import argparse
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
RUN = CODE.parent
SHARED = RUN.parent / "four_datasets_rd_mcc_20261204"
OLD = RUN.parent / "domainnet_3to1_erm_pego_trial1_20261203_9tZIB6"
GPU = {"ERM": 0, "PEGO": 1}
HEADROOM = 5120
MIN_RAM = 5120
ADMISSION_RAM = 18000


def json_read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def gpu_query(gpu):
    row = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(",")
    return row[0].strip(), int(row[1])


def gpu_processes(uuid):
    lines = subprocess.check_output([
        "nvidia-smi", "-i", uuid, "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    usage = {}
    for line in lines:
        fields = [x.strip() for x in line.split(",")]
        if len(fields) == 2 and all(x.isdigit() for x in fields):
            usage[int(fields[0])] = int(fields[1])
    return usage


def available_ram():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable is unavailable")


def is_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def stop_child(child):
    if child.poll() is not None:
        return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def managed_run(method, phase, budget):
    gpu = GPU[method]
    state = RUN / method / "state.json"
    log = state.parent / (phase + ".log")
    ledger = SHARED / f"gpu{gpu}.json"
    pid = str(os.getpid())
    command = [sys.executable, "-u", str(CODE / "domainnet_domainbed.py"), method]
    if phase == "smoke":
        command.append("--smoke")
    with (SHARED / f"gpu{gpu}.lock").open("a") as lock, log.open("x") as output:
        while True:
            with (SHARED / "host-admission.lock").open("a") as host_lock:
                fcntl.flock(host_lock, fcntl.LOCK_EX)
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    reservations = {p: row for p, row in json_read(ledger, {}).items() if is_alive(p)}
                    uuid, free = gpu_query(gpu)
                    usage = gpu_processes(uuid)
                    pending = sum(max(0, v["budget"] - usage.get(v["child"], 0)) for v in reservations.values())
                    ram = available_ram()
                    record = dict(phase=phase, gpu=gpu, gpu_uuid=uuid, free_mib=free,
                                  reserved_mib=pending, budget_mib=budget, available_ram_mib=ram)
                    if free-pending > budget+HEADROOM and ram >= ADMISSION_RAM:
                        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
                                           TORCH_HOME=str(RUN / "torch"))
                        child = subprocess.Popen(command, cwd=CODE, env=environment, stdout=output,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                        reservations[pid] = dict(child=child.pid, budget=budget)
                        json_write(ledger, reservations)
                        json_write(state, dict(record, state="running", pid=child.pid))
                        break
                    json_write(state, dict(record, state="waiting_resources"))
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(20)
        peak = 0
        reason = None
        min_ram = ram
        try:
            tick = 0
            with (state.parent / (phase + "_resources.jsonl")).open("x", buffering=1) as metrics:
                while child.poll() is None:
                    ram = available_ram()
                    min_ram = min(ram, min_ram)
                    if ram < MIN_RAM:
                        reason = "host_memory_below_5_GiB"
                        stop_child(child)
                        break
                    if tick % 5 == 0:
                        _, free = gpu_query(gpu)
                        used = gpu_processes(uuid).get(child.pid, 0)
                        peak = max(peak, used)
                        metrics.write(json.dumps({"unix_time": time.time(), "used_mib": used,
                                                  "free_mib": free, "available_ram_mib": ram}) + "\n")
                    tick += 1
                    time.sleep(2)
        finally:
            stop_child(child)
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                reservations = json_read(ledger, {})
                reservations.pop(pid, None)
                json_write(ledger, reservations)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        passed = child.returncode == 0 and (state.parent / phase / "complete.json").is_file()
        json_write(state, dict(record, state="complete" if passed else "stopped" if reason else "failed",
                               peak_process_gpu_mib=peak, min_ram_mib=min_ram, exit_status=child.returncode,
                               reason=reason))
        if not passed:
            raise SystemExit(child.returncode or 1)
        return peak


def run(method):
    destination = RUN / method
    destination.mkdir(exist_ok=True)
    state = destination / "state.json"
    while not (RUN / "protocol.json").is_file():
        json_write(state, {"state": "waiting_for_protocol", "gpu": GPU[method]})
        time.sleep(10)
    old_peak = math.ceil(json_read(OLD / method / "training_complete.json")["peak_vram_bytes"] / 2**20)
    minimum_budget = old_peak + 1024
    smoke_peak = managed_run(method, "smoke", minimum_budget)
    both = [RUN / name / "smoke/complete.json" for name in GPU]
    while not all(path.exists() for path in both):
        json_write(state, {"state": "waiting_for_other_smoke", "gpu": GPU[method]})
        other = next(name for name in GPU if name != method)
        other_state = json_read(RUN / other / "state.json", {})
        if other_state.get("state") in ("failed", "stopped"):
            raise SystemExit("The other method failed the protocol smoke check")
        time.sleep(10)
    assert json_read(RUN / "ERM/smoke/sampling.json") == json_read(RUN / "PEGO/smoke/sampling.json")
    managed_run(method, "formal", max(minimum_budget, smoke_peak + 1024))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=GPU)
    run(parser.parse_args().method)
