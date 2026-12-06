"""Serial ERM leave-one-domain-out completion queue."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path("$LGG_ROOT/results/erm_domainnet_fourfold_trial1_20261205")
OLD = Path("$LGG_ROOT/results/domainnet_3to1_erm_pego_domainbed_iid")
PYTHON = "$LGG_ROOT/envs/lgg/bin/python"
CONTROL = ROOT / "control"
DOMAINS = [(0, "clipart"), (2, "painting"), (5, "sketch")]
GPU = "0"
GPU_UUID = "[gpu-redacted]"

def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)

def validate_complete(path):
    complete = json.loads((path / "complete.json").read_text())
    selected = json.loads((path / "selected.json").read_text())
    records = [json.loads(line) for line in (path / "checkpoints.jsonl").read_text().splitlines()]
    assert complete["updates"] == 15000
    assert records[-1]["updates"] == 15000
    assert [row["step"] for row in records] == list(range(0, 15000, 1000)) + [14999]
    best = max(records, key=lambda record: record["train_out"])
    assert selected == best and complete["best"] == best
    return dict(best_step=best["step"], source_val=best["train_out"],
                iid=best["test_in"], test_out=best["test_out"])

def summarize():
    rows = [dict(target="real", reused=True, **validate_complete(OLD / "ERM/formal"))]
    for index, name in DOMAINS:
        for path in sorted((ROOT / name).glob("attempt_*/ERM/formal/complete.json")):
            result = validate_complete(path.parent)
            rows.append(dict(target=name, reused=False, **result))
            break
    temporary = ROOT / "folds_summary.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ROOT / "folds_summary.csv")
    report = dict(completed_folds=len(rows), folds=rows)
    if len(rows) == 4:
        report["four_domain_mean"] = {
            key: sum(row[key] for row in rows) / 4
            for key in ("source_val", "iid", "test_out")
        }
    write(ROOT / "summary.json", report)
    return rows

def admission(target):
    budget = json.loads((OLD / "ERM/state.json").read_text())["budget_mib"]
    while True:
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:")) / 1024
        free = int(subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True).strip())
        if available > 10240 and free >= budget:
            return
        write(ROOT / "status.json", dict(status="WAITING_RESOURCES", target=target,
              ram_available_mib=available, gpu_free_mib=free, gpu=GPU, controller_pid=os.getpid()))
        time.sleep(30)

def stage(action, folder, index, smoke=False):
    command = [PYTHON, "-B", "-u", str(CONTROL / "domainnet_fourfold.py"), action]
    if smoke:
        command.append("--smoke")
    label = "smoke" if smoke else action
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       DOMAINNET_TARGET_ID=str(index), DOMAINNET_FOLD_ROOT=str(folder),
                       TORCH_HOME=str(OLD / "torch"), OMP_NUM_THREADS="2",
                       MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    environment.pop("PYTHONPATH", None)
    with (folder / (label + ".console.log")).open("a") as log:
        child = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        status = {"prepare": "PREPARING", "smoke": "SMOKE_TEST", "ERM": "RUNNING"}[label]
        write(ROOT / "status.json", dict(status=status,
              target=index, child_pid=child.pid, controller_pid=os.getpid(), gpu=GPU))
        result = child.wait()
    if result:
        raise RuntimeError(f"{action} target {index} exited {result}; see {folder}")

def verify_pego_pair(folder, name):
    """Check paired splits and initial sampling if PEGO has prepared this fold."""
    peer = Path("$LGG_ROOT/results/pego_domainnet_fourfold_trial1_20261205") / name
    protocol = json.loads((folder / "protocol.json").read_text())
    for reference in sorted(peer.glob("attempt_*/protocol.json"), reverse=True):
        reference_sampling = reference.parent / "sampling_reference.json"
        if not reference_sampling.is_file():
            continue
        pego = json.loads(reference.read_text())
        for key in ("sha256", "source_ids", "target_id", "training_seed",
                    "train_loader_seeds", "eval_loader_seeds", "holdout_fraction", "steps", "check"):
            if protocol[key] != pego[key]:
                raise ValueError(f"{name} ERM/PEGO protocol differs at {key}")
        assert (folder / "sampling_reference.json").read_bytes() == reference_sampling.read_bytes()
        print(f"{name}: ERM and PEGO sample splits and initial batch indices match", flush=True)
        return
    print(f"{name}: PEGO has not yet prepared the paired fold", flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Queue is already active.", flush=True)
            return
        original = json.loads((OLD / "protocol.json").read_text())
        assert original["target_id"] == 4 and set(original["source_ids"]) == {0, 2, 5}
        assert original["steps"] == 15000 and original["check"] == 1000
        uuid = subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
        assert uuid == GPU_UUID
        state = json.loads((OLD / "ERM/state.json").read_text())
        model = json.loads((OLD / "ERM/formal/model.json").read_text())
        complete = json.loads((OLD / "ERM/formal/complete.json").read_text())
        assert state["state"] == "complete" and model["method"] == "ERM"
        assert model["protocol"] == complete["sha256"] == original["sha256"]
        for index, name in DOMAINS:
            if any(row["target"] == name for row in summarize()):
                continue
            admission(name)
            target = ROOT / name
            target.mkdir(exist_ok=True)
            folder = target / f"attempt_{len(list(target.glob('attempt_*')))+1:03d}"
            folder.mkdir()
            stage("prepare", folder, index)
            verify_pego_pair(folder, name)
            admission(name)
            stage("ERM", folder, index, smoke=True)
            admission(name)
            stage("ERM", folder, index)
            summarize()
        write(ROOT / "status.json", dict(status="COMPLETE", completed_folds=4,
              controller_pid=os.getpid(), summary=str(ROOT / "summary.json")))

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        write(ROOT / "status.json", dict(status="FAILED", error=repr(error),
              controller_pid=os.getpid()))
        traceback.print_exc()
        sys.exit(1)
