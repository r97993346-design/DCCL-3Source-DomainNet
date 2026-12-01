"""Wait for the specified local OfficeHome GPU0 queue to finish."""
import fcntl
import json
import os
from contextlib import ExitStack
from pathlib import Path

DOMAINS = {"Art", "Clipart", "Product", "Real_World"}
WEIGHTS = (7, 10)


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return {}


def matching_cases(root):
    for run in sorted(root.iterdir()):
        if not run.is_dir() or run.name.startswith("."):
            continue
        for dataset in dict.fromkeys((run / "OfficeHome", run / "OfficeHome" / "OfficeHome",
                        run if "officehome" in run.name.lower() else run / "OfficeHome")):
            cases = {}
            for config in (dataset / "trials").glob("*/config.json"):
                cfg = read(config)
                cc = cfg.get("cipt_condcov_weight")
                if cfg.get("cipt_s_uniform_weight") == 0.5 and cc in WEIGHTS:
                    cases.setdefault(cc, set()).add(config.parent)
            if cases:
                yield run, dataset, cases


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def live_processes(path):
    prefixes = tuple(os.fsencode(str(p)) + b"/" for p in {path, path.resolve()})
    live = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(arg.startswith(prefixes) for arg in args):
            live.append(int(proc.name))
    return live


def check(output_root):
    observed = {}
    ready = []
    for run, dataset, cases in matching_cases(output_root):
        status = read(dataset / "status.json") or read(run / "status.json")
        protocol = read(dataset / "protocol.json") or read(run / "protocol.json")
        gpu = status.get("gpu", protocol.get("gpu"))
        state = status.get("state")
        completed = status.get("completed_cases", [])
        verified = {}
        for weight, folders in cases.items():
            for folder in sorted(folders):
                folds = read(folder / "result.json").get("folds", [])
                names = {f.get("domain") for f in folds}
                if (folder.name in completed and len(folds) == 4
                        and {f.get("fold") for f in folds} == set(range(4))
                        and {n.replace(" ", "_").lower() for n in names if isinstance(n, str)}
                        == {d.lower() for d in DOMAINS}
                        and all(read(folder / f"fold_{i}.json").get("fold") == i for i in range(4))):
                    verified[weight] = folder.name
        observed[str(dataset)] = dict(gpu=gpu, state=state,
            configured_weights=sorted(cases), completed_cases=verified)
        if gpu != 0 or state != "stopped" or set(verified) != set(WEIGHTS):
            continue
        if pid_alive(status.get("controller_pid")) or pid_alive(status.get("pid")) or live_processes(run):
            observed[str(dataset)]["processes_exited"] = False
            continue
        with ExitStack() as locks:
            for lock in {dataset / "ablation.lock", run / "ablation.lock",
                         dataset / "controller.lock", run / "controller.lock"}:
                if lock.is_file():
                    try:
                        fcntl.flock(locks.enter_context(lock.open("rb")), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        break
            else:
                ready.append(dict(output=str(dataset), completed_cases=verified,
                                  completed_folds=8, processes_exited=True))
    return (ready[0] if len(ready) == 1 else None), observed
