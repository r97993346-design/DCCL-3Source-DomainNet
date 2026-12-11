"""Per-fold resource policy for subsequent jobs; prior folds retain their recorded settings."""
import json
from pathlib import Path
import time


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def effective_config_path(folder):
    override = folder / "resource_config.json"
    return override if override.exists() else folder.parent / "config.json"


def expected_workers(folder, original=4):
    return 2 if (folder / "resource_policy.json").exists() else original


def diagnostic_steps(folder, filename):
    path = folder / filename
    return [json.loads(line)["step"] for line in path.read_text().splitlines()] if path.exists() else []


def prepare_command(command):
    command = list(command)
    folder = Path(command[command.index("--output_root") + 1]).parent
    config_index = next(i for i, value in enumerate(command) if Path(value).name == "config.json")
    config = json.loads(Path(command[config_index]).read_text())
    config["ind_grad_steps"] = []
    save_json(folder / "resource_config.json", config)
    command[config_index] = str(folder / "resource_config.json")
    command[command.index("--num_workers") + 1] = "2"
    for i, value in enumerate(command):
        if Path(value).name in ("observe.py", "observe_A1.py", "observe_A2.py"):
            original = Path(value)
            replacement = original.with_name(original.stem + "_resource2.py")
            if not replacement.exists():
                raise FileNotFoundError(replacement)
            command[i] = str(replacement)
            break
    else:
        raise ValueError("Unknown observer entry point")
    save_json(folder / "resource_policy.json", {
        "num_workers_per_source": 2, "ind_grad_steps": [],
        "reason": "User request on 2026-12-11", "created_unix": time.time(),
    })
    return command


def adopt_existing(folder):
    if not folder.exists():
        return False
    candidates = []
    target = str(folder / "raw").encode()
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            cmd = (path / "cmdline").read_bytes().split(b"\0")
            if b"--algorithm" in cmd and target in cmd and (path / "comm").read_text().strip() == "python":
                candidates.append(int(path.name))
        except OSError:
            continue
    if len(candidates) > 1:
        raise RuntimeError(f"Multiple training parents for {folder}: {candidates}")
    if candidates:
        pid = candidates[0]
        save_json(folder / "queue_adoption.json", {
            "training_pid": pid, "adopted_unix": time.time(), "resource_policy_applies_to": "subsequent jobs",
        })
        print(f"Adopting existing training PID {pid} in {folder}", flush=True)
        while (Path("/proc") / str(pid)).exists():
            try:
                stat = (Path("/proc") / str(pid) / "stat").read_text()
                if stat[stat.rfind(")") + 2:].split()[0] == "Z":
                    break
            except FileNotFoundError:
                break
            time.sleep(5)
        return True
    # A child may have finished just before the queue was handed over.
    # The caller's full validation is required before writing completion.
    return bool(list(folder.glob("raw/*/*/results.jsonl")))
