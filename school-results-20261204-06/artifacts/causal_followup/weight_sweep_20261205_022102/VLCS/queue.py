
import json
import os
import subprocess
import sys
import time
from pathlib import Path

queue_dir = Path(__file__).resolve().parent
plan = json.loads((queue_dir / "plan.json").read_text())
state_file = queue_dir / "state.json"

def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

states = {case["name"]: {"status": "QUEUED"} for case in plan["cases"]}
while subprocess.run(["tmux", "has-session", "-t", "=" + plan["session"]],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
    save(state_file, {"status": "WAITING_FOR_PREVIOUS", "previous": plan["previous"], "cases": states})
    time.sleep(30)

previous = Path(plan["previous"])
results = {}
if (previous / "summary.json").exists():
    results["previous"] = json.loads((previous / "summary.json").read_text())

for case in plan["cases"]:
    name = case["name"]
    dest = queue_dir / name
    states[name] = {"status": "RUNNING"}
    save(state_file, {"status": "RUNNING", "current": name, "cases": states})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan["gpu"]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONPATH=plan["code"], OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    with (dest / "controller.log").open("x") as log:
        process = subprocess.run([sys.executable, "-u", str(dest / "launch.py")],
                                 cwd=plan["code"], env=env, stdout=log, stderr=subprocess.STDOUT)
    summary = dest / "summary.json"
    if process.returncode == 0 and summary.exists():
        results[name] = json.loads(summary.read_text())
        states[name] = {"status": "COMPLETE", "mean": results[name]["mean"]}
    else:
        states[name] = {"status": "FAILED", "exit_code": process.returncode,
                        "log": str(dest / "controller.log")}
    winner = max(results, key=lambda case: results[case]["mean"]["source_val"]) if results else None
    save(queue_dir / "comparison.json", {"cases": results, "best_by_mean_source_val": winner})

save(state_file, {"status": "COMPLETE" if all(x["status"] == "COMPLETE" for x in states.values())
                  else "FINISHED_WITH_FAILURES", "cases": states})
