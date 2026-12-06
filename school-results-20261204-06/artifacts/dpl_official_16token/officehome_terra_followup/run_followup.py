
import json
import subprocess
import sys
from pathlib import Path

from domainbed.lib.misc import seed_hash
from domainbed.model_selection import IIDAccuracySelectionMethod

root = Path(__file__).resolve().parent
protocol = json.loads((root / "protocol.json").read_text())
dataset_root = Path(protocol["data_dir"])
code = Path(protocol["code"])
commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=code, text=True).strip()
assert commit == protocol["commit"]

def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

import time
dependency = Path(protocol["dependency"])
while True:
    status_file = dependency / "status.json"
    state = json.loads(status_file.read_text()) if status_file.exists() else {}
    if state.get("status") == "COMPLETE":
        break
    if state.get("status") in ("FAILED", "VLCS_DECODE_FAILED"):
        save(root / "status.json", {"status":"DEPENDENCY_FAILED", "dependency_status":state})
        sys.exit(1)
    save(root / "status.json", {"status":"WAITING_FOR_PACS_VLCS", "dependency":str(dependency)})
    time.sleep(30)

results = {}
for dataset in protocol["datasets"]:
    folds = []
    for fold in range(4):
        dest = root / dataset / f"env{fold}"
        dest.mkdir(parents=True)
        save(root / "status.json", {"status":"RUNNING", "dataset":dataset, "fold":fold, "completed":results})
        command = [sys.executable, "-u", str(root / "train_official.py"),
                   "--data_dir", str(dataset_root), "--dataset", dataset, "--algorithm", "DPLCLIP",
                   "--test_envs", str(fold), "--trial_seed", "1", "--hparams_seed", "0",
                   "--seed", str(seed_hash(dataset,"DPLCLIP",[fold],0,1)),
                   "--hparams", json.dumps(protocol["hparams_overrides"]),
                   "--output_dir", str(dest)]
        save(dest / "command.json", command)
        print("START", dataset, fold, flush=True)
        with (dest / "console.log").open("x") as log:
            process = subprocess.run(command, cwd=code, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode or not (dest / "done").exists():
            save(root / "status.json", {"status":"FAILED", "dataset":dataset, "fold":fold,
                                       "returncode":process.returncode, "completed":results})
            sys.exit(process.returncode or 1)
        records = [json.loads(line) for line in (dest / "results.jsonl").read_text().splitlines()]
        assert records[-1]["step"] == 5000
        best = max(records, key=lambda row: IIDAccuracySelectionMethod._step_acc(row)["val_acc"])
        score = IIDAccuracySelectionMethod._step_acc(best)
        fold_result = dict(fold=fold, best_step=best["step"], source_val=float(score["val_acc"]),
                           iid=float(score["test_acc"]), test_out=best[f"env{fold}_out_acc"])
        save(dest / "summary.json", fold_result)
        folds.append(fold_result)
    results[dataset] = {"folds":folds, "mean":{
        key:sum(row[key] for row in folds)/len(folds) for key in ("source_val","iid","test_out")}}
    save(root / "summary.json", results)
save(root / "status.json", {"status":"COMPLETE", "datasets":list(results)})
