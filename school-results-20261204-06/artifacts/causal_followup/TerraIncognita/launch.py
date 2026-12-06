
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for fold in range(4):
    dest = root / f"env{fold}"
    dest.mkdir()
    command = [sys.executable, "-u", "train_all.py", f"Terra_ClipGuidedCrossDomain_trial1_fold{fold}",
               str(root / "config.json"), "--dataset", "TerraIncognita", "--algorithm", "CIPTDCCL",
               "--data_dir", "/home/hooasia/lgg/data/repro_dccl_data",
               "--cipt_clip_path", "/home/hooasia/.cache/clip/ViT-B-16.pt", "--test_envs", str(fold),
               "--source_sampling", "domain_balanced", "--steps", "5001", "--checkpoint_freq", "300",
               "--trial_seed", "1", "--hparams_seed", "0", "--batch_size", "32",
               "--holdout_fraction", "0.2", "--num_workers", "8", "--eval_num_workers", "0",
               "--deterministic", "--source_only_selection", "--evalmode", "all", "--aug", "0.0",
               "--model_save", "0", "--cipt_cache_eval_visual", "--output_root", str(dest)]
    (dest / "command.json").write_text(json.dumps(command, indent=2))
    (root / "status.json").write_text(json.dumps({"status": "RUNNING", "fold": fold}))
    with (dest / "console.log").open("x") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        (root / "status.json").write_text(json.dumps({"status": "FAILED", "fold": fold, "exit": result.returncode}))
        raise SystemExit(result.returncode)
folds = []
for fold in range(4):
    path, = (root / f"env{fold}").rglob("results.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert records[-1]["step"] == 5000
    best = max(records, key=lambda row: row["train_out"])
    folds.append({"fold": fold, "best_step": best["step"], "source_val": best["train_out"],
                  "iid": best["test_in"], "test_in": best["test_in"], "test_out": best["test_out"]})
summary = {"status": "COMPLETE", "folds": folds,
           "mean": {metric: sum(row[metric] for row in folds) / 4
                    for metric in ("source_val", "iid", "test_in", "test_out")}}
(root / "summary.json").write_text(json.dumps(summary, indent=2))
(root / "status.json").write_text(json.dumps({"status": "COMPLETE"}))
