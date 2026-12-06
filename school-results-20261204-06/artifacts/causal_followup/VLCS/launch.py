
import importlib.util
import json
from pathlib import Path
from PIL import ImageFile

ROOT = Path(__file__).resolve().parent
ImageFile.LOAD_TRUNCATED_IMAGES = True
runner_path = Path('/media/hooasia/data/dplclip_upstream_n4_20261204-code/DCCL/DCCL/scripts/dplclip_upstream/run_vlcs.py')
spec = importlib.util.spec_from_file_location("vlcs_upstream", runner_path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.ROOT = ROOT
runner.MANIFESTS = ROOT / "manifests"
try:
    runner.check()
    for fold in range(4):
        runner.train(fold)
    folds = [json.loads((ROOT / "VLCS" / f"env{fold}" / "best_summary.json").read_text())
             for fold in range(4)]
    runner.atomic(ROOT / "summary.json", {
        "status": "COMPLETE", "folds": folds,
        "mean": {metric: sum(row[metric] for row in folds) / 4
                 for metric in ("source_val", "iid", "test_in", "test_out")},
    })
except Exception as exc:
    runner.atomic(ROOT / "controller_failure.json", {"status": "FAILED", "error": repr(exc)})
    raise
