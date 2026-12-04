import json
import shutil
import subprocess
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
RUN = CODE.parent
RESULTS = RUN / "results-branch" / "domainnet_3to1_erm_pego_domainbed_iid"
BRANCH = "results/domainnet_3to1_erm_pego_domainbed_iid"


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize():
    summaries = {}
    for method in ("ERM", "PEGO"):
        root = RUN / method / "formal"
        complete = read_json(root / "complete.json")
        model = read_json(root / "model.json")
        checkpoints = read_lines(root / "checkpoints.jsonl")
        assert [x["step"] for x in checkpoints] == [*range(0, 15000, 1000), 14999]
        assert complete["updates"] == 15000 and len(read_lines(root / "updates.jsonl")) == 15000
        selected = max(checkpoints, key=lambda row: row["train_out"])
        assert selected == complete["best"] == read_json(root / "selected.json")
        assert selected["iid"] == selected["test_in"] == selected["Real_in_acc"]
        summaries[method] = {"source_val": selected["train_out"], "iid": selected["iid"],
                             "test_in": selected["test_in"], "test_out": selected["test_out"],
                             "best_step": selected["step"], "best_updates": selected["updates"],
                             "backbone": model["backbone"], "trainable_parameters": model["trainable_parameters"]}
    protocol = read_json(RUN / "protocol.json")
    reference = read_json(RUN / "sampling_reference.json")
    assert all(read_json(RUN / m / "formal/sampling.json") == reference for m in summaries)
    metric_results = {}
    for metric in ("iid", "test_in", "test_out"):
        erm, pego = [summaries[method][metric] for method in summaries]
        decline = (pego-erm) / (1-erm)*100 if erm < 1 else None
        metric_results[metric] = {"erm_error_pct": 100*(1-erm), "pego_error_pct": 100*(1-pego),
                                  "relative_error_reduction_pct": decline,
                                  "strictly_above_10_pct": decline > 10 if decline is not None else None}
    return {"splits_sha256": protocol["sha256"], "methods": summaries, "metrics": metric_results,
            "accuracy_units": "fraction", "comparison": "complete methods with different backbones",
            "selection": "max mean source validation accuracy, earliest tied checkpoint"}


def publish_local(report):
    RESULTS.mkdir(parents=True, exist_ok=True)
    for filename in ("protocol.json", "splits.npz", "sampling_reference.json"):
        shutil.copy2(RUN / filename, RESULTS / filename)
    for method in report["methods"]:
        for phase in ("smoke", "formal"):
            dest = RESULTS / method / phase
            dest.mkdir(parents=True, exist_ok=True)
            for path in sorted((RUN / method / phase).glob("*.json*")):
                shutil.copy2(path, dest / path.name)
            for filename in (phase + ".log", phase + "_resources.jsonl"):
                shutil.copy2(RUN / method / filename, dest / filename)
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    subprocess.run(["git", "-C", str(RESULTS), "add", "."], check=True)
    subprocess.run(["git", "-C", str(RESULTS), "-c", "user.name=lgg experiments",
                    "-c", "user.email=lgg-experiments@users.noreply.github.com",
                    "commit", "-m", "Record DomainNet ERM and PEGO DomainBed IID results"], check=True)


if __name__ == "__main__":
    while not all((RUN / method / "formal/complete.json").is_file() for method in ("ERM", "PEGO")):
        time.sleep(60)
    report = summarize()
    publish_local(report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
