"""Run four PACS RD+MCC settings, preserving the completed controls' protocol."""
import fcntl
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import core

p, runner = core.p, core.runner
NAME = "pacs_rd_mcc_joint_a3_a6_20261201"
ROOT = Path("/media/hooasia/data/outputs") / NAME
SOURCE = ROOT / "reference"
DATASETS = ("PACS",)
DATASET, = DATASETS
GPU = 0
CASES = {"A3": (0.5, 20), "A4": (1, 10), "A5": (1, 20), "A6": (2, 20)}
CONTROLS = {"A0": ("none", 0), "A1": ("relative_distance", 2), "A2": ("mcc", 20)}
METRICS = ("source_val", "iid", "test_in", "test_out")
STEPS = list(range(0, 5001, 100))
core.ROOT = p.OUTPUT = runner.OUTPUT = ROOT


def status(state, **fields):
    p.write_json(ROOT / "status.json", dict(state=state, gpu=GPU, controller_pid=os.getpid(), **fields))
    (ROOT / "sync.request").touch()


def folder_for(case):
    return ROOT / DATASET / "trials" / case


def prepare():
    baseline = p.read_json(SOURCE / "A0" / "config.json")
    fixed = p.read_json(SOURCE / "protocol.json")
    args = dict(fixed["fixed_args"], num_workers=4)
    seeds = [p.seed_for(DATASET, fold) for fold in range(4)]
    effective = {}
    for case, (constraint, weight) in CONTROLS.items():
        base = SOURCE / case
        cfg = p.read_json(base / "config.json")
        assert cfg == dict(baseline, cipt_env_constraint=constraint, cipt_env_loss_weight=weight), case
        control = p.read_json(base / "result.json")
        assert [f["fold"] for f in control["folds"]] == list(range(4))
        assert [f["seed"] for f in control["folds"]] == seeds == fixed["seeds"]
        for fold in control["folds"]:
            rows = p.read_rows(Path(fold["log"]))
            first = rows[0]["args"]
            hparams = rows[0]["hparams"]
            if case == "A0":
                effective[fold["fold"]] = hparams
            else:
                assert hparams == dict(effective[fold["fold"]], cipt_env_constraint=constraint,
                                       cipt_env_loss_weight=weight), (case, fold["fold"])
            assert all(first[k] == v for k, v in args.items()), (case, fold["fold"])
            assert first["cipt_cache_eval_visual"] is True and first["seed"] == fold["seed"]
            assert [r["step"] for r in rows] == p.EVAL_STEPS
            assert max(rows, key=lambda r: r["train_out"])["step"] == fold["selected_step"]
            assert len(p.read_rows(Path(fold["learning_rates"]))) == 5001
    assert fixed["eval_cache"] and fixed["checkpoint_selection"] == "earliest_max_source_val"
    required = dict(lr=2e-5,cipt_lr_schedule="cosine",cipt_lr_min=0.,optimizer="adam",
        weight_decay=0.,batch_size=32,cipt_clip_backbone="ViT-B/16",cipt_prompt_length=4,
        cipt_prompt_init="a photo of a",cipt_clip_teacher_mix=.25,cipt_use_de=True,
        cipt_e_cls_weight=1.,cipt_s_uniform_weight=2.,cipt_condcov_weight=5.,ind_mode="condcov",
        cipt_use_ind=False,cipt_use_tda=False,cipt_use_contrastive=False,cipt_contrastive_weight=0.,
        cipt_causal_contrastive_weight=0.,swad=None,cipt_env_inference="e_only",
        cipt_template_mode="b5b",cipt_env_selection="all",cipt_env_topk=80,cipt_rd_anchor_mode="full")
    assert all(baseline[k] == v for k, v in required.items())
    for case,(rd,mcc) in CASES.items():
        folder = folder_for(case)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "config.json"
        config = dict(baseline, cipt_env_constraint="rd_mcc", cipt_env_loss_weight=0.,
                      cipt_rd_weight=rd,cipt_mcc_weight=mcc,ind_grad_steps=STEPS)
        if path.exists():
            assert p.read_json(path) == config
        else:
            p.write_json(path, config)
    p.write_json(SOURCE / "effective_hparams_by_fold.json",effective)
    p.write_json(ROOT / "protocol_audit.json", dict(
        control_mapping={"A0":"causal_only","A1":"RD2","A2":"MCC20"},
        verified_historical_folds=12,
        requested=dict(steps=5000,checkpoint_freq=100),
        effective=dict(steps=5001,checkpoint_freq=300),
        reason="Use the source-validation selection grid and actual Adam update budget of the completed PACS controls.",
        diagnostic_interval=100, source_selection="earliest_max_source_val",
        environment_bank="Frozen CLIP, official B5b 80 templates with identical class and template indices",
        rd="Cosine relationship MSE to a normalized full-bank class anchor; frozen text targets",
        mcc="Mean ordered-pair predictive KL across templates; both E-dependent predictions remain differentiable",
        gradients="RD and MCC both use the same E, with no connection to S, frozen CLIP or learnable classifier prompts",
        changes=["Independent RD and MCC coefficients", "Observation-only diagnostics every 100 updates"]))
    p.write_json(ROOT / "protocol.json", dict(gpu=GPU,order=list(CASES),cases=CASES,
        fixed_args=args,training_seeds=seeds,model_selection="earliest_max_source_val",
        diagnostics_steps=STEPS, fixed_hparams=required, eval_cache=True,
        minimum_available_ram_bytes=10_000_000_000))
    return args, effective


def resource_gate(gpu, case, fold):
    while True:
        ram = runner.available_ram_kib() * 1024
        query = subprocess.check_output(["nvidia-smi","-i",gpu,"--query-compute-apps=pid",
                                         "--format=csv,noheader,nounits"], text=True)
        busy = [int(pid) for pid in query.splitlines() if pid.strip().isdigit()]
        if ram > 10_000_000_000 and not busy:
            p.write_json(ROOT / "resource_gate.json", dict(case=case,fold=fold,gpu=GPU,
                         available_ram_bytes=ram,gpu0_compute_pids=busy))
            return
        status("waiting_for_gpu0_or_ram",case=case,fold=fold,
               available_ram_bytes=ram,gpu0_compute_pids=busy)
        time.sleep(15)


def gradient_summary(attempt):
    norms = p.read_rows(attempt / "gradient_norms.jsonl")
    cosine = p.read_rows(attempt / "gradient_cosines.jsonl")
    assert [r["step"] for r in norms] == [r["step"] for r in cosine] == STEPS
    summary = {}
    for space in cosine[0]["cosines"]:
        directions = [r["cosines"][space]["rd_vs_mcc"] for r in cosine]
        valid = [x for x in directions if x is not None]
        def norm_ratio(key):
            values = [r["norms"][space]["joint"][key] for r in norms]
            values = [x for x in values if x is not None]
            return statistics.mean(values) if values else None
        summary[space] = dict(
            rd_mcc_cosine_mean=statistics.mean(valid) if valid else None,
            rd_mcc_conflict_rate=sum(x < 0 for x in valid) / len(valid) if valid else None,
            valid_records=len(valid), joint_to_e_cls_mean=norm_ratio("ratio_to_e_cls"),
            joint_to_decomposition_mean=norm_ratio("ratio_to_decomposition"))
    p.write_json(attempt / "gradient_summary.json", summary)
    return summary


def report():
    results = {k:p.read_json(SOURCE / k / "result.json") for k in CONTROLS}
    for case in CASES:
        path = folder_for(case) / "result.json"
        if path.is_file():
            results[case] = p.read_json(path)
    def deltas(row, refs):
        return {f"{k}_delta_pp_vs_{case}":100*(row[k]-ref[k])
                for case,ref in refs.items() for k in METRICS}
    rows, folds = [], []
    for case,result in results.items():
        weights = CASES.get(case, {"A0":(0,0),"A1":(2,0),"A2":(0,20)}.get(case))
        refs = {k:results[k] for k in CONTROLS}
        grad_fields = ("rd_mcc_cosine_mean","rd_mcc_conflict_rate","joint_to_e_cls_mean","joint_to_decomposition_mean")
        per_case = []
        for f in result["folds"]:
            grad = f.get("gradient_summary",{}).get("E",{})
            per_case.append(grad)
            folds.append(dict(case=case,domain=f["domain"],seed=f["seed"],checkpoint=f["selected_step"],
                **{k:f[k] for k in METRICS},**deltas(f,{k:v["folds"][f["fold"]] for k,v in refs.items()}),
                **{key:grad.get(key) for key in grad_fields}))
        rows.append(dict(case=case,rd=weights[0],mcc=weights[1],**{k:result[k] for k in METRICS},
            **deltas(result,refs),**{key:statistics.mean(xs) if (xs:=[f[key] for f in per_case
                         if f.get(key) is not None]) else None for key in grad_fields}))
    p.write_csv(ROOT / "comparison.csv",rows,list(rows[0]))
    p.write_csv(ROOT / "folds_comparison.csv",folds,list(folds[0]))
    if len(results) == 7:
        final_report(results, rows)


def final_report(results, rows):
    by_case = {row["case"]:row for row in rows}
    lines = ["# PACS RD and MCC joint constraints", "",
             "All scores use the earliest checkpoint with maximum source validation accuracy. "
             "Differences are in percentage points.", "",
             "| Case | IID (%) | Test Out (%) | ΔIID vs RD-only | ΔIID vs MCC-only | E RD/MCC cosine | E conflict rate | Joint/E CE norm |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case,row in by_case.items():
        diag = [row[k] for k in ("rd_mcc_cosine_mean","rd_mcc_conflict_rate","joint_to_e_cls_mean")]
        fields = " | ".join(f"{v:.4f}" if v is not None else "N/A" for v in diag)
        lines.append(f"| {case} | {row['iid']*100:.4f} | {row['test_out']*100:.4f} | "
                     f"{row['iid_delta_pp_vs_A1']:+.4f} | {row['iid_delta_pp_vs_A2']:+.4f} | {fields} |")
    lines += ["", "## Matched comparisons", ""]
    for a,b in (("A3","A5"),("A5","A6"),("A4","A5")):
        iid = 100*(results[b]["iid"]-results[a]["iid"])
        test = 100*(results[b]["test_out"]-results[a]["test_out"])
        lines.append(f"- {a} → {b}, IID {iid:+.4f} pp and Test Out {test:+.4f} pp.")
    candidates = [by_case[case] for case in CASES]
    for metric in ("iid", "test_out"):
        highest = max(candidates, key=lambda row: row[metric])
        lines.append(f"- Highest joint {metric}: {highest['case']} ({highest[metric]*100:.4f}%). "
                     f"Δ vs A1 {highest[f'{metric}_delta_pp_vs_A1']:+.4f} pp, "
                     f"Δ vs A2 {highest[f'{metric}_delta_pp_vs_A2']:+.4f} pp.")
    lines += ["", "## Gradient and performance trends", ""]
    for field in ("rd_mcc_cosine_mean","rd_mcc_conflict_rate","joint_to_e_cls_mean",
                  "joint_to_decomposition_mean"):
        matched = [(row[field],row["iid"]) for row in candidates if row[field] is not None]
        enough = len(matched) >= 3 and len({x for x,_ in matched}) > 1 and len({y for _,y in matched}) > 1
        correlation = f"{statistics.correlation(*zip(*matched)):+.3f}" if enough else "N/A"
        lines.append(f"- Four-configuration correlation with IID for {field}: {correlation}.")
    lines += ["", "A3 → A5 → A6 varies RD at MCC=20. A4 → A5 varies MCC at RD=1. "
              "The conflict rate counts negative RD/MCC cosines among defined observations. "
              "Joint-to-E-CE and joint-to-decomposition norms describe the strength of the extra constraint. "
              "The comparisons are descriptive at one trial seed.",
              "", "See folds_comparison.csv and each fold's gradient files for per-domain metrics and trajectories."]
    p.write_text(ROOT / "final_analysis.md","\n".join(lines)+"\n")


def run():
    with (ROOT / "ablation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        args,effective=prepare()
        assert p.read_json(ROOT / "preflight.json")["passed"]
        p.FIXED_ARGS.update(args)
        p.PROTOCOL_ARGS.update(args,cipt_cache_eval_visual=True)
        report()
        gpu=runner.gpu_uuids()[GPU]
        for number,(case,(rd,mcc)) in enumerate(CASES.items(),3):
            folder=folder_for(case)
            cfg=p.read_json(folder / "config.json")
            folds=[]
            for fold in range(4):
                parent=folder/f"env{fold}"
                parent.mkdir(exist_ok=True)
                attempts=sorted(parent.glob("attempt_*"))
                good=[a for a in attempts if (a/"exit_code").exists() and (a/"exit_code").read_text().strip()=="0"]
                if good:
                    attempt=good[-1]
                else:
                    resource_gate(gpu,case,fold)
                    attempt=parent/f"attempt_{len(attempts)+1:03d}"
                    runner.start_attempt(attempt,DATASET,fold,number,folder/"config.json",
                                         GPU,runner.environment_for(gpu),lock.fileno())
                core.hp=lambda _:dict(effective[fold],**cfg)
                result=core.read_attempt(attempt,DATASET,fold,dict(s_weight=2.,condcov_weight=5.,
                    rd_weight=rd,mcc_weight=mcc,contrastive_weight=0.))
                result["gradient_summary"]=gradient_summary(attempt)
                log_rows=p.read_rows(Path(result["log"]))
                p.write_json(attempt / "effective_config.json",
                             dict(args=log_rows[0]["args"],hparams=log_rows[0]["hparams"]))
                p.write_json(folder/f"fold_{fold}.json",result)
                folds.append(result)
                status("fold_complete",case=case,fold=fold,selected_step=result["selected_step"])
            p.write_json(folder/"result.json",p.summarize(folds))
            report()
            status("case_complete",case=case)
        status("stopped",completed_cases=list(CASES),completed_folds=16)


if __name__ == "__main__":
    if len(sys.argv)>2 and sys.argv[2]=="prepare":
        prepare()
        report()
    else:
        try:
            run()
        except BlockingIOError:
            raise SystemExit("Another controller holds the experiment lock.")
        except Exception as exc:
            status("paused_error",error=f"{type(exc).__name__}: {exc}")
            raise
