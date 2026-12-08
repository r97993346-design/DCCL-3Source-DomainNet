from pathlib import Path
import os,sys,json,math,hashlib,time,importlib.util
ROOT=Path(os.environ["PROMPT_LR_RUN_ROOT"])
PLAN=json.loads((ROOT/"plan.json").read_text())
CODE=Path(PLAN["code"])
spec=importlib.util.spec_from_file_location("prompt_lr_atomic_helpers",CODE/"scripts/cipt_clip_supcon_optuna/protocol.py")
framework=importlib.util.module_from_spec(spec);spec.loader.exec_module(framework)
write_json,write_csv,read_json=(getattr(framework,n) for n in ["write_json","write_csv","read_json"])
STEPS=PLAN["steps"]
EVAL_STEPS=sorted({*range(0,STEPS,PLAN["check"]),STEPS-1})
def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def digest(t):return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def alive(pid,needle):
    try:return needle in (Path("/proc")/str(pid)/"cmdline").read_bytes().replace(b"\0",b" ").decode()
    except OSError:return False
def signature(case,fold):return hashlib.sha256(json.dumps(dict(protocol=PLAN["protocol_signature"],config=read_json(ROOT/case/"config.json"),fold=fold),sort_keys=True).encode()).hexdigest()
def verify_source():
    for filename,sha in PLAN["source_sha256"].items():
        if hashlib.sha256((CODE/filename).read_bytes()).hexdigest()!=sha:raise RuntimeError("Experiment source changed: "+filename)
def selection(checkpoints):return max(checkpoints,key=lambda r:r["train_out"])
def result_for(attempt,case,fold):
    done=read_json(attempt/"completion.json");assert done["optimizer_updates"]==done["scheduler_updates"]==STEPS
    assert all(v==0 for v in done["final_group_lrs"].values())
    paths=list((attempt/"raw").rglob("results.jsonl"));assert len(paths)==1
    checkpoints=rows(paths[0]);assert [x["step"] for x in checkpoints]==EVAL_STEPS
    cfg=read_json(ROOT/case/"config.json")
    for row in checkpoints:
        args,h=row["args"],row["hparams"]
        assert args["trial_seed"]==1 and args["hparams_seed"]==0 and args["num_workers"]==4 and args["eval_num_workers"]==0
        assert args["steps"]==STEPS and args["checkpoint_freq"]==PLAN["check"] and args["model_save"]==0
        assert args["source_sampling"]=="domain_balanced" and args["source_only_selection"]
        assert all(h[k]==v for k,v in cfg.items())
        assert math.isclose(row["env_loss_w"],cfg["cipt_env_loss_weight"],rel_tol=1e-10,abs_tol=1e-12)
    assert [x["step"] for x in rows(attempt/"diagnostics.jsonl")]==PLAN["diagnostic_steps"]
    trace=rows(attempt/"learning_rates.jsonl");assert [x["step"] for x in trace]==list(range(STEPS))
    assert len(rows(attempt/"training_losses.jsonl"))==STEPS
    assert read_json(attempt/"attempt.json")["signature"]==signature(case,fold)
    assert not any(attempt.rglob("*.pth"))
    best=selection(checkpoints);peak=max(checkpoints,key=lambda r:r["test_in"]);after=[r for r in checkpoints if r["step"]>=peak["step"]];out_peak=max(checkpoints,key=lambda r:r["test_out"])
    return dict(fold=fold,target=PLAN["domains"][fold],source_val=best["train_out"],train_in=best["train_in"],iid=best["test_in"],test_in=best["test_in"],test_out=best["test_out"],best_step=best["step"],last_step=STEPS-1,signature=signature(case,fold),attempt=str(attempt),elapsed_seconds=read_json(attempt/"exit.json")["elapsed_seconds"],target_diagnostic_only=dict(peak_iid=peak["test_in"],peak_iid_step=peak["step"],final_iid=checkpoints[-1]["test_in"],peak_to_final_drop_pp=(peak["test_in"]-checkpoints[-1]["test_in"])*100,peak_to_trough_drop_pp=(peak["test_in"]-min(r["test_in"] for r in after))*100,peak_test_out=out_peak["test_out"],peak_test_out_step=out_peak["step"],peak_test_out_to_final_drop_pp=(out_peak["test_out"]-checkpoints[-1]["test_out"])*100))
