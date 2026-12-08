from common import *
import itertools,runpy,torch
import torch.nn.functional as F
sys.path.insert(0,str(CODE))
import domainbed.trainer as trainer
import domainbed.algorithms.cipt_env_kl as env
from domainbed.lib import misc
from domainbed.algorithms.cipt_env_kl import CIPTDCCL
from torch.optim.optimizer import register_optimizer_step_post_hook
DEST=Path(sys.argv[1]);ARGV=sys.argv[2:];CONFIG=read_json(Path(ARGV[1]));FOLD=int(os.environ["PROMPT_LR_TARGET_FOLD"])
state={}
original_init=CIPTDCCL.__init__;original_update=CIPTDCCL.update;original_diag=env.ind_gradient_diagnostics;original_seed=trainer.reset_training_rng;original_data=trainer.get_dataset;original_scheduler=trainer.make_cipt_lr_scheduler

def reset_seed(a,folds):
    original_seed(a,folds)
    assert a.seed==misc.seed_hash(PLAN["dataset"],"CIPTDCCL",list(folds),0,1)
    assert a.trial_seed==1 and a.hparams_seed==0 and not a.fixed_fold_seed
    assert a.num_workers==4 and a.eval_num_workers==0 and a.steps==STEPS and a.checkpoint_freq==PLAN["check"]
    write_json(DEST/"effective_seed.json",dict(seed=a.seed,inputs=[PLAN["dataset"],"CIPTDCCL",list(folds),0,1]))
def get_data(*a,**kw):
    data,ins,outs=original_data(*a,**kw)
    manifest=[dict(domain=data.environments[i],in_indices=[int(k) for k in inside.keys],out_indices=[int(k) for k in outside.keys],samples_sha256=hashlib.sha256(json.dumps(data.datasets[i].samples).encode()).hexdigest()) for i,((inside,_),(outside,_)) in enumerate(zip(ins,outs))]
    sha=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();ref=ROOT/f"split_reference_env{FOLD}.json"
    if ref.exists():assert read_json(ref)["sha256"]==sha,"Split differs across cases"
    else:write_json(ref,dict(sha256=sha,domains=manifest))
    write_json(DEST/"split_manifest.json",dict(sha256=sha,domains=manifest));return data,ins,outs

def init(self,*a,**kw):
    original_init(self,*a,**kw);state["model"]=self
    h=self.hparams;context=self.text_features.prompt_learner.context
    assert h["cipt_class_text_mode"]=="learnable" and h["cipt_env_selection"]=="all" and h["cipt_env_topk"]==80 and h["cipt_template_mode"]=="b5b"
    assert self.e_cls_weight==1 and self.s_uniform_weight==CONFIG["cipt_s_uniform_weight"] and self.ind_weight==CONFIG["cipt_condcov_weight"]
    assert self.rd_weight==CONFIG["cipt_rd_weight"]>0 and self.rd_anchor_mode=="full" and self.mcc_weight==0
    assert not h["cipt_use_contrastive"] and h["cipt_causal_contrastive_weight"]==0 and h["cipt_contrastive_warmup_steps"]==0
    assert self.inference_mode=="e_only" and h["cipt_clip_backbone"]=="ViT-B/16" and h["optimizer"]=="adam" and h["weight_decay"]==0
    assert context.shape[0]==h["cipt_prompt_length"]==CONFIG["cipt_prompt_length"] and h["cipt_prompt_init"]=="a photo of a"
    assert context.requires_grad== (not CONFIG["freeze_prompt"])
    assert all(not p.requires_grad for p in self.clip_model.parameters())
    assert self.ind_grad_steps==frozenset(PLAN["diagnostic_steps"])
    ids=[id(p) for g in self.optimizer.param_groups for p in g["params"]];assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in self.parameters() if p.requires_grad}
    initial=context.detach().cpu().clone();state["prompt_initial"]=initial;state["bank_initial"]=self.text_features.full_b5b_text_features().cpu().clone();state["anchor_initial"]=self.env_class_anchors.cpu().clone()
    state["initial_lrs"]={g["group_name"]:g["lr"] for g in self.optimizer.param_groups}
    assert state["initial_lrs"]["non_prompt"]==CONFIG["lr"]
    if not CONFIG["freeze_prompt"]:assert state["initial_lrs"]["prompt"]==CONFIG["prompt_lr"]
    else:assert "prompt" not in state["initial_lrs"]
    write_json(DEST/"parameter_groups.json",self.prompt_optimizer_report)
    write_json(DEST/"trainable_parameters.json",[dict(name=n,shape=list(p.shape),numel=p.numel()) for n,p in self.named_parameters() if p.requires_grad])
    write_json(DEST/"effective_model.json",dict(hparams=dict(h),groups=self.prompt_optimizer_report,prompt_shape=list(context.shape),initial_prompt_sha256=digest(initial),initial_prompt_norm=float(initial.norm()),rd_bank_sha256=digest(state["bank_initial"]),rd_anchor_sha256=digest(state["anchor_initial"])))
    print("PARAMETER_GROUPS",json.dumps(self.prompt_optimizer_report),flush=True)

def diagnose(e,s,le,ls,lrd,lcc,weight):
    model=state["model"];terms={"e_cls":(le,model.e_cls_weight),"s_uniform":(ls,model.s_uniform_weight),"condcov":(lcc,weight),"rd":(lrd,model.rd_weight)}
    params=tuple(p for p in model.parameters() if p.requires_grad);previous=[p.grad for p in params];rng=torch.random.get_rng_state();cuda=torch.cuda.get_rng_state();vectors={};norms={}
    for name,(loss,w) in terms.items():
        grads=torch.autograd.grad(loss,(e,s,*params),retain_graph=True,allow_unused=True) if w and loss.requires_grad else (None,)*(len(params)+2)
        v=torch.cat([(g if g is not None else torch.zeros_like(p)).detach().float().flatten()*w for g,p in zip(grads[2:],params)]);vectors[name]=v
        norms[name]=dict(weight=w,loss=float(loss.detach()),weighted_loss=float(loss.detach())*w,weighted_parameter_norm=float(v.norm()),weighted_E_norm=float(grads[0].norm()*w) if grads[0] is not None else None,weighted_S_norm=float(grads[1].norm()*w) if grads[1] is not None else None)
    cos={}
    for a,b in itertools.combinations(vectors,2):
        u,v=vectors[a],vectors[b];den=u.norm()*v.norm();cos[a+"_vs_"+b]=float((u.dot(v)/den).clamp(-1,1)) if den else None
    state["loss_gradients"]=dict(norms=norms,cosines=cos)
    assert all(p.grad is g for p,g in zip(params,previous)) and torch.equal(rng,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    return original_diag(e,s,le,ls,lrd,lcc,weight)
def norm(parameters):
    values=[p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.
def update(self,*a,**kw):
    step=kw["step"];state["step"]=step;state.pop("loss_gradients",None)
    used={g["group_name"]:float(g["lr"]) for g in self.optimizer.param_groups};state["used_lrs"]=used
    for name,lr in used.items():assert math.isclose(lr,state["initial_lrs"][name]*(1+math.cos(math.pi*step/STEPS))/2,rel_tol=1e-8,abs_tol=1e-15)
    result=original_update(self,*a,**kw);assert state["optimizer_updates"]==step+1
    weighted={"e_cls":result["loss_e_cls"]*self.e_cls_weight,"s_uniform":result["loss_s_uniform"]*self.s_uniform_weight,"condcov":result["loss_condcov"]*self.ind_weight,"rd":result["env_rd_loss"]*self.rd_weight}
    assert math.isclose(sum(weighted.values()),result["total_loss"],rel_tol=1e-5,abs_tol=1e-5)
    with (DEST/"training_losses.jsonl").open("a") as f:f.write(json.dumps(dict(step=step,lrs_used=used,weighted_losses=weighted,metrics=result),default=lambda v:float(v),allow_nan=False)+"\n")
    if step in self.ind_grad_steps:
        context=self.text_features.prompt_learner.context;current=context.detach().cpu();initial=state["prompt_initial"];distance=float((current-initial).norm())
        if CONFIG["freeze_prompt"]:assert torch.equal(current,initial) and context.grad is None
        else:
            assert context.grad is not None and torch.isfinite(context.grad).all()
            if step==0:assert context.grad.norm()>0
        assert torch.equal(self.text_features.full_b5b_text_features().cpu(),state["bank_initial"]) and torch.equal(self.env_class_anchors.cpu(),state["anchor_initial"])
        state["pending_diagnostic"]=dict(step=step,initial_lrs=state["initial_lrs"],lrs_used=used,prompt_l2_from_init=distance,prompt_relative_change=distance/max(float(initial.norm()),1e-12),prompt_cosine_with_init=float(F.cosine_similarity(current.flatten(),initial.flatten(),dim=0)),group_gradient_norms=dict(prompt=norm([context]),E=norm(self.causal_decomposition.causal_adapter.parameters()),S=norm(self.causal_decomposition.spurious_adapter.parameters()),non_prompt=norm([p for g in self.optimizer.param_groups if g["group_name"]=="non_prompt" for p in g["params"]])),loss_gradients=state["loss_gradients"],rd_bank_unchanged=True,rd_anchor_unchanged=True,freeze_prompt=CONFIG["freeze_prompt"])
    return result
def optimizer_post(optimizer,*a,**kw):
    if optimizer is getattr(state.get("model"),"optimizer",None):state["optimizer_updates"]=state.get("optimizer_updates",0)+1
hook=register_optimizer_step_post_hook(optimizer_post)
def make_scheduler(*a,**kw):
    scheduler=original_scheduler(*a,**kw);assert scheduler is not None;native_step=scheduler.step
    def step(*x,**y):
        value=native_step(*x,**y);state["scheduler_updates"]=state.get("scheduler_updates",0)+1
        after={g["group_name"]:float(g["lr"]) for g in state["model"].optimizer.param_groups}
        assert state["scheduler_updates"]==state["step"]+1
        with (DEST/"learning_rates.jsonl").open("a") as f:f.write(json.dumps(dict(step=state["step"],initial_lrs=state["initial_lrs"],lrs_used=state["used_lrs"],lrs_after_scheduler=after))+"\n")
        if "pending_diagnostic" in state:
            diagnostic=state.pop("pending_diagnostic");diagnostic["lrs_after_scheduler"]=after
            with (DEST/"diagnostics.jsonl").open("a") as f:f.write(json.dumps(diagnostic,allow_nan=False)+"\n")
        return value
    scheduler.step=step;return scheduler
CIPTDCCL.__init__=init;CIPTDCCL.update=update;env.ind_gradient_diagnostics=diagnose;trainer.reset_training_rng=reset_seed;trainer.get_dataset=get_data;trainer.make_cipt_lr_scheduler=make_scheduler
sys.argv=[str(CODE/"train_all.py"),*ARGV]
runpy.run_path(sys.argv[0],run_name="__main__")
assert state["optimizer_updates"]==state["scheduler_updates"]==STEPS
final={g["group_name"]:float(g["lr"]) for g in state["model"].optimizer.param_groups};assert all(v==0 for v in final.values())
write_json(DEST/"completion.json",dict(optimizer_updates=state["optimizer_updates"],scheduler_updates=state["scheduler_updates"],final_group_lrs=final,finished_at=time.time()))
