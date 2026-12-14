
import itertools,json,os,runpy,sys
from pathlib import Path
import torch
import domainbed.algorithms.cipt_env_kl as env
from domainbed.algorithms.cipt_env_kl import CIPTDCCL
code=Path.cwd()
dest=Path(sys.argv[1])
args=sys.argv[2:]
config=json.loads(Path(args[1]).read_text())
state={}
import hashlib
import domainbed.trainer as trainer
from domainbed.lib import misc
from domainbed.algorithms.cipt_prompt import PromptLearner
root=dest.parent.parent
plan=json.loads((root/"plan.json").read_text())
case=plan["cases"][dest.parent.name]
fold=int(dest.name[3:])
original_seed=trainer.reset_training_rng
original_dataset=trainer.get_dataset
original_prompt=PromptLearner.__init__
def save(name,value):(dest/name).write_text(json.dumps(value,indent=2)+"\n")
def reset_seed(a,envs):
    original_seed(a,envs)
    inputs=["VLCS","CIPTDCCL",list(envs),0,1]
    expected=0 if case["fixed_seed"] else misc.seed_hash(*inputs)
    assert a.seed==expected and a.trial_seed==1 and bool(a.fixed_fold_seed)==case["fixed_seed"]
    assert a.num_workers==4 and a.steps==5001 and a.checkpoint_freq==case["checkpoint_frequency"]
    assert a.holdout_fraction==0.2 and a.model_save==0 and a.source_only_selection
    save("effective_seed.json",dict(seed=a.seed,trial_seed=a.trial_seed,hparams_seed=a.hparams_seed,fixed_fold_seed=a.fixed_fold_seed,hash_inputs=None if case["fixed_seed"] else inputs))
def get_dataset(*a,**kw):
    result=original_dataset(*a,**kw)
    dataset,ins,outs=result
    assert [n.upper() for n in dataset.environments]==["CALTECH","LABELME","PASCAL","SUN"]
    assert fold in (0,1,2,3)
    save("domain_mapping.json",dict(environments=dataset.environments,target_index=fold,target_name=dataset.environments[fold],source_indices=[i for i in range(4) if i!=fold]))
    manifest=[]
    for i,((inside,_),(outside,_)) in enumerate(zip(ins,outs)):
        samples=dataset.datasets[i].samples
        manifest.append(dict(domain=dataset.environments[i],in_indices=[int(k) for k in inside.keys],out_indices=[int(k) for k in outside.keys],ordered_samples_sha256=hashlib.sha256(json.dumps(samples).encode()).hexdigest()))
    digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    reference=root/f"split_reference_env{fold}.json"
    if reference.exists():assert json.loads(reference.read_text())["sha256"]==digest,"Splits differ across cases"
    else:reference.write_text(json.dumps(dict(sha256=digest,domains=manifest)))
    save("split_manifest.json",dict(sha256=digest,domains=manifest,matches_reference=True))
    return result
def prompt(self,*a,**kw):
    original_prompt(self,*a,**kw)
    assert self.context.shape[0]==case["prompt"] and self.context.requires_grad
    save("effective_prompt.json",dict(requested=case["prompt"],actual_shape=list(self.context.shape),trainable=True))
trainer.reset_training_rng=reset_seed
trainer.get_dataset=get_dataset
PromptLearner.__init__=prompt

original_init=CIPTDCCL.__init__
original_env=CIPTDCCL._env_anchor_loss
original_con=CIPTDCCL._causal_contrastive_loss
original_diag=env.ind_gradient_diagnostics
original_update=CIPTDCCL.update

def init(self,*a,**kw):
    original_init(self,*a,**kw)
    report=self.prompt_optimizer_report
    assert report["requested_prompt_lr"] is None and not report["freeze_prompt"] and report["prompt_trainable"]
    assert len(self.optimizer.param_groups)==1 and isinstance(self.optimizer,torch.optim.Adam)
    save("optimizer.json",report)
    state["model"]=self
    assert self.ind_grad_steps==frozenset(plan["diagnostic_steps"])
    assert self.hparams["optimizer"]=="adam" and self.hparams["weight_decay"]==0 and self.hparams["cipt_lr_min"]==0
    assert not self.hparams["cipt_use_contrastive"] and self.hparams["cipt_rd_weight"]==config["cipt_rd_weight"]

    assert self.e_cls_weight==1 and self.s_uniform_weight==2 and self.ind_weight==config["cipt_condcov_weight"]
    assert self.rd_weight==config["cipt_env_loss_weight"] and self.env_active
    assert self.mcc_weight==0 and not self.use_contrastive
    assert self.env_loss_weight==config["cipt_env_loss_weight"] and self.env_constraint==config["cipt_env_constraint"]
    assert self.hparams["cipt_env_topk"]==80
    assert self.hparams["cipt_prompt_length"]==config["cipt_prompt_length"]
    assert self.hparams["cipt_prompt_init"]=="a photo of a"
    assert self.hparams["cipt_env_selection"]=="all" and self.hparams["cipt_template_mode"]=="b5b"
    assert self.hparams["cipt_env_inference"]=="e_only"
    assert self.hparams["cipt_clip_backbone"]=="ViT-B/16"
    assert self.hparams["lr"]==config["lr"] and self.hparams["cipt_lr_schedule"]==config["cipt_lr_schedule"]
    assert self.hparams["batch_size"]==32
    assert self.hparams["cipt_mcc_weight"]==0
    assert self.hparams["cipt_causal_contrastive_weight"]==config["cipt_causal_contrastive_weight"]
    assert self.hparams["cipt_use_contrastive"]==config["cipt_use_contrastive"]
    assert self.contrastive_type=="clip_guided_cross_domain"
    assert self.hparams["cipt_contrastive_temperature"]==0.07
    assert self.hparams["cipt_clip_teacher_temperature"]==0.2
    assert all(not p.requires_grad for p in self.clip_model.parameters())
    assert self.hparams["cipt_clip_teacher_mix"]==config["cipt_clip_teacher_mix"]
    (dest/"effective_model.json").write_text(json.dumps(dict(hparams=dict(self.hparams),
        trainable=sum(p.numel() for p in self.parameters() if p.requires_grad)),indent=2))

def anchor(self,*a,**kw):
    terms,metrics=original_env(self,*a,**kw)
    state["env"]=terms
    return terms,metrics

def contrast(self,*a,**kw):
    result=original_con(self,*a,**kw)
    state["contrast"]=result
    return result

def diagnose(e,s,le,ls,lrd,lcc,weight):
    model=state["model"]
    con,_,cw,_=state["contrast"]
    terms={"e_cls":(le,model.e_cls_weight),"s_uniform":(ls,model.s_uniform_weight),
           "condcov":(lcc,weight),"rd":(lrd,config["cipt_env_loss_weight"]),"contrastive":(con,cw)}
    params=tuple(p for p in model.parameters() if p.requires_grad)
    before=[p.grad for p in params]
    rng=torch.random.get_rng_state();cuda=torch.cuda.get_rng_state()
    vectors={};norms={}
    for key,(loss,w) in terms.items():
        gradients=torch.autograd.grad(loss,(e,s,*params),retain_graph=True,allow_unused=True) if loss.requires_grad and w else (None,)*(len(params)+2)
        vectors[key]=torch.cat([(g if g is not None else torch.zeros_like(p)).detach().float().flatten()*w for g,p in zip(gradients[2:],params)])
        norms[key]={"weighted_parameter_norm":float(vectors[key].norm()),
                    "weighted_E_norm":float(gradients[0].norm()*w) if gradients[0] is not None else None,
                    "weighted_S_norm":float(gradients[1].norm()*w) if gradients[1] is not None else None,
                    "weight":w,"loss":float(loss.detach())}
    cos={}
    for left,right in itertools.combinations(vectors,2):
        a,b=vectors[left],vectors[right];den=a.norm()*b.norm()
        cos[left+"_vs_"+right]=float((a.dot(b)/den).clamp(-1,1)) if den else None
    state["diag"]={"norms":norms,"cosines":cos}
    assert all(p.grad is g for p,g in zip(params,before))
    assert torch.equal(rng,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    return original_diag(e,s,le,ls,lrd,lcc,weight)

def update(self,*a,**kw):
    state.pop("diag",None)
    import math
    step=kw["step"]
    rates=[group["lr"] for group in self.optimizer.param_groups]
    expected=config["lr"] if config["cipt_lr_schedule"]=="constant" else config["lr"]*(1+math.cos(math.pi*step/5001))/2
    assert all(math.isclose(rate,expected,rel_tol=1e-8,abs_tol=1e-15) for rate in rates),(step,rates,expected)
    with (dest/"learning_rates.jsonl").open("a") as f:f.write(json.dumps(dict(step=step,learning_rates=rates,expected=expected))+"\n")
    result=original_update(self,*a,**kw)
    assert math.isclose(result["env_loss_term"],self.rd_weight*result["loss_rd"],rel_tol=1e-5,abs_tol=1e-8)
    if step==0:save("rd_check.json",dict(raw=result["loss_rd"],weight=self.rd_weight,weighted=result["env_loss_term"]))
    if step in self.ind_grad_steps:
        assert "diag" in state
        with (dest/"gradients.jsonl").open("a") as f:f.write(json.dumps(dict(step=step,**state["diag"]),allow_nan=False)+"\n")
    return result

CIPTDCCL.__init__=init
CIPTDCCL._env_anchor_loss=anchor
CIPTDCCL._causal_contrastive_loss=contrast
CIPTDCCL.update=update
env.ind_gradient_diagnostics=diagnose
sys.argv=[str(code/"train_all.py"),*args]
runpy.run_path(sys.argv[0],run_name="__main__")
