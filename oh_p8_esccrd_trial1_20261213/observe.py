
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
    inputs=["OfficeHome","CIPTDCCL",list(envs),0,a.trial_seed]
    expected=0 if case["fixed_seed"] else misc.seed_hash(*inputs)
    assert a.seed==expected and a.trial_seed==1 and bool(a.fixed_fold_seed)==case["fixed_seed"]
    assert a.num_workers==plan.get("worker_overrides",{}).get(dest.parent.name+"/"+dest.name,4) and a.steps==5001 and a.checkpoint_freq==case["checkpoint_frequency"]
    assert a.holdout_fraction==0.2 and a.model_save==0 and a.source_only_selection
    save("effective_seed.json",dict(seed=a.seed,trial_seed=a.trial_seed,hparams_seed=a.hparams_seed,fixed_fold_seed=a.fixed_fold_seed,hash_inputs=None if case["fixed_seed"] else inputs))
def get_dataset(*a,**kw):
    result=original_dataset(*a,**kw)
    dataset,ins,outs=result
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
    state["model"]=self
    assert self.ind_grad_steps==frozenset(plan["diagnostic_steps"])
    assert self.hparams["optimizer"]=="adam" and self.hparams["weight_decay"]==0 and self.hparams["cipt_lr_min"]==0
    assert not self.hparams["cipt_use_contrastive"] and self.rd_weight==case["RD"] and self.env_active==bool(case["RD"])

    assert self.e_cls_weight==1 and self.s_uniform_weight==case["S"] and self.ind_weight==config["cipt_condcov_weight"]
    assert self.env_loss_weight==config["cipt_env_loss_weight"] and self.env_constraint==config["cipt_env_constraint"]
    assert self.hparams["cipt_env_topk"]==80
    assert self.hparams["cipt_prompt_length"]==config["cipt_prompt_length"]
    assert self.hparams["cipt_prompt_init"]=="a photo of a"
    assert self.hparams["cipt_env_selection"]=="all" and self.hparams["cipt_template_mode"]=="b5b"
    assert self.hparams["cipt_env_inference"]=="e_only"
    assert self.hparams["cipt_clip_backbone"]=="ViT-B/16"
    assert self.hparams["lr"]==2e-5 and self.hparams["cipt_lr_schedule"]=="cosine"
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

    assert self.ind_mode==config['ind_mode'] and not self.ind_grad_steps and not self.hparams['swad']
    print('VERIFIED',self.ind_mode,self.ind_weight,self.rd_weight,self.s_uniform_weight,flush=True)
def forbid(*a,**kw):raise AssertionError('disabled component invoked')
CIPTDCCL.__init__=init
env.ind_gradient_diagnostics=forbid
if not case['CC']:env.conditional_covariance_loss=forbid
if not case['RD']:CIPTDCCL._env_anchor_loss=forbid
from torch.optim.optimizer import register_optimizer_step_post_hook
def counter(opt,*a):
 if 'model' in state and opt is state['model'].optimizer:
  n=state['updates']=state.get('updates',0)+1
  if n==1 or n%300==0 or n==5001:print('ADAM_UPDATES',n,flush=True)
hook=register_optimizer_step_post_hook(counter)
sys.argv=[str(code/'train_all.py'),*args]
runpy.run_path(sys.argv[0],run_name='__main__')
assert state['updates']==5001
