"""R05 original instrument plus observational gradients; no model files edited."""
import hashlib,itertools,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'protocol.json').read_text())
CODE=Path(PLAN['code']);sys.path[:0]=[str(CODE),str(CODE/'scripts/cipt_clip_supcon_optuna')]
dest=Path(sys.argv[1]).parent
config=json.loads((dest.parent/'config.json').read_text())
import domainbed.trainer as trainer
import domainbed.algorithms.cipt_env_kl as env
from domainbed.lib.misc import seed_hash
old_seed=trainer.reset_training_rng
def seed(args,envs):
 old_seed(args,envs)
 assert args.trial_seed in [1] and args.hparams_seed==0 and not args.fixed_fold_seed
 assert args.seed==seed_hash('PACS','CIPTDCCL',list(envs),0,args.trial_seed)
 assert args.num_workers==4 and args.eval_num_workers==0 and args.steps==5001 and args.checkpoint_freq==300
 (dest/'effective_seed.json').write_text(json.dumps(dict(trial_seed=args.trial_seed,seed=args.seed,test_envs=list(envs))))
trainer.reset_training_rng=seed
original=env.ind_gradient_diagnostics
state={}
old_init=env.CIPTDCCL.__init__
def init(self,*a,**kw):
 old_init(self,*a,**kw);state['model']=self
 assert (self.e_cls_weight,self.s_uniform_weight,self.ind_weight,self.env_loss_weight)==(1.,config['cipt_s_uniform_weight'],0.,config['cipt_env_loss_weight'])
 assert self.env_constraint=='relative_distance' and not self.use_contrastive
 assert self.ind_grad_steps==frozenset(range(0,5001,100))
 assert all(not p.requires_grad for p in self.clip_model.parameters())
 (dest/'effective_model.json').write_text(json.dumps(dict(hparams=dict(self.hparams),trainable=sum(p.numel() for p in self.parameters() if p.requires_grad)),indent=2))
env.CIPTDCCL.__init__=init
def diagnose(e,s,le,ls,lrd,lcc,weight):
 model=state['model'];params=tuple(p for p in model.parameters() if p.requires_grad)
 before=[p.grad for p in params];cpu=torch.random.get_rng_state();cuda=torch.cuda.get_rng_state()
 vectors={};norms={}
 for name,(loss,w) in dict(e_cls=(le,1.),s_uniform=(ls,model.s_uniform_weight),condcov=(lcc,weight),rd=(lrd,model.env_loss_weight)).items():
  grads=torch.autograd.grad(loss,(e,s,*params),retain_graph=True,allow_unused=True) if w and loss.requires_grad else (None,)*(len(params)+2)
  v=torch.cat([(g if g is not None else torch.zeros_like(p)).detach().float().flatten() for g,p in zip(grads[2:],params)])
  vectors[name]=v*w
  norms[name]=dict(loss=loss.detach().item(),weight=w,weighted_loss=loss.detach().item()*w,
   raw_parameter_norm=v.norm().item() if w and loss.requires_grad else None,weighted_parameter_norm=(v*w).norm().item(),
   raw_E_norm=None if grads[0] is None else grads[0].norm().item(),
   weighted_E_norm=None if grads[0] is None else (grads[0]*w).norm().item(),
   raw_S_norm=None if grads[1] is None else grads[1].norm().item())
 cos={}
 for a,b in itertools.combinations(vectors,2):
  x,y=vectors[a],vectors[b];den=x.norm()*y.norm()
  cos[a+'_vs_'+b]=float((x.dot(y)/den).clamp(-1,1)) if den>0 else None
 assert all(p.grad is g for p,g in zip(params,before))
 assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
 state['diag']=dict(norms=norms,cosines=cos)
 return original(e,s,le,ls,lrd,lcc,weight)
env.ind_gradient_diagnostics=diagnose
original_update=env.CIPTDCCL.update
def update(self,*a,**kw):
 state.pop('diag',None);out=original_update(self,*a,**kw)
 if kw['step'] in self.ind_grad_steps:
  with (dest/'gradients.jsonl').open('a') as f:f.write(json.dumps(dict(step=kw['step'],**state['diag']))+'\n')
 return out
env.CIPTDCCL.update=update
source=CODE/'scripts/pacs_rd_mcc_refined/instrument.py'
instrument=source.read_text().replace('    for term,weight in weights.items():',
    '    values.setdefault("loss_condcov",0.)\n    for term,weight in weights.items():')
exec(compile(instrument,str(source),'exec'),dict(__name__='__main__',__file__=str(source)))
