import copy,hashlib,itertools,json,os,runpy,sys,weakref
from pathlib import Path
import torch
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text());C=Path(P['code']);sys.path.insert(0,str(C))
dest=Path(sys.argv[1]).parent;config=json.loads((dest.parent/'config.json').read_text());state={'updates':0,'best_source':-float('inf')}
def save(name,x):(dest/name).write_text(json.dumps(x,indent=2)+'\n')
import domainbed.trainer as trainer
from domainbed import swad as swad_module
from domainbed.lib import swa_utils
from domainbed.lib.misc import seed_hash
import domainbed.algorithms.cipt_env_kl as env
from placement_gpu2 import install
mark=install(dest,config,state)
old_seed=trainer.reset_training_rng
def reset(a,envs):
 old_seed(a,envs)
 assert a.seed==seed_hash(a.dataset,'CIPTDCCL',list(envs),0,1) and a.steps==5000 and a.num_workers==2 and a.source_only_selection
 save('effective_seed.json',dict(seed=a.seed,trial_seed=1,test_envs=list(envs),dataset=a.dataset,holdout_fraction=a.holdout_fraction))
trainer.reset_training_rng=reset
old_init=env.CIPTDCCL.__init__
def init(self,*a,**kw):
 old_init(self,*a,**kw);state['model']=self
 assert all(not p.requires_grad for p in self.clip_model.parameters())
 assert not self.ind_grad_steps and self.ind_mode=='condcov' and self.ind_weight==config['cipt_condcov_weight'] and self.env_loss_weight==config['cipt_env_loss_weight']
 save('effective_model.json',dict(hparams=dict(self.hparams),clip_frozen=True))
env.CIPTDCCL.__init__=init
old_valley_update=swad_module.LossValley.update_and_evaluate
old_final=swad_module.LossValley.get_final_model
def valley_update(self,segment,val_acc,val_loss,prt):
 old_valley_update(self,segment,val_acc,val_loss,prt)
 a=self.final_model
 with (dest/'swad_intervals.jsonl').open('a') as f:f.write(json.dumps(dict(training_updates=state['updates'],source_val_acc=float(val_acc),source_val_loss=float(val_loss),converged=self.is_converged,dead_valley=self.dead_valley,start_step=None if a is None else int(a.start_step),end_step=None if a is None else int(a.end_step),n_averaged=None if a is None else int(a.n_averaged)))+'\n')
def final(self):
 a=old_final(self)
 assert all(x.data_ptr()!=y.data_ptr() for x,y in zip(a.module.parameters(),state['model'].parameters()))
 save('swad_averaging.json',dict(converged=self.is_converged,fallback=not self.is_converged,dead_valley=self.dead_valley,start_step=int(a.start_step),end_step=int(a.end_step),n_averaged=int(a.n_averaged),selection='source validation loss only'))
 return a
swad_module.LossValley.update_and_evaluate=valley_update;swad_module.LossValley.get_final_model=final
# Save independent ordinary-best and SWAD checkpoints without moving the live model.
def checkpoint(path,model,metrics):
 base=model.module if isinstance(model,swa_utils.AveragedModel) else model
 full=base.state_dict();kept={k:v.detach().cpu().clone() for k,v in full.items() if not (k.startswith('clip_model.') or '.clip_model.' in k)}
 torch.save(dict(model_dict=kept,omitted_frozen_keys=[k for k in full if k not in kept],frozen_clip_reference=P['frozen_clip_reference'],model_hparams=dict(base.hparams),metrics=metrics),path)

def ordinary(model,results):
 if results['train_out']>state['best_source']:
  state['best_source']=results['train_out'];metrics={k:results[k] for k in ['step','train_in','train_out','tr_outloss','test_in','test_out']}
  checkpoint(dest/'ordinary_best.pth',model,metrics);save('ordinary_best.json',metrics)
def swad_save(model,results):
 assert state['updates']==5000
 checkpoint(dest/'swad_final.pth',model,results);save('swad_evaluation.json',results)
 save('training_verification.json',dict(parameter_updates=state['updates'],swad_did_not_stop_training=True,base_and_average_parameters_independent=True))
source=(C/'domainbed/trainer.py').read_text()
assert 'main training continues to the fixed step budget.' in source
source=source.replace('            results.update(accuracies)','            results.update(accuracies)\n            _save_ordinary(algorithm, results)')
source=source.replace('            results = {**summaries, **accuracies}','            results = {**summaries, **accuracies}\n            _save_swad(swad_algorithm, results)')
trainer.__dict__.update(_save_ordinary=ordinary,_save_swad=swad_save)
exec(compile(source,str(C/'domainbed/trainer.py'),'exec'),trainer.__dict__)
# Reapply seed hook after executing the audited trainer namespace.
trainer.reset_training_rng=reset
def forbidden_gradient_diagnostics(*a,**kw):
 raise AssertionError('Extra gradient diagnostics are forbidden in this run')
env.ind_gradient_diagnostics=forbidden_gradient_diagnostics
from torch.optim.optimizer import register_optimizer_step_post_hook
def post_step(optimizer,args,kwargs):
 if 'model' in state and optimizer is state['model'].optimizer:
  state['updates']+=1
  if state['updates'] in (1,2,10) or state['updates']%100==0: mark('optimizer_update',lr=optimizer.param_groups[0]['lr'])
  if state['updates']%300==0 or state['updates']==5000:
   with (dest/'updates.jsonl').open('a') as f:f.write(json.dumps(dict(parameter_updates=state['updates'],lr=optimizer.param_groups[0]['lr']))+'\n')
optimizer_counter_hook=register_optimizer_step_post_hook(post_step)
sys.argv=[str(C/'train_all.py'),*sys.argv[2:]];runpy.run_path(sys.argv[0],run_name='__main__')
assert state['updates']==5000
