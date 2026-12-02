"""Run the existing trainer with the text-free algorithm and audit hooks."""
import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

CODE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(CODE))
import torch
from domainbed import algorithms,datasets
from domainbed.algorithms.causal_random_linear import CausalRandomLinear
from domainbed.lib import misc
from domainbed.evaluator import Evaluator

parser=argparse.ArgumentParser()
parser.add_argument('dataset')
parser.add_argument('fold',type=int)
parser.add_argument('folder',type=Path)
parser.add_argument('--smoke',action='store_true')
opts=parser.parse_args()
root=Path('/root/autodl-tmp/outputs/causal_random_linear_trial1_20261202')
ref=json.loads((root/'reference'/f'{opts.dataset}.json').read_text())
manifest=json.loads((Path('/root/autodl-tmp/outputs/pego_official_trial1_20261202/manifests')/f'{opts.dataset}_env{opts.fold}.json').read_text())
hp=dict(ref['hparams'])
# Explicitly disable even dormant zero-weight CL in the text-free experiment.
assert hp['cipt_env_loss_weight']==hp['cipt_causal_contrastive_weight']==hp['cipt_contrastive_weight']==0
hp['cipt_use_contrastive']=False
hp['cipt_env_constraint']='none'
# Persist requested effective hparams, with text-related keys retained only as
# inactive reference metadata.
steps,check=(3,1) if opts.smoke else (ref['fixed_args']['steps'],ref['fixed_args']['checkpoint_freq'])
folder=opts.folder
folder.mkdir(parents=True,exist_ok=True)
config=folder/'config.json'
config.write_text(json.dumps(hp,indent=2)+'\n')
original_get=datasets.get_dataset
def get_dataset(*a,**kw):
    result=original_get(*a,**kw)
    dataset,ins,outs=result
    report=[]
    for i,domain in enumerate(manifest['domains']):
        env=dataset.datasets[i]
        digest=hashlib.sha256()
        for path,label in env.samples:
            digest.update(f"{Path(path).relative_to(env.root).as_posix()}\t{label}\n".encode())
        assert digest.hexdigest()==domain['sample_sha256']
        assert env.classes==domain['classes']
        assert ins[i][0].keys==domain['in_keys'],(opts.dataset,i,'in order')
        assert outs[i][0].keys==domain['out_keys'],(opts.dataset,i,'out order')
        report.append(dict(domain=domain['name'],sample_sha256=digest.hexdigest(),sample_indices_equal=True))
    (folder/'split_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return result
datasets.get_dataset=get_dataset
# train_all imports trainer after this replacement, so both paths use the audit.
import domainbed.trainer as trainer
trainer.get_dataset=get_dataset
# Existing dataset dispatch selects the baseline CLIP transform by class name.
# Keep that dispatch identity while recording the implementation module below.
CausalRandomLinear.__name__='CIPTDCCL'
algorithms.CIPTDCCL=CausalRandomLinear
holder={}
original_init=CausalRandomLinear.__init__
def model_init(self,*a,**kw):
    original_init(self,*a,**kw)
    holder['model']=self
    self.audit_first_update=True
    assert not hasattr(self.clip_model,'transformer')
    assert not hasattr(self,'text_features') and not hasattr(self,'tda')
    names=[n for n,p in self.named_parameters() if p.requires_grad]
    assert all(n.startswith(('causal_decomposition.','classifier.')) for n in names)
    (folder/'model_audit.json').write_text(json.dumps(dict(text_modules=0,tda_modules=0,
       trainable_names=names,head='nn.Linear(512,C), random default initialization, raw E, bias enabled',
       s_head='F.linear(S, W.detach(), b.detach())'),indent=2)+'\n')
CausalRandomLinear.__init__=model_init
count=0
trace=(folder/'learning_rates.jsonl').open('x',buffering=1)
loss_trace=(folder/'step_losses.jsonl').open('x',buffering=1)
orig_update=CausalRandomLinear.update
def update(self,*a,**kw):
    global count
    lr=self.optimizer.param_groups[0]['lr']
    expected=ref['hparams']['lr']*(1+math.cos(math.pi*count/steps))/2
    assert math.isclose(lr,expected,rel_tol=1e-7,abs_tol=1e-16)
    values=orig_update(self,*a,**kw)
    assert all(math.isfinite(v) for v in values.values())
    assert all(p.grad is None for p in self.clip_model.parameters())
    for name in ('e_cls','s_uniform','condcov'):
        values[f'share_{name}']=values[f'weighted_{name}']/values['loss_total'] if values['loss_total'] else 0.
    loss_trace.write(json.dumps(dict(step=count,**values),allow_nan=False)+'\n')
    trace.write(json.dumps(dict(step=count,optimizer_updates=count+1,lr_used=lr),allow_nan=False)+'\n')
    if count==0:
        (folder/'first_update_audit.json').write_text(json.dumps(self.last_audit,indent=2)+'\n')
    count+=1
    return values
CausalRandomLinear.update=update
if opts.smoke:
    original_evaluate=Evaluator.evaluate
    def evaluate(self,*a,**kw):
        self.debug=True
        for _,loader,_ in self.eval_meta:
            loader['batch_size']=8
            if len(loader['dataset'])>8:
                loader['dataset']=torch.utils.data.Subset(loader['dataset'],range(8))
        return original_evaluate(self,*a,**kw)
    Evaluator.evaluate=evaluate
args=[str(CODE/'train_all.py'),f'{opts.dataset}_random_linear_env{opts.fold}',str(config),
      '--dataset',opts.dataset,'--test_envs',str(opts.fold),'--algorithm','CIPTDCCL',
      '--data_dir','/root/autodl-tmp/datasets','--cipt_clip_path','/root/autodl-tmp/weights/ViT-B-16.pt',
      '--output_root',str(folder/'raw'),'--source_only_selection','--deterministic',
      '--steps',str(steps),'--checkpoint_freq',str(check),'--model_save','0',
      '--cipt_cache_eval_visual']
for key in ('trial_seed','hparams_seed','holdout_fraction','aug','evalmode','num_workers','eval_num_workers','source_sampling'):
    args.extend([f'--{key}',str(ref['fixed_args'][key])])
sys.argv=args
try:
    runpy.run_path(args[0],run_name='__main__')
finally:
    trace.close();loss_trace.close()
assert count==steps
model=holder['model']
assert model.optimizer.param_groups[0]['lr']==0
assert not list(folder.rglob('*.pth'))
log,=list((folder/'raw').glob(f'{opts.dataset}/*/results.jsonl'))
rows=[json.loads(l) for l in log.read_text().splitlines()]
expected=sorted(set(range(0,steps,check))|{steps-1})
assert [r['step'] for r in rows]==expected
seed=misc.seed_hash(opts.dataset,'CIPTDCCL',[opts.fold],0,1)
assert rows[0]['args']['seed']==seed==ref['result']['folds'][opts.fold]['seed']
best=max(rows,key=lambda row:row['train_out'])
diag=[int(k) for row in rows for k in row.get('ind_grad_by_step',{})]
assert diag==[k for k in hp['ind_grad_steps'] if k<steps]
summary=dict(dataset=opts.dataset,fold=opts.fold,domain=manifest['domains'][opts.fold]['name'],
 seed=seed,updates=count,checkpoint_freq=check,evaluations=len(rows),diagnostic_steps=diag,
 selected_step=best['step'],source_val=best['train_out'],iid=best['test_in'],
 test_in=best['test_in'],test_out=best['test_out'],log=str(log),smoke=opts.smoke,
 original_reference=ref['source'],final_lr=model.optimizer.param_groups[0]['lr'],
 peak_vram_bytes=torch.cuda.max_memory_allocated())
temp=folder/'summary.tmp'
temp.write_text(json.dumps(summary,indent=2)+'\n')
temp.replace(folder/'summary.json')
print('COMPLETE',json.dumps(summary),flush=True)
