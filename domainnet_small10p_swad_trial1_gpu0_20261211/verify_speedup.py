"""Audit the first training folds and independent, synchronous evaluation timings."""
import json, hashlib, datetime, subprocess
from pathlib import Path
from run import R,C,P,save
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(l) for l in p.read_text().splitlines() if l]
def stamp(x):return datetime.datetime.strptime(x['time_utc'],'%Y-%m-%dT%H:%M:%SZ')
report={}
assert all(hashlib.sha256((C/f).read_bytes()).hexdigest()==h for f,h in P['source_sha256'].items())
for gpu,a in [('2','A0'),('5','A3')]:
 d=R/a/'env0';old=R.parent/'domainnet10p_pre_fast_20261212'/(a+'_env0')
 assert read(old/'effective_seed.json')==read(d/'effective_seed.json')
 cmd=read(d/'command.json');prior=read(old/'command.json')
 assert cmd[cmd.index('--eval_num_workers')+1]=='2' and prior[prior.index('--eval_num_workers')+1]=='0'
 assert [(l,k) for l,k in zip(cmd,prior) if l!=k]==[(str(R/'observe_fast.py'),prior[3]),('2','0')] and len(cmd)==len(prior)
 effective=read(d/'effective_model.json');cfg=read(d.parent/'config.json')
 assert effective['clip_frozen'] and all(effective['hparams'].get(k)==v for k,v in cfg.items())
 if (old/'effective_model.json').exists():assert read(old/'effective_model.json')==effective
 assert cmd[cmd.index('--evalmode')+1]=='all' and '--source_only_selection' in cmd
 ev=lines(d/'progress.jsonl')
 uuid=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 assert 'GPU-'+ev[0]['uuid']==uuid and all(x['gpu']==int(gpu) for x in ev)
 first=next(x for x in ev if x['event']=='optimizer_update')
 splits=[x for x in ev if x['event']=='encoded_split' and x['updates']==1]
 assert all(x['native_logits_exact'] for x in splits)
 evaluations=[x for x in ev if x['event']=='full_eval_end' and not x['swad']]
 assert all(x['images']==59601 and x['splits']==12 for x in evaluations)
 if evaluations:
  assert sum(x['images'] for x in splits)==59601 and len(set(x['name'] for x in splits))==12
  assert evaluations[0]['verified_splits']==12
 rows=list(d.glob('raw/DomainNet/*/results.jsonl'))
 logs=lines(rows[0]) if rows else []
 for row in logs:
  assert len([k for k in row if k.startswith('env') and k.endswith(('_in','_out')) and k[3:4].isdigit()])==12
  assert all(row['hparams'].get(k)==v for k,v in cfg.items()) and not row['hparams']['ind_grad_steps']
  assert row['args']['source_only_selection'] and row['args']['evalmode']=='all' and row['args']['num_workers']==2
 if len(evaluations)>=2:
  assert evaluations[1]['step']==300 and evaluations[1]['cached_splits']==12
  assert (d/'ordinary_best.pth').exists() and (d/'swad_intervals.jsonl').exists()
  for row,interval in zip(logs,lines(d/'swad_intervals.jsonl')):
   assert row['tr_outloss']==interval['source_val_loss'] and row['train_out']==interval['source_val_acc']
 report[a]=dict(gpu=int(gpu),first_pid=first['pid'],seed=read(d/'effective_seed.json')['seed'],same_config=True,
    startup_to_update_s=(stamp(first)-stamp(ev[0])).total_seconds(),updates_observed=ev[-1]['updates'],
    first_batches_exact=len(splits),images_encoded=sum(x['images'] for x in splits),
    recorded_steps=[x['step'] for x in logs],eval_seconds=[x['seconds'] for x in evaluations],hits=[x['cached_splits'] for x in evaluations])
print(json.dumps(report,indent=2))
save(R/'performance_verification.json',report)
