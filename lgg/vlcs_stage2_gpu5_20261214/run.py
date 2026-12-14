import os,json,sys,csv,statistics,subprocess as sp,fcntl,time
from pathlib import Path
R=Path.cwd();S=R/'source'
def load(p):return json.loads(p.read_text())
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def table(n,rows):
 with open(n,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
lock=open('lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=load(R/'plan.json');C=Path(p['code'])
assert os.environ['CUDA_VISIBLE_DEVICES']=='5'
assert sp.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()==p['commit']=='96ca53a63c5ef11181a434b07f207a60c4940a8b'
folds=[];summary=[]
for n in p['order']:
 cfg=load(R/n/'config.json')
 for e in [0,2]:
  d=R/n/f'env{e}'
  if (d/'result.json').exists():continue
  if d.exists():d.rename(R/f'failed_{n}_{e}_{int(time.time())}')
  d.mkdir()
  cmd=load(S/n/'env1/command.json')
  cmd[:7]=[sys.executable,'-B','-u',str(R/'observe.py'),str(d),f'VLCS_{n}_trial1_fold{e}',str(R/n/'config.json')]
  for k,v in dict(data_dir='/home/ai/lgg/datasets',cipt_clip_path='/home/ai/lgg/cache/models/ViT-B-16.pt',test_envs=str(e),output_root=str(d/'raw')).items():cmd[cmd.index('--'+k)+1]=v
  save(d/'command.json',cmd)
  with open(d/'console.log','w') as f:
   child=sp.Popen(cmd,cwd=C,stdout=f,stderr=sp.STDOUT)
   state=dict(controller=os.getpid(),pid=child.pid,case=n,env=e,status='running')
   save(R/'status.json',state)
   if child.wait():save(R/'status.json',dict(state,status='failed'));sys.exit(1)
  a=list(map(json.loads,next(d.rglob('results.jsonl')).open()))
  assert [r['step'] for r in a]==[*range(0,5001,300),5000]
  assert len((d/'learning_rates.jsonl').read_text().splitlines())==5001
  b=max(a,key=lambda x:x['train_out'])
  save(d/'result.json',dict(target_env=e,domain=['CALTECH','','PASCAL'][e],source_val=b['train_out'],iid=b['test_in'],test_in=b['test_in'],test_out=b['test_out'],best_step=b['step']))
 group=[]
 for e in range(4):
  x=load((S if e%2 else R)/n/f'env{e}'/'result.json')
  group.append(dict(config_id=n,stage=1 if e%2 else 2,**{k:x[k] for k in ['domain','target_env','source_val','iid','test_in','test_out','best_step']}))
 folds+=group
 summary.append(dict(config_id=n,**{k:statistics.mean(x[k] for x in group) for k in ['source_val','iid','test_out']}))
 table('folds.csv',folds);table('comparison.csv',summary)
save(R/'status.json',dict(status='complete',completed=6))
sp.run(['bash','publish.sh'],check=True)
