import csv,os,sys,time,json,subprocess as sp,fcntl,traceback
from pathlib import Path
R=Path.cwd()
def load(p):return json.loads(p.read_text())
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
p=load(R/'plan.json');C=Path(p['code']);H=Path(p['reference']);ref=load(R/'historical_A6.json')['folds']
lock=open('gpu2.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def summary():
 rows=[];folds=[]
 for a,v in p['cases'].items():
  xs=ref if a=='A6' else [load(f) for f in sorted((R/a).glob('env*/result.json'))]
  if a!='A6':folds+=xs
  if len(xs)==4:
   rows.append({'Experiment':a,'E':1,**{k:v[k] for k in ('S','CC','RD')},**{x['domain']:x['iid']*100 for x in xs},'Mean IID':sum(x['iid'] for x in xs)*25,'Mean Test Out':sum(x['test_out'] for x in xs)*25})
 with open('comparison.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 save(R/'summary.json',dict(comparison=rows,new_folds=folds,history=ref))
def status(s,**kw):save(R/'gpu2.json',dict(state=s,controller=os.getpid(),experiment=a,fold=e,**kw))
try:
 a='A3';e=0
 for a in ['A3','A4','A5']:
  for e in range(4):
   assert sp.check_output(['git','-C',str(C),'rev-parse','HEAD'],text=True).strip()==p['commit']
   d=R/a/f'env{e}'
   if a=='A3' and e==0:assert list(d.iterdir())==[d/'gpu2.claim']
   else:d.mkdir()
   cmd=load(H/d.name/'command.json')
   cmd[:6]=[sys.executable,'-u',str(R/'observe.py'),str(d),f'OH_P8_{a}_trial1_fold{e}',str(d.parent/'config.json')]
   for k,v in [('data_dir','$LGG_ROOT/datasets'),('cipt_clip_path','$LGG_ROOT/cache/models/ViT-B-16.pt'),('output_root',str(d/'raw'))]:cmd[cmd.index('--'+k)+1]=v
   save(d/'command.json',cmd)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONPATH=str(C),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
   start=time.time()
   with (d/'console.log').open('x') as log:
    child=sp.Popen(cmd,cwd=C,env=env,stdout=log,stderr=sp.STDOUT)
    status('RUNNING',pid=child.pid,log=str(d/'console.log'));rc=child.wait()
   save(d/'runtime.json',dict(seconds=time.time()-start,exit_code=rc))
   assert rc==0
   xs=[json.loads(l) for l in next(d.glob('raw/OfficeHome/*/results.jsonl')).read_text().splitlines()]
   assert [x['step'] for x in xs]==[*range(0,5001,300),5000]
   assert all(x['args']['seed']==ref[e]['seed'] and x['args']['source_only_selection'] and x['e_only_infer']==1 for x in xs)
   b=max(xs,key=lambda x:x['train_out'])
   save(d/'result.json',dict(case=a,domain=p['domains'][e],seed=b['args']['seed'],best_step=b['step'],source_val=b['train_out'],iid=b['test_in'],test_out=b['test_out']))
   status('FINISHED_FOLD')
 status('COMPLETE')
except BaseException:
 status('FAILED',error=traceback.format_exc());raise
