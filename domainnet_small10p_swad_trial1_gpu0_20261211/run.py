import csv,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text());C=Path(P['code']);PAC=Path(P['pacs_root'])
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def pacs_ready():
 s=json.loads((PAC/'status.json').read_text());completed=[];problems=[]
 for a in ['A1','A2','A3']:
  for e in range(4):
   d=PAC/a/f'env{e}'
   if not (d/'result.json').exists():continue
   run=json.loads((d/'runtime.json').read_text());xs=list(d.glob('raw/PACS/*/results.jsonl'))
   if run['exit_code']!=0 or len(xs)!=1:problems.append(str(d));continue
   rows=[json.loads(l) for l in xs[0].read_text().splitlines()]
   if rows[-1]['step']!=5000:problems.append(str(d));continue
   completed.append(f'{a}/env{e}')
 active=[]
 for f in Path('/proc').iterdir():
  if not f.name.isdigit():continue
  try:
   cmd=(f/'cmdline').read_bytes().replace(b'\0',b' ').decode();cwd=(f/'cwd').resolve()
   if str(PAC/'observe.py') in cmd or (cwd==PAC and 'run.py' in cmd):active.append(int(f.name))
  except (OSError,UnicodeError):pass
 unlocked=False
 try:
  with (PAC/'execution.lock').open('r') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);unlocked=True
 except BlockingIOError:pass
 report=dict(pacs_state=s,completed_folds=len(completed),expected_folds=12,active_pacs_pids=active,pacs_lock_released=unlocked,invalid_completed_folds=problems)
 return s.get('state')=='COMPLETE' and len(completed)==12 and not active and unlocked and not problems,report

def summary():
 rows=[];means=[]
 for a in P['order']:
  xs=[json.loads(p.read_text()) for p in sorted((R/a).glob('env*/result.json'))];rows+=xs
  if len(xs)==6:
   x=dict(case=a,**{k:sum(v[k] for v in xs)/6 for k in ['train_in','train_out','test_in','test_out','iid','swad_test_in','swad_test_out']},swad_converged_folds=sum(not v['swad_fallback'] for v in xs));means.append(x);save(R/a/'summary.json',dict(mean=x,folds=xs))
 for name,xs in [('folds.csv',rows),('comparison.csv',means)]:
  if xs:
   with (R/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(xs[0]));w.writeheader();w.writerows(xs)
 save(R/'summary.json',dict(completed_folds=len(rows),completed_cases=len(means),cases=means))
def validate(a,e,d):
 ps=list(d.glob('raw/DomainNet/*/results.jsonl'));assert len(ps)==1
 xs=[json.loads(l) for l in ps[0].read_text().splitlines()];assert [x['step'] for x in xs]==[*range(0,5000,300),4999]
 assert json.loads((d/'training_verification.json').read_text())['parameter_updates']==5000
 cfg=json.loads((d.parent/'config.json').read_text())
 for x in xs:
  assert all(x['hparams'].get(k)==v for k,v in cfg.items()) and not x['hparams']['ind_grad_steps']
  assert x['args']['source_only_selection'] and len(x['args']['source_envs'])==5 and x['args']['num_workers']==2
 b=max(xs,key=lambda x:x['train_out']);sw=json.loads((d/'swad_evaluation.json').read_text());av=json.loads((d/'swad_averaging.json').read_text())
 assert (d/'ordinary_best.pth').exists() and (d/'swad_final.pth').exists()
 return dict(case=a,target=e,domain=P['domains'][e],seed=b['args']['seed'],best_step=b['step'],train_in=b['train_in'],train_out=b['train_out'],test_in=b['test_in'],test_out=b['test_out'],iid=b['test_in'],swad_test_in=sw['test_in'],swad_test_out=sw['test_out'],swad_fallback=av['fallback'],swad_start=av['start_step'],swad_end=av['end_step'],swad_n_averaged=av['n_averaged'])
def resources():
 free=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 apps=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 ram=next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
 return not apps and free>16000 and ram>16*1024*1024,dict(gpu0_other_pids=apps,gpu_free_mib=free,ram_available_kib=ram)
def main():
 with (R/'execution.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);summary()
  for f,h in P['source_sha256'].items():assert hashlib.sha256((C/f).read_bytes()).hexdigest()==h
  while True:
   ready,audit=pacs_ready();save(R/'pacs_gate.json',audit)
   if ready:break
   save(R/'status.json',dict(state='WAITING_PACS_QUEUE',pid=os.getpid(),**audit));time.sleep(30)
  save(R/'pacs_completed_gate.json',audit)
  for a in P['order']:
   for e in range(6):
    d=R/a/f'env{e}'
    if (d/'result.json').exists():validate(a,e,d);continue
    while True:
     ready,res=resources()
     if ready:break
     save(R/'status.json',dict(state='WAITING_GPU0_RESOURCES',pacs_complete=True,**res));time.sleep(30)
    d.mkdir(exist_ok=False);sources=[i for i in range(6) if i!=e]
    cmd=[sys.executable,'-B','-u',str(R/'observe.py'),str(d/'updates.jsonl'),f'DomainNet10p_{a}_trial1_fold{e}',str(d.parent/'config.json'),'--dataset','DomainNet','--algorithm','CIPTDCCL','--data_dir',P['data_dir'],'--cipt_clip_path','$LGG_ROOT/cache/models/ViT-B-16.pt','--source_envs',*map(str,sources),'--target_env',str(e),'--test_envs',str(e),'--trial_seed','1','--hparams_seed','0','--source_sampling','domain_balanced','--steps','5000','--checkpoint_freq','300','--batch_size','32','--num_workers','2','--eval_num_workers','0','--holdout_fraction','0.2','--deterministic','--source_only_selection','--evalmode','all','--aug','0.0','--model_save','0','--output_root',str(d/'raw')]
    save(d/'command.json',cmd)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(C));start=time.time()
    with (d/'console.log').open('x') as log:
     child=subprocess.Popen(cmd,cwd=C,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     save(R/'status.json',dict(state='RUNNING',case=a,fold=e,pid=child.pid,queue_pid=os.getpid(),gpu=0,log=str(d/'console.log')));child.wait()
    save(d/'runtime.json',dict(exit_code=child.returncode,seconds=time.time()-start))
    if child.returncode:raise RuntimeError(f'{a}/env{e} exited {child.returncode}')
    save(d/'result.json',validate(a,e,d));summary()
  save(R/'status.json',dict(state='COMPLETE',completed_folds=36));summary()
if __name__=='__main__':
 try:main()
 except Exception as exc:save(R/'status.json',dict(state='FAILED',error=repr(exc)));raise
