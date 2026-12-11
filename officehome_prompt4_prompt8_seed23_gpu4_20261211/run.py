import csv,fcntl,hashlib,json,os,statistics,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent
P=json.loads((R/'plan.json').read_text())
PY='$LGG_ROOT/envs/lgg/bin/python'
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def readrows(d):
 paths=list(d.glob('raw/OfficeHome/*/results.jsonl'));assert len(paths)==1
 return [json.loads(l) for l in paths[0].read_text().splitlines() if l]
def validate(a,t,e,d):
 rows=readrows(d);c=json.loads((d.parent/'config.json').read_text())
 assert [x['step'] for x in rows]==[*range(0,5001,300),5000]
 expected=int(hashlib.md5(str(('OfficeHome','CIPTDCCL',[e],0,t)).encode()).hexdigest(),16)%(2**31)
 for x in rows:
  assert x['args']['trial_seed']==t and x['args']['seed']==expected
  assert x['args']['num_workers']==P.get('worker_overrides',{}).get(f'{a}_seed{t}/env{e}',P['workers'][a]) and x['args']['source_only_selection']
  assert all(x['hparams'].get(k)==v for k,v in c.items())
  assert x['e_only_infer']==1
 diag=d/('gradient_norms.jsonl' if a=='A1' else 'gradients.jsonl')
 assert len(diag.read_text().splitlines())==(51 if a=='A1' else 18)
 b=max(rows,key=lambda x:x['train_out'])
 return dict(case=a,trial_seed=t,fold=e,domain=P['domains'][e],seed=expected,best_step=b['step'],source_val=b['train_out'],iid=b['test_in'],test_out=b['test_out'])
def summary():
 audit=json.loads((R/'trial1_audit.json').read_text());rows=[f for a in audit.values() for f in a['folds']]
 for a,t in P['order']:
  for d in sorted((R/f'{a}_seed{t}').glob('env*/result.json')):rows.append(json.loads(d.read_text()))
 for name,data in [('folds.csv',rows)]:
  with (R/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 out={}
 for a in ['A1','A2']:
  seeds={str(t):[x for x in rows if x['case']==a and x['trial_seed']==t] for t in [1,2,3]}
  ready={t:xs for t,xs in seeds.items() if len(xs)==4};stats={}
  for domain in [*P['domains'],'overall']:
   vals={m:[(sum(x[m] for x in xs)/4 if domain=='overall' else next(x[m] for x in xs if x['domain']==domain))*100 for xs in ready.values()] for m in ['iid','test_out']}
   stats[domain]={m:dict(n=len(v),mean=statistics.mean(v),std_sample=statistics.stdev(v) if len(v)>1 else None,std_population=statistics.pstdev(v)) for m,v in vals.items()}
  out[a]=dict(complete=len(ready)==3,seeds=seeds,statistics_percent=stats)
 save(R/'summary.json',out)
 return len(rows)
def publish():
 
 try:p=subprocess.run([PY,str(R/'publish.py')],stdout=(R/'publish.log').open('a'),stderr=subprocess.STDOUT,timeout=55)
 except subprocess.TimeoutExpired:save(R/'publish_status.json',dict(state='RETRY_PENDING',error='network timeout'));return
 if p.returncode:save(R/'publish_status.json',dict(state='RETRY_PENDING',exit_code=p.returncode))
def admission():
 while True:
  lines=subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
  uuid,free=lines[0].strip(),int(lines[1]);apps=subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
  others=[]
  for p in apps.splitlines():
   try:
    pid=int(p);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if 'gpu_holder_41.py' not in cmd:others.append(pid)
   except (ValueError,FileNotFoundError):continue
  ram=next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
  load=os.getloadavg()[0]
  if not others and free>12000 and ram>20*1024*1024 and load<os.cpu_count()*0.85:return uuid
  save(R/'status.json',dict(state='WAITING_RESOURCES',gpu=4,other_pids=others,free_mib=free,ram_kib=ram,load=load));time.sleep(30)
def main():
 with (R/'execution.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  (R/'queue.pid').write_text(str(os.getpid())+'\n')
  summary();publish()
  for a,t in P['order']:
   code=Path(P['code'][a]);assert subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD'],text=True).strip()==P['commit']
   assert not subprocess.check_output(['git','-C',str(code),'status','--porcelain'])
   for e in range(4):
    d=R/f'{a}_seed{t}'/f'env{e}'
    if (d/'result.json').exists():validate(a,t,e,d);continue
    if d.exists():raise RuntimeError(f'Incomplete previous attempt: {d}')
    uuid=admission();d.mkdir()
    root=Path(P['originals'][a]);orig=root/f'fold_{e}/attempt_001' if a=='A1' else root/f'env{e}'
    cmd=json.loads((orig/'command.json').read_text());cmd[0]=PY;cmd[cmd.index('--trial_seed')+1]=str(t);cmd[cmd.index('--num_workers')+1]=str(P.get('worker_overrides',{}).get(f'{a}_seed{t}/env{e}',P['workers'][a]))
    if a=='A1':
     cmd[3]=str(R/'observe_A1.py');cmd[4]=str(d/'learning_rates.jsonl');cmd[5]=f'OH_{a}_trial{t}_fold{e}';cmd[6]=str(d.parent/'config.json')
    else:
     cmd[2]=str(R/'observe_A2.py');cmd[3]=str(d);cmd[4]=f'OH_{a}_trial{t}_fold{e}';cmd[5]=str(d.parent/'config.json')
    for flag,val in [('--data_dir','$LGG_ROOT/datasets'),('--cipt_clip_path','$LGG_ROOT/cache/models/ViT-B-16.pt'),('--output_root',str(d/'raw'))]:cmd[cmd.index(flag)+1]=val
    save(d/'command.json',cmd)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='4',GPU4_UUID=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONPATH=str(code),PYTHONDONTWRITEBYTECODE='1')
    started=time.time()
    with (d/'console.log').open('x') as log:
     child=subprocess.Popen(cmd,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     save(R/'status.json',dict(state='RUNNING',case=a,trial_seed=t,fold=e,pid=child.pid,queue_pid=os.getpid(),gpu=4,log=str(d/'console.log')))
     child.wait()
    save(d/'runtime.json',dict(exit_code=child.returncode,seconds=time.time()-started))
    if child.returncode:raise RuntimeError(f'{a} seed{t} env{e} exit={child.returncode}')
    save(d/'result.json',validate(a,t,e,d));summary();publish()
  assert summary()==24
  save(R/'status.json',dict(state='COMPLETE',completed_new_folds=16,total_with_trial1=24));publish()
  while json.loads((R/'publish_status.json').read_text()).get('state')!='PUBLISHED':time.sleep(60);publish()
if __name__=='__main__':
 try:main()
 except Exception as exc:save(R/'status.json',dict(state='FAILED',error=repr(exc)));raise
