from queue_resource_runtime import effective_config_path, expected_workers, diagnostic_steps, prepare_command, adopt_existing
import csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'protocol.json').read_text());CODE=Path(PLAN['code'])
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def summary():
 rows=[];means=[]
 for case in ['A1','A2','A3']:
  folds=[]
  for e in range(4):
   p=ROOT/case/f'env{e}/result.json'
   if p.exists():
    x=json.loads(p.read_text());rows.append(dict(experiment=case,**x));folds.append(x)
  if len(folds)==4:
   means.append(dict(experiment=case,trial_seed=folds[0]['trial_seed'],**{k:sum(x[k] for x in folds)/4 for k in ['source_val','iid','test_in','test_out']}))
   save(ROOT/case/'summary.json',dict(mean=means[-1],folds=folds))
 for name,data in [('folds_summary.csv',rows),('comparison.csv',means)]:
  if data:
   with (ROOT/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 return len(rows)
def validate(dest,trial,fold):
 paths=list(dest.glob('raw/PACS/*/results.jsonl'));assert len(paths)==1
 rows=[json.loads(x) for x in paths[0].read_text().splitlines() if x]
 assert [x['step'] for x in rows]==[*range(0,5001,300),5000]
 for r in rows:
  a,h=r['args'],r['hparams']
  assert a['trial_seed']==trial and a['seed']==PLAN['seeds'][str(trial)][fold] and a['num_workers']==expected_workers(dest)
  cfg=json.loads(effective_config_path(dest).read_text())
  assert all(h.get(k)==v for k,v in cfg.items())
  assert r['contrastive_weight_eff']==0 and r['e_only_infer']==1
 rates=[json.loads(x) for x in (dest/'learning_rates.jsonl').read_text().splitlines()]
 assert len(rates)==5001 and rates[-1]['lr_after_scheduler']==0
 assert rates[-1]['optimizer_updates']==rates[-1]['scheduler_updates']==5001
 assert diagnostic_steps(dest,'gradients.jsonl')==cfg['ind_grad_steps']
 assert not list(dest.rglob('*.pth'))
 b=max(rows,key=lambda x:x['train_out'])
 return dict(target_env=fold,domain=PLAN['domains'][fold],trial_seed=trial,seed=PLAN['seeds'][str(trial)][fold],best_step=b['step'],
  source_val=b['train_out'],iid=b['test_in'],test_in=b['test_in'],test_out=b['test_out'])
def main():
 with (ROOT/'execution.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()==PLAN['commit']
  assert not subprocess.check_output(['git','-C',str(CODE),'status','--porcelain'])
  for case,trial in [('A1',1),('A2',1),('A3',1)]:
   for e in range(4):
    d=ROOT/case/f'env{e}'
    if (d/'result.json').exists():assert validate(d,trial,e)==json.loads((d/'result.json').read_text());continue
    if adopt_existing(d):
     save(d/'result.json',validate(d,trial,e));summary();continue
    if d.exists():d.rename(d.with_name(d.name+f'.interrupted-{time.time_ns()}'))
    d.mkdir()
    while True:
     uuid,free=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
     ram=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
     apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
     busy=[x for x in apps.splitlines() if x.split(',')[0].strip()==uuid.strip()]
     if not busy and int(free)>10240 and ram>10240*1024:break
     save(ROOT/'status.json',dict(state='WAITING_RESOURCES',gpu=0,free_mib=int(free),ram_kib=ram));time.sleep(20)
    cmd=[sys.executable,'-B','-u',str(ROOT/'observe.py'),str(d/'learning_rates.jsonl'),f'PACS_R05_{case}_seed{trial}_fold{e}',str(d.parent/'config.json'),
     '--dataset','PACS','--algorithm','CIPTDCCL','--data_dir','/home/ai/lgg/datasets','--cipt_clip_path','/home/ai/lgg/cache/models/ViT-B-16.pt',
     '--test_envs',str(e),'--trial_seed',str(trial),'--hparams_seed','0','--source_sampling','domain_balanced','--steps','5001','--checkpoint_freq','300',
     '--batch_size','32','--num_workers','4','--eval_num_workers','0','--holdout_fraction','0.2','--deterministic','--source_only_selection','--evalmode','all',
     '--aug','0.0','--model_save','0','--cipt_cache_eval_visual','--output_root',str(d/'raw')]
    cmd=prepare_command(cmd)
    save(d/'command.json',cmd)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid.strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    start=time.time()
    with (d/'console.log').open('x') as log:
     child=subprocess.Popen(cmd,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     save(ROOT/'status.json',dict(state='RUNNING',case=case,trial_seed=trial,fold=e,domain=PLAN['domains'][e],pid=child.pid,gpu=0))
     child.wait()
    save(d/'runtime.json',dict(exit_code=child.returncode,seconds=time.time()-start))
    if child.returncode:raise RuntimeError(f'{d}/console.log exit {child.returncode}')
    save(d/'result.json',validate(d,trial,e));summary()
  assert summary()==12
  save(ROOT/'status.json',dict(state='COMPLETE',completed_folds=12))
if __name__=='__main__':
 try:main()
 except Exception as e:save(ROOT/'status.json',dict(state='FAILED',error=repr(e)));raise
