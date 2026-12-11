from queue_resource_runtime import effective_config_path, expected_workers, diagnostic_steps, prepare_command, adopt_existing
import csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent;P=json.loads((R/'plan.json').read_text());C=Path(P['code'])
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def validate(a,e,d):
 rows=[json.loads(l) for l in next(d.glob('raw/VLCS/*/results.jsonl')).read_text().splitlines()]
 assert [x['step'] for x in rows]==[*range(0,5001,300),5000]
 cfg=json.loads(effective_config_path(d).read_text());seed=P['original_results'][e]['seed']
 for x in rows:
  assert x['args']['seed']==seed and x['args']['trial_seed']==1 and x['args']['num_workers']==expected_workers(d)
  assert all(x['hparams'].get(k)==v for k,v in cfg.items())
  assert x['contrastive_weight_eff']==0 and x['e_only_infer']==1
 for name in ['gradient_norms.jsonl','gradient_cosines.jsonl']:
  assert diagnostic_steps(d,name)==cfg['ind_grad_steps']
 rates=[json.loads(l) for l in (d/'learning_rates.jsonl').read_text().splitlines()];assert len(rates)==5001 and rates[-1]['lr_after_scheduler']==0
 b=max(rows,key=lambda x:x['train_out'])
 return dict(case=a,fold=e,domain=P['domains'][e],trial_seed=1,seed=seed,RD=P['cases'][a]['RD'],best_step=b['step'],source_val=b['train_out'],iid=b['test_in'],test_out=b['test_out'])
def summary():
 rows=[];means=[]
 for a in P['order']:
  xs=[json.loads(p.read_text()) for p in sorted((R/a).glob('env*/result.json'))];rows+=xs
  if len(xs)==4:
   x=dict(case=a,RD=P['cases'][a]['RD'],**{k:sum(v[k] for v in xs)/4 for k in ['source_val','iid','test_out']});means.append(x);save(R/a/'summary.json',dict(mean=x,folds=xs))
 for name,xs in [('folds.csv',rows),('comparison.csv',means)]:
  if xs:
   with (R/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(xs[0]));w.writeheader();w.writerows(xs)
 save(R/'summary.json',dict(completed_folds=len(rows),completed_cases=len(means),cases=means))
def main():
 with (R/'execution.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert subprocess.check_output(['git','-C',str(C),'rev-parse','HEAD'],text=True).strip()==P['commit']
  assert not subprocess.check_output(['git','-C',str(C),'status','--porcelain'])
  (R/'queue.pid').write_text(str(os.getpid()));summary()
  for a in P['order']:
   for e in range(4):
    d=R/a/f'env{e}'
    if (d/'result.json').exists():validate(a,e,d);continue
    if d.exists():
     state=json.loads((R/'status.json').read_text())
     assert state['case']==a and state['fold']==e
     pid=state['pid'];save(R/'status.json',dict(state,queue_pid=os.getpid(),adopted_existing_training=True))
     while Path(f'/proc/{pid}').exists():
      if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
      time.sleep(5)
     save(d/'result.json',validate(a,e,d));summary();continue
    d.mkdir(exist_ok=False)
    cmd=[sys.executable,'-B','-u',str(R/'observe.py'),str(d/'learning_rates.jsonl'),f'VLCS_{a}_RD{P["cases"][a]["RD"]}_trial1_fold{e}',str(d.parent/'config.json'),
    '--test_envs',str(e),'--dataset','VLCS','--data_dir','$LGG_ROOT/datasets','--cipt_clip_path','$LGG_ROOT/cache/models/ViT-B-16.pt','--batch_size','32','--deterministic','--source_only_selection','--output_root',str(d/'raw'),'--algorithm','CIPTDCCL','--source_sampling','domain_balanced','--steps','5001','--checkpoint_freq','300','--trial_seed','1','--hparams_seed','0','--holdout_fraction','0.2','--aug','0.0','--evalmode','all','--num_workers','4','--eval_num_workers','0','--model_save','0','--cipt_cache_eval_visual']
    cmd=prepare_command(cmd)
    save(d/'command.json',cmd)
    uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',GPU1_UUID=uuid,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(C)+':'+str(R))
    start=time.time()
    with (d/'console.log').open('x') as log:
     child=subprocess.Popen(cmd,cwd=C,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     save(R/'status.json',dict(state='RUNNING',case=a,fold=e,pid=child.pid,queue_pid=os.getpid(),gpu=1,log=str(d/'console.log')));child.wait()
    save(d/'runtime.json',dict(exit_code=child.returncode,seconds=time.time()-start))
    if child.returncode:raise RuntimeError(f'{a}/env{e} exited {child.returncode}')
    save(d/'result.json',validate(a,e,d));summary()
  save(R/'status.json',dict(state='COMPLETE',completed_folds=12))
if __name__=='__main__':
 try:main()
 except Exception as exc:save(R/'status.json',dict(state='FAILED',error=repr(exc)));raise
