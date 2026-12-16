from pathlib import Path
import os,sys,json,subprocess,time,math,statistics,csv,traceback
root=Path(__file__).resolve().parent
code=root/'project/DCCL/DCCL'
gpu=int(sys.argv[1])
ds,pat,rd=[('VLCS','vlcs_rd_weak*/W1_RD0.025',.025),('TerraIncognita','terra_rd_lr_prompt*/A01*',1.5)][gpu]
base=next(root.parent.glob(pat))
def save(f,x):
 t=f.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(f)
def records(d):
 return [json.loads(l) for l in next(d.glob('raw/**/results.jsonl')).read_text().splitlines()]
def run(g,i,n,h):
 d=g/f'env{i}'
 if (d/'metrics.json').exists():return json.loads((d/'metrics.json').read_text())
 if d.exists():d.rename(g/f'failed{i}_{int(time.time())}')
 d.mkdir()
 args=json.loads((root.parent/'vlcs_W5_domainbalanced_w700_w1000_20261216/plan.json').read_text())['args']
 args[args.index('--dataset')+1]=ds
 args[args.index('--steps')+1]=str(n)
 assert args[args.index('--source_sampling')+1]=='domain_balanced'
 cmd=[sys.executable,'-Bu','train_all.py',f'OUR_{ds}_{g.name}_{i}',str(g/'config.json'),*args,'--test_envs',str(i),'--output_root',str(d/'raw')]
 save(d/'command.json',cmd)
 while int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']))<10240:time.sleep(30)
 with (d/'train.log').open('w') as f:
  proc=subprocess.Popen(cmd,cwd=code,stdout=f,stderr=subprocess.STDOUT)
  save(root/f'state{gpu}.json',dict(dataset=ds,case=g.name,fold=i,pid=proc.pid,updates=n))
  print(time.ctime(),ds,g.name,i,proc.pid)
  if proc.wait():raise RuntimeError(str(d/'train.log'))
 a=records(d);old=records(base/f'env{i}')
 assert [r['step'] for r in a]==sorted(set(range(0,n,300))|{n-1})
 cfg=a[0]['hparams']
 save(d/'effective_config.json',dict(args=a[0]['args'],hparams=cfg))
 for k in ['our_weight','lr','cipt_prompt_length','swad','cipt_e_cls_weight','cipt_s_uniform_weight','cipt_condcov_weight','cipt_rd_weight','batch_size']:
  assert cfg[k]==h[k],k
 assert a[0]['args']['seed']==old[0]['args']['seed']
 for r in a:
  assert math.isclose(r['loss_our']*h['our_weight'],r['loss_our_weighted'],rel_tol=1e-5)
  assert all(math.isfinite(r[k]) for k in ['our_orth_norm','loss_rd','loss_total','train_out','test_in','test_out'])
 assert a[0]['our_orth_norm']>0 and a[0]['loss_our']>0
 best=max(a,key=lambda r:r['train_out'])
 keys=['step','train_out','test_in','test_out','loss_our','loss_our_weighted','our_orth_norm','loss_rd']
 with (d/'curve.csv').open('w') as f:
  writer=csv.writer(f);writer.writerow(keys+['baseline_rd'])
  for r,v in zip(a,old):writer.writerow([r[k] for k in keys]+[v['loss_rd']])
 row=dict(fold=i,step=best['step'],source_val=best['train_out'],iid=best['test_in'],test_out=best['test_out'],**{k+'_'+tag:r[k] for k in keys[4:] for tag,r in [('first',a[0]),('last',a[-1])]},baseline_rd_last=old[-1]['loss_rd'])
 save(d/'metrics.json',row)
 return row
def main():
 h=json.loads((base/'config.json').read_text())
 assert h['cipt_rd_weight']==rd and not h['swad'] and h['lr']==2e-5
 for name,w,n in [('smoke',1,2),('OUR1',1,5001),('OUR5',5,5001),('OUR10',10,5001)]:
  g=root/ds/name;g.mkdir(parents=True,exist_ok=True)
  h['our_weight']=w
  save(g/'config.json',h)
  rows=[run(g,i,n,h) for i in range(1 if n==2 else 4)]
  save(g/'summary.json',dict(dataset=ds,updates=n,baseline=str(base),folds=rows,mean={k:statistics.mean(x[k] for x in rows) for k in ['iid','test_out','source_val']}))
  print('COMPLETE',ds,name)
  if n==2:
   while not all((root/x/'smoke/summary.json').exists() for x in ['VLCS','TerraIncognita']):time.sleep(5)
 save(root/f'state{gpu}.json',dict(status='COMPLETE'))
main()
