from pathlib import Path
import json,os,csv,hashlib,subprocess as sp,numpy as np,collections,shutil
from domainbed.datasets.datasets import VLCS
from domainbed.lib.misc import seed_hash
C=Path(os.environ['PYTHONPATH']);S=Path('source')
p=json.load(open(S/'plan.json'))
for k,h in p['source_sha256'].items():
 if (C/k).exists() and hashlib.sha256((C/k).read_bytes()).hexdigest()!=h: print('changed',k)
ds=VLCS('/home/ai/lgg/datasets')
for e in range(4):
 m=[]
 for i,d in enumerate(ds.datasets):
  keys=list(range(len(d)));np.random.RandomState(seed_hash(1,i)).shuffle(keys)
  n=len(keys)//5; y=collections.defaultdict(list)
  for k in keys[n:]:y[d.targets[k]].append(k)
  samples=[(f.replace('/home/ai/lgg/datasets','/home/hooasia/lgg/data/repro_dccl_data'),l) for f,l in d.samples]
  m.append(dict(domain=ds.environments[i],in_indices=keys[n:] if i==e else sum(y.values(),[]),out_indices=keys[:n],ordered_samples_sha256=hashlib.sha256(json.dumps(samples).encode()).hexdigest()))
 if e in (1,3):
  old=json.load(open(S/f'split_reference_env{e}.json'))['domains']
  print(e,[(i,k) for i in range(4) for k in m[i] if m[i][k]!=old[i][k]])
  assert old==m
 else:
  for i,d in enumerate(ds.datasets):m[i]['ordered_samples_sha256']=hashlib.sha256(json.dumps(d.samples).encode()).hexdigest()
  Path(f'split_reference_env{e}.json').write_text(json.dumps(dict(domains=m,sha256=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest())))
ids=[x['config_id'] for x in list(csv.DictReader(open(S/'stage1_ranking.csv')))[:3]]
assert ids==['LR3e-05_P8_RD3','LR2.5e-05_P8_RD1','LR2.5e-05_P8_RD3']
for name in ids:
 for e in [1,3]:
  d=S/name/f'env{e}';a=list(map(json.loads,next(d.rglob('results.jsonl')).open()))
  assert [x['step'] for x in a]==[*range(0,5001,300),5000]
  b=max(a,key=lambda x:x['train_out']);ref=json.load(open(d/'result.json'))
  assert (b['step'],b['train_out'],b['test_in'],b['test_out'])==(ref['best_step'],ref['source_val'],ref['iid'],ref['test_out'])
 Path(name).mkdir(exist_ok=True);shutil.copy(S/name/'config.json',name)
p.update(code=str(C),commit=sp.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip(),branch=sp.check_output(['git','branch','--show-current'],cwd=C,text=True).strip(),gpu=5,resource_gate='none',order=ids,source_sha256={k:hashlib.sha256((C/k).read_bytes()).hexdigest() for k in p['source_sha256'] if (C/k).exists()})
Path('plan.json').write_text(json.dumps(p,indent=2))
