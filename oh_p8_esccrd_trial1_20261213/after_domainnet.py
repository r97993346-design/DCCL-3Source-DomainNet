import os,sys,fcntl,json,time,subprocess
from pathlib import Path
d=Path('../domainnet_full_A4_15k_20261213')
def status(state):
 p=Path('gpu2.json');t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(state=state,controller=os.getpid(),experiment='A3',fold=0)));t.replace(p)
status('WAITING_DOMAINNET')
with open(d/'gpu2.lock','a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 if json.loads((d/'gpu2.json').read_text())['state']!='COMPLETE' or not all((d/a/'result.json').exists() for a in ['painting','quickdraw']):
  status('FAILED');raise RuntimeError('DomainNet GPU2 incomplete')
 while subprocess.check_output(['nvidia-smi','-i','2','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():time.sleep(30)
os.execv(sys.executable,[sys.executable,'-B','-u','gpu2.py'])
