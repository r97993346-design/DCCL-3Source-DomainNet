import subprocess,shutil,time,json
from pathlib import Path
R=Path(__file__).resolve().parent
W=R/'.github-sync';W.mkdir(exist_ok=True)
branch='experiment/qwen-vl-environment-80'
def git(*args):
 return subprocess.run(['git','-C',str(W),*args],check=True,capture_output=True,text=True,timeout=90).stdout
if not (W/'.git').exists():
 git('init','-b',branch)
 git('remote','add','origin','ssh://git@ssh.github.com:443/r97993346-design/DCCL-3Source-DomainNet.git')
previous=None
while True:
 try:
  status=json.loads((R/'status.json').read_text())
  marker=(status['state'],len(list(R.glob('batch_*.json'))))
  if marker!=previous:
   for p in R.iterdir():
    if p.is_file() and p.suffix in ('.py','.json','.jsonl','.txt','.log'):
     shutil.copy2(p,W/p.name)
   git('add','.')
   if git('diff','--cached','--name-only'):
    git('-c','user.name=CIPT automation','-c','user.email=cipt-automation@users.noreply.github.com','commit','-m','Record Qwen environment generation progress')
   git('push','origin','HEAD:refs/heads/'+branch)
   previous=marker
  if status['state'] in ('complete','failed','stopped_protection','monitor_failed'):break
 except Exception as exc:print(type(exc).__name__,str(exc)[:200],flush=True)
 time.sleep(10)
