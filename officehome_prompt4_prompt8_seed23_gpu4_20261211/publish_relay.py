import fcntl,json,os,re,subprocess,tempfile,time
from pathlib import Path
R=Path(__file__).resolve().parent
REPO=R/'publish.git';BRANCH='results/officehome_prompt4_prompt8_3seeds_20261211'
def status(x):(R/'publish_status.json').write_text(json.dumps(x,indent=2)+'\n')
def git(*args,env=None,data=None):
 p=subprocess.run(['git','--git-dir',str(REPO),*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=180)
 if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
 return p.stdout.decode().strip()
def sanitize(p):
 s=p.read_text(errors='replace');s=re.sub(r'\x1b\[[0-9;?]*[a-zA-Z]','',s)
 for path,label in [(str(R),'$RUN'),('$LGG_ROOT','$LGG_ROOT'),('$SOURCE_HOME','$SOURCE_HOME'),('$SOURCE_DATA','$SOURCE_DATA')]:s=s.replace(path,label)
 s=re.sub(r'GPU-[a-fA-F0-9-]{36}','[gpu-redacted]',s)
 s=re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b','[ip-redacted]',s)
 if re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|BEGIN (?:OPENSSH|RSA) PRIVATE KEY|https?://[^\s/@]+:[^\s/@]+@',s):raise ValueError('Credential pattern in '+p.name)
 return s.encode()
def main():
 if not REPO.exists():
  subprocess.run(['git','init','--bare',str(REPO)],check=True,stdout=subprocess.DEVNULL)
  git('config','remote.origin.url','git@github.com:r97993346-design/DCCL-3Source-DomainNet.git')
  git('config','user.name','Experiment Results');git('config','user.email','r97993346-design@users.noreply.github.com')
  git('config','core.sshCommand','ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes')
 ref='refs/heads/'+BRANCH
 heads=dict(l.split()[::-1] for l in git('ls-remote','--heads','origin',ref,'refs/heads/results/officehome_rd_mcc_cc15_search').splitlines())
 parent=heads.get(ref) or heads['refs/heads/results/officehome_rd_mcc_cc15_search']
 git('fetch','--depth=1','--filter=blob:none','--no-tags','origin',parent)
 with tempfile.TemporaryDirectory(dir=R) as tmp:
  env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/'index'));git('read-tree',parent,env=env);entries=[]
  for p in sorted(R.rglob('*')):
   rel=p.relative_to(R)
   if not p.is_file() or p.is_symlink() or any(x in rel.parts for x in ['publish.git','__pycache__']):continue
   if p.suffix not in {'.json','.jsonl','.csv','.log','.py','.txt'}:continue
   if p.name in {'publish.log','controller.log','publish_status.json'}:continue
   # Publish only finished folds; current training logs stay local until validation succeeds.
   if rel.parts[0].startswith(('A1_seed','A2_seed')) and len(rel.parts)>2 and rel.parts[1].startswith('env') and not (R/rel.parts[0]/rel.parts[1]/'result.json').exists():continue
   target=R.name+'/'+str(rel);blob=git('hash-object','-w','--stdin',data=sanitize(p))
   entries.append(f'100644 {blob}\t{target}\n')
  git('update-index','--index-info',env=env,data=''.join(entries).encode());tree=git('write-tree',env=env)
  old=git('rev-parse',parent+'^{tree}')
  commit=parent if tree==old else git('commit-tree',tree,'-p',parent,'-m','Record OfficeHome Prompt4/8 three-seed experiment progress')
  git('push','origin',commit+':'+ref)
  remote=git('ls-remote','--heads','origin',ref).split()[0];assert remote==commit
  status(dict(state='PUBLISHED',branch=BRANCH,commit=commit,verified=True,time=time.time()))
if __name__=='__main__':
 try:main()
 except Exception as e:status(dict(state='RETRY_PENDING',error=repr(e)));raise
