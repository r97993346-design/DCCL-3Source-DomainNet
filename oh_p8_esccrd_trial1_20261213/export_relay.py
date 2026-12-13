import hashlib,json,os,re,sys,tarfile
from pathlib import Path
R=Path(__file__).resolve().parent
cmd=os.environ.get('SSH_ORIGINAL_COMMAND','export')
if cmd.startswith('ack '):
 _,commit,digest=cmd.split();assert re.fullmatch('[0-9a-f]{40}',commit) and re.fullmatch('[0-9a-f]{64}',digest)
 (R/'relay_receipt.json').write_text(json.dumps(dict(commit=commit,digest=digest)))
 sys.exit(0)
assert cmd=='export'
ready=json.loads((R/"status.json").read_text())["state"]=="COMPLETE"
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as out:
 for p in sorted(R.rglob('*')):
  rel=p.relative_to(R)
  if not ready and str(rel) not in ("status.json","summary.json"):continue
  if not p.is_file() or p.is_symlink() or any(x in rel.parts for x in ['publish.git','__pycache__']):continue
  if p.suffix not in {'.json','.jsonl','.csv','.log','.py','.txt'} or p.name in {'relay_receipt.json','publish.log','controller.log','publish_status.json'}:continue
  if rel.parts[0].startswith(('A1_seed','A2_seed')) and len(rel.parts)>2 and rel.parts[1].startswith('env') and not (R/rel.parts[0]/rel.parts[1]/'result.json').exists():continue
  out.add(p,arcname=str(rel),recursive=False)
