"""Job-scoped read-only export for the automatic result publisher."""
import json,sys,tarfile
from pathlib import Path
r=Path(__file__).resolve().parent
if not (r/'status.json').exists() or json.loads((r/'status.json').read_text()).get('state')!='COMPLETE':sys.exit(75)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as out:
 for p in sorted(r.rglob('*')):
  if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.suffix in {'.json','.jsonl','.csv','.log','.py','.txt'}:
   out.add(p,arcname='lgg/'+r.name+'/'+str(p.relative_to(r)),recursive=False)
