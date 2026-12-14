set -eu
python3 - <<'PY'
import tarfile,json,pathlib
p=pathlib.Path
assert json.load(open('status.json'))['status']=='complete'
assert len(list(p('.').glob('LR*/env*/result.json')))==6
with tarfile.open('publish.tmp','w:gz') as t:
 for f in p('.').rglob('*'):
  if f.parts[0].startswith('failed_') or f.is_symlink() or not f.is_file():continue
  if f.suffix in ('.py','.json','.csv','.jsonl','.log','.txt','.sh') and f.stat().st_size<95000000:t.add(f,arcname='lgg/vlcs_stage2_gpu5_20261214/'+str(f))
p('publish.tmp').replace('publish.tar.gz')
PY
sha256sum publish.tar.gz > publish.ready
