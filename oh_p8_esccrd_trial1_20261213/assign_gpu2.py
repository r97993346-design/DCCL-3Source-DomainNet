import json,sys
from pathlib import Path
p=Path('plan.json')
x=json.loads(p.read_text())
assert all(not list(Path(a).glob('env*')) for a in ['A3','A4','A5'])
assert json.loads(Path('status.json').read_text())['experiment'] in ['A1','A2']
x['gpu_by_case']={'A1':1,'A2':1,'A3':2,'A4':2,'A5':2}
x['gpu2_policy']=sys.argv[1]
Path('plan_gpu1_original.json').write_bytes(p.read_bytes())
Path('A3/env0').mkdir()
Path('A3/env0/gpu2.claim').write_text('Reserved by gpu2.py. Original run.py stops at exclusive mkdir after A2. See merge_queues.py.')
t=p.with_suffix('.new');t.write_text(json.dumps(x,indent=2));t.replace(p)
