from pathlib import Path
import time,json,fcntl,os
R=Path.cwd()
exec(Path('run.py').read_text().split("lock=open")[0])
exec("def summary():"+Path('run.py').read_text().split('def summary():')[1].split('def status')[0])
def ready(cases):return all((R/a/f'env{i}/result.json').is_file() for a in cases for i in range(4))
with open('lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 old=load(R/'status.json')
 if not (ready(['A1','A2']) and old['state']=='FAILED' and 'FileExistsError' in old['error'] and '/A3/env0' in old['error']):raise RuntimeError(old)
 save(R/'gpu1_handoff.json',old)
 while True:
  g=load(R/'gpu2.json')
  summary()
  if g['state']=='COMPLETE':
   assert ready(['A3','A4','A5'])
   assert len(load(R/'summary.json')['comparison'])==6
  save(R/'status.json',dict(g,gpu=2,gpu1='COMPLETE'))
  if g['state'] in ['COMPLETE','FAILED']:break
  time.sleep(10)
