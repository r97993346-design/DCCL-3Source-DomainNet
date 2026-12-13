"""Map the pre-migration GPU5 controller's legacy '0' key to GPU2 without interrupting that controller."""
import time,json,fcntl
from run import R,save
def normalized(obj):
 qs=obj['queues']
 if '0' in qs:
  if qs['0'].get('gpu')!=2 or '2' in qs:raise RuntimeError(qs)
  obj['queues']={'2':qs['0'],'5':qs['5']}
 return obj
if __name__=='__main__':
 path=R/'status.json'
 last=None
 while True:
  stamp=path.stat().st_mtime_ns
  if stamp!=last:
   with (R/'summary.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    s=json.loads(path.read_text())
    if '0' in s['queues']:save(path,normalized(s))
    last=path.stat().st_mtime_ns
    if s['queues']['5']['state'] in ('COMPLETE','FAILED'):break
  time.sleep(3)
