import json,os,signal,subprocess,time,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
child=None
minimum_ram=None
minimum_gpu=None
def save(state,**kw):
 (R/'status.json').write_text(json.dumps(dict(state=state,**kw),indent=2))
def stop(reason):
 targets={child.pid}
 for _ in range(6):
  for p in Path('/proc').iterdir():
   if p.name.isdigit():
    try:
     if int((p/'stat').read_text().rsplit(')',1)[1].split()[1]) in targets:targets.add(int(p.name))
    except (OSError,ValueError):pass
 for pid in targets:
  try:os.kill(pid,signal.SIGKILL)
  except ProcessLookupError:pass
 save('stopped_protection',reason=reason,minimum_ram_bytes=minimum_ram,minimum_gpu_bytes=minimum_gpu)
while True:
 try:
  ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
  gpu=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=1).strip())*1024**2
  minimum_ram=ram if minimum_ram is None else min(minimum_ram,ram)
  minimum_gpu=gpu if minimum_gpu is None else min(minimum_gpu,gpu)
  with (R/'resources.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),available_ram=ram,gpu_free=gpu))+'\n')
  if child is None:
   if ram>=16_000_000_000 and gpu>=12*1024**3 and shutil.disk_usage(R).free>=15_000_000_000:
    stream=(R/'console.log').open('a')
    child=subprocess.Popen(['/home/hooasia/miniconda3/bin/python',str(R/'worker.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',PIP_CONFIG_FILE='/dev/null',PIP_INDEX_URL='https://pypi.tuna.tsinghua.edu.cn/simple',PIP_EXTRA_INDEX_URL='',HF_ENDPOINT='https://hf-mirror.com'),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    save('running',pid=child.pid)
   else:save('waiting_for_resources',available_ram_bytes=ram,gpu_free_bytes=gpu)
  else:
   log=(R/'console.log').read_text(errors='replace').lower()
   if ram<5_000_000_000 or gpu<1024**3 or any(x in log for x in ['out of memory','outofmemoryerror','cannot allocate memory']):
    stop('RAM/VRAM threshold or allocation exception');break
   if child.poll() is not None:
    save('complete' if child.returncode==0 else 'failed',exit_code=child.returncode,minimum_ram_bytes=minimum_ram,minimum_gpu_bytes=minimum_gpu)
    break
 except Exception as exc:
  if child is not None:stop('Resource monitor failure: '+str(exc))
  else:save('monitor_failed',error=str(exc))
  break
 time.sleep(1)
