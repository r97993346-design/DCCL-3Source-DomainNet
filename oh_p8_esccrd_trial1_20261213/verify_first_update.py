import time,json,pathlib,subprocess
p=pathlib.Path('A3/env0/console.log')
while True:
 s=p.read_text(errors='replace')
 gpu=subprocess.check_output(['nvidia-smi','-i','2','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True)
 state='UPDATED' if 'ADAM_UPDATES 1' in s else 'CHECK_LOG' if 'Traceback' in s or not pathlib.Path('/proc/2038341').exists() else 'INITIALIZING'
 pathlib.Path('A3/env0/startup.json').write_text(json.dumps(dict(state=state,utc=time.strftime('%FT%TZ',time.gmtime()),gpu2=gpu,pid=2038341),indent=2))
 if state!='INITIALIZING':break
 time.sleep(15)
