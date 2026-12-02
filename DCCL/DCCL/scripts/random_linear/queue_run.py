import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CODE=Path(__file__).resolve().parents[2]
ROOT=Path('/root/autodl-tmp/outputs/causal_random_linear_trial1_20261202')
ORDER=('PACS','VLCS','OfficeHome','TerraIncognita')

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def status(state,**extra):
    atomic(ROOT/'status.json',dict(state=state,controller_pid=os.getpid(),gpu=0,order=ORDER,**extra))

def wait_ram():
    while True:
        available=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
        limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit!='max':
            available=min(available,int(limit)-int(Path('/sys/fs/cgroup/memory.current').read_text()))
        if available>10_000_000_000:return
        status('waiting_for_ram',available_ram_bytes=available)
        time.sleep(30)

def launch(ds,fold,folder,smoke=False):
    wait_ram()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    args=[sys.executable,'-B','-u',str(CODE/'scripts/random_linear/entry.py'),ds,str(fold),str(folder)]
    if smoke:args.append('--smoke')
    folder.mkdir(parents=True,exist_ok=True)
    with folder.with_suffix('.console.log').open('ab') as stream:
        child=subprocess.Popen(args,cwd=CODE,env=env,stdout=stream,stderr=subprocess.STDOUT,pass_fds=(LOCK.fileno(),))
        status('smoke_running' if smoke else 'running',dataset=ds,fold=fold,training_pid=child.pid,output=str(folder))
        rc=child.wait()
    (folder/'exit_code').write_text(str(rc)+'\n')
    return rc

def report():
    folds=[];means=[]
    for ds in ORDER:
        ref=json.loads((ROOT/'reference'/f'{ds}.json').read_text())
        current=[]
        for i in range(4):
            paths=sorted((ROOT/'formal'/ds/f'env{i}').glob('attempt_*/summary.json'))
            completed=[p for p in paths if (p.parent/'exit_code').is_file() and (p.parent/'exit_code').read_text().strip()=='0']
            if not completed:continue
            row=json.loads(completed[-1].read_text())
            assert row['updates']==ref['fixed_args']['steps']
            old=ref['result']['folds'][i]
            fields=dict(dataset=ds,domain=row['domain'],seed=row['seed'],selected_step=row['selected_step'])
            for k in ('source_val','iid','test_in','test_out'):
                fields[k]=row[k];fields['original_'+k]=old[k];fields[k+'_delta_pp']=100*(row[k]-old[k])
            folds.append(fields);current.append(row)
        if len(current)==4:
            fields=dict(dataset=ds,completed_folds=4)
            for k in ('source_val','iid','test_in','test_out'):
                fields[k]=sum(r[k] for r in current)/4
                fields['original_'+k]=ref['result'][k]
                fields[k+'_delta_pp']=100*(fields[k]-fields['original_'+k])
            means.append(fields)
    for name,rows in (('folds_summary.csv',folds),('dataset_comparison.csv',means)):
        if rows:
            with (ROOT/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return len(folds)

def main():
    assert json.loads((ROOT/'preflight.json').read_text())['passed']
    for ds in ORDER:
        folder=ROOT/'smoke'/ds
        if (folder/'summary.json').is_file():continue
        if folder.exists():folder.rename(folder.with_name(ds+f'.failed_{int(time.time())}'))
        if launch(ds,0,folder,True):
            raise RuntimeError(f'{ds} smoke failed; see {folder}.console.log')
    atomic(ROOT/'smoke_passed.json',dict(passed=True,datasets=ORDER,steps_per_dataset=3))
    for ds in ORDER:
        for fold in range(4):
            parent=ROOT/'formal'/ds/f'env{fold}'
            previous=list(parent.glob('attempt_*/summary.json'))
            if any((p.parent/'exit_code').is_file() and (p.parent/'exit_code').read_text().strip()=='0' for p in previous):
                continue
            for retry in range(3):
                attempts=list(parent.glob('attempt_*'))
                folder=parent/f'attempt_{len(attempts)+1:03d}'
                rc=launch(ds,fold,folder)
                if rc==0:break
                console=folder.with_suffix('.console.log').read_text(errors='replace')
                if 'out of memory' not in console.lower() or retry==2:
                    raise RuntimeError(f'{ds}/{fold} failed, see {folder}.console.log')
                status('retry_after_oom',dataset=ds,fold=fold,retry=retry+1);time.sleep(30)
            report()
    assert report()==16
    status('stopped_complete',completed_folds=16)

if __name__=='__main__':
    with (ROOT/'queue.lock').open('a') as LOCK:
        fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
