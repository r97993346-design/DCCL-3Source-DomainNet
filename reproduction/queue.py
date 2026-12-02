"""One controller, two smoke configurations, then sixteen official PEGO folds."""
import bootstrap
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from audit_data import OUT, DATASETS, MANIFESTS, atomic

def status(state,**fields):
    atomic(OUT/'status.json',dict(state=state,controller_pid=os.getpid(),gpu=0,**fields))

def resources(required_vram):
    while True:
        host_available=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()
                            if l.startswith('MemAvailable:'))
        cgroup=Path('/sys/fs/cgroup')
        limit=(cgroup/'memory.max').read_text().strip()
        used=int((cgroup/'memory.current').read_text())
        available=min(host_available,int(limit)-used) if limit!='max' else host_available
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
                         '--format=csv,noheader,nounits'],text=True).strip())*1024**2
        if available>10_000_000_000 and free>required_vram:
            return
        status('waiting_for_resources',available_ram_bytes=available,free_vram_bytes=free,
               required_vram_bytes=required_vram)
        time.sleep(30)

def summary():
    rows=[]
    for dataset in DATASETS:
        for fold in range(4):
            path=OUT/'formal'/dataset/f'env{fold}'
            attempts=sorted(path.glob('attempt_*'))
            completed=[a for a in attempts if (a/'summary.json').is_file() and
                       (a/'exit_code').is_file() and (a/'exit_code').read_text().strip()=='0']
            if completed:
                record=json.loads((completed[-1]/'summary.json').read_text())
                assert record['updates']==5001 and record['evaluations']==26 and not record['smoke']
                rows.append(record)
    fields=['dataset','target','domain','training_seed','updates','best_step','source_val','iid',
            'test_in','test_out','train_in','elapsed_seconds','peak_vram_bytes']
    with (OUT/'folds_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    means=[]
    for dataset in DATASETS:
        folds=[r for r in rows if r['dataset']==dataset]
        if len(folds)==4:
            means.append(dict(dataset=dataset,completed_folds=4,
                **{key:sum(r[key] for r in folds)/4 for key in ('source_val','iid','test_in','test_out','train_in')}))
    atomic(OUT/'dataset_means.json',means)
    return rows

def launch(dataset,fold,folder,smoke=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    args=[sys.executable,'-B','-u',str(bootstrap.CODE/'reproduction/run_fold.py'),
          dataset,str(fold),'--output',str(folder)]
    if smoke:
        args.append('--smoke')
    folder.mkdir(parents=True,exist_ok=True)
    with folder.with_suffix('.console.log').open('ab',buffering=0) as console:
        child=subprocess.Popen(args,cwd=bootstrap.CODE,env=env,stdout=console,stderr=subprocess.STDOUT,
                               pass_fds=(QUEUE_LOCK.fileno(),))
        status('smoke_running' if smoke else 'running',dataset=dataset,fold=fold,
               domain=json.loads((MANIFESTS/f'{dataset}_env{fold}.json').read_text())['domains'][fold]['name'],
               training_pid=child.pid,output=str(folder),order=list(DATASETS))
        code=child.wait()
    (folder/'exit_code').write_text(str(code)+'\n')
    return code

def smoke_tests():
    for dataset in ('PACS','VLCS'):
        folder=OUT/'smoke'/f'{dataset}_env0'
        if (folder/'summary.json').is_file():
            result=json.loads((folder/'summary.json').read_text())
            assert result['smoke'] and result['updates']==3 and result['frozen_clip_unchanged']
            assert result['upstream_update_bitwise_match']
            continue
        # Preserve all failed setup attempts and restart from a new initialization.
        if folder.exists():
            folder.rename(folder.with_name(folder.name+f'.failed_{int(time.time())}'))
        resources(11*1024**3)
        if launch(dataset,0,folder,smoke=True):
            raise RuntimeError(f'{dataset} smoke failed; see {folder}.console.log')
    results=[json.loads((OUT/'smoke'/f'{ds}_env0'/'summary.json').read_text()) for ds in ('PACS','VLCS')]
    atomic(OUT/'smoke_passed.json',dict(passed=True,groups_checked=[2,4],results=results))
    return max(r['peak_vram_bytes'] for r in results)+2*1024**3

def main():
    required=smoke_tests()
    for dataset in DATASETS:
        for fold in range(4):
            existing=summary()
            if any(r['dataset']==dataset and r['target']==fold for r in existing):
                continue
            parent=OUT/'formal'/dataset/f'env{fold}'
            parent.mkdir(parents=True,exist_ok=True)
            retries=0
            while True:
                resources(required)
                attempts=list(parent.glob('attempt_*'))
                folder=parent/f'attempt_{len(attempts)+1:03d}'
                code=launch(dataset,fold,folder)
                if code==0:
                    record=json.loads((folder/'summary.json').read_text())
                    assert record['updates']==5001 and record['evaluations']==26
                    summary()
                    break
                text=folder.with_suffix('.console.log').read_text(errors='replace')
                if ('out of memory' in text.lower() or 'OutOfMemoryError' in text) and retries<2:
                    retries+=1
                    required+=1024**3
                    status('waiting_after_oom',dataset=dataset,fold=fold,retry=retries)
                    time.sleep(30)
                    continue
                raise RuntimeError(f'{dataset} fold {fold} exited {code}; see {folder}.console.log')
    assert len(summary())==16
    status('stopped_complete',completed_folds=16,completed_datasets=list(DATASETS))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('a') as QUEUE_LOCK:
        fcntl.flock(QUEUE_LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except Exception as exc:
            status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
