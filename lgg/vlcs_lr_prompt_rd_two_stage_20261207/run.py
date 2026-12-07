"""Source-validation-only, two-stage Optuna grid. Model files remain unchanged."""
import csv,fcntl,hashlib,itertools,json,math,os,shutil,sqlite3,statistics,subprocess,sys,time
from pathlib import Path
import optuna
from optuna.trial import TrialState
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'plan.json').read_text())
CODE=Path(PLAN['code']);PY=sys.executable
SPACE={'lr':[2.5e-5,3e-5,4e-5],'prompt_length':[8,16],'rd_weight':[.2,1.,3.]}
BRANCH='results/vlcs-lr-prompt-rd-two-stage-20261207'
REMOTE='ssh://git@ssh.github.com:443/r97993346-design/DCCL-3Source-DomainNet.git'


def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)


def case_id(p):return 'LR'+format(p['lr'],'.8g')+'_P'+str(p['prompt_length'])+'_RD'+format(p['rd_weight'],'.4g')


def capacity():
    uuid,free=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
    ram=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    return uuid.strip(),int(free)*1024**2,ram*1024


def gate():
    while True:
        uuid,free,ram=capacity()
        if free>10000000000:return uuid
        save(ROOT/'status.json',dict(state='WAITING_RESOURCES',gpu=0,free_gpu_bytes=free,ram_available_bytes=ram))
        time.sleep(20)


def validate(dest,params,fold):
    rowsfile=list(dest.glob('raw/*/*/results.jsonl'))
    assert len(rowsfile)==1,rowsfile
    rows=[json.loads(x) for x in rowsfile[0].read_text().splitlines() if x]
    assert [x['step'] for x in rows]==[*range(0,5001,300),5000]
    cfg=json.loads((ROOT/case_id(params)/'config.json').read_text())
    for x in rows:
        a,h=x['args'],x['hparams']
        expected={'dataset':'VLCS','steps':5001,'checkpoint_freq':300,'num_workers':4,
                  'eval_num_workers':0,'trial_seed':1,'hparams_seed':0,'source_only_selection':True,
                  'model_save':0,'real_test_envs':[fold]}
        assert all(a.get(k)==v for k,v in expected.items()),[(k,a.get(k),v) for k,v in expected.items() if a.get(k)!=v]
        assert all(h.get(k)==v for k,v in cfg.items()),[(k,h.get(k),v) for k,v in cfg.items() if h.get(k)!=v]
        assert x['e_only_infer']==1
        assert x['contrastive_weight_eff']==0
    assert not list(dest.rglob('*.pth'))
    rates=[json.loads(x) for x in (dest/'learning_rates.jsonl').read_text().splitlines()]
    assert [x['step'] for x in rates]==list(range(5001))
    diag=[json.loads(x) for x in (dest/'gradients.jsonl').read_text().splitlines()]
    assert [x['step'] for x in diag]==PLAN['diagnostic_steps']
    assert all(x['norms']['rd']['weight']==params['rd_weight'] for x in diag)
    assert any(x['norms']['rd']['weighted_E_norm'] and x['norms']['rd']['weighted_E_norm']>0 for x in diag)
    best=max(rows,key=lambda x:x['train_out'])
    return dict(target_env=fold,domain=['CALTECH','LABELME','PASCAL','SUN'][fold],
                source_val=best['train_out'],iid=best['test_in'],test_in=best['test_in'],
                test_out=best['test_out'],best_step=best['step'],path=str(dest))


def run_fold(params,fold,stage,trial):
    name=case_id(params);parent=ROOT/name;dest=parent/f'env{fold}';result=dest/'result.json'
    if result.exists():
        data=validate(dest,params,fold)
        assert json.loads(result.read_text())==data
        return data
    # Preserve interrupted attempts; no stateful model resume without model weights.
    if dest.exists():dest.rename(parent/f'env{fold}.interrupted-{time.time_ns()}')
    dest.mkdir(parents=True)
    assert subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()==PLAN['commit']
    for file,digest in PLAN['source_sha256'].items():
        assert hashlib.sha256((CODE/file).read_bytes()).hexdigest()==digest,file
    uuid=gate()
    cmd=[PY,'-B','-u',str(ROOT/'observe.py'),str(dest),f'VLCS_{name}_trial1_fold{fold}',str(parent/'config.json'),
         '--dataset','VLCS','--algorithm','CIPTDCCL','--data_dir','/home/hooasia/lgg/data/repro_dccl_data',
         '--cipt_clip_path','/home/hooasia/.cache/clip/ViT-B-16.pt','--test_envs',str(fold),
         '--trial_seed','1','--hparams_seed','0','--source_sampling','domain_balanced','--steps','5001',
         '--checkpoint_freq','300','--batch_size','32','--num_workers','4','--eval_num_workers','0',
         '--holdout_fraction','0.2','--deterministic','--source_only_selection','--evalmode','all',
         '--aug','0.0','--model_save','0','--cipt_cache_eval_visual','--output_root',str(dest/'raw')]
    save(dest/'command.json',cmd)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',PYTHONPATH=str(CODE),
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    start=time.time()
    with (dest/'console.log').open('x') as log,(dest/'resources.jsonl').open('w',buffering=1) as monitor:
        child=subprocess.Popen(cmd,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(ROOT/'status.json',dict(state='RUNNING',stage=stage,trial=trial,case=name,fold=fold,
             pid=child.pid,gpu=0,command=cmd))
        while child.poll() is None:
            _,free,ram=capacity();monitor.write(json.dumps(dict(time=time.time(),free_gpu_bytes=free,ram_available_bytes=ram))+'\n')
            time.sleep(5)
        save(dest/'runtime.json',dict(exit_code=child.returncode,seconds=time.time()-start))
        if child.returncode:raise RuntimeError(f'{name}/env{fold} failed: {dest}/console.log')
    out=validate(dest,params,fold);save(result,out);return out


def aggregate(folds):
    return {k:statistics.mean(x[k] for x in folds) for k in ['source_val','iid','test_in','test_out']}


def csv_write(path,rows):
    if not rows:return
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(path)


def ranking(folds):
    rows=[]
    for name,p in PLAN['params'].items():
        paths=[ROOT/name/f'env{e}/result.json' for e in folds]
        if all(f.exists() for f in paths):
            results=[json.loads(f.read_text()) for f in paths]
            rows.append(dict(config_id=name,**p,**aggregate(results)))
    return sorted(rows,key=lambda r:(-r['source_val'],r['config_id']))


def summarize():
    one=ranking([1,3]);two=ranking([0,1,2,3])
    csv_write(ROOT/'stage1_ranking.csv',one);csv_write(ROOT/'stage2_ranking.csv',two)
    save(ROOT/'rankings.json',dict(selection_metric='source_val',stage1=one,stage2=two))
    rows=[]
    for name,p in PLAN['params'].items():
        for fold in range(4):
            f=ROOT/name/f'env{fold}/result.json'
            if f.exists():rows.append(dict(config_id=name,**p,**json.loads(f.read_text())))
    csv_write(ROOT/'folds_summary.csv',rows)


def sync():
    """Independent Git index/worktree; consistent SQLite snapshots; no live DB merge."""
    try:
        work=ROOT/'.publication';work.mkdir(exist_ok=True)
        dest=work/'lgg'/ROOT.name;dest.mkdir(parents=True,exist_ok=True)
        for src in ROOT.rglob('*'):
            if not src.is_file() or '.publication' in src.parts or src.suffix in {'.sqlite3','.db'}:continue
            if src.name.endswith(('-wal','-shm')) or src.name in {'execution.lock','controller.log','sync.log'}:continue
            if '.interrupted-' in str(src):continue
            if src.suffix not in {'.json','.jsonl','.csv','.log','.txt','.py','.md'}:continue
            target=dest/src.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
        for db in ROOT.glob('*.sqlite3'):
            target=dest/db.name
            with sqlite3.connect(str(db)) as src,sqlite3.connect(str(target)) as dst:src.backup(dst)
        def git(*args):
            return subprocess.check_output(['git','-c','core.hooksPath=/dev/null','-C',str(work),*args],
               stderr=subprocess.STDOUT,env=dict(os.environ,GIT_TERMINAL_PROMPT='0'),timeout=120)
        if not (work/'.git').exists():
            git('init','-b',BRANCH);git('remote','add','origin',REMOTE)
            existing=git('ls-remote','origin',f'refs/heads/{BRANCH}')
            if existing:raise RuntimeError('Result branch already exists: refusing to replace remote history')
        git('add','--','lgg')
        if git('diff','--cached','--name-only').strip():
            git('-c','user.name=CIPT automation','-c','user.email=cipt-automation@users.noreply.github.com',
                'commit','-m','Update VLCS two-stage source-validation GridSampler results')
        git('push','origin',f'HEAD:refs/heads/{BRANCH}')
        sha=git('rev-parse','HEAD').decode().strip()
        remote=git('ls-remote','origin',f'refs/heads/{BRANCH}').decode().split()[0]
        assert sha==remote
        save(ROOT/'sync_status.json',dict(state='SYNCED',commit=sha,branch=BRANCH,time=time.time()))
    except Exception as e:
        save(ROOT/'sync_status.json',dict(state='PENDING_RETRY',error=str(e)[-1000:],branch=BRANCH))
        print('SYNC_PENDING',type(e).__name__,flush=True)


def study(name,space,file):
    s=optuna.create_study(study_name=name,storage='sqlite:///'+str(ROOT/file),load_if_exists=True,
          direction='maximize',sampler=optuna.samplers.GridSampler(space,seed=42),pruner=optuna.pruners.NopPruner())
    s.set_user_attr('objective','mean source validation accuracy; target scores report only')
    # Legal recovery leaves interrupted trial records intact; folds are reused after validation.
    for t in s.get_trials(deepcopy=False,states=(TrialState.RUNNING,)):
        s.tell(t.number,state=TrialState.FAIL)
    done=[t.params for t in s.get_trials(states=(TrialState.COMPLETE,))]
    waiting=[t.user_attrs.get('fixed_params') for t in s.get_trials(states=(TrialState.WAITING,))]
    for t in s.get_trials(states=(TrialState.FAIL,)):
        if t.params and t.params not in done and t.params not in waiting:
            s.enqueue_trial(t.params);waiting.append(t.params)
    return s


def main():
    with (ROOT/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s1=study('VLCS_LR_Prompt_RD_Stage1',SPACE,'stage1.sqlite3')
        def objective1(t):
            p={k:t.suggest_categorical(k,v) for k,v in SPACE.items()}
            folds=[run_fold(p,e,1,t.number) for e in [1,3]]
            summary=aggregate(folds)
            t.set_user_attr('config_id',case_id(p));t.set_user_attr('folds',folds)
            t.set_user_attr('metrics',summary)
            return summary['source_val']
        def callback(s,t):summarize();sync()
        if len({t.user_attrs.get('config_id') for t in s1.trials if t.state==TrialState.COMPLETE})<18:
            s1.optimize(objective1,n_trials=18-len([t for t in s1.trials if t.state==TrialState.COMPLETE]),callbacks=[callback],gc_after_trial=True)
        ranked=ranking([1,3]);assert len(ranked)==18
        chosen=ranked[:3];save(ROOT/'stage2_selection.json',dict(metric='mean_source_val_only',selected=chosen))
        ids=[x['config_id'] for x in chosen]
        s2=study('VLCS_LR_Prompt_RD_Stage2',{'config_id':ids},'stage2.sqlite3')
        def objective2(t):
            name=t.suggest_categorical('config_id',ids);p=PLAN['params'][name]
            # Stage1 folds are read and validated, never trained in this stage.
            folds=[validate(ROOT/name/f'env{e}',p,e) for e in [1,3]]
            folds += [run_fold(p,e,2,t.number) for e in [0,2]]
            summary=aggregate(folds)
            t.set_user_attr('full_params',p);t.set_user_attr('reused_stage1_envs',[1,3])
            t.set_user_attr('folds',folds);t.set_user_attr('metrics',summary)
            return summary['source_val']
        s2.optimize(objective2,n_trials=3-len([t for t in s2.trials if t.state==TrialState.COMPLETE]),callbacks=[callback],gc_after_trial=True)
        summarize();assert len(ranking([0,1,2,3]))==3
        save(ROOT/'status.json',dict(state='COMPLETE',stage1_combinations=18,stage2_combinations=3,total_target_trainings=42))
        sync()


if __name__=='__main__':
    try:main()
    except Exception as e:
        save(ROOT/'status.json',dict(state='FAILED',error=repr(e)));raise
