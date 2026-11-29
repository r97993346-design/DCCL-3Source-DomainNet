import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.argv[1:2] = ['PACS']
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'final_motpe'))
import core

p, runner = core.p, core.runner
OLD = core.ROOT
NAME = 'pacs_trial7_rd_cl_ablation_20261129'
ROOT = OLD.parents[1] / NAME
BASELINE = OLD / 'PACS/trials/trial_007'
SOURCE_COMMIT = '5ca97abf3fc89bce0d24db493007e9cc2281a38b'
METRICS = ('source_val','iid','test_in','test_out')
CASES = {
    'A1': {'cipt_use_contrastive': False, 'cipt_causal_contrastive_weight': 0., 'cipt_contrastive_weight': 0.},
    'A2': {'cipt_env_loss_weight': 0.},
    'A3': {'cipt_env_loss_weight': 0., 'cipt_use_contrastive': False,
           'cipt_causal_contrastive_weight': 0., 'cipt_contrastive_weight': 0.},
}
original_hp = core.hp

def write_status(state, **fields):
    p.write_json(ROOT/'status.json', dict(state=state,gpu=1,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    base = p.read_json(BASELINE/'config.json')
    baseline = p.read_json(BASELINE/'result.json')
    assert len(baseline['folds']) == 4
    assert all(f['code_commit'] == SOURCE_COMMIT for f in baseline['folds'])
    params = dict(s_weight=2.,condcov_weight=2.,rd_weight=3.,contrastive_weight=.025)
    assert original_hp(params) == base
    for fold in baseline['folds']:
        attempt = Path(fold['log']).parents[3]
        audited = core.read_attempt(attempt,'PACS',fold['fold'],params)
        assert all(audited[k] == fold[k] for k in (*METRICS,'selected_step'))
    configs = {}
    for number,(case, overrides) in enumerate(CASES.items(),1):
        cfg = dict(base, **overrides)
        configs[case] = cfg
        folder = ROOT/'PACS/trials'/case
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'config.json'
        if path.exists():
            assert p.read_json(path) == cfg
        p.write_json(path,cfg)
        assert {k for k in cfg if cfg[k] != base[k]} == set(overrides)
    p.write_json(ROOT/'baseline_config.json',base)
    p.write_json(ROOT/'baseline_result.json',baseline)
    p.write_json(ROOT/'protocol.json',dict(baseline_trial=7,baseline_commit=SOURCE_COMMIT,
        fixed_args=p.FIXED_ARGS, gpu=1, order=list(CASES), overrides=CASES,
        fold_seeds=[p.seed_for('PACS',i) for i in range(4)],lr_policy=p.LR_POLICY,
        evaluation_cache=True,selection='earliest_max_source_val',stop_after_all_folds=True))
    return configs,baseline

def report(baseline):
    rows=[]; fold_rows=[]
    for name,result in [('Trial 7', baseline),*((case,p.read_json(path)) for case in CASES
          if (path:=ROOT/'PACS/trials'/case/'result.json').exists())]:
        rows.append(dict(case=name,**{k:result[k] for k in METRICS},
                         **{k+'_delta_pp':100*(result[k]-baseline[k]) for k in METRICS}))
        for f in result['folds']:
            original=baseline['folds'][f['fold']]
            fold_rows.append(dict(case=name,domain=f['domain'],selected_step=f['selected_step'],
                **{k:f[k] for k in METRICS},**{k+'_delta_pp':100*(f[k]-original[k]) for k in METRICS}))
    p.write_csv(ROOT/'comparison.csv',rows,['case',*METRICS,*[k+'_delta_pp' for k in METRICS]])
    p.write_csv(ROOT/'folds_comparison.csv',fold_rows,
                ['case','domain','selected_step',*METRICS,*[k+'_delta_pp' for k in METRICS]])

def wait_for_gpu(lock):
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            old = p.read_json(OLD/'status.json')
            write_status('waiting_for_motpe_trial_boundary',motpe_trial=old.get('trial'),
                         motpe_domain=old.get('domain'),motpe_controller=old.get('controller_pid'))
            time.sleep(15)
            continue
        gpu = runner.gpu_uuids()[1]
        line = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
        pids=[int(x.strip()) for x in line.splitlines() if x.strip().isdigit()]
        if not pids:
            return gpu
        write_status('waiting_for_gpu1_jobs',gpu_processes=pids)
        time.sleep(15)

def launch():
    cfgs, baseline=prepare()
    report(baseline)
    with (ROOT/'ablation.lock').open('a') as local, (OLD/'controller.lock').open('a') as motpe:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu=wait_for_gpu(motpe)
        runner.OUTPUT=ROOT
        for number,(case,cfg) in enumerate(cfgs.items(),1):
            folder=ROOT/'PACS/trials'/case
            params=dict(s_weight=cfg['cipt_s_uniform_weight'],condcov_weight=cfg['cipt_condcov_weight'],
                        rd_weight=cfg['cipt_env_loss_weight'],contrastive_weight=cfg['cipt_contrastive_weight'])
            core.hp=lambda ignored:cfg
            folds=[]
            for fold in range(4):
                parent=folder/f'env{fold}'
                parent.mkdir(exist_ok=True)
                attempts=sorted(parent.glob('attempt_*'))
                done=[a for a in attempts if (a/'exit_code').exists() and (a/'exit_code').read_text().strip()=='0']
                if done:
                    attempt=done[-1]
                else:
                    attempt=parent/f'attempt_{len(attempts)+1:03d}'
                    write_status('running',case=case,fold=fold,domain=p.DATASETS['PACS'][0][fold])
                    runner.start_attempt(attempt,'PACS',fold,number,folder/'config.json',1,
                                         runner.environment_for(gpu),local.fileno())
                result=core.read_attempt(attempt,'PACS',fold,params)
                for row in p.read_rows(Path(result['log'])):
                    for term in ('rd','contrastive'):
                        if params[term+'_weight']==0:
                            for field in ('loss_'+term,'weight_'+term,'weighted_'+term):
                                core.expect(f'{case}/{fold}/{row["step"]} {field}',row.get(field),0.)
                p.write_json(folder/f'fold_{fold}.json',result)
                folds.append(result)
                write_status('fold_complete',case=case,fold=fold,selected_step=result['selected_step'])
            p.write_json(folder/'result.json',p.summarize(folds))
            report(baseline)
            write_status('case_complete',case=case)
        write_status('stopped',completed_folds=12,completed_cases=list(CASES))

def sync_results():
    import sync
    sync.ROOT=ROOT
    sync.NAME=NAME
    sync.BRANCH='results/'+NAME
    sync.WORK=ROOT/'.github-sync'
    sync.TOP.update({'baseline_config.json','baseline_result.json','comparison.csv','folds_comparison.csv'})
    sync.main()

if __name__ == '__main__':
    mode=sys.argv[2] if len(sys.argv)>2 else 'run'
    if mode=='prepare':
        cfg,baseline=prepare()
        report(baseline)
        write_status('prepared',case_order=list(CASES))
    elif mode=='sync':
        sync_results()
    else:
        try:
            launch()
        except Exception as exc:
            write_status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
