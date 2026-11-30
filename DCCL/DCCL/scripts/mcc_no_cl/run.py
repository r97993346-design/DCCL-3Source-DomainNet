import fcntl
import os
import sys
from pathlib import Path

sys.argv[1:2] = ['PACS']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mcc_no_cl'))
import core

p, runner = core.p, core.runner
NAME='pacs_mcc_weight_search_20261130'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
DATASETS=('PACS',)
METRICS=('source_val','iid','test_in','test_out')
BASELINE={'PACS':('MCC=3',)}
CASES={'M10':('PACS',{'cipt_env_loss_weight':10.}),
       'M20':('PACS',{'cipt_env_loss_weight':20.})}
core.ROOT=runner.OUTPUT=ROOT

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=1,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def folder_for(case,ds):
    return ROOT/ds/'trials'/case

def prepare():
    source=SOURCE/'PACS'
    baseline=p.read_json(source/'config.json')
    result=p.read_json(source/'result.json')
    previous_protocol=p.read_json(source/'protocol.json')
    assert [f['fold'] for f in result['folds']]==list(range(4))
    seeds=[p.seed_for('PACS',f) for f in range(4)]
    assert [f['seed'] for f in result['folds']]==previous_protocol['source_refs']['PACS']['fold_seeds']==seeds
    expected=dict(cipt_env_constraint='mcc',cipt_env_loss_weight=3.,cipt_use_contrastive=False,
        cipt_causal_contrastive_weight=0.,cipt_contrastive_weight=0.,cipt_e_cls_weight=1.,
        cipt_s_uniform_weight=2.,cipt_condcov_weight=2.,cipt_env_selection='all',cipt_env_topk=80,
        cipt_lr_schedule='cosine',lr=2e-5,cipt_lr_min=0.,optimizer='adam',weight_decay=0.,
        cipt_prompt_length=4,batch_size=32,swad=None,cipt_env_inference='e_only')
    assert all(baseline[k]==v for k,v in expected.items())
    first=p.read_rows(Path(result['folds'][0]['log']))[0]['args']
    fixed={k:first[k] for k in p.FIXED_ARGS}
    assert fixed==dict(p.FIXED_ARGS,num_workers=4)
    assert first['cipt_cache_eval_visual'] and previous_protocol['selection']=='earliest_max_source_val'
    p.PROTOCOL_ARGS.update(fixed)
    original_hp=core.hp
    core.hp=lambda ignored:baseline
    params=dict(s_weight=2.,condcov_weight=2.,rd_weight=0.,contrastive_weight=0.,mcc_weight=3.)
    try:
        for fold in result['folds']:
            checked=core.read_attempt(Path(fold['log']).parents[3],'PACS',fold['fold'],params)
            assert all(checked[k]==fold[k] for k in (*METRICS,'selected_step'))
    finally:
        core.hp=original_hp
    for case,(ds,overrides) in CASES.items():
        folder=folder_for(case,ds)
        folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(baseline,**overrides)
        assert {k for k in cfg if cfg[k]!=baseline[k]}=={'cipt_env_loss_weight'}
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    protocol=dict(previous_protocol,fixed_args=fixed,gpu=1,order=list(CASES),cases=CASES,
        source_experiment='mcc_no_cl_ablation_20261130',fold_seeds=seeds,fresh_model_per_fold=True)
    p.write_json(ROOT/'protocol.json',protocol)
    return {'PACS':(baseline,protocol,result)}

def report(bases):
    rows=[]
    folds=[]
    for ds in DATASETS:
        baseline=bases[ds][2]
        relevant=[(BASELINE[ds][0],baseline)]
        for name,(dataset,_) in CASES.items():
            result=folder_for(name,dataset)/'result.json'
            if ds==dataset and result.exists():
                relevant.append((name,p.read_json(result)))
        for label,result in relevant:
            rows.append(dict(dataset=ds,case=label,**{k:result[k] for k in METRICS},
                             **{k+'_delta_pp':100*(result[k]-baseline[k]) for k in METRICS}))
            for f in result['folds']:
                original=baseline['folds'][f['fold']]
                folds.append(dict(dataset=ds,case=label,domain=f['domain'],seed=f['seed'],step=f['selected_step'],
                    **{k:f[k] for k in METRICS},**{k+'_delta_pp':100*(f[k]-original[k]) for k in METRICS}))
    fields=[*METRICS,*[k+'_delta_pp' for k in METRICS]]
    p.write_csv(ROOT/'comparison.csv',rows,['dataset','case',*fields])
    p.write_csv(ROOT/'folds_comparison.csv',folds,['dataset','case','domain','seed','step',*fields])

def run():
    with (ROOT/'ablation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bases=prepare()
        report(bases)
        gpu=runner.gpu_uuids()[1]
        for number,(case,(ds,_)) in enumerate(CASES.items(),1):
            base_protocol=bases[ds][1]
            p.FIXED_ARGS.update(base_protocol['fixed_args'],num_workers=4)
            p.PROTOCOL_ARGS.update(p.FIXED_ARGS)
            folder=folder_for(case,ds)
            cfg=p.read_json(folder/'config.json')
            core.hp=lambda unused:cfg
            params=dict(s_weight=cfg['cipt_s_uniform_weight'],condcov_weight=cfg['cipt_condcov_weight'],
                        rd_weight=0.,mcc_weight=cfg['cipt_env_loss_weight'],contrastive_weight=cfg['cipt_contrastive_weight'])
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
                    status('running',case=case,dataset=ds,fold=fold,domain=p.DATASETS[ds][0][fold])
                    runner.start_attempt(attempt,ds,fold,number,folder/'config.json',1,
                                         runner.environment_for(gpu),lock.fileno())
                result=core.read_attempt(attempt,ds,fold,params)
                for row in p.read_rows(Path(result['log'])):
                    for term in ('rd','contrastive'):
                        if params[term+'_weight']==0:
                            for field in ('loss_'+term,'weight_'+term,'weighted_'+term):
                                core.expect(f'{case}/{fold}/{row["step"]} {field}',row.get(field),0.)
                p.write_json(folder/f'fold_{fold}.json',result)
                folds.append(result)
                status('fold_complete',case=case,dataset=ds,fold=fold,selected_step=result['selected_step'])
            p.write_json(folder/'result.json',p.summarize(folds))
            report(bases)
            status('case_complete',case=case,dataset=ds)
        status('stopped',completed_cases=list(CASES),completed_folds=8)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='prepare':
        report(prepare())
        status('prepared',order=list(CASES))
    else:
        try:
            run()
        except Exception as exc:
            status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
