import fcntl
import json
import os
import math
import time
import sys
from pathlib import Path

sys.argv[1:2] = ['TerraIncognita']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'terra_high_weight_search'))
import core
from officehome_gate import check as check_officehome

p, runner = core.p, core.runner
NAME='terra_high_weight_joint_search_20261201'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'/'TerraIncognita'
ORIGINAL=ROOT.parent/'terra_causal_weight_search_20261201'
GPU=0
DATASETS=('TerraIncognita',)
METRICS=('source_val','iid','test_in','test_out')
WEIGHTS={f'T{i}':('TerraIncognita',s,cov) for i,(s,cov) in
         enumerate(((.5,20.),(5.,5.),(5.,10.),(5.,20.)),6)}
CASES={case:(ds,dict(cipt_s_uniform_weight=s,cipt_condcov_weight=cov,ind_grad_steps=p.EVAL_STEPS))
       for case,(ds,s,cov) in WEIGHTS.items()}
core.ROOT=p.OUTPUT=runner.OUTPUT=ROOT
runner.GPU_FOR_DATASET={DATASETS[0]:GPU}
runner.ACTIVE_GPU={GPU:0}

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=GPU,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def folder_for(case,ds):
    return ROOT/ds/'trials'/case

def prepare():
    baseline=p.read_json(SOURCE/'config.json')
    protocol=p.read_json(SOURCE/'protocol.json')
    seeds=[p.seed_for(DATASETS[0],i) for i in range(4)]
    assert dict(protocol['fixed_args'],steps=5001,checkpoint_freq=300)==p.FIXED_ARGS
    assert protocol['fold_seeds']==seeds
    assert protocol['gradient_steps']==baseline['ind_grad_steps']
    assert p.EVAL_STEPS==[*range(0,5001,300),5000] and len(p.EVAL_STEPS)==18
    assert protocol['selection']=='earliest_max_source_val' and protocol['eval_cache']
    assert all(baseline[k]==v for k,v in dict(
        cipt_e_cls_weight=1.,cipt_env_constraint='none',cipt_env_loss_weight=0.,
        cipt_use_contrastive=False,cipt_contrastive_weight=0.,cipt_causal_contrastive_weight=0.,
        cipt_use_ind=False,cipt_use_tda=False,swad=None,cipt_clip_backbone='ViT-B/16',
        cipt_env_inference='e_only',cipt_template_mode='b5b').items())
    assert p.CLIP.is_file()
    assert all((p.DATA/'terra_incognita_fixed'/domain).is_dir()
               for domain in p.DATASETS[DATASETS[0]][0])
    for case,(ds,overrides) in CASES.items():
        folder=folder_for(case,ds)
        folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(baseline,**overrides)
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():
            existing=p.read_json(path)
            assert dict(existing,ind_grad_steps=p.EVAL_STEPS)==cfg
        p.write_json(path,cfg)
    updated=dict(protocol,gpu=GPU,order=list(CASES),cases=CASES,
                 original_protocol_commit=(SOURCE/'source_commit.txt').read_text().strip(),
                 dependency='GPU0 OfficeHome S0.5 CC7 and S0.5 CC10, four folds each, controller and training exited',
                 original_terra_output=str(ORIGINAL),
                 approved_config_changes=['cipt_s_uniform_weight','cipt_condcov_weight','ind_grad_steps'],
                 differences=['GPU1 to GPU0', 'S and CondCov weights', 'OfficeHome completion gate', '5001 updates, check300, diagnostics300'],
                 diagnostic_last_step=5000,fixed_args=dict(p.FIXED_ARGS),
                 gradient_steps=p.EVAL_STEPS,evaluation_steps=p.EVAL_STEPS,evaluations_per_fold=18,
                 scheduler=dict(initial_lr=2e-5,eta_min=0,total_updates=5001),
                 historical_control_note='Auxiliary reselection from 5000-update/check100 history. Final old step4999 substituted for unavailable step5000. Cosine horizon differs.')
    p.write_json(ROOT/'protocol.json',updated)
    return baseline


def report():
    rows=[]
    folds=[]
    dataset=DATASETS[0]
    reference=p.read_json(ROOT/'historical_check300/T0/result.json')
    for i in range(10):
        case=f'T{i}'
        trial_root=(ORIGINAL if i<6 else ROOT)/dataset/'trials'/case
        path=(ROOT/'historical_check300'/case/'result.json') if i<6 else trial_root/'result.json'
        if not path.is_file():
            continue
        result=p.read_json(path)
        if len(result['folds'])!=4:
            continue
        cfg=p.read_json(trial_root/'config.json')
        rows.append(dict(case=case,s_weight=cfg['cipt_s_uniform_weight'],
            condcov_weight=cfg['cipt_condcov_weight'],
            auxiliary_historical_control=i<6,actual_updates=5000 if i<6 else 5001,
            cosine_t_max=5000 if i<6 else 5001,selection_check=300,
            final_available_step=4999 if i<6 else 5000,
            **{k:result[k] for k in METRICS},
            **{k+'_delta_pp_vs_T0':100*(result[k]-reference[k]) if reference else None for k in METRICS}))
        for f in result['folds']:
            folds.append(dict(case=case,domain=f['domain'],seed=f['seed'],checkpoint=f['selected_step'],
                              auxiliary_historical_control=i<6,actual_updates=5000 if i<6 else 5001,
                              **{k:f[k] for k in METRICS}))
    p.write_csv(ROOT/'comparison.csv',rows,['case','s_weight','condcov_weight','auxiliary_historical_control','actual_updates','cosine_t_max','selection_check','final_available_step',*METRICS,*[k+'_delta_pp_vs_T0' for k in METRICS]])
    p.write_csv(ROOT/'folds_comparison.csv',folds,['case','domain','seed','checkpoint','auxiliary_historical_control','actual_updates',*METRICS])
    return len(rows)


def wait_for_officehome():
    previous=None
    while True:
        dependency,observed=check_officehome(ROOT.parent)
        available=runner.available_ram_kib()*1024
        if dependency and available>10_000_000_000:
            p.write_json(ROOT/'startup_gate.json',dict(gpu=GPU,officehome=dependency,
                                                       available_ram_bytes=available))
            return
        state=(dependency,observed,available>10_000_000_000)
        if state!=previous:
            status('waiting_for_officehome_or_ram',officehome_dependency=dependency,
                   officehome_candidates=observed,available_ram_bytes=available)
            previous=state
        time.sleep(15)


def gradient_breakdown(row,cfg):
    raw=row.get('ind_grad_by_step',{}).get(str(row['step']))
    if raw is None: raise ValueError(f"missing gradient diagnostic at step {row['step']}")
    values=dict(e_cls=raw['ind_grad_e_cls_norm']*cfg['cipt_e_cls_weight'],
        s_uniform=raw['ind_grad_s_uniform_norm']*cfg['cipt_s_uniform_weight'],
        condcov=math.hypot(raw['ind_grad_e_selected_weighted_norm'],raw['ind_grad_s_selected_weighted_norm']))
    assert all(math.isfinite(x) and x>=0 for x in values.values())
    total=sum(values.values())
    return dict(weighted_norms=values,shares={k:v/total if total else 0. for k,v in values.items()},
        norms={
            'e_cls':dict(raw=raw['ind_grad_e_cls_norm'],weighted=values['e_cls']),
            's_uniform':dict(raw=raw['ind_grad_s_uniform_norm'],weighted=values['s_uniform']),
            'condcov_e':dict(raw=raw['ind_grad_e_selected_norm'],weighted=raw['ind_grad_e_selected_weighted_norm']),
            'condcov_s':dict(raw=raw['ind_grad_s_selected_norm'],weighted=raw['ind_grad_s_selected_weighted_norm']),
        }, cosine={'condcov_e_vs_e_cls':raw['ind_grad_e_cls_cosine'],
                   'condcov_s_vs_s_uniform':raw['ind_grad_s_uniform_cosine']})

def run():
    with (ROOT/'ablation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        report()
        wait_for_officehome()
        gpu=runner.gpu_uuids()[GPU]
        for number,(case,(ds,_)) in enumerate(CASES.items(),1):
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
                    runner.start_attempt(attempt,ds,fold,number,folder/'config.json',GPU,
                                         runner.environment_for(gpu),lock.fileno())
                result=core.read_attempt(attempt,ds,fold,params)
                for row in p.read_rows(Path(result['log'])):
                    for term in ('rd','contrastive','mcc'):
                        if params[term+'_weight']==0:
                            for field in ('loss_'+term,'weight_'+term,'weighted_'+term):
                                core.expect(f'{case}/{fold}/{row["step"]} {field}',row.get(field),0.)
                terms=('e_cls','s_uniform','condcov','rd','contrastive','mcc')
                breakdown=[]
                for row in p.read_rows(Path(result['log'])):
                    total=row['loss_total']
                    breakdown.append(dict(step=row['step'],total_loss=total,gradients=gradient_breakdown(row,cfg),
                        features={k:row[k] for k in ('e_feature_batch_var','s_feature_batch_var',
                          'mean_e_norm','mean_s_norm','condcov_valid_classes','condcov_valid_classes_per_batch')},terms={
                        name:dict(raw=row['loss_'+name],weight=row['weight_'+name],weighted=row['weighted_'+name],
                                  share=(row['weighted_'+name]/total if total else 0.)) for name in terms}))
                selected=next(x for x in breakdown if x['step']==result['selected_step'])
                result['loss_breakdown']=selected
                p.write_text(attempt/'loss_breakdown.jsonl',''.join(json.dumps(x)+'\n' for x in breakdown))
                p.write_json(folder/f'fold_{fold}.json',result)
                folds.append(result)
                status('fold_complete',case=case,dataset=ds,fold=fold,selected_step=result['selected_step'])
            p.write_json(folder/'result.json',p.summarize(folds))
            report()
            status('case_complete',case=case,dataset=ds)
        status('stopped',completed_cases=list(CASES),completed_folds=16)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='prepare':
        prepare()
        report()
        status('prepared',order=list(CASES))
    else:
        try:
            run()
        except Exception as exc:
            status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
