import fcntl
import json
import os
import sys
from pathlib import Path

sys.argv[1:2] = ['OfficeHome']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'oh_condcov_search'))
import core

p, runner = core.p, core.runner
NAME='officehome_condcov_extended_search_20261202'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
PRIOR=ROOT.parent/'officehome_condcov_weight_search_20261130'
DATASETS=('OfficeHome',)
METRICS=('source_val','iid','test_in','test_out')
BASELINE={'OfficeHome':('Full Trial 5',)}
WEIGHTS={'OH-CC8':('OfficeHome',.5,8.),'OH-CC15':('OfficeHome',.5,15.),'OH-CC20':('OfficeHome',.5,20.)}
CASES={case:(ds,dict(cipt_s_uniform_weight=s,cipt_condcov_weight=cov,
          cipt_env_constraint='none',cipt_env_loss_weight=0.,
          cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,
          cipt_contrastive_weight=0.)) for case,(ds,s,cov) in WEIGHTS.items()}
core.ROOT=runner.OUTPUT=ROOT

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=0,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def folder_for(case,ds):
    return ROOT/ds/'trials'/case

def prepare():
    bases={}
    expected=dict(cipt_lr_schedule='cosine',lr=2e-5,cipt_lr_min=0.,optimizer='adam',
        weight_decay=0.,cipt_prompt_length=4,cipt_prompt_init='a photo of a',batch_size=32,
        cipt_clip_teacher_mix=.25,cipt_contrastive_temperature=.07,cipt_env_inference='e_only',
        cipt_e_cls_weight=1.,swad=None,ind_mode='condcov',cipt_use_de=True,cipt_clip_backbone='ViT-B/16')
    for ds in DATASETS:
        source=SOURCE/ds
        baseline=p.read_json(source/'config.json')
        protocol=p.read_json(source/'protocol.json')
        result=p.read_json(source/'result.json')
        assert all(baseline[k]==v for k,v in expected.items())
        assert [f['seed'] for f in result['folds']]==protocol['seeds']==[p.seed_for(ds,f) for f in range(4)]
        assert protocol['eval_cache'] and protocol['checkpoint_selection']=='earliest_max_source_val'
        assert dict(protocol['fixed_args'],num_workers=4)==dict(p.FIXED_ARGS,num_workers=4)
        bases[ds]=(baseline,protocol,result)
    for case,(ds,overrides) in CASES.items():
        folder=folder_for(case,ds)
        folder.mkdir(parents=True,exist_ok=True)
        baseline=bases[ds][0]
        cfg=dict(baseline,**overrides)
        control=p.read_json(PRIOR/ds/'trials'/'OH-CC5'/'config.json')
        assert cfg==dict(control,cipt_s_uniform_weight=overrides['cipt_s_uniform_weight'],
                         cipt_condcov_weight=overrides['cipt_condcov_weight'])
        assert not cfg['cipt_use_ind'] and not cfg['cipt_use_tda'] and not cfg['ind_grad_steps']
        assert all(cfg[k]==v for k,v in overrides.items())
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=0,order=list(CASES),cases=CASES,
         active_losses=['e_cls','s_uniform','condcov'], startup_gate='system MemAvailable>10GB only; GPU0 sharing explicitly authorized',evaluation_cache=True,selection='earliest_max_source_val',
         num_workers=4,eval_num_workers=0,minimum_available_ram_bytes=10_000_000_000,
         fixed_args={ds:dict(bases[ds][1]['fixed_args'],num_workers=4) for ds in DATASETS},
         seeds={ds:bases[ds][1]['seeds'] for ds in DATASETS}))
    return bases

def history_info(label):
    if label in CASES:
        return dict(s_weight=.5,condcov_weight=CASES[label][1]['cipt_condcov_weight'],
                    protocol_note='Identical CC7/CC10 protocol; only CondCov changed; extra gradient diagnostics disabled in original')
    if label.startswith('OH-S05-CC'):
        return dict(s_weight=.5,condcov_weight=float(label.split('CC')[-1]),
                    protocol_note='Exact protocol reference; extra gradient diagnostics disabled')
    if label.startswith('OH-CC'):
        return dict(s_weight=2.,condcov_weight=float(label.split('CC')[-1]),
                    protocol_note='Historical S=2 differs from this round S=0.5')
    return dict(s_weight=1.,condcov_weight=5.,protocol_note='Historical Full Trial5: RD=2 and CL=0.05; not a pure CondCov-only control')

def report(bases):
    rows=[]
    folds=[]
    for ds in DATASETS:
        baseline=bases[ds][2]
        relevant=[(BASELINE[ds][0],baseline)]
        history=[(PRIOR,('OH-CC2','OH-CC3','OH-CC5')),
                 (ROOT.parent/'officehome_high_condcov_search_20261202',('OH-S05-CC7','OH-S05-CC10'))]
        for parent,names in history:
            for label in names:
                path=parent/ds/'trials'/label/'result.json'
                if path.is_file():relevant.append((label,p.read_json(path)))
        for name,(dataset,_) in CASES.items():
            result=folder_for(name,dataset)/'result.json'
            if ds==dataset and result.exists():
                relevant.append((name,p.read_json(result)))
        for label,result in relevant:
            info=history_info(label)
            rows.append(dict(dataset=ds,case=label,**info,**{k:result[k] for k in METRICS},
                             **{k+'_delta_pp':100*(result[k]-baseline[k]) for k in METRICS}))
            for f in result['folds']:
                original=baseline['folds'][f['fold']]
                folds.append(dict(dataset=ds,case=label,**info,domain=f['domain'],seed=f['seed'],step=f['selected_step'],
                    **{k:f[k] for k in METRICS},**{k+'_delta_pp':100*(f[k]-original[k]) for k in METRICS}))
    fields=[*METRICS,*[k+'_delta_pp' for k in METRICS]]
    p.write_csv(ROOT/'comparison.csv',rows,['dataset','case','s_weight','condcov_weight','protocol_note',*fields])
    p.write_csv(ROOT/'folds_comparison.csv',folds,['dataset','case','s_weight','condcov_weight','protocol_note','domain','seed','step',*fields])

def run():
    with (ROOT/'ablation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bases=prepare()
        report(bases)
        gpu=runner.gpu_uuids()[0]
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
                    runner.start_attempt(attempt,ds,fold,number,folder/'config.json',0,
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
                    breakdown.append(dict(step=row['step'],total_loss=total,terms={
                        name:dict(raw=row['loss_'+name],weight=row['weight_'+name],weighted=row['weighted_'+name],
                                  share=(row['weighted_'+name]/total if total else 0.)) for name in terms}))
                selected=next(x for x in breakdown if x['step']==result['selected_step'])
                result['loss_breakdown']=selected
                p.write_text(attempt/'loss_breakdown.jsonl',''.join(json.dumps(x)+'\n' for x in breakdown))
                p.write_json(folder/f'fold_{fold}.json',result)
                folds.append(result)
                status('fold_complete',case=case,dataset=ds,fold=fold,selected_step=result['selected_step'])
            p.write_json(folder/'result.json',p.summarize(folds))
            report(bases)
            status('case_complete',case=case,dataset=ds)
        status('stopped',completed_cases=list(CASES),completed_folds=12)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2]=='prepare':
        report(prepare())
        status('prepared',order=list(CASES))
    else:
        try:
            run()
        except BlockingIOError:
            raise SystemExit('OfficeHome controller already holds the queue lock')
        except Exception as exc:
            status('paused_error',error=f'{type(exc).__name__}: {exc}')
            raise
