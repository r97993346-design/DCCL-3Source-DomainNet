import fcntl
import json
import os
import math
import subprocess
import time
import sys
from pathlib import Path

sys.argv[1:2] = ['TerraIncognita']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'terra_causal_search'))
import core

p, runner = core.p, core.runner
NAME='terra_low_weight_causal_search_20261202'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
DATASETS=('TerraIncognita',)
METRICS=('source_val','iid','test_in','test_out')
WEIGHTS={f'B{i}':('TerraIncognita',s,cov) for i,(s,cov) in
         enumerate(((0.,0.),(.1,1.),(.25,1.),(.75,1.),(1.,1.),(.5,0.),(.5,.1),(.5,.5)))}
CASES={case:(ds,dict(cipt_s_uniform_weight=s,cipt_condcov_weight=cov,
          cipt_env_constraint='none',cipt_env_loss_weight=0.,
          cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,
          cipt_contrastive_weight=0.,cipt_use_ind=False,ind_grad_steps=p.EVAL_STEPS)) for case,(ds,s,cov) in WEIGHTS.items()}
core.ROOT=runner.OUTPUT=ROOT

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=1,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def folder_for(case,ds):
    return ROOT/ds/'trials'/case

def prepare():
    baseline=p.read_json(SOURCE/'PACS/config.json')
    protocol=p.read_json(SOURCE/'PACS/protocol.json')
    schedule=dict(protocol['fixed_args'],steps=5001,checkpoint_freq=300,num_workers=4)
    assert schedule==p.FIXED_ARGS
    assert protocol['checkpoint_selection']=='earliest_max_source_val' and protocol['eval_cache']
    assert all(baseline[k]==v for k,v in dict(lr=2e-5,cipt_lr_schedule='cosine',cipt_lr_min=0.,
        cipt_prompt_length=4,cipt_prompt_init='a photo of a',cipt_clip_teacher_mix=.25,
        cipt_contrastive_temperature=.07,optimizer='adam',weight_decay=0.,batch_size=32,
        cipt_use_de=True,cipt_env_inference='e_only',ind_mode='condcov',cipt_e_cls_weight=1.,swad=None).items())
    assert p.CLIP.is_file()
    terra=p.DATA/'terra_incognita_fixed'
    assert all((terra/domain).is_dir() for domain in p.DATASETS['TerraIncognita'][0])
    history=p.read_json(SOURCE/'historical_terra_protocol.json')
    assert history['fixed_args']!=schedule
    p.write_json(ROOT/'history_audit.json',dict(exact_completed_match=False,
        archived_fixed_args=history['fixed_args'],requested_fixed_args=schedule,
        reuse='complete exact-protocol result only; no match located in existing Terra archives'))
    for case,(ds,overrides) in CASES.items():
        folder=folder_for(case,ds)
        folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(baseline,**overrides)
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():assert {k for k in cfg if p.read_json(path).get(k)!=cfg[k]} <= {'ind_grad_steps'}
        p.write_json(path,cfg)
    seeds=[p.seed_for('TerraIncognita',i) for i in range(4)]
    p.write_json(ROOT/'protocol.json',dict(gpu=1,order=list(CASES),cases=CASES,
        active_losses=['e_cls','s_uniform','condcov'],eval_cache=True,selection='earliest_max_source_val',
        fixed_args=schedule,fold_seeds=seeds,gradient_steps=p.EVAL_STEPS,gradient_space='E and S feature tensors',
        gradient_share_definition='each weighted L2 norm divided by sum of component weighted L2 norms',
        minimum_available_ram_bytes=10_000_000_000,historical_matches=0))
    return {'TerraIncognita':(baseline,dict(fixed_args=schedule),None)}

def report(bases):
    rows=[]
    folds=[]
    reference=p.read_json(ROOT.parent/'terra_causal_weight_search_20261201/TerraIncognita/trials/T0/result.json')
    for historical in range(6):
        folder=ROOT.parent/'terra_causal_weight_search_20261201/TerraIncognita/trials'/f'T{historical}'
        result=p.read_json(folder/'result.json')
        cfg=p.read_json(folder/'config.json')
        rows.append(dict(case=f'T{historical}',s_weight=cfg['cipt_s_uniform_weight'],condcov_weight=cfg['cipt_condcov_weight'],
                    **{k:result[k] for k in METRICS},**{k+'_delta_pp_vs_T0':100*(result[k]-reference[k]) for k in METRICS}))
        for f in result['folds']:
            folds.append(dict(case=f'T{historical}',domain=f['domain'],seed=f['seed'],checkpoint=f['selected_step'],**{k:f[k] for k in METRICS}))
    for case,(dataset,_) in CASES.items():
        path=folder_for(case,dataset)/'result.json'
        if not path.exists():continue
        result=p.read_json(path)
        if case=='T0':reference=result
        rows.append(dict(case=case,s_weight=WEIGHTS[case][1],condcov_weight=WEIGHTS[case][2],
            **{k:result[k] for k in METRICS},
            **{k+'_delta_pp_vs_T0':100*(result[k]-reference[k]) if reference else None for k in METRICS}))
        for f in result['folds']:
            folds.append(dict(case=case,domain=f['domain'],seed=f['seed'],checkpoint=f['selected_step'],
                              **{k:f[k] for k in METRICS}))
    diagnostic_files=list(ROOT.glob('TerraIncognita/trials/*/env*/attempt_*/gradient_diagnostics.jsonl'))
    summary={}
    for diagnostic in diagnostic_files:
        records=p.read_rows(diagnostic)
        entry=dict(records=len(records),first_step=records[0]['step'] if records else None,last_step=records[-1]['step'] if records else None,cosines={},ratios={})
        for group in ('E','S','E_path_parameters','trainable_parameters'):
            entry['cosines'][group]={}
            for pair in (records[0]['cosines'].get(group,{}) if records else {}):
                valid=[x['cosines'][group][pair] for x in records if x['cosines'][group][pair] is not None]
                entry['cosines'][group][pair]=dict(mean=sum(valid)/len(valid) if valid else None,conflict_rate=sum(x<0 for x in valid)/len(valid) if valid else None,valid_records=len(valid))
            entry['ratios'][group]={}
            for key in ('S_over_E','CondCov_over_E'):
                valid=[x.get('ratios',{}).get(group,{}).get(key) for x in records if x.get('ratios',{}).get(group,{}).get(key) is not None]
                entry['ratios'][group][key]=sum(valid)/len(valid) if valid else None
        summary[str(diagnostic.relative_to(ROOT))]=entry
    p.write_json(ROOT/'gradient_summary.json',summary)
    p.write_text(ROOT/'final_analysis.md','# Terra low-weight causal search\n\nSource Val selects checkpoints and configurations. IID and Test Out are reporting metrics.\n\n'+
        'T0-T5 use 5000 updates and Check100; B0-B7 use 5001 updates and Check300. These protocols differ. Check300 high-weight experiments are archived separately.\n\n'+
        'Completed low-weight cases: '+str(sum((folder_for(c,d)/'result.json').exists() for c,(d,_) in CASES.items()))+'/8.\n')
    complete=[row for row in rows if row['case'].startswith('B')]
    text='# Terra low-weight causal search\n\n5001 Adam updates, Check300, source-validation checkpoint selection.\n\n'
    text+='|Case|S|CondCov|Source Val %|IID %|Test Out %|\n|---|---:|---:|---:|---:|---:|\n'
    for row in rows:
        text+=f"|{row['case']}|{row['s_weight']}|{row['condcov_weight']}|{100*row['source_val']:.4f}|{100*row['iid']:.4f}|{100*row['test_out']:.4f}|\n"
    if complete:
        best=max(complete,key=lambda row:row['source_val'])
        text+='\nHighest source-validation configuration among completed B cases: '+best['case']+'.\n'
    text+='\nCompleted B configurations: '+str(len(complete))+'/8. T0-T5 have a different 5000/Check100 protocol, so comparisons are descriptive. T6-T9 remain in their separate archive. Gradient means and conflict rates are in gradient_summary.json. Single trial seed results are descriptive.\n'
    p.write_text(ROOT/'final_analysis.md',text)
    p.write_csv(ROOT/'comparison.csv',rows,['case','s_weight','condcov_weight',*METRICS,*[k+'_delta_pp_vs_T0' for k in METRICS]])
    p.write_csv(ROOT/'folds_comparison.csv',folds,['case','domain','seed','checkpoint',*METRICS])

def wait_for_gpu1(gpu):
    while runner.available_ram_kib()*1024<=10_000_000_000:
        status('waiting_for_ram',available_ram_bytes=runner.available_ram_kib()*1024)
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
        condcov_e=raw['ind_grad_e_selected_weighted_norm'],condcov_s=raw['ind_grad_s_selected_weighted_norm'])

def run():
    with (ROOT/'ablation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'stop.request').exists():raise SystemExit('User stop marker present')
        bases=prepare()
        report(bases)
        gpu=runner.gpu_uuids()[1]
        wait_for_gpu1(gpu)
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
                    for term in ('rd','contrastive','mcc'):
                        if params[term+'_weight']==0:
                            for field in ('loss_'+term,'weight_'+term,'weighted_'+term):
                                core.expect(f'{case}/{fold}/{row["step"]} {field}',row.get(field),0.)
                terms=('e_cls','s_uniform','condcov','rd','contrastive','mcc')
                breakdown=[]
                for row in p.read_rows(Path(result['log'])):
                    total=row['loss_total']
                    breakdown.append(dict(step=row['step'],total_loss=total,gradients=gradient_breakdown(row,cfg),terms={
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
        status('stopped',completed_cases=list(CASES),completed_folds=32)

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
