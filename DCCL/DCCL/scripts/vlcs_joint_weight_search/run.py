import fcntl
import json
import os
import sys
from pathlib import Path

sys.argv[1:2] = ['VLCS']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vlcs_joint_weight_search'))
import core

p, runner = core.p, core.runner
NAME='vlcs_joint_s_condcov_weight_search_20261201'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
DATASETS=('VLCS',)
METRICS=('source_val','iid','test_in','test_out')
HISTORY={'S2_CC2':(2.,2.),'S2_CC3':(2.,3.),'S2_CC5':(2.,5.),'S3_CC3':(3.,3.)}
WEIGHTS={'V01':('VLCS',2.,2.5),'V02':('VLCS',2.,4.),
         'V03':('VLCS',3.,5.),'V04':('VLCS',3.,7.),'V07':('VLCS',4.,7.)}
CASES={case:(ds,dict(cipt_s_uniform_weight=s,cipt_condcov_weight=cov,
          cipt_env_constraint='none',cipt_env_loss_weight=0.,
          cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,
          cipt_contrastive_weight=0.,ind_grad_steps=[],cipt_neighbor_diagnostics=False)) for case,(ds,s,cov) in WEIGHTS.items()}
core.ROOT=runner.OUTPUT=ROOT

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=1,controller_pid=os.getpid(),**fields))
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
        assert all(cfg[k]==v for k,v in overrides.items())
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=1,order=list(CASES),cases=CASES,
         active_losses=['e_cls','s_uniform','condcov'],evaluation_cache=True,selection='earliest_max_source_val',
         num_workers=4,eval_num_workers=0,extra_gradient_diagnostics=False,minimum_available_ram_bytes=10_000_000_000,
         fixed_args={ds:dict(bases[ds][1]['fixed_args'],num_workers=4) for ds in DATASETS},
         seeds={ds:bases[ds][1]['seeds'] for ds in DATASETS}))
    return bases

def report(bases):
    refs={}
    records=[]
    seeds=bases['VLCS'][1]['seeds']
    for name,(s,cov) in HISTORY.items():
        folder=SOURCE/name
        cfg=p.read_json(folder/'config.json')
        r=p.read_json(folder/'result.json')
        meta=p.read_json(folder/'protocol.json')
        fixed=meta['fixed_args'].get('VLCS',meta['fixed_args'])
        assert (cfg['cipt_s_uniform_weight'],cfg['cipt_condcov_weight'])==(s,cov)
        assert cfg['cipt_env_loss_weight']==cfg['cipt_contrastive_weight']==0
        assert [f['fold'] for f in r['folds']]==list(range(4))
        assert [f['seed'] for f in r['folds']]==seeds
        refs[name]=r
        records.append((name,'historical',s,cov,fixed['num_workers'],r))
    for name,(ds,s,cov) in WEIGHTS.items():
        result=folder_for(name,ds)/'result.json'
        if result.exists():records.append((name,'new',s,cov,4,p.read_json(result)))
    def deltas(row,reference):
        return {f'{metric}_delta_pp_vs_{name}':100*(row[metric]-r[metric])
                for name,r in reference.items() for metric in METRICS}
    rows=[]
    folds=[]
    for name,origin,s,cov,workers,result in records:
        rows.append(dict(case=name,origin=origin,s_weight=s,condcov_weight=cov,num_workers=workers,
                         **{k:result[k] for k in METRICS},**deltas(result,refs)))
        for f in result['folds']:
            folds.append(dict(case=name,origin=origin,domain=f['domain'],seed=f['seed'],step=f['selected_step'],
                **{k:f[k] for k in METRICS},**deltas(f,{k:r['folds'][f['fold']] for k,r in refs.items()})))
    p.write_csv(ROOT/'comparison.csv',rows,list(rows[0]))
    p.write_csv(ROOT/'folds_comparison.csv',folds,list(folds[0]))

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
                    assert not row.get('ind_grad_by_step')
                    assert not any(k.startswith('ind_grad_') for k in row)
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
        status('stopped',completed_cases=list(CASES),completed_folds=20)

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
