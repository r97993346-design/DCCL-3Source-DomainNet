import fcntl
import os
import sys
from pathlib import Path

sys.argv[1:2] = ['PACS']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final_motpe'))
import core

p, runner = core.p, core.runner
NAME='vlcs_oh_rd_cl_ablation_20261129'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=Path('/media/hooasia/data/.vlcs-oh-ablation-input.daYzkB')
DATASETS=('VLCS','OfficeHome')
METRICS=('source_val','iid','test_in','test_out')
BASELINE={'VLCS':(2,2.,5.,3.,.01,.829764,.820929),
          'OfficeHome':(5,1.,5.,2.,.05,.847409,.858628)}
DISABLE_CL=dict(cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,cipt_contrastive_weight=0.)
CASES={'A1':('VLCS',DISABLE_CL),'A2':('VLCS',{'cipt_env_loss_weight':0.}),
       'B1':('OfficeHome',DISABLE_CL),'B2':('OfficeHome',{'cipt_env_loss_weight':0.})}
core.ROOT=runner.OUTPUT=ROOT

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=1,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def folder_for(case,ds):
    return ROOT/ds/'trials'/case

def prepare():
    configs={}
    for ds,(trial,s,cov,rd,cl,iid,out) in BASELINE.items():
        source=SOURCE/ds
        cfg=p.read_json(source/'config.json')
        protocol=p.read_json(source/'protocol.json')
        result=p.read_json(source/'result.json')
        assert abs(result['iid']-iid)<5e-7 and abs(result['test_out']-out)<5e-7
        assert [f['seed'] for f in result['folds']]==protocol['seeds']==[p.seed_for(ds,f) for f in range(4)]
        assert [f['fold'] for f in result['folds']]==list(range(4))
        expected=dict(cipt_s_uniform_weight=s,cipt_condcov_weight=cov,cipt_env_loss_weight=rd,
            cipt_causal_contrastive_weight=cl,cipt_contrastive_weight=cl,cipt_use_contrastive=True,
            cipt_lr_schedule='cosine',lr=2e-5,cipt_lr_min=0.,optimizer='adam',weight_decay=0.,
            cipt_prompt_length=4,cipt_clip_teacher_mix=.25,cipt_contrastive_temperature=.07,
            batch_size=32,swad=None,cipt_e_cls_weight=1.,cipt_env_inference='e_only')
        assert all(cfg[k]==v for k,v in expected.items())
        assert protocol['evaluation_cache'] and protocol['checkpoint_selection']=='earliest_max_source_val'
        assert dict(protocol['fixed_args'],num_workers=4)==dict(p.FIXED_ARGS,num_workers=4)
        configs[ds]=(cfg,protocol,result)
    for case,(ds,overrides) in CASES.items():
        folder=folder_for(case,ds)
        folder.mkdir(parents=True,exist_ok=True)
        base=configs[ds][0]
        cfg=dict(base,**overrides)
        assert {k for k in cfg if cfg[k]!=base[k]}==set(overrides)
        path=folder/'config.json'
        if path.exists():
            assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=1,order=list(CASES),cases=CASES,cache=True,workers=4,
        eval_workers=0,selection='earliest_max_source_val',source_refs={ds:dict(trial=BASELINE[ds][0],
        result_branch='results/condcov_rd_crossdomain_cosine2e5_prompt4_final_motpe_20261128-'+ds.lower(),
        github_commit=(SOURCE/ds/'source_commit.txt').read_text().strip(),
        fold_seeds=configs[ds][1]['seeds']) for ds in DATASETS}))
    return configs

def report(bases):
    rows=[]
    folds=[]
    for ds in DATASETS:
        baseline=bases[ds][2]
        relevant=[(f'Full Trial {BASELINE[ds][0]}',baseline)]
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
                        rd_weight=cfg['cipt_env_loss_weight'],contrastive_weight=cfg['cipt_contrastive_weight'])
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
        status('stopped',completed_cases=list(CASES),completed_folds=16)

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
