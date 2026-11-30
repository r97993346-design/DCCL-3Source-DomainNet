import fcntl
import json
import os
import sqlite3
import time
import sys
from pathlib import Path

sys.argv[1:2] = ['PACS']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rd_mcc_comparison'))
import core

p, runner = core.p, core.runner
NAME='rd_mcc_comparison_s2_cc5_20261130'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
OFFICEHOME=ROOT.parent/'condcov_rd_crossdomain_cosine2e5_prompt4_final_motpe_20261128'/'OfficeHome'
REQUIRED_TRIAL=14
REQUIRED_CONTROLLER=1796740
DATASETS=('PACS','VLCS')
METRICS=('source_val','iid','test_in','test_out')
BASELINE={'PACS':('Full Trial 7',),'VLCS':('Full Trial 2',)}
WEIGHTS={
    'B01':('PACS','relative_distance',2.),
    'B02':('PACS','mcc',20.),
    'B03':('VLCS','relative_distance',3.),
    'B04':('VLCS','mcc',20.),
}
CASES={case:(ds,dict(cipt_s_uniform_weight=2.,cipt_condcov_weight=5.,
          cipt_env_constraint=constraint,cipt_env_loss_weight=weight,
          cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,
          cipt_contrastive_weight=0.)) for case,(ds,constraint,weight) in WEIGHTS.items()}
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
        assert all(cfg[k]==v for k,v in overrides.items())
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=0,order=list(CASES),cases=CASES,
         active_losses=['e_cls','s_uniform','condcov','rd_or_mcc'], start_after_officehome_trial=REQUIRED_TRIAL,evaluation_cache=True,selection='earliest_max_source_val',
         num_workers=4,eval_num_workers=0,minimum_available_ram_bytes=10_000_000_000,
         fixed_args={ds:dict(bases[ds][1]['fixed_args'],num_workers=4) for ds in DATASETS},
         seeds={ds:bases[ds][1]['seeds'] for ds in DATASETS}))
    return bases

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

def wait_for_officehome(motpe_lock):
    db=OFFICEHOME/'study.sqlite3'
    trial=OFFICEHOME/'OfficeHome/trials'/f'trial_{REQUIRED_TRIAL:03d}'
    while True:
        state=p.read_json(OFFICEHOME/'status.json')
        available=runner.available_ram_kib()*1024
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=10) as conn:
            rows=conn.execute('SELECT number,state FROM trials WHERE number>=? ORDER BY number',(REQUIRED_TRIAL,)).fetchall()
        completed=[i for i in range(4) if (trial/f'fold_{i}.json').is_file()]
        try:
            old_cmd=Path(f'/proc/{REQUIRED_CONTROLLER}/cmdline').read_bytes()
        except FileNotFoundError:
            old_cmd=b''
        old_live=b'scripts/final_motpe/run.py' in old_cmd and b'OfficeHome' in old_cmd
        complete=rows==[(REQUIRED_TRIAL,'COMPLETE')] and len(completed)==4 and (trial/'result.json').is_file()
        stopped=state.get('state') in ('PAUSED','TARGET_REACHED','SEARCH_SPACE_EXHAUSTED')
        paused=(OFFICEHOME/'pause.request').is_file()
        if complete and stopped and not old_live and paused:
            try:
                fcntl.flock(motpe_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if available>10_000_000_000:
                    status('startup_gate_passed',officehome_trial=REQUIRED_TRIAL,
                           completed_folds=completed,available_ram_bytes=available)
                    return
                fcntl.flock(motpe_lock,fcntl.LOCK_UN)
        status('waiting_for_officehome_or_ram',officehome_trial=REQUIRED_TRIAL,
               officehome_status=state.get('state'),officehome_active_domain=state.get('domain'),
               officehome_db_rows=rows,officehome_completed_folds=completed,
               officehome_controller_live=old_live,pause_marker_present=paused,available_ram_bytes=available)
        time.sleep(15)

def run():
    with (ROOT/'ablation.lock').open('a') as lock, (OFFICEHOME/'controller.lock').open('a') as motpe_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bases=prepare()
        report(bases)
        wait_for_officehome(motpe_lock)
        gpu=runner.gpu_uuids()[0]
        for number,(case,(ds,_)) in enumerate(CASES.items(),1):
            base_protocol=bases[ds][1]
            p.FIXED_ARGS.update(base_protocol['fixed_args'],num_workers=4)
            p.PROTOCOL_ARGS.update(p.FIXED_ARGS)
            folder=folder_for(case,ds)
            cfg=p.read_json(folder/'config.json')
            core.hp=lambda unused:cfg
            params=dict(s_weight=cfg['cipt_s_uniform_weight'],condcov_weight=cfg['cipt_condcov_weight'],
                        rd_weight=cfg['cipt_env_loss_weight'] if cfg['cipt_env_constraint']=='relative_distance' else 0.,
                        mcc_weight=cfg['cipt_env_loss_weight'] if cfg['cipt_env_constraint']=='mcc' else 0.,
                        contrastive_weight=0.)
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
