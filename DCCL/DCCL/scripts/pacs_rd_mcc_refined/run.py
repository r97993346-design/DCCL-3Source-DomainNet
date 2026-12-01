import fcntl
import json
import os
import time
import sys
from pathlib import Path

sys.argv[1:2] = ['PACS']
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pacs_rd_mcc_refined'))
import core

p, runner = core.p, core.runner
NAME='pacs_rd_mcc_refined_search_20261201'
ROOT=Path('/media/hooasia/data/outputs')/NAME
SOURCE=ROOT/'reference'
TERRA=ROOT.parent/'terra_causal_weight_search_20261201'
TERRA_CASES=[f'T{i}' for i in range(6)]
DATASETS=('PACS',)
METRICS=('source_val','iid','test_in','test_out')
WEIGHTS={
    'R04':('PACS','relative_distance',1.5),
    'R05':('PACS','relative_distance',3.),
    'M05':('PACS','mcc',15.),
    'M06':('PACS','mcc',25.),
}
HISTORICAL={'causal_only':('none',0.),'R01':('relative_distance',.25),
    'R02':('relative_distance',.5),'R03':('relative_distance',1.),
    'RD2':('relative_distance',2.),'MCC20':('mcc',20.),'M03':('mcc',30.),'M04':('mcc',40.)}
CASES={case:(ds,dict(cipt_s_uniform_weight=2.,cipt_condcov_weight=5.,
          cipt_env_constraint=constraint,cipt_env_loss_weight=weight,
          cipt_use_contrastive=False,cipt_causal_contrastive_weight=0.,
          cipt_contrastive_weight=0.)) for case,(ds,constraint,weight) in WEIGHTS.items()}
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
        baseline=p.read_json(SOURCE/'RD2/config.json')
        cfg=dict(baseline,**overrides)
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= {'cipt_env_constraint','cipt_env_loss_weight'}
        assert all(cfg[k]==v for k,v in overrides.items())
        assert cfg['ind_grad_steps']==[] and cfg['cipt_use_tda'] is False
        assert cfg['cipt_template_mode']=='b5b' and cfg['cipt_env_selection']=='all' and cfg['cipt_env_topk']==80
        assert {k for k in cfg if cfg[k]!=baseline[k]} <= set(overrides)
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=1,order=list(CASES),cases=CASES,
         active_losses=['e_cls','s_uniform','condcov','rd_or_mcc'], start_after_terra_cases=TERRA_CASES, oom_max_retries_per_fold=3,evaluation_cache=True,selection='earliest_max_source_val',
         num_workers=4,eval_num_workers=0,minimum_available_ram_bytes=10_000_000_000,
         fixed_args={ds:dict(bases[ds][1]['fixed_args'],num_workers=4) for ds in DATASETS},
         seeds={ds:bases[ds][1]['seeds'] for ds in DATASETS}))
    return bases

def report(bases):
    baseline, protocol, _ = bases['PACS']
    historical={}
    for label,(route,weight) in HISTORICAL.items():
        folder=SOURCE/label
        cfg=p.read_json(folder/'config.json')
        expected=dict(baseline,**dict(next(iter(CASES.values()))[1],
                     cipt_env_constraint=route,cipt_env_loss_weight=weight))
        assert cfg==expected,label
        result=p.read_json(folder/'result.json')
        assert [f['fold'] for f in result['folds']]==list(range(4))
        assert [f['seed'] for f in result['folds']]==protocol['seeds']
        for f in result['folds']:
            args=p.read_rows(Path(f['log']))[0]['args']
            assert all(args[k]==v for k,v in dict(protocol['fixed_args'],num_workers=4).items())
            assert args['cipt_cache_eval_visual'] is True
        historical[label]=result
    relevant=list(historical.items())
    for case in CASES:
        result=folder_for(case,'PACS')/'result.json'
        if result.exists():relevant.append((case,p.read_json(result)))
    def deltas(row,references):
        return {f'{metric}_delta_pp_vs_{name}':100*(row[metric]-ref[metric])
                for name,ref in references.items() for metric in METRICS}
    def weights(label):
        route,weight=HISTORICAL[label] if label in HISTORICAL else WEIGHTS[label][1:]
        return dict(rd_weight=weight if route=='relative_distance' else 0.,
                    mcc_weight=weight if route=='mcc' else 0.)
    results=[dict(case=label,**weights(label),**{k:r[k] for k in METRICS},**deltas(r,historical))
             for label,r in relevant]
    folds=[]
    for label,result in relevant:
        for f in result['folds']:
            refs={name:r['folds'][f['fold']] for name,r in historical.items()}
            folds.append(dict(case=label,domain=f['domain'],seed=f['seed'],step=f['selected_step'],
                              **{k:f[k] for k in METRICS},**deltas(f,refs)))
    p.write_csv(ROOT/'comparison.csv',results,list(results[0]))
    p.write_csv(ROOT/'folds_comparison.csv',folds,list(folds[0]))

def start_with_oom_retry(parent,case,ds,fold,number,folder,gpu,lock):
    max_retries=3
    for retry in range(max_retries+1):
        attempts=list(parent.glob('attempt_*'))
        index=max((int(a.name.split('_')[-1]) for a in attempts),default=0)+1
        attempt=parent/f'attempt_{index:03d}'
        status('running',case=case,dataset=ds,fold=fold,attempt=index)
        runner.start_attempt(attempt,ds,fold,number,folder/'config.json',1,
                             runner.environment_for(gpu),lock.fileno())
        rc=(attempt/'exit_code').read_text().strip()
        if rc=='0':
            return attempt
        console=(attempt/'console.log').read_text(errors='replace')
        if 'CUDA out of memory' not in console and 'torch.cuda.OutOfMemoryError' not in console:
            raise RuntimeError(f'{case} fold {fold} exit={rc}; see {attempt}/console.log')
        p.write_json(attempt/'failure.json',dict(reason='cuda_out_of_memory',exit_code=rc,
                                                retry=retry,retry_limit=max_retries))
        if retry==max_retries:
            raise RuntimeError(f'{case} fold {fold} CUDA OOM after {retry} retries; see {attempt}/console.log')
        wait=60*(2**retry)
        status('waiting_after_cuda_oom',case=case,fold=fold,failed_attempt=index,retry_in_seconds=wait)
        time.sleep(wait)

def terra_live_processes():
    live=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid!=os.getuid():
                continue
            args=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        if b'scripts/terra_causal_search/run.py' in args or any(
                x.startswith(os.fsencode(TERRA/'TerraIncognita/trials')+b'/') for x in args):
            live.append(int(proc.name))
    return sorted(live)

def wait_for_terra():
    last=None
    while True:
        terra=p.read_json(TERRA/'status.json')
        available=runner.available_ram_kib()*1024
        all_saved=(terra.get('state')=='stopped' and terra.get('completed_cases')==TERRA_CASES
                   and terra.get('completed_folds')==24)
        live=terra_live_processes() if all_saved else None
        if all_saved and not live and available>10_000_000_000:
            # The original controller and each domain launcher hold the lock until exit.
            with (TERRA/'ablation.lock').open('rb') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    for case in TERRA_CASES:
                        path=TERRA/'TerraIncognita/trials'/case
                        result=p.read_json(path/'result.json')
                        assert [f['fold'] for f in result['folds']]==list(range(4))
                        assert all((path/f'fold_{i}.json').is_file() for i in range(4))
                    p.write_json(ROOT/'startup_gate.json',dict(terra_completed=TERRA_CASES,
                        terra_completed_folds=24,terra_live_processes=[],available_ram_bytes=available))
                    return
        progress=(terra.get('state'),terra.get('trial'),terra.get('domain'),all_saved,tuple(live or ()),
                  available>10_000_000_000)
        if progress!=last:
            status('waiting_for_terra_or_ram',terra_state=terra.get('state'),terra_trial=terra.get('trial'),
                   terra_domain=terra.get('domain'),terra_live_processes=live,available_ram_bytes=available)
            last=progress
        time.sleep(15)

def run():
    with (ROOT/'ablation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bases=prepare()
        report(bases)
        wait_for_terra()
        gpu=runner.gpu_uuids()[1]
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
                    attempt=start_with_oom_retry(parent,case,ds,fold,number,folder,gpu,lock)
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
