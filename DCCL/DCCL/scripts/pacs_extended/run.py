import fcntl
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.argv[1:2]=['PACS']
import core

p,runner=core.p,core.runner
NAME='pacs_rd_mcc_mse_extended_search_20261202'
ROOT=Path('/media/hooasia/data/outputs')/NAME
DATASETS=('PACS',)
DEPENDENCY=ROOT.parent/'officehome_condcov_extended_search_20261202'
CASES={'R06':('relative_distance',5.),'R07':('relative_distance',7.),
       'R08':('relative_distance',10.),'M07':('mcc',22.),'M08':('mcc',18.),'C01':('center_mse',3.)}
DIAG=list(range(0,5001,100))
METRICS=('source_val','iid','test_in','test_out')
core.ROOT=p.OUTPUT=runner.OUTPUT=ROOT
p.FIXED_ARGS.update(num_workers=4)
p.PROTOCOL_ARGS.update(p.FIXED_ARGS,cipt_cache_eval_visual=True)

def status(state,**fields):
    p.write_json(ROOT/'status.json',dict(state=state,gpu=0,controller_pid=os.getpid(),**fields))
    (ROOT/'sync.request').touch()

def prepare():
    base=p.read_json(ROOT/'reference/RD3_config.json')
    reference=p.read_json(ROOT/'reference/RD3_result.json')
    expected=dict(lr=2e-5,cipt_lr_schedule='cosine',cipt_lr_min=0.,optimizer='adam',
        weight_decay=0.,batch_size=32,cipt_prompt_length=4,cipt_prompt_init='a photo of a',
        cipt_e_cls_weight=1.,cipt_s_uniform_weight=2.,cipt_condcov_weight=5.,
        cipt_env_constraint='relative_distance',cipt_env_loss_weight=3.,
        cipt_use_de=True,cipt_use_tda=False,cipt_use_contrastive=False,swad=None,
        cipt_template_mode='b5b',cipt_env_selection='all',cipt_env_topk=80,cipt_env_inference='e_only')
    assert all(base[k]==v for k,v in expected.items())
    for fold in reference['folds']:
        rows=p.read_rows(Path(fold['log']))
        assert [x['step'] for x in rows]==p.EVAL_STEPS
        assert rows[0]['args']['steps']==5001 and rows[0]['args']['checkpoint_freq']==300
        assert rows[0]['args']['num_workers']==4 and rows[0]['args']['eval_num_workers']==0
        assert fold['seed']==p.seed_for('PACS',fold['fold'])
    for case,(mode,weight) in CASES.items():
        folder=ROOT/'PACS/trials'/case
        folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(base,cipt_env_constraint=mode,cipt_env_loss_weight=weight,ind_grad_steps=DIAG)
        path=folder/'config.json'
        if path.exists():assert p.read_json(path)==cfg
        else:p.write_json(path,cfg)
    p.write_json(ROOT/'protocol.json',dict(gpu=0,order=list(CASES),cases=CASES,
        fixed_args=p.FIXED_ARGS,cosine_T_max=5001,diagnostic_steps=DIAG,
        eval_steps=p.EVAL_STEPS,training_seeds=[p.seed_for('PACS',i) for i in range(4)],
        dependency=str(DEPENDENCY),minimum_available_ram_bytes=10_000_000_000,
        selection='earliest_max_source_val',center_mse='existing template_alignment_loss(mode=center_mse), unnormalized mean of unit texts',
        configuration_changes=['environment route and weight','observation-only diagnostics every100']))
    return base

def dependency_ready():
    path=DEPENDENCY/'status.json'
    if not path.exists():return False
    state=p.read_json(path)
    for case in ('OH-CC8','OH-CC15','OH-CC20'):
        result=DEPENDENCY/'OfficeHome/trials'/case/'result.json'
        if not result.exists() or len(p.read_json(result).get('folds',[]))!=4:return False
    if state.get('state')!='stopped':return False
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():continue
        try:
            cwd=str((process/'cwd').resolve())
            cmd=(process/'cmdline').read_bytes()
            if 'officehome_condcov_extended_search_20261202-code' in cwd and (
                b'oh_condcov_search/run.py' in cmd or b'oh_condcov_search/instrument.py' in cmd):
                return False
        except OSError:continue
    return True

def wait_dependency():
    while not dependency_ready():
        status('waiting_for_officehome',dependency=str(DEPENDENCY))
        time.sleep(20)

def summarize_gradients(attempt):
    rows=p.read_rows(attempt/'gradient_norms.jsonl')
    angles=p.read_rows(attempt/'gradient_cosines.jsonl')
    assert [x['step'] for x in rows]==[x['step'] for x in angles]==DIAG
    result={}
    for space in angles[0]['cosines']:
        result[space]={}
        for pair in angles[0]['cosines'][space]:
            valid=[x['cosines'][space][pair] for x in angles if x['cosines'][space][pair] is not None]
            result[space][pair]=dict(mean=statistics.mean(valid) if valid else None,
                conflict_rate=sum(x<0 for x in valid)/len(valid) if valid else None,valid_records=len(valid))
        result[space]['environment_over_E']=statistics.mean(x['norms'][space]['joint']['ratio_to_e_cls'] for x in rows
            if x['norms'][space]['joint']['ratio_to_e_cls'] is not None) if any(
            x['norms'][space]['joint']['ratio_to_e_cls'] is not None for x in rows) else None
    p.write_json(attempt/'gradient_summary.json',result)
    return result

def report():
    results={}
    base=p.read_json(ROOT/'reference/RD3_config.json')
    for parent in ROOT.parent.iterdir():
        if not parent.is_dir() or parent==ROOT:continue
        for cfg_path in parent.glob('PACS/trials/*/config.json'):
            result=cfg_path.with_name('result.json')
            if not result.exists():continue
            cfg=p.read_json(cfg_path)
            stable=('lr','cipt_lr_schedule','cipt_lr_min','optimizer','weight_decay','batch_size',
                    'cipt_prompt_length','cipt_s_uniform_weight','cipt_condcov_weight','cipt_e_cls_weight',
                    'cipt_use_tda','cipt_use_contrastive','cipt_env_selection','cipt_env_topk')
            if not all(cfg.get(k)==base.get(k) for k in stable):continue
            data=p.read_json(result)
            if len(data.get('folds',[]))!=4:continue
            try:
                args=p.read_rows(Path(data['folds'][0]['log']))[0]['args']
                if args['steps']!=5001 or args['checkpoint_freq']!=300 or args['trial_seed']!=1:continue
            except (OSError,KeyError):continue
            label=parent.name+'/'+cfg_path.parent.name
            results[label]=(cfg,data,'historical; diagnostic availability may differ')
    for case in CASES:
        path=ROOT/'PACS/trials'/case/'result.json'
        if path.exists():results[case]=(p.read_json(path.with_name('config.json')),p.read_json(path),'current')
    rows=[];folds=[];grad={}
    for label,(cfg,data,note) in results.items():
        row=dict(case=label,environment=cfg['cipt_env_constraint'],weight=cfg['cipt_env_loss_weight'],
            protocol_note=note,**{k:data[k] for k in METRICS})
        rows.append(row)
        for f in data['folds']:
            folds.append(dict(case=label,domain=f['domain'],seed=f['seed'],selected_step=f['selected_step'],
                              **{k:f[k] for k in METRICS}))
            if f.get('gradient_summary'):grad[label+'/'+f['domain']]=f['gradient_summary']
    p.write_csv(ROOT/'comparison.csv',rows,list(rows[0]) if rows else ['case',*METRICS])
    p.write_csv(ROOT/'folds_comparison.csv',folds,list(folds[0]) if folds else ['case','domain',*METRICS])
    p.write_json(ROOT/'gradient_summary.json',grad)
    text='# PACS RD, MCC and Center MSE comparison\n\nSource Val selects checkpoints. Single-seed IID and Test Out are report metrics.\n\n'
    text+='|Case|Mode|Weight|Source Val %|IID %|Test Out %|\n|---|---|---:|---:|---:|---:|\n'
    for row in rows:text+=f"|{row['case']}|{row['environment']}|{row['weight']}|{100*row['source_val']:.4f}|{100*row['iid']:.4f}|{100*row['test_out']:.4f}|\n"
    current=[x for x in rows if x['case'] in CASES]
    text+='\nCompleted current settings: '+str(len(current))+'/6.\n'
    if current:text+='Highest current source-validation setting: '+max(current,key=lambda x:x['source_val'])['case']+'.\n'
    text+='Gradient means, environment/CE ratios and conflict rates are recorded per target domain in gradient_summary.json.\n'
    p.write_text(ROOT/'final_analysis.md',text)

def run():
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();report()
        assert p.read_json(ROOT/'preflight.json')['passed']
        wait_dependency()
        gpu=runner.gpu_uuids()[0]
        for number,(case,(mode,weight)) in enumerate(CASES.items(),1):
            folder=ROOT/'PACS/trials'/case
            cfg=p.read_json(folder/'config.json')
            core.hp=lambda unused:cfg
            parameters=dict(s_weight=2.,condcov_weight=5.,rd_weight=weight if mode=='relative_distance' else 0.,
                mcc_weight=weight if mode=='mcc' else 0.,center_mse_weight=weight if mode=='center_mse' else 0.,contrastive_weight=0.)
            folds=[]
            for fold in range(4):
                parent=folder/f'env{fold}';parent.mkdir(exist_ok=True)
                attempts=sorted(parent.glob('attempt_*'))
                completed=[a for a in attempts if (a/'exit_code').exists() and (a/'exit_code').read_text().strip()=='0']
                if completed:attempt=completed[-1]
                else:
                    attempt=parent/f'attempt_{len(attempts)+1:03d}'
                    status('starting',case=case,fold=fold)
                    runner.start_attempt(attempt,'PACS',fold,number,folder/'config.json',0,runner.environment_for(gpu),lock.fileno())
                result=core.read_attempt(attempt,'PACS',fold,parameters)
                result['gradient_summary']=summarize_gradients(attempt)
                p.write_json(folder/f'fold_{fold}.json',result)
                folds.append(result)
                status('fold_complete',case=case,fold=fold)
            p.write_json(folder/'result.json',p.summarize(folds))
            report();status('case_complete',case=case)
        status('stopped',completed_cases=list(CASES),completed_folds=24)

if __name__=='__main__':
    try:run()
    except Exception as exc:
        status('paused_error',error=f'{type(exc).__name__}: {exc}')
        raise
