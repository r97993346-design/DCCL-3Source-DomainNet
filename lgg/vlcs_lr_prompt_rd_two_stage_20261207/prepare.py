import hashlib,itertools,json,shutil,subprocess
from pathlib import Path
ROOT=Path('/media/hooasia/data/outputs/vlcs_lr_prompt_rd_two_stage_20261207')
CODE=Path('/media/hooasia/data/pacs_rd_mcc_mse_extended_search_20261202-code/DCCL/DCCL')
REF=Path('/home/hooasia/lgg/outputs/vlcs_rd_weak_search_20261206/W1_RD0.025/config.json')
DIAG=list(range(0,5001,100))
base=json.loads(REF.read_text())
assert base['ind_grad_steps']==DIAG
obs=Path('/home/hooasia/lgg/outputs/vlcs_labelme_sun_lr_diagnostic_20261207_152845/observe.py').read_text()
obs=obs.replace('assert fold in (1,3)','assert fold in (0,1,2,3)')
obs=obs.replace('self.hparams["cipt_rd_weight"]==0','self.hparams["cipt_rd_weight"]==config["cipt_rd_weight"]')
obs=obs.replace('    assert self.env_loss_weight==config["cipt_env_loss_weight"]',
'''    assert self.rd_weight==config["cipt_env_loss_weight"] and self.env_active
    assert self.mcc_weight==0 and not self.use_contrastive
    assert self.env_loss_weight==config["cipt_env_loss_weight"]''')
compile(obs,'observe.py','exec');(ROOT/'observe.py').write_text(obs)
params={};cases={}
for lr,prompt,rd in itertools.product([2.5e-5,3e-5,4e-5],[8,16],[.2,1.,3.]):
 p=dict(lr=lr,prompt_length=prompt,rd_weight=rd)
 name='LR'+format(lr,'.8g')+'_P'+str(prompt)+'_RD'+format(rd,'.4g')
 cfg=dict(base,lr=lr,cipt_prompt_length=prompt,cipt_env_loss_weight=rd,cipt_rd_weight=rd)
 folder=ROOT/name;folder.mkdir(exist_ok=True)
 (folder/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
 (folder/'config_diff.json').write_text(json.dumps({k:dict(old=base.get(k),new=v) for k,v in cfg.items() if base.get(k)!=v},indent=2)+'\n')
 params[name]=p;cases[name]=dict(prompt=prompt,checkpoint_frequency=300,fixed_seed=False)
files=['train_all.py','domainbed/trainer.py','domainbed/datasets/__init__.py','domainbed/algorithms/cipt_env_kl.py',
       'domainbed/algorithms/cipt_ind.py','domainbed/algorithms/cipt_prompt.py','domainbed/lib/cipt_lr_schedule.py']
commit=subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()
assert commit=='334240aea0513c24e2bfbd6f8736493f1f0407a1'
assert not subprocess.check_output(['git','-C',str(CODE),'status','--porcelain'])
plan=dict(code=str(CODE),branch=subprocess.check_output(['git','-C',str(CODE),'branch','--show-current'],text=True).strip(),
 commit=commit,source_sha256={f:hashlib.sha256((CODE/f).read_bytes()).hexdigest() for f in files},
 params=params,cases=cases,diagnostic_steps=DIAG,reference_config=str(REF),
 stage1_folds=[1,3],stage2_additional_folds=[0,2],selection='Source Val only',gpu=0,workers=4,
 training_updates=5001,checkpoint_frequency=300,prompt_init='a photo of a',
 checkpoint_tie='earliest',sampler='GridSampler',sampler_seed=42,pruner='NopPruner',
 resource_gate='GPU0 free >10,000,000,000 bytes; no GPU-idle condition',
 rd_weight_note='relative_distance mode: effective RD coefficient is cipt_env_loss_weight; cipt_rd_weight mirrors historical config and is not multiplied twice')
(ROOT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
shutil.copyfile(REF,ROOT/'reference_config.json')
historical=Path('/home/hooasia/lgg/outputs/vlcs_rd_weak_search_20261206/summary.json')
x=json.loads(historical.read_text())['cases']['W1_RD0.025']
(ROOT/'historical_reference.json').write_text(json.dumps(dict(actual_reference=x,
 other_user_supplied_references=[dict(lr=3e-5,prompt_length=8,rd_weight=0,two_domain_iid=.729798),
 dict(lr=4e-5,prompt_length=8,rd_weight=0,two_domain_iid=.731993)],
 usage='post-hoc comparison only; never optimization inputs'),indent=2)+'\n')
# Carry forward real per-target sample-membership reference manifests when available.
refroot=Path('/home/hooasia/lgg/outputs/vlcs_labelme_sun_lr_diagnostic_20261207_152845')
for e in [1,3]:
 f=refroot/f'split_reference_env{e}.json'
 if f.exists():shutil.copyfile(f,ROOT/f.name)
print('PREPARED_18_CONFIGS',commit)
