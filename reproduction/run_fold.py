"""External fold protocol adapter for the official PEGO train/update loop."""
import bootstrap
import argparse
import ast
import contextlib
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import clip
from sconf import Config
from domainbed import datasets, hparams_registry, trainer
from domainbed.evaluator import Evaluator
from domainbed.lib import misc
from domainbed.lib.logger import Logger
from domainbed.lib.writers import get_writer
from domainbed.algorithms.algorithms import PEGO
from domainbed.networks import backbones
from domainbed.networks.clip_model import convert_weights
from audit_data import OUT, DATA, DATASETS, MANIFESTS, atomic

COMMIT='fb8700b4b92b0db168e1fb56b54d1631026c4f11'
WEIGHTS=Path('/root/autodl-tmp/weights/ViT-B-16.pt')

def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()

def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])

def frozen_hash(model):
    digest=hashlib.sha256()
    for name,tensor in model.named_parameters():
        if not tensor.requires_grad:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def fold_run(name,fold,folder,smoke):
    folder.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((MANIFESTS/f'{name}_env{fold}.json').read_text())
    seed=manifest['training_seed']
    assert seed==misc.seed_hash(name,'PEGO',[fold],0,1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    hp=Config(open(bootstrap.CODE/'config.yaml'),default=hparams_registry.default_hparams('PEGO',name))
    hp.argv_update(['--model','clip_vit-b16_lora','--ld','0.001','--peft_hp','4','--lora_nums',
                   '2' if name=='PACS' else '4','--lr','0.0005'])
    assert hp.optimizer=='adam' and hp.batch_size==32 and hp.weight_decay==0 and not hp.swad
    assert hp.val_augment is False
    args=SimpleNamespace(dataset=name,data_dir=DATA/DATASETS[name],algorithm='PEGO',
       trial_seed=1,hparams_seed=0,seed=seed,holdout_fraction=.2,real_test_envs=[fold],
       model_save=0,deterministic=True,prebuild_loader=False,evalmode='all',debug=smoke,
       out_dir=folder,tb_freq=200,source_only_selection=True)
    steps,check=(3,1) if smoke else (5001,200)
    dataset_class=getattr(datasets.datasets,name)
    dataset_class.N_WORKERS=8
    # Official splits wrap the frozen, pre-existing sample index manifests.
    original_split=datasets.split_dataset
    domain_index=0
    def fixed_split(dataset,n,seed=0):
        nonlocal domain_index
        index=domain_index
        domain=manifest['domains'][index]
        assert seed==misc.seed_hash(1,index)
        assert dataset.classes==domain['classes'] and len(dataset)==domain['count']
        digest=hashlib.sha256()
        for path,label in dataset.samples:
            digest.update(f"{Path(path).relative_to(dataset.root).as_posix()}\t{label}\n".encode())
        assert digest.hexdigest()==domain['sample_sha256']
        assert n==len(domain['out_keys'])==int(.2*len(dataset))
        domain_index+=1
        return (datasets._SplitDataset(dataset,domain['out_keys']),
                datasets._SplitDataset(dataset,domain['in_keys']))
    datasets.split_dataset=fixed_split
    original_loader=trainer.InfiniteDataLoader
    source_ids=iter(i for i in range(4) if i!=fold)
    def train_loader(dataset,weights,batch_size,num_workers):
        i=next(source_ids)
        assert dataset.keys==manifest['domains'][i]['in_keys'] and batch_size==32 and num_workers==8
        generator=torch.Generator().manual_seed(misc.seed_hash(seed,'DPLCLIP','train',i))
        return original_loader(dataset,weights,batch_size,num_workers,generator=generator)
    trainer.InfiniteDataLoader=train_loader
    original_get=trainer.get_dataset
    def get_dataset(*a,**kw):
        result=original_get(*a,**kw)
        assert domain_index==4
        atomic(folder/'split_check.json',dict(matched=True,manifest=str(MANIFESTS/f'{name}_env{fold}.json'),
                                                training_seed=seed,samples='paths, labels and exact in/out index lists'))
        return result
    trainer.get_dataset=get_dataset
    # Override only checkpoint location, leaving official CLIP architecture intact.
    def local_clip(name):
        assert name=='ViT-B/16'
        model,_=clip.load(str(WEIGHTS),device='cpu',jit=False)
        # clip.encode_image normally casts input to conv1.dtype. Upstream PEGO
        # calls the visual submodule directly, so restore that dtype boundary.
        model.visual.register_forward_pre_hook(
            lambda module,inputs:(inputs[0].to(dtype=module.conv1.weight.dtype),))
        return model.visual
    backbones.clip_imageencoder=local_clip
    original_evaluate=Evaluator.evaluate
    eval_count=0
    def evaluate(self,algorithm,*a,**kw):
        nonlocal eval_count
        train_state=rng_state()
        try:
            eval_seed=misc.seed_hash(seed,'PEGO','evaluation',eval_count)
            random.seed(eval_seed)
            np.random.seed(eval_seed)
            torch.manual_seed(eval_seed)
            for index,(_,loader,_) in enumerate(self.eval_meta):
                loader['generator']=torch.Generator().manual_seed(misc.seed_hash(seed,'DPLCLIP','eval',index))
                if smoke:
                    loader['batch_size']=16
            result=original_evaluate(self,algorithm,*a,**kw)
            eval_count+=1
            return result
        finally:
            restore_rng(train_state)
    Evaluator.evaluate=evaluate
    holder={}
    original_init=PEGO.__init__
    def init(self,*a,**kw):
        original_init(self,*a,**kw)
        allowed=lambda n: 'attn.qkv.linear_' in n or n.startswith('classifier.')
        named=list(self.named_parameters())
        trainable=[n for n,p in named if p.requires_grad]
        assert trainable and all(allowed(n) for n in trainable),trainable
        assert all(not p.requires_grad for n,p in named if not allowed(n))
        assert len(self.featurizer.network.lora_vit.transformer.resblocks)==12
        assert all(len(block.attn.qkv.linear_a_q)==hp.lora_nums
                   for block in self.featurizer.network.lora_vit.transformer.resblocks)
        holder['model']=self
        if smoke:
            holder['frozen_hash']=frozen_hash(self)
        atomic(folder/'model_audit.json',dict(trainable_names=trainable,
            trainable_parameters=sum(p.numel() for _,p in named if p.requires_grad),
            frozen_parameters=sum(p.numel() for _,p in named if not p.requires_grad),
            groups=hp.lora_nums,rank=hp.peft_hp,
            trainable_scope='Only official Q/V LoRA groups and linear classifier',
            original_clip_weights=str(WEIGHTS)))
    PEGO.__init__=init
    real_steps=0
    gradients=[]
    def pre_step(optimizer,a,kw):
        assert isinstance(optimizer,torch.optim.Adam)
        assert optimizer.param_groups[0]['lr']==.0005 and optimizer.param_groups[0]['weight_decay']==0
        if real_steps<3 or real_steps%200==0:
            model=holder['model']
            lora=[p for n,p in model.named_parameters() if p.requires_grad and 'attn.qkv.linear_' in n]
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in lora)
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            gradients.append(dict(update=real_steps+1,
                lora_gradient_norm=float(torch.stack([p.grad.float().norm() for p in lora]).norm())))
    def post_step(optimizer,a,kw):
        nonlocal real_steps
        real_steps+=1
    from torch.optim.optimizer import register_optimizer_step_pre_hook,register_optimizer_step_post_hook
    hooks=[register_optimizer_step_pre_hook(pre_step),register_optimizer_step_post_hook(post_step)]
    original_update=PEGO.update
    trace=(folder/'step_metrics.jsonl').open('x',buffering=1)
    def update(self,x,y,**kw):
        assert len(x)==len(y)==3 and all(len(batch)==32 for batch in x)
        before=rng_state() if smoke and kw['step']==0 else None
        if before:
            # Exact first-update regression against pristine upstream function.
            src=subprocess.check_output(['git','show',f'{COMMIT}:domainbed/algorithms/algorithms.py'],text=True)
            cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='PEGO')
            method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='update')
            namespace=dict(torch=torch,F=F,convert_weights=convert_weights)
            exec(compile(ast.Module(body=[method],type_ignores=[]),'<official PEGO.update>','exec'),namespace)
            params=[p for p in self.parameters() if p.requires_grad]
            start=[p.detach().clone() for p in params]
            pristine=namespace['update'](self,x,y,**kw)
            expected=[p.detach().clone() for p in params]
            with torch.no_grad():
                for p,value in zip(params,start):
                    p.copy_(value)
            self.optimizer.state.clear()
            restore_rng(before)
            real_count=holder.get('baseline_steps',0)
            holder['baseline_steps']=real_count+1
        values=original_update(self,x,y,**kw)
        if before:
            assert pristine['loss_c']==values['loss_c'] and pristine['loss_o']==values['loss_o']
            assert all(torch.equal(p,value) for p,value in zip(params,expected))
            holder['upstream_update_bitwise_match']=True
        assert all(math.isfinite(v) for v in values.values()),values
        assert math.isclose(values['loss_o'],values['loss_preserve_weighted']+values['loss_diversify_weighted'],
                            rel_tol=.015,abs_tol=.005)
        # Official objective is summed in FP16 before optimizer FP32 conversion.
        assert math.isclose(values['loss_total'],values['loss_c']+values['loss_o'],rel_tol=.002,abs_tol=.005)
        record=dict(step=kw['step'],optimizer_updates=real_steps-holder.get('baseline_steps',0),
                    lr=.0005,**values)
        trace.write(json.dumps(record,allow_nan=False)+'\n')
        return dict(values,optimizer_updates=record['optimizer_updates'],lr=.0005)
    PEGO.update=update
    atomic(folder/'config.json',dict(official_commit=COMMIT,dataset=name,target=fold,training_seed=seed,
          trial_seed=1,hash_arguments=manifest['hash_arguments'],steps=steps,checkpoint_freq=check,
          num_workers=8,eval_num_workers=8,batch_per_source=32,total_batch=96,hparams=dict(hp),
          scheduler='none (official constant learning rate)',model_save=0,smoke=smoke,
          preprocessing='official ImageNet normalization and official train/eval transforms'))
    writer=get_writer(folder/'tensorboard')
    logger=Logger.get(folder/'log.txt')
    torch.cuda.reset_peak_memory_stats()
    start_time=time.monotonic()
    try:
        result,records=trainer.train([fold],args,hp,steps,check,logger,writer)
    finally:
        trace.close()
        writer.writer.close()
        for hook in hooks:
            hook.remove()
    rows=[json.loads(l) for l in (folder/'results.jsonl').read_text().splitlines()]
    expected_steps=list(range(0,steps,check))
    assert [row['step'] for row in rows]==expected_steps
    assert real_steps-holder.get('baseline_steps',0)==steps
    assert not list(folder.rglob('*.pth'))
    best=max(rows,key=lambda row:row['train_out'])
    if smoke:
        assert frozen_hash(holder['model'])==holder['frozen_hash']
        assert any(g['lora_gradient_norm']>0 for g in gradients)
        assert holder['upstream_update_bitwise_match']
        assert all(row['env0_in']>=0 for row in rows)
        assert any(row['loss_preserve_raw']>0 for row in rows[1:])
        assert any(row['loss_diversify_raw']>0 for row in rows[1:])
    summary=dict(dataset=name,target=fold,domain=manifest['domains'][fold]['name'],training_seed=seed,
       updates=steps,evaluations=len(rows),step0='evaluation after the first Adam update',
       best_step=best['step'],iid=best['test_in'],test_in=best['test_in'],test_out=best['test_out'],
       source_val=best['train_out'],train_in=best['train_in'],selection='earliest maximum train_out',
       elapsed_seconds=time.monotonic()-start_time,peak_vram_bytes=torch.cuda.max_memory_allocated(),
       official_commit=COMMIT,gradient_checks=gradients,smoke=smoke,
       frozen_clip_unchanged=True if smoke else 'verified frozen and gradient-free during all sampled updates',
       upstream_update_bitwise_match=holder.get('upstream_update_bitwise_match'))
    atomic(folder/'summary.json',summary)
    print('FOLD_COMPLETE',json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=list(DATASETS))
    parser.add_argument('fold',type=int)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args()
    fold_run(opts.dataset,opts.fold,opts.output,opts.smoke)
