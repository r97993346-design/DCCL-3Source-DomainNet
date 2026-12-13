"""Place frozen prompt-bank encoding on the assigned device. Retain native evaluation."""
import time,os,json
from pathlib import Path
import torch
from domainbed.algorithms.cipt_prompt import CIPTTextFeatures
from domainbed.evaluator import Evaluator
def install(dest,config,state):
 gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
 assert gpu in (2,5) and torch.cuda.device_count()==1
 assert config['cipt_objective']=='env_anchor' and config['cipt_class_text_mode']=='learnable' and config['cipt_env_inference']=='e_only'
 def mark(event,**kw):
  obj=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),event=event,pid=os.getpid(),gpu=gpu,updates=state['updates'],**kw)
  print('PROGRESS',json.dumps(obj),flush=True)
  with (dest/'progress.jsonl').open('a') as f: f.write(json.dumps(obj)+'\n')
 mark('started',device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid))
 # ImageFolder returns samples[index][1] without a target_transform.
 # Only the split label loop needs metadata. Keep the full original sampling code.
 import inspect
 import domainbed.datasets as ds
 import domainbed.trainer as trainer
 from torchvision.datasets import ImageFolder
 def label(dataset,key):
  if type(dataset) is ImageFolder and dataset.target_transform is None:
   return dataset.samples[key][1]
  return dataset[key][1]
 src=inspect.getsource(ds.get_dataset)
 assert src.count('_, y = underlying_dataset[key]')==1
 ns=dict(vars(ds),_label=label)
 exec(compile(src.replace('_, y = underlying_dataset[key]','y = _label(underlying_dataset,key)'),'<domainnet_index_labels>','exec'),ns)
 ds.get_dataset=trainer.get_dataset=ns['get_dataset']
 orig=CIPTTextFeatures._encode_texts
 def encode(self,texts,tokenize,batch_size=256):
  dev=next(self.clip_model.parameters()).device
  assert self.clip_model.dtype==torch.float32 and not any(p.requires_grad for p in self.clip_model.parameters())
  start=time.monotonic()
  mark('frozen_text_begin',count=len(texts),batch_size=batch_size,device='cuda:0',dtype='float32')
  try:
   self.clip_model.to('cuda:0')
   out=orig(self,texts,tokenize,batch_size=batch_size).to(dev)
  finally:self.clip_model.to(dev)
  assert out.shape[0]==len(texts) and out.dtype==torch.float32 and torch.isfinite(out).all()
  mark('frozen_text_end',count=len(texts),seconds=round(time.monotonic()-start,3))
  return out
 CIPTTextFeatures._encode_texts=encode
 from domainbed.lib.eval_visual_cache import EvalVisualCache
 from domainbed.lib.swa_utils import AveragedModel
 from domainbed.datasets.transforms import clip_basic
 from domainbed.algorithms.cipt_env_kl import CIPTDCCL
 # Evaluation-only memoization. A fresh scope is created per model and checkpoint.
 current={}
 text=CIPTDCCL._class_text_features
 def get_text(self):
  if self is not current.get('model') or self.training or torch.is_grad_enabled():
   return text(self)
  if 'features' not in current:
   current['features']=text(self)
  return current['features']
 CIPTDCCL._class_text_features=get_text
 class CheckedCache(EvalVisualCache):
  def batches(self,name,make_loader,encode,device):
   was_hit=name in self._splits
   count=0
   def checked(x):
    raw=encode(x)
    if count==0:
     model=current.pop('model')
     try:ref=model.predict(x)
     finally:current['model']=model
     pred=model.predict_from_eval_visual(raw)
     torch.testing.assert_close(pred,ref,atol=0,rtol=0)
     current['verified']+=1
    return raw
   # Do not keep a worker's shared-memory descriptor alive for every label batch.
   def private_labels():
    for batch in make_loader():
     y=batch['y'].clone()
     assert not y.is_shared()
     yield {'x':batch['x'],'y':y}
   for b in super().batches(name,private_labels,checked,device):
    count+=len(b['y'])
    yield b
   current['images']+=count
   if not was_hit:mark('encoded_split',name=name,images=count,native_logits_exact=True)
 cache=CheckedCache()
 orig_eval=Evaluator.evaluate
 def evaluate(self,algorithm,*args,**kwargs):
  assert self.evalmode=='all' and not self.debug and len(self.eval_meta)==12
  assert not config['val_augment'] and not config['cipt_use_aug_view']
  assert not current and self.visual_cache is None
  for _,kw,_ in self.eval_meta:
   ds=kw['dataset']
   assert ds.transforms=={'x':clip_basic} and ds.cipt_single_view
  is_avg=isinstance(algorithm,AveragedModel)
  model=algorithm.module if is_avg else algorithm
  assert isinstance(model,CIPTDCCL) and model.inference_mode=='e_only'
  assert is_avg or model is state['model']
  start=time.monotonic()
  mark('full_eval_begin',step=state['updates']-1,splits=12,swad=is_avg)
  current.update(model=model,images=0,verified=0)
  # Only the ordinary model uses its own feature cache. The averaged model
  # runs the native, uncached visual path with its own freshly encoded prompts.
  if not is_avg:
   model.clip_model.eval()
   self.visual_cache=cache
  try:
   result=orig_eval(self,algorithm,*args,**kwargs)
   n=sum(len(kw['dataset']) for _,kw,_ in self.eval_meta)
   assert len(result[0])==12 and n==59601
   if not is_avg:
    assert current['images']==n and current['verified']+cache.hit_splits==12
   mark('full_eval_end',step=state['updates']-1,splits=12,images=n,swad=is_avg,
        verified_splits=current['verified'],cached_splits=0 if is_avg else cache.hit_splits,
        cache_bytes=0 if is_avg else cache.size_bytes,seconds=round(time.monotonic()-start,3))
   return result
  finally:
   self.visual_cache=None
   current.clear()
 Evaluator.evaluate=evaluate
 return mark
