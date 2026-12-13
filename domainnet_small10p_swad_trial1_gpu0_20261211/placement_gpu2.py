"""Place frozen prompt-bank encoding on the assigned device. Retain native evaluation."""
import time,os,json
from pathlib import Path
import torch
from domainbed.algorithms.cipt_prompt import CIPTTextFeatures
from domainbed.evaluator import Evaluator
def install(dest,config,state):
 assert os.environ['CUDA_VISIBLE_DEVICES']=='2' and torch.cuda.device_count()==1
 assert config['cipt_env_loss_weight']==0 and config['cipt_class_text_mode']=='learnable' and config['cipt_env_inference']=='e_only'
 def mark(event,**kw):
  obj=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),event=event,pid=os.getpid(),gpu=2,updates=state['updates'],**kw)
  print('PROGRESS',json.dumps(obj),flush=True)
  with (dest/'progress.jsonl').open('a') as f: f.write(json.dumps(obj)+'\n')
 mark('started',device=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid))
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
 orig_eval=Evaluator.evaluate
 def evaluate(self,algorithm,*args,**kwargs):
  assert self.evalmode=='all' and len(self.eval_meta)==12
  start=time.monotonic()
  mark('full_eval_begin',step=state['updates']-1,splits=len(self.eval_meta))
  result=orig_eval(self,algorithm,*args,**kwargs)
  mark('full_eval_end',step=state['updates']-1,splits=len(result[0]),seconds=round(time.monotonic()-start,3))
  return result
 Evaluator.evaluate=evaluate
 return mark
