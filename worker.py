import json,os,subprocess,sys,re,random,time,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
V=R/'env'
if sys.prefix!=str(V):
 subprocess.run(['/home/hooasia/miniconda3/bin/python','-m','venv',str(V)],check=True)
 subprocess.run([str(V/'bin/pip'),'install','torch==2.6.0','torchvision==0.21.0','transformers==4.49.0','accelerate','huggingface_hub','sentencepiece','safetensors'],check=True)
 subprocess.run([str(V/'bin/pip'),'install','autoawq==0.2.8','--no-deps','--no-build-isolation'],check=True)
 subprocess.run([str(V/'bin/pip'),'install','autoawq-kernels','datasets==3.3.2','huggingface_hub==0.30.2','zstandard'],check=True)
 os.execv(str(V/'bin/python'),[str(V/'bin/python'),str(__file__)])
subprocess.run([str(V/'bin/pip'),'install','transformers==4.49.0','huggingface_hub==0.30.2','datasets==3.3.2'],check=True)
subprocess.run([str(V/'bin/pip'),'install','autoawq==0.2.8','--no-deps','--no-build-isolation'],check=True)
subprocess.run([str(V/'bin/pip'),'uninstall','-y','hf-xet'],check=True)
os.environ['HF_HUB_DISABLE_XET']='1'
import torch
from huggingface_hub import snapshot_download,HfApi
from transformers import Qwen2_5_VLForConditionalGeneration,AutoTokenizer,AutoConfig
model_id='Qwen/Qwen2.5-VL-7B-Instruct-AWQ'
revision=HfApi().model_info(model_id).sha
path=snapshot_download(model_id,revision=revision,cache_dir=str(R/'models'))
torch.manual_seed(42);random.seed(42)
config=dict(model=model_id,revision=revision,seed=42,precision='AWQ 4bit',batch_size=1,max_new_tokens=1400,temperature=.7,top_p=.9)
(R/'generation_config.json').write_text(json.dumps(config,indent=2))
while True:
 ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
 free=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())*1024**2
 if ram>=16_000_000_000 and free>=12*1024**3 and shutil.disk_usage(R).free>=15_000_000_000:break
 print('WAIT_BEFORE_MODEL_LOAD',ram,free,flush=True)
 time.sleep(10)
cfg=AutoConfig.from_pretrained(path,local_files_only=True)
cfg.quantization_config['modules_to_not_convert']=['visual','lm_head']
model,loading=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,config=cfg,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='eager',output_loading_info=True)
(R/'loading_audit.json').write_text(json.dumps(loading,indent=2,default=lambda x:list(x) if isinstance(x,set) else str(x)))
assert not loading['missing_keys'] and not loading['unexpected_keys']
for name,module in model.named_modules():
 if hasattr(module,'qweight'):
  assert module.qweight.dtype==torch.int32,(name,module.qweight.dtype)
  assert module.qzeros.dtype==torch.int32,(name,module.qzeros.dtype)
  module.scales=module.scales.to(torch.float16)

import awq.modules.linear.gemm as gemm_backend
gemm_backend.awq_ext=None
assert gemm_backend.TRITON_AVAILABLE
from awq.utils.packing_utils import dequantize_gemm
for module in model.modules():
 if hasattr(module,'qweight'):
  x=torch.randn(1,2,module.in_features,device='cuda',dtype=torch.float16)
  with torch.no_grad():
   observed=module(x)
   weight=dequantize_gemm(module.qweight,module.qzeros,module.scales,module.w_bit,module.group_size)
   expected=x@weight
   if module.bias is not None:expected+=module.bias
  difference=float((observed-expected).abs().max())
  (R/'kernel_audit.json').write_text(json.dumps({'backend':'official AutoAWQ Triton','max_absolute_difference':difference}))
  assert torch.allclose(observed.float(),expected.float(),rtol=.05,atol=.05)
  del x,observed,expected,weight
  break
torch.manual_seed(42)
tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
factors=['artistic representation','lighting and color','background and scene','viewpoint and composition','scale and camera distance','occlusion and visibility','image acquisition quality','combined environmental changes']
all_text=[]
from safetensors import safe_open
audit=[]
index=json.loads((Path(path)/'model.safetensors.index.json').read_text())
for key in ['lm_head.weight','model.embed_tokens.weight','model.norm.weight']:
 with safe_open(str(Path(path)/index['weight_map'][key]),framework='pt',device='cpu') as f:
  reference=f.get_slice(key)[:2]
 actual=model.get_parameter(key).detach()[:2].cpu()
 audit.append({'name':key,'equal':torch.equal(actual,reference.to(actual.dtype)),'maxdiff':float((actual-reference.to(actual.dtype)).abs().max())})
(R/'tensor_loading_audit.json').write_text(json.dumps(audit,indent=2))
assert all(x['equal'] for x in audit)
for batch,factor in enumerate(factors):
 for attempt in range(8):
  torch.manual_seed(42+batch*100+attempt)
  prompt=('List exactly ten distinct realistic English environmental conditions about '+factor+'. '
          'Each item must be a 15 to 25 word descriptive clause beginning with the word under, with, or viewed. '
          'Do not mention any specific object, person, animal, building, or class. Describe only the environment and its visual effect. '
          'Use realistic conditions and correct English. Return ONLY a JSON array of ten strings, no explanations.')

  text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
  inputs=tokenizer(text,return_tensors='pt').to('cuda:0')
  with torch.inference_mode():
   output=model.generate(**inputs,max_new_tokens=1400,do_sample=True,temperature=.7,top_p=.9)
  raw=tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
  (R/f'batch_{batch}_attempt_{attempt}.txt').write_text(raw)
  try:
   texts=json.loads(raw[raw.index('['):raw.rindex(']')+1])
   texts=['An image showing {class}, '+x.strip().rstrip('.')+'.' for x in texts]
   assert len(texts)==10 and all(x.startswith('An image showing {class}, ') for x in texts)
   assert len(texts)==10 and all(isinstance(x,str) and x.count('{class}')==1 and x.count('{')==x.count('}')==1 for x in texts)
   assert len(set(x.lower() for x in all_text+texts))==len(all_text)+10
  except (ValueError,AssertionError):continue
  break
 else:raise RuntimeError('Invalid batch '+str(batch))
 all_text+=texts
 (R/f'batch_{batch}.json').write_text(json.dumps(texts,indent=2))
 (R/'templates.json').write_text(json.dumps(all_text,indent=2))
# Use the existing CLIP tokenizer in a separate CPU subprocess.
qa="""import json,clip
from pathlib import Path
r=Path(%r)
texts=json.loads((r/'templates.json').read_text())
checks=[]
for t in texts:
 row={'template':t,'placeholder_ok':t.count('{class}')==1,'lengths':{}}
 for label in ['object','empty','black and white warbler']:
  ids=clip.tokenize(t.replace('{class}',label),truncate=False)
  row['lengths'][label]=int((ids!=0).sum())
 checks.append(row)
(r/'quality_report.json').write_text(json.dumps({'count':len(texts),'checks':checks,'grammar_review':'English grammar and empty-class semantic suitability require review; tokenizer and placeholder checks automated'},indent=2))
""" % str(R)
subprocess.run(['/home/hooasia/miniconda3/envs/dccl/bin/python','-c',qa],check=True)
(R/'completed.json').write_text(json.dumps({'completed':True,'templates':80,'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated()}))
del model
torch.cuda.empty_cache()
