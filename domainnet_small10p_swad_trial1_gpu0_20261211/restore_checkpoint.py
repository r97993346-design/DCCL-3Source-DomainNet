import hashlib,sys
from pathlib import Path
import torch
def load_checkpoint(path,device="cpu"):
 payload=torch.load(path,map_location="cpu",weights_only=False)
 ref=payload["frozen_clip_reference"];assert hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest()==ref["sha256"]
 from domainbed.algorithms import get_algorithm_class
 h=payload["model_hparams"];h["cipt_clip_path"]=ref["path"]
 model=get_algorithm_class("CIPTDCCL")((3,224,224),len(h["cipt_class_names"]),5,h)
 missing,unexpected=model.load_state_dict(payload["model_dict"],strict=False)
 assert not unexpected and sorted(missing)==sorted(payload["omitted_frozen_keys"])
 return model.to(device),payload
