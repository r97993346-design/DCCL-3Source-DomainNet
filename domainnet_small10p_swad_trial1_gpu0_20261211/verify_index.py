"""CPU-only label/order equivalence audit. Original ImageFolder label logic, image pixels ignored."""
import inspect,hashlib,json,textwrap,types
from pathlib import Path
from run import P,R,save
from torchvision.datasets import ImageFolder
from domainbed import datasets as ds
from domainbed.algorithms.cipt_env_kl import CIPTDCCL
# Compile the exact isolated split adapter without invoking its CUDA setup.
src=(R/'fast_runtime.py').read_text()
ns={}
exec(textwrap.dedent(src[src.index(' def label('):src.index(' ds.get_dataset=trainer.get_dataset=')]),globals(),ns)
idx=ns['ns']['get_dataset']
h=json.loads((R/'A0/env0/effective_model.json').read_text())['hparams']
assert h['label_ratio']==1 and not h['class_balanced']
orig=ImageFolder.__init__
def init(self,*a,**kw):
 orig(self,*a,**kw)
 assert self.target_transform is None and self.transform is None
 self.loader=lambda path:None
ImageFolder.__init__=init
report=[]
for t in range(6):
 args=types.SimpleNamespace(dataset='DomainNet',source_envs=[i for i in range(6) if i!=t],target_env=t,data_dir=P['data_dir'],trial_seed=1,holdout_fraction=.2)
 old=ds.get_dataset([t],args,h,CIPTDCCL)
 new=idx([t],args,h,CIPTDCCL)
 assert old[0].environments==new[0].environments
 digest=hashlib.sha256();total=0
 for i in range(6):
  assert old[0][i].samples==new[0][i].samples and new[0][i].classes==h['cipt_class_names']
  for s in [1,2]:
   keys=new[s][i][0].keys
   assert old[s][i][0].keys==keys
   total+=len(keys);digest.update(json.dumps(keys).encode())
  assert sorted(new[1][i][0].keys+new[2][i][0].keys)==list(range(len(new[0][i])))
 assert total==59601
 report.append(dict(target=t,samples=total,ordered_keys_equal=True,ordered_key_sha256=digest.hexdigest()))
save(R/'split_order_verification.json',report)
print('Exact key order and class mapping matched across six targets.')
