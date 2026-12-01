"""Compare original and independent RD/MCC updates on the frozen PACS backbone."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from domainbed.algorithms.cipt_env_kl import CIPTDCCL

ROOT = Path(sys.argv[1])
torch.set_num_threads(3)
torch.manual_seed(193)
data_dir=Path("/home/hooasia/lgg/data/repro_dccl_data/PACS")
domains=sorted(d for d in data_dir.iterdir() if d.is_dir())
names=sorted(p.name for p in domains[0].iterdir() if p.is_dir() and not p.name.startswith("."))
assert len(names) == 7
old = types.ModuleType("original_env_kl")
source = subprocess.check_output(["git","show","ce57efb:DCCL/DCCL/domainbed/algorithms/cipt_env_kl.py"],text=True)
exec(compile(source,"original_env_kl.py","exec"),old.__dict__)
control=json.loads((ROOT / "reference/A0/result.json").read_text())
with Path(control["folds"][0]["log"]).open() as stream:
    cfg=json.loads(next(stream))["hparams"]
cfg.update(json.loads((ROOT / "PACS/trials/A3/config.json").read_text()))
cfg.update(cipt_class_names=names,cipt_clip_path="/home/hooasia/.cache/clip/ViT-B-16.pt")
model = CIPTDCCL((3,224,224),len(names),3,cfg)
frozen = [(parameter,parameter._version) for parameter in model.clip_model.parameters()]
assert frozen and all(not parameter.requires_grad for parameter,_ in frozen)
optim_ids = {id(p) for g in model.optimizer.param_groups for p in g["params"]}
assert not optim_ids.intersection(id(p) for p,_ in frozen)
trainable = [p for p in model.parameters() if p.requires_grad]
initial = [p.detach().clone() for p in trainable]
base_inputs = torch.randn(6,3,224,224)
images = base_inputs.chunk(3)
labels = torch.tensor([0,1,0,1,0,1]).chunk(3)
# Use actual CLIP to encode this one fixed batch once. All update comparisons
# then see exactly the same frozen feature tensor, as in deterministic replay.
with torch.no_grad():
    visual = model._visual(base_inputs)
model._visual = lambda _images: visual
rng = torch.random.get_rng_state()
new_anchor = model._env_anchor_loss
checks = {}
def run(rd,mcc,original=False,diagnostics=False):
    with torch.no_grad():
        for p,v in zip(trainable,initial):
            p.copy_(v)
    model.optimizer.state.clear()
    torch.random.set_rng_state(rng)
    model.env_active = bool(rd or mcc)
    model.joint_env = not original
    model.env_constraint = ("relative_distance" if rd else "mcc" if mcc else "none") if original else "rd_mcc"
    model.env_loss_weight = (rd or mcc) if original else 0.
    model.rd_weight,model.mcc_weight = rd,mcc
    model._env_anchor_loss = types.MethodType(old.CIPTDCCL._env_anchor_loss,model) if original else new_anchor
    model.ind_grad_steps = {0} if diagnostics else set()
    records = []
    model.record_joint_gradients = records.append
    update = old.CIPTDCCL.update if original else CIPTDCCL.update
    values = update(model,images,labels,step=0)
    assert torch.equal(torch.random.get_rng_state(),rng)
    grads = [None if p.grad is None else p.grad.detach().clone() for p in trainable]
    return values,[p.detach().clone() for p in trainable],grads,records
def equal(a,b):
    for left,right in zip(a,b):
        if left is None or right is None:
            assert left is right
        else:
            torch.testing.assert_close(left,right,atol=0,rtol=0)
for name,rd,mcc in (("both_off",0,0),("rd_only",.5,0),("mcc_only",0,20)):
    before = run(rd,mcc,original=True)
    after = run(rd,mcc)
    for field in ("loss_total","loss_e_cls","loss_s_uniform","loss_condcov","env_rd_loss","env_mcc_loss"):
        assert before[0][field] == after[0][field], (name,field)
    equal(before[1],after[1])
    equal(before[2],after[2])
    checks[name] = "bitwise equal raw losses, all trainable gradients and Adam update"
off = run(.5,20)
on = run(.5,20,diagnostics=True)
equal(off[1],on[1])
equal(off[2],on[2])
v = on[0]
total = v["loss_e_cls"]+2*v["loss_s_uniform"]+5*v["loss_condcov"]+.5*v["env_rd_loss"]+20*v["env_mcc_loss"]
assert abs(total-v["loss_total"]) < 2e-6
assert v["env_rd_loss"] > 0 and v["env_mcc_loss"] > 0
record, = on[3]
for component in ("rd","mcc"):
    assert record["norms"]["E"][component]["raw"] > 0
    assert record["norms"]["E_path_parameters"][component]["raw"] > 0
    assert record["norms"]["S"][component]["raw"] is None
assert record["cosines"]["E"]["rd_vs_mcc"] is not None
assert record["cosines"]["E"]["s_uniform_vs_rd"] is None
assert all(parameter.grad is None and parameter._version == version for parameter,version in frozen)
payload = dict(passed=True, device="cpu", exact_checks=checks, joint_losses=v,
               joint_diagnostics=record, frozen_parameter_tensors=len(frozen),
               diagnostics_preserve_gradient_update_and_rng=True)
result = ROOT / "preflight.json"
temp = result.with_suffix(".tmp")
temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
os.replace(temp,result)
print("CPU preflight passed four modes, frozen CLIP and observational diagnostics",flush=True)
