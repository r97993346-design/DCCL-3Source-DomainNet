"""CPU checks of the new head, original decomposition, and diagnostic neutrality."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import copy,json
import torch
from torch import nn
from domainbed.algorithms.causal_random_linear import CausalRandomLinear
from domainbed.algorithms.cipt_modules import CausalDecomposition
from domainbed.algorithms.cipt_ind import conditional_covariance_loss

torch.set_num_threads(1)
torch.manual_seed(17)
model=CausalRandomLinear.__new__(CausalRandomLinear)
nn.Module.__init__(model)
model.num_classes=7
model.causal_decomposition=CausalDecomposition(512)
model.classifier=nn.Linear(512,7)
model.e_weight=1.;model.s_weight=2.;model.ind_weight=5.
x=torch.nn.functional.normalize(torch.randn(96,512),dim=-1)
y=torch.arange(96)%7
e,s,logits,le,ls,lcc,valid=model.loss_terms(x,y)
head=tuple(model.classifier.parameters())
grads=torch.autograd.grad(ls,(*head,s),allow_unused=True,retain_graph=True)
assert grads[0] is grads[1] is None and grads[2].norm()>0
total=le+2*ls+5*lcc
g1=torch.autograd.grad(total,head,retain_graph=True)
g2=torch.autograd.grad(le,head,retain_graph=True)
assert all(torch.equal(a,b) for a,b in zip(g1,g2))
assert torch.equal(lcc,conditional_covariance_loss(e,s,y,7)[0])
assert torch.isfinite(total) and logits.abs().max()<1
from domainbed.algorithms.cipt_ind import ind_gradient_diagnostics
params=tuple(model.parameters())
before=torch.autograd.grad(total,params,retain_graph=True)
state=torch.random.get_rng_state()
diag=ind_gradient_diagnostics(e,s,le,ls,e.new_zeros(()),lcc,5.)
after=torch.autograd.grad(total,params,retain_graph=True)
assert all(torch.equal(a,b) for a,b in zip(before,after))
assert torch.equal(torch.random.get_rng_state(),state)
out=Path('/root/autodl-tmp/outputs/causal_random_linear_trial1_20261202')
(out/'preflight.json').write_text(json.dumps(dict(passed=True,
 s_updates_classifier=False,s_feature_gradient_norm=float(grads[2].norm()),
 classifier_total_gradient_equals_e_ce=True,condcov_original=True,
 diagnostics_preserve_gradients_and_rng=True,linear_input='raw E, no cosine normalization or CLIP scale',
 initial_logits_std=float(logits.std()),initial_cross_entropy=float(le)),indent=2)+'\n')
print('CPU gradient and loss tests passed')
