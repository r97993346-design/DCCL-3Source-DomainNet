import copy,math,unittest
import torch
from torch import nn
from domainbed.lib.prompt_optimizer import build_prompt_optimizer
from domainbed.lib.cipt_lr_schedule import make_cipt_lr_scheduler
import test_cipt_env_anchor as fixture

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.e=nn.Linear(4,4);self.s=nn.Linear(4,4)
        self.text_features=nn.Module();self.text_features.prompt_learner=nn.Module();self.text_features.prompt_learner.context=nn.Parameter(torch.randn(2,4))
    def forward(self,x):return self.e(x)+self.s(x)+self.text_features.prompt_learner.context.mean(0)
class Groups(unittest.TestCase):
    def h(self,**kw):return dict(optimizer="adam",lr=4e-5,weight_decay=0.,cipt_lr_schedule="cosine",cipt_lr_min=0.,cipt_objective="env_anchor",**kw)
    def test_omitted_options_reproduce_original_adam_updates(self):
        torch.manual_seed(7);a=Tiny();b=copy.deepcopy(a);old=torch.optim.Adam(a.parameters(),lr=4e-5,weight_decay=0.);new=build_prompt_optimizer(b,self.h())
        self.assertEqual(len(new.param_groups),1)
        for _ in range(8):
            x=torch.randn(3,4)
            for m,o in [(a,old),(b,new)]:o.zero_grad();m(x).square().mean().backward();o.step()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
    def test_two_groups_cover_exactly_all_trainable_parameters(self):
        m=Tiny();m.optimizer=build_prompt_optimizer(m,self.h(prompt_lr=1e-5))
        self.assertEqual([g["group_name"] for g in m.optimizer.param_groups],["non_prompt","prompt"])
        ids=[id(p) for g in m.optimizer.param_groups for p in g["params"]];self.assertEqual(len(ids),len(set(ids)));self.assertEqual(set(ids),{id(p) for p in m.parameters() if p.requires_grad})
        m(torch.randn(3,4)).square().mean().backward();self.assertGreater(float(m.text_features.prompt_learner.context.grad.norm()),0)
    def test_each_group_follows_own_cosine_rate(self):
        m=Tiny();m.optimizer=build_prompt_optimizer(m,self.h(prompt_lr=5e-6));scheduler=make_cipt_lr_scheduler(m,self.h(prompt_lr=5e-6),101)
        for step in range(101):
            for group,initial in zip(m.optimizer.param_groups,[4e-5,5e-6]):self.assertAlmostEqual(group["lr"],initial*(1+math.cos(math.pi*step/101))/2,places=14)
            m.optimizer.zero_grad();m(torch.ones(2,4)).sum().backward();m.optimizer.step();scheduler.step()
        self.assertTrue(all(g["lr"]==0 for g in m.optimizer.param_groups))
    def test_freeze_keeps_forward_and_initial_prompt(self):
        m=Tiny();before=m.text_features.prompt_learner.context.detach().clone();x=torch.randn(2,4);forward=m(x).detach().clone();m.optimizer=build_prompt_optimizer(m,self.h(freeze_prompt=True))
        torch.testing.assert_close(m(x),forward,rtol=0,atol=0)
        e=m.e.weight.detach().clone()
        for _ in range(5):m.optimizer.zero_grad();m(x).square().mean().backward();m.optimizer.step()
        torch.testing.assert_close(m.text_features.prompt_learner.context,before,rtol=0,atol=0);self.assertIsNone(m.text_features.prompt_learner.context.grad);self.assertFalse(torch.equal(e,m.e.weight))
    def test_native_model_short_updates_with_groups_and_frozen_prompt(self):
        for frozen in [False,True]:
            torch.manual_seed(19)
            model=fixture.build("relative_distance",cipt_e_cls_weight=1.,cipt_s_uniform_weight=2.,ind_mode="condcov",cipt_condcov_weight=4.,cipt_env_loss_weight=1.,prompt_lr=1e-5,freeze_prompt=frozen,lr=4e-5,cipt_use_contrastive=False)
            before=model.text_features.prompt_learner.context.detach().clone();bank=model.text_features.full_b5b_text_features().clone();e=model.causal_decomposition.causal_adapter.weight.detach().clone()
            scheduler=make_cipt_lr_scheduler(model,self.h(prompt_lr=1e-5),6)
            for step in range(6):
                result=model.update(*fixture.batches(),step=step);scheduler.step();self.assertTrue(math.isfinite(result["total_loss"]))
            self.assertFalse(torch.equal(e,model.causal_decomposition.causal_adapter.weight));torch.testing.assert_close(bank,model.text_features.full_b5b_text_features(),rtol=0,atol=0)
            if frozen:torch.testing.assert_close(before,model.text_features.prompt_learner.context,rtol=0,atol=0)
            else:self.assertFalse(torch.equal(before,model.text_features.prompt_learner.context))
    def test_invalid_rates_and_invalid_parameter_coverage_are_rejected(self):
        for value in [0.,-1.,float("nan")]:
            with self.assertRaises(ValueError):build_prompt_optimizer(Tiny(),self.h(prompt_lr=value))
        m=Tiny();params=list(m.parameters())
        with self.assertRaises(ValueError):build_prompt_optimizer(m,self.h(prompt_lr=1e-5),params+params[:1])
        with self.assertRaises(ValueError):build_prompt_optimizer(m,self.h(prompt_lr=1e-5),params[:1])
if __name__=="__main__":unittest.main()
