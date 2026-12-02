"""Frozen CLIP visual features, original E/S and CondCov, random shared head."""
import torch
from torch import nn
import torch.nn.functional as F
from domainbed.algorithms.algorithms import Algorithm
from domainbed.algorithms.cipt_modules import CausalDecomposition
from domainbed.algorithms.cipt_prompt import load_frozen_clip
from domainbed.algorithms.cipt_losses import decomposition_loss_terms
from domainbed.algorithms.cipt_ind import conditional_covariance_loss,feature_statistics,ind_gradient_diagnostics
from domainbed.optimizers import get_optimizer

class VisualOnlyCLIP(nn.Module):
    def __init__(self,visual):
        super().__init__()
        self.visual=visual
        self.visual.requires_grad_(False)

    def encode_image(self,x):
        return self.visual(x.to(dtype=self.visual.conv1.weight.dtype))

class CausalRandomLinear(Algorithm):
    def __init__(self,input_shape,num_classes,num_domains,hparams):
        super().__init__(input_shape,num_classes,num_domains,hparams)
        for flag in ('cipt_use_tda','cipt_use_contrastive','cipt_use_ind'):
            assert not hparams[flag],flag
        assert hparams['cipt_env_constraint']=='none' and hparams['cipt_env_loss_weight']==0
        assert hparams['cipt_contrastive_weight']==hparams['cipt_causal_contrastive_weight']==0
        assert hparams['ind_mode']=='condcov' and hparams['swad'] is None
        frozen,_=load_frozen_clip(hparams['cipt_clip_backbone'],hparams['cipt_clip_path'])
        self.clip_model=VisualOnlyCLIP(frozen.visual)
        dim=self.clip_model.visual.output_dim
        self.causal_decomposition=CausalDecomposition(dim)
        self.classifier=nn.Linear(dim,num_classes)
        self.ind_mode='condcov'
        self.ind_weight=float(hparams['cipt_condcov_weight'])
        self.e_weight=float(hparams['cipt_e_cls_weight'])
        self.s_weight=float(hparams['cipt_s_uniform_weight'])
        self.ind_grad_steps=frozenset(hparams['ind_grad_steps'])
        self.optimizer=get_optimizer(hparams['optimizer'],
              [p for p in self.parameters() if p.requires_grad],
              lr=hparams['lr'],weight_decay=hparams['weight_decay'])
        self.audit_first_update=False
        self.last_audit=None

    def train(self,mode=True):
        super().train(mode)
        self.clip_model.eval()
        return self

    def _visual(self,x):
        with torch.no_grad():
            return F.normalize(self.clip_model.encode_image(x).float(),dim=-1)

    def loss_terms(self,visual,labels):
        e,s=self.causal_decomposition(visual)
        logits_e=self.classifier(e)
        logits_s=F.linear(s,self.classifier.weight.detach(),self.classifier.bias.detach())
        loss_e,loss_s=decomposition_loss_terms(logits_e,logits_s,labels)
        loss_cc,valid=conditional_covariance_loss(e,s,labels,self.num_classes)
        return e,s,logits_e,loss_e,loss_s,loss_cc,valid

    def update(self,x,y,**kwargs):
        visual=self._visual(torch.cat(x))
        labels=torch.cat(y)
        e,s,logits,loss_e,loss_s,loss_cc,valid=self.loss_terms(visual,labels)
        total=self.e_weight*loss_e+self.s_weight*loss_s+self.ind_weight*loss_cc
        diagnostics={}
        if kwargs.get('step') in self.ind_grad_steps:
            diagnostics=ind_gradient_diagnostics(e,s,loss_e,loss_s,e.new_zeros(()),loss_cc,self.ind_weight)
        if self.audit_first_update:
            head=tuple(self.classifier.parameters())
            s_grads=torch.autograd.grad(loss_s,(*head,s),allow_unused=True,retain_graph=True)
            assert all(g is None for g in s_grads[:-1])
            assert s_grads[-1] is not None and s_grads[-1].norm()>0
            total_head=torch.autograd.grad(total,head,retain_graph=True)
            ce_head=torch.autograd.grad(self.e_weight*loss_e,head,retain_graph=True)
            assert all(torch.allclose(a,b,atol=1e-7,rtol=1e-6) for a,b in zip(total_head,ce_head))
            self.last_audit=dict(s_classifier_gradients_absent=True,
                 s_feature_gradient_norm=float(s_grads[-1].norm()),
                 head_total_gradient_equals_e_ce=True,
                 initial_logits_std=float(logits.detach().std()),initial_logits_max=float(logits.detach().abs().max()),
                 initial_ce=float(loss_e),expected_uniform_ce=float(torch.log(torch.tensor(self.num_classes,dtype=torch.float32))))
            assert self.last_audit['initial_logits_max']<1
            self.audit_first_update=False
        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()
        terms=dict(e_cls=(loss_e,self.e_weight),s_uniform=(loss_s,self.s_weight),condcov=(loss_cc,self.ind_weight))
        metrics=dict(loss_total=float(total),total_loss=float(total),**feature_statistics(e,s,valid),**diagnostics,
             mean_e_norm=float(e.detach().norm(dim=-1).mean()),mean_s_norm=float(s.detach().norm(dim=-1).mean()),
             mean_es_cosine=float(F.cosine_similarity(e.detach(),s.detach()).mean()),
             logits_std=float(logits.detach().std()),logits_abs_max=float(logits.detach().abs().max()),
             e_only_infer=1.,ablation_de_enabled=1.,ablation_ind_enabled=1.,ablation_tda_enabled=0.,
             ablation_contrastive_enabled=0.,cipt_ind_loss=0.,nbr_check=0.,env_anchor_active=0.,
             cg_active=0.,env_mcc_loss=0.,env_rd_loss=0.)
        for name,(loss,weight) in terms.items():
            metrics.update({f'loss_{name}':float(loss),f'weight_{name}':weight,f'weighted_{name}':float(weight*loss)})
        for name in ('rd','mcc','contrastive'):
            metrics.update({f'loss_{name}':0.,f'weight_{name}':0.,f'weighted_{name}':0.})
        return metrics

    def predict(self,x):
        return self.predict_from_eval_visual(self.encode_eval_visual(x))

    def encode_eval_visual(self,x):
        with torch.no_grad():
            return self.clip_model.encode_image(x)

    def predict_from_eval_visual(self,visual):
        e,_=self.causal_decomposition(F.normalize(visual.float(),dim=-1))
        return self.classifier(e)

    def predict_embed(self,x):
        e,_=self.causal_decomposition(self._visual(x))
        return e
