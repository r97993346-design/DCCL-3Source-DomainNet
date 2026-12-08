"""Class-agnostic text perturbations train E with optional fused CE and MCC.

``cipt_objective=legacy`` delegates to the original component-ablation wrapper.
``env_kl`` uses explicit E CE, S uniformity, E/S independence, original-E
contrastive learning, optional fused-feature label CE, and symmetric prompt KL.
Fused CE and prompt KL have independent weights; inference is configurable.
``env_anchor`` instead regularizes E directly with entropy-selected or randomly
sampled official B5b templates, using MCC or relative cosine-distance matching.
"""

import math

import torch
import torch.nn.functional as F

from domainbed.algorithms.algorithms import Algorithm
from domainbed.algorithms.cipt_dccl_component_ablation import CIPTDCCL as _BaseCIPTDCCL
from domainbed.algorithms.cipt_prompt import CLIPTextEncoder, PromptLearner, load_frozen_clip
from domainbed.algorithms.cipt_sigm import SemanticInteractionGuidance
from domainbed.algorithms.cipt_entropy_selector import (
    EntropyPromptSelector, class_prompt_logits,
)
from domainbed.algorithms.cipt_random_selector import RandomPromptSelector
from domainbed.algorithms.cipt_ind import (
    conditional_covariance_loss, coopood_loss, feature_statistics,
    ind_gradient_diagnostics, resolve_ind_config,
)
from domainbed.optimizers import get_optimizer
from domainbed.algorithms.cipt_joint_gradient import joint_gradient_diagnostics
from domainbed.algorithms.cipt_losses import (
    classification_loss as cipt_classification_loss,
    decomposition_loss_terms,
    independence_loss,
    prompt_consistency_loss,
    relative_distance_loss,
    template_alignment_loss,
)


class CIPTDCCL(_BaseCIPTDCCL):
    """Legacy, CLIP CE, fused env-KL, or direct-E environment constraints."""

    def __init__(self, input_shape, num_classes, num_domains, hparams):
        objective = str(hparams.get("cipt_objective", "legacy")).lower()
        if objective not in ("legacy", "env_kl", "clip_ce", "env_anchor"):
            raise ValueError("cipt_objective must be legacy, env_kl, clip_ce, or env_anchor")
        ind_mode, ind_weight, ind_grad_steps = resolve_ind_config(hparams)

        if objective == "clip_ce":
            # Minimal CoOp-style baseline. Crucially, do NOT call the CIPTDCCL
            # parent constructor: it would create E/S, TDA, SIGM, selectors,
            # projection heads and contrastive objectives unnecessarily.
            Algorithm.__init__(self, input_shape, num_classes, num_domains, hparams)
            self.objective_mode = objective
            if not hparams.get("cipt_enabled", True):
                raise ValueError("clip_ce requires cipt_enabled=true")
            self.clip_model, tokenize = load_frozen_clip(
                hparams["cipt_clip_backbone"], hparams["cipt_clip_path"]
            )
            class_names = hparams.get("cipt_class_names") or [
                "class {}".format(i) for i in range(num_classes)
            ]
            if len(class_names) != num_classes:
                raise ValueError("cipt_class_names must match num_classes")
            self.prompt_learner = PromptLearner(
                class_names, self.clip_model, tokenize,
                hparams["cipt_prompt_length"], hparams["cipt_prompt_init"],
            )
            self.text_encoder = CLIPTextEncoder(self.clip_model)
            # Only the learnable text context enters the optimizer.
            self.optimizer = self._make_prompt_optimizer(hparams, self.prompt_learner.parameters())
            self.trainable_parameter_count = sum(
                p.numel() for p in self.parameters() if p.requires_grad
            )
            self.frozen_parameter_count = sum(
                p.numel() for p in self.parameters() if not p.requires_grad
            )
            print("CIPTDCCL clip_ce: raw CLIP visual + learnable class prompts; "
                  "only CE, weight=1, trainable={}, frozen={}".format(
                      self.trainable_parameter_count, self.frozen_parameter_count))
            return

        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.objective_mode = objective
        if self.objective_mode == "legacy":
            if hparams.get("prompt_lr") is not None or hparams.get("freeze_prompt",False):
                self.optimizer = self._make_prompt_optimizer(hparams)
            return
        self.ind_mode = ind_mode
        self.ind_weight = ind_weight
        self.ind_grad_steps = ind_grad_steps
        self.ind_num_classes = num_classes
        self.use_ind = ind_mode != "none"
        if self.objective_mode == "env_anchor":
            self._init_env_anchor(num_classes, hparams)
            return

        self.fusion_mode = str(hparams.get("cipt_fusion_mode", "tda")).lower()
        self.inference_mode = str(hparams.get("cipt_env_inference", "e_only")).lower()
        if self.fusion_mode not in ("tda", "sigm"):
            raise ValueError("cipt_fusion_mode must be tda or sigm")
        if self.inference_mode not in ("e_only", "mean_logits", "mean_probs"):
            raise ValueError("cipt_env_inference must be e_only, mean_logits, or mean_probs")

        if self.fusion_mode == "sigm":
            # Preserve the existing _select_interventions selector exactly:
            # it calls self.tda(E, text) for each candidate/prompt. Swap only
            # the fusion operator; both training and optional fused inference
            # use the same module without changing the selector or loss.
            dim = self.causal_decomposition.causal_adapter.out_features
            self.tda = SemanticInteractionGuidance(
                dim,
                scale=float(hparams.get("cipt_sigm_scale", 1.0)),
                init_std=float(hparams.get("cipt_sigm_init_std", 0.02)),
            )
            # The parent constructs its optimizer before we replace TDA.
            # Rebuild it so SIGM parameters are optimized, not the old TDA.
            trainable = (p for p in self.parameters() if p.requires_grad)
            self.optimizer = self._make_prompt_optimizer(hparams, trainable)
            self.trainable_parameter_count = sum(
                p.numel() for p in self.parameters() if p.requires_grad
            )

        def coefficient(name, default):
            value = hparams.get(name)
            value = float(default if value is None else value)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(name + " must be finite and non-negative")
            return value

        # E classification is the unit-weight anchor of the new objective.
        # S uniformity and the other regularizers have separate coefficients;
        # do not inherit the source branch's duplicated E CE via 1+beta.
        self.e_cls_weight = coefficient("cipt_e_cls_weight", 1.0)
        configured_s_weight = coefficient("cipt_s_uniform_weight", self.beta)
        self.s_uniform_weight = configured_s_weight if self.use_de else 0.0
        self.env_kl_weight = coefficient("cipt_env_kl_weight", 0.1)
        self.fused_cls_weight = coefficient("cipt_fused_cls_weight", 0.0)
        self.env_kl_active = self.use_tda and self.env_kl_weight > 0.0
        self.fused_cls_active = self.use_tda and self.fused_cls_weight > 0.0
        self.env_active = self.env_kl_active or self.fused_cls_active

        if self.env_active or self.inference_mode != "e_only":
            if self.cipt_template_mode not in ("b5a", "b5c"):
                raise ValueError("env_kl requires class-agnostic b5a or b5c prompts")
            bank_size = self.text_features.full_intervention_features().shape[0]
            if self.env_kl_active and bank_size < 2:
                raise ValueError("env_kl requires at least two environment prompts")
            if (self.env_kl_active and self.prompt_selector_mode != "all"
                    and int(hparams["cipt_k"]) < 2):
                raise ValueError("env_kl requires cipt_k >= 2")

        print(
            "CIPTDCCL env_kl: fusion_mode={}, inference_mode={}, "
            "SIGM_trainable={}, E_CE_weight={}, S_uniform_weight={}, "
            "IND_weight={}, prompt_KL_weight={}, prompt_KL_active={}, "
            "fused_CE_weight={}, fused_CE_active={}, "
            "KL=ordered_pair_mean, detach=False, "
            "KL_warmup=0".format(
                self.fusion_mode, self.inference_mode,
                int(self.fusion_mode == "sigm"),
                self.e_cls_weight, self.s_uniform_weight,
                self.ind_weight,
                self.env_kl_weight, self.env_kl_active,
                self.fused_cls_weight, self.fused_cls_active,
            )
        )

        if hparams.get("prompt_lr") is not None or hparams.get("freeze_prompt",False):
            self.optimizer = self._make_prompt_optimizer(hparams)

    def _make_prompt_optimizer(self, hparams, parameters=None):
        from domainbed.lib.prompt_optimizer import build_prompt_optimizer
        optimizer = build_prompt_optimizer(self, hparams, parameters)
        self.trainable_parameter_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.frozen_parameter_count = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return optimizer

    def _init_env_anchor(self, num_classes, hparams):
        """Keep this branch independent of all legacy fusion configuration."""
        def coefficient(name, default):
            value = hparams.get(name)
            value = float(default if value is None else value)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(name + " must be finite and non-negative")
            return value

        self.env_constraint = str(hparams.get("cipt_env_constraint", "mcc")).lower()
        if self.env_constraint not in (
                "mcc", "relative_distance", "center_mse",
                "mean_template_mse", "none", "rd_mcc"):
            raise ValueError("cipt_env_constraint must be mcc, relative_distance, center_mse, mean_template_mse, none, or rd_mcc")
        if self.cipt_template_mode != "b5b" or self.prompt_selector_mode != "random":
            raise ValueError("env_anchor requires cipt_template_mode=b5b and cipt_selector_mode=random")
        self.inference_mode = str(hparams.get("cipt_env_inference", "e_only")).lower()
        if self.inference_mode != "e_only":
            raise ValueError("env_anchor requires cipt_env_inference=e_only")
        if self.use_tda:
            raise ValueError("env_anchor requires cipt_use_tda=false")
        self.env_kl_weight = coefficient("cipt_env_kl_weight", 0.0)
        self.fused_cls_weight = coefficient("cipt_fused_cls_weight", 0.0)
        if self.env_kl_weight != 0.0 or self.fused_cls_weight != 0.0:
            raise ValueError("env_anchor requires cipt_env_kl_weight=0 and cipt_fused_cls_weight=0")
        self.e_cls_weight = coefficient("cipt_e_cls_weight", 1.0)
        s_weight = coefficient("cipt_s_uniform_weight", self.beta)
        self.s_uniform_weight = s_weight if self.use_de else 0.0
        self.gamma = coefficient("cipt_gamma", self.gamma)
        self.env_loss_weight = coefficient("cipt_env_loss_weight", 1.0)
        self.joint_env = self.env_constraint == "rd_mcc"
        if self.joint_env and self.env_loss_weight:
            raise ValueError("rd_mcc requires cipt_env_loss_weight=0; set RD and MCC weights separately")
        self.rd_weight = (coefficient("cipt_rd_weight", 0.0) if self.joint_env
                          else self.env_loss_weight if self.env_constraint == "relative_distance" else 0.0)
        self.mcc_weight = (coefficient("cipt_mcc_weight", 0.0) if self.joint_env
                           else self.env_loss_weight if self.env_constraint == "mcc" else 0.0)
        # Independent classifier text switch: keep learnable CIPT prompts by
        # default; optionally replace them with frozen 80-template prototypes.
        # This does NOT alter the RD / Center-MSE teacher bank or formula.
        self.class_text_mode = str(
            hparams.get("cipt_class_text_mode", "learnable")
        ).lower()
        if self.class_text_mode not in ("learnable", "fixed80"):
            raise ValueError("cipt_class_text_mode must be learnable or fixed80")
        self.env_selection = str(hparams.get("cipt_env_selection", "entropy")).lower()
        if self.env_selection not in ("entropy", "random", "all"):
            raise ValueError("cipt_env_selection must be entropy, random or all")
        self.rd_anchor_mode = str(hparams.get("cipt_rd_anchor_mode", "full")).lower()
        if self.rd_anchor_mode not in ("full", "selected"):
            raise ValueError("cipt_rd_anchor_mode must be full or selected")
        topk = hparams.get("cipt_env_topk", 40)
        if self.env_selection == "all":
            if isinstance(topk, bool) or topk != 80:
                raise ValueError("cipt_env_selection=all requires cipt_env_topk=80")
            # No sampler is constructed, and all eighty indices are used.
            self.entropy_selector = None
            self.random_selector = None
            self.env_topk = 80
        elif self.env_selection == "entropy":
            self.entropy_selector = EntropyPromptSelector(topk)
            self.random_selector = None
            self.env_topk = self.entropy_selector.topk
        else:
            self.entropy_selector = None
            self.random_selector = RandomPromptSelector(topk)
            self.env_topk = self.random_selector.topk
        # center_mse uses the current selector's per-image indices (entropy,
        # random or all). mean_template_mse remains the original all-80 control.
        if self.env_constraint == "mean_template_mse" and self.env_selection != "all":
            raise ValueError("mean_template_mse requires all 80 official templates")
        self.env_active = (bool(self.rd_weight or self.mcc_weight) if self.joint_env
                           else self.env_constraint != "none" and self.env_loss_weight > 0.0)
        if self.joint_env:
            print(f"CIPT independent environment weights: RD={self.rd_weight}, MCC={self.mcc_weight}")
        self.fusion_mode = "none"
        self.env_kl_active = self.fused_cls_active = False

        bank = self.text_features.full_b5b_text_features()
        dim = self.causal_decomposition.causal_adapter.out_features
        if bank.shape != (num_classes, 80, dim) or bank.requires_grad:
            raise ValueError("env_anchor requires a frozen official text bank [C,80,D]")
        # Keep the original full-bank buffer for backward-compatible state
        # dictionaries. Selected-mode RD builds its per-image teacher only
        # after choosing J, using exactly the vectors in those relationships.
        with torch.no_grad():
            anchors = F.normalize(bank.detach().float().mean(dim=1), dim=-1)
        self.register_buffer("env_class_anchors", anchors)
        if self.class_text_mode == "fixed80":
            # No trainable text classifier: these context tokens are never
            # evaluated in env_anchor and must not enter the optimizer.
            self.text_features.prompt_learner.requires_grad_(False)

        # The inherited constructor creates TDA. Keep it inactive and frozen;
        # do not instantiate SIGM even if a previous YAML set fusion_mode=sigm.
        self.tda.requires_grad_(False)
        trainable = [p for p in self.parameters() if p.requires_grad]
        self.optimizer = self._make_prompt_optimizer(hparams, trainable)
        self.trainable_parameter_count = sum(p.numel() for p in trainable)
        self.frozen_parameter_count = sum(
            p.numel() for p in self.parameters() if not p.requires_grad
        )
        print("CIPTDCCL env_anchor: constraint={}, topk={}, env_weight={}, "
              "E_CE_weight={}, S_uniform_weight={}, IND_weight={}, "
              "fusion=none, inference=e_only, env_selection={}, selector={}, "
              "rd_anchor_mode={}, class_text_mode={}".format(
                  self.env_constraint, self.env_topk, self.env_loss_weight,
                  self.e_cls_weight, self.s_uniform_weight,
                  self.ind_weight, self.env_selection,
                  "frozen_CLIP_entropy" if self.env_selection == "entropy"
                  else ("per_image_random_without_replacement" if self.env_selection == "random"
                        else "all_80_without_selection"),
                  self.rd_anchor_mode, self.class_text_mode))

    def _class_text_features(self):
        """Class prototypes shared by E-CE, S-uniformity and e_only inference.

        fixed80 is the normalized ensemble of ALL 80 frozen official B5b
        class texts, not the trainable CoOp/CIPT class prompt. It is independent
        of the number of templates used for the environment loss.
        """
        if self.objective_mode == "env_anchor" and self.class_text_mode == "fixed80":
            return self.env_class_anchors
        return self.text_features.class_features()

    def _env_anchor_loss(self, visual, causal, labels):
        """Select without labels/E/S, then regularize differentiable E."""
        bank = self.text_features.full_b5b_text_features()
        scale = self.clip_model.logit_scale.exp().detach().float()
        if self.env_selection == "all":
            indices = torch.arange(80, device=visual.device, dtype=torch.long)
            indices = indices.unsqueeze(0).expand(visual.shape[0], -1)
            metrics = {"entropy_selector_active": visual.new_zeros(())}
        elif self.env_selection == "random":
            indices, metrics = self.random_selector(visual, bank)
        else:
            indices, metrics = self.entropy_selector(visual, bank, scale)
        terms = {}
        if self.mcc_weight:
            logits = class_prompt_logits(causal, bank, scale)
            logits = logits.gather(1, indices[:, :, None].expand(-1, -1, bank.shape[0]))
            terms["mcc"] = prompt_consistency_loss(logits.float())
        if self.rd_weight:
            terms["rd"] = relative_distance_loss(
                causal, self.env_class_anchors, bank, labels, indices,
                anchor_mode=self.rd_anchor_mode,
            )
        if self.env_constraint in ("center_mse", "mean_template_mse"):
            terms[self.env_constraint] = template_alignment_loss(
                causal, bank, labels, indices, mode=self.env_constraint,
            )
        return terms, metrics

    def _clip_ce_visual(self, images):
        # CLIP is frozen; leave gradient flow through the text encoder only.
        with torch.no_grad():
            return F.normalize(self.clip_model.encode_image(images).float(), dim=-1)

    def _clip_ce_logits(self, images):
        visual = self._clip_ce_visual(images)
        text = self.text_encoder(
            self.prompt_learner(), self.prompt_learner.tokenized_prompts
        )
        text = F.normalize(text.float(), dim=-1)
        scale = self.clip_model.logit_scale.exp().detach().float()
        return scale * visual @ text.t()

    def update(self, x, y, **kwargs):
        if self.objective_mode == "clip_ce":
            logits = self._clip_ce_logits(torch.cat(x))
            loss = F.cross_entropy(logits, torch.cat(y))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            return {
                "total_loss": loss.item(),
                "cipt_base_loss": loss.item(),
                "cipt_cls_loss": loss.item(),
                "clip_ce_loss": loss.item(),
            }
        if self.objective_mode == "legacy":
            return super().update(x, y, **kwargs)

        visual = self._visual(torch.cat(x))
        labels = torch.cat(y)
        causal, spurious = self.causal_decomposition(visual)
        class_features = self._class_text_features()
        causal_logits = self._logits(causal[:, None, :], class_features)[:, 0]
        zero = causal.new_zeros(())

        if self.use_de and self.s_uniform_weight > 0.0:
            spurious_logits = self._logits(spurious[:, None, :], class_features)[:, 0]
            loss_e, loss_s = decomposition_loss_terms(
                causal_logits, spurious_logits, labels
            )
        else:
            loss_e = F.cross_entropy(causal_logits, labels)
            loss_s = zero
        valid_classes = None
        if self.ind_mode == "original":
            loss_ind = independence_loss(causal, spurious)
        elif self.ind_mode == "condcov":
            loss_ind, valid_classes = conditional_covariance_loss(
                causal, spurious, labels, self.ind_num_classes,
            )
        elif self.ind_mode == "coopood":
            loss_ind = coopood_loss(causal, spurious, labels, self.ind_num_classes)
        else:
            loss_ind = zero
        base = (
            self.e_cls_weight * loss_e
            + self.s_uniform_weight * loss_s
            + self.ind_weight * loss_ind
        )

        loss_env = zero
        loss_fused_cls = zero
        env_shift = zero
        env_spread = zero
        env_l2_shift = zero
        env_spread_l2 = zero
        env_pred_agreement = zero
        selector_metrics = self._empty_selector_metrics(causal, prompt_count=0)
        anchor_mode = self.objective_mode == "env_anchor"
        anchor_metrics = {}
        anchor_terms = {}
        joint_mode = anchor_mode and self.joint_env
        if anchor_mode:
            if self.env_active:
                anchor_terms, selection_metrics = self._env_anchor_loss(visual, causal, labels)
                loss_env = sum(anchor_terms.values()) if joint_mode else next(iter(anchor_terms.values()))
                selector_metrics["prompt_count"] = causal.new_tensor(float(self.env_topk))
                anchor_metrics.update(self._selector_metric_items(selection_metrics))
            else:
                anchor_metrics["entropy_selector_active"] = 0.0
            anchor_metrics.update({
                "env_loss": loss_env.item(),
                "env_mcc_loss": anchor_terms.get("mcc", zero).item(),
                "env_rd_loss": anchor_terms.get("rd", zero).item(),
                "env_center_mse_loss": loss_env.item() if self.env_constraint == "center_mse" else 0.0,
                "env_mean_template_mse_loss": loss_env.item() if self.env_constraint == "mean_template_mse" else 0.0,
                "env_loss_w": self.env_loss_weight if self.env_active else 0.0,
                "env_topk": float(self.env_topk),
                "env_all_templates_active": float(self.env_active and self.env_selection == "all"),
                "env_anchor_active": float(self.env_active),
                "random_selector_active": float(self.env_active and self.env_selection == "random"),
                "env_rd_selected_anchor": float(
                    self.rd_weight > 0
                    and self.rd_anchor_mode == "selected"
                ),
            })
        elif self.env_active:
            # Selection is label-free. Gathered features retain the E/TDA graph;
            # share one fusion pass for CE and MCC, keeping each prompt separate.
            interventions, selector_metrics = self._select_interventions(
                visual, causal, class_features, labels=None
            )
            prompt_logits = self._logits(interventions, class_features)
            if self.fused_cls_active:
                # Each environment predicts the true class using the same
                # learnable class-text anchors. Average CE, not fused features.
                loss_fused_cls = cipt_classification_loss(prompt_logits, labels)
            if self.env_kl_active:
                loss_env = prompt_consistency_loss(prompt_logits)
            with torch.no_grad():
                unit_z = F.normalize(interventions.float(), dim=-1)
                unit_e = F.normalize(causal.float(), dim=-1)[:, None, :]
                env_shift = (1.0 - (unit_z * unit_e).sum(dim=-1)).mean()
                # Zero when all prompts produce the same normalized feature.
                env_spread = (
                    unit_z - unit_z.mean(dim=1, keepdim=True)
                ).square().sum(dim=-1).mean()
                # Raw-space diagnostics complement the normalized measurements.
                raw_z = interventions.float()
                env_l2_shift = (raw_z - causal.float()[:, None, :]).norm(dim=-1).mean()
                env_spread_l2 = (
                    raw_z - raw_z.mean(dim=1, keepdim=True)
                ).square().sum(dim=-1).mean()
                env_pred_agreement = (
                    prompt_logits.argmax(dim=-1)
                    == causal_logits.argmax(dim=-1)[:, None]
                ).float().mean()

        loss_con, valid_fraction, con_weight, neighbor_stats = (
            self._causal_contrastive_loss(
                visual, causal, labels, y, domain_batches=kwargs.get("d"),
            )
        )
        loss_rd = anchor_terms.get("rd", zero)
        loss_mcc = anchor_terms.get("mcc", zero)
        if joint_mode:
            env_term = self.rd_weight * loss_rd + self.mcc_weight * loss_mcc
        else:
            env_term = (self.env_loss_weight if anchor_mode else self.env_kl_weight) * loss_env
        if anchor_mode:
            anchor_metrics["env_loss_term"] = env_term.item()
        fused_cls_term = self.fused_cls_weight * loss_fused_cls
        base = base + fused_cls_term
        total = base + con_weight * loss_con + env_term
        grad_metrics = {}
        if kwargs.get("step") in self.ind_grad_steps:
            grad_metrics = ind_gradient_diagnostics(
                causal, spurious, loss_e, loss_s, loss_rd, loss_ind, self.ind_weight,
            )
            if joint_mode and (record := getattr(self, "record_joint_gradients", None)):
                components = {
                    "e_cls": (loss_e, self.e_cls_weight),
                    "s_uniform": (loss_s, self.s_uniform_weight),
                    "condcov": (loss_ind, self.ind_weight),
                    "rd": (loss_rd, self.rd_weight),
                    "mcc": (loss_mcc, self.mcc_weight),
                }
                record(joint_gradient_diagnostics(self, causal, spurious, components))

        if self.debug_shapes:
            print(
                "CIPTDCCL {} shapes: E={} S={} class_logits={} "
                "prompt_logits={} fused_CE_active={}".format(
                    self.objective_mode,
                    tuple(causal.shape), tuple(spurious.shape),
                    tuple(causal_logits.shape),
                    tuple(prompt_logits.shape) if self.env_active and not anchor_mode else None,
                    self.fused_cls_active,
                )
            )

        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()

        total_value, e_value, s_value, ind_value, con_value = (
            value.item() for value in (total, loss_e, loss_s, loss_ind, loss_con)
        )
        ind_metrics = feature_statistics(causal, spurious, valid_classes)
        if self.use_ind:
            name = "original_ind" if self.ind_mode == "original" else self.ind_mode
            ind_metrics[f"loss_{name}"] = ind_value
        supcon_metrics = {}
        if anchor_mode and (joint_mode or self.contrastive_type == "clip_guided_supcon"):
            components = {
                "e_cls": (e_value, self.e_cls_weight), "s_uniform": (s_value, self.s_uniform_weight),
                "condcov": (ind_value, self.ind_weight),
                "rd": (anchor_metrics.get("env_rd_loss", 0.0), self.rd_weight if joint_mode else self.env_loss_weight),
                "contrastive": (con_value, con_weight),
            }
            supcon_metrics = {"loss_contrastive": con_value, "tr_loss": total_value}
            if joint_mode:
                components["mcc"] = (anchor_metrics["env_mcc_loss"], self.mcc_weight)
                supcon_metrics["loss_mcc"] = anchor_metrics["env_mcc_loss"]
            for name, (value, weight) in components.items():
                supcon_metrics[f"weight_{name}"] = weight
                supcon_metrics[f"weighted_{name}"] = weight * value
        return {
            **anchor_metrics,
            **ind_metrics,
            **supcon_metrics,
            **grad_metrics,
            **{name: value.item() for name, value in neighbor_stats.items()},
            **self._selector_metric_items(selector_metrics),
            "total_loss": total_value,
            "loss_total": total_value,
            "loss_e_cls": e_value,
            "loss_s_uniform": s_value,
            "loss_rd": anchor_metrics.get("env_rd_loss", 0.0),
            "loss_clip_contrast": con_value if self.contrastive_type in (
                "clip_guided_cross_domain", "clip_guided_supcon"
            ) else 0.0,
            "ind_weight": self.ind_weight,
            "cipt_base_loss": base.item(),
            # Compatibility diagnostics only; DE is NOT added again to total.
            "cipt_cls_loss": e_value,
            "cipt_de_loss": (loss_e + loss_s).item() if self.use_de else 0.0,
            "cipt_de_orig_loss": (loss_e + loss_s).item() if self.use_de else 0.0,
            "cipt_de_aug_loss": 0.0,
            "cipt_ind_loss": ind_value if self.ind_mode == "original" else 0.0,
            "causal_consistency_loss": loss_env.item(),
            "dccl_contrastive_loss": con_value,
            "contrastive_weight_eff": float(con_weight),
            "contrastive_valid_anchor_fraction": valid_fraction.item(),
            "pre_cl_loss": 0.0,
            "reg_loss": 0.0,
            "mean_e_norm": causal.norm(dim=-1).mean().item(),
            "mean_s_norm": spurious.norm(dim=-1).mean().item(),
            "mean_es_cosine": F.cosine_similarity(causal, spurious, dim=-1).mean().item(),
            "ablation_de_enabled": float(self.use_de),
            "ablation_ind_enabled": float(self.use_ind),
            "ablation_tda_enabled": float(self.use_tda),
            "ablation_contrastive_enabled": float(self.use_contrastive),
            # Explicit runtime proof of which classifier was used. For fixed80
            # E/S CE and E-only inference use frozen mean B5b class vectors,
            # while the RD teacher and its all/entropy selector are unchanged.
            "class_text_fixed80_active": float(
                anchor_mode and self.class_text_mode == "fixed80"
            ),
            "class_text_learnable_active": float(
                anchor_mode and self.class_text_mode == "learnable"
            ),
            "e_cls_loss": e_value,
            "fused_cls_loss": loss_fused_cls.item(),
            "s_uni_loss": s_value,
            "env_kl_loss": loss_env.item() if not anchor_mode else 0.0,
            "e_cls_w": self.e_cls_weight,
            "fused_cls_w": self.fused_cls_weight if self.fused_cls_active else 0.0,
            "s_uni_w": self.s_uniform_weight,
            "env_kl_w": self.env_kl_weight if self.env_kl_active else 0.0,
            "e_cls_term": (self.e_cls_weight * loss_e).item(),
            "fused_cls_term": fused_cls_term.item(),
            "s_uni_term": (self.s_uniform_weight * loss_s).item(),
            "env_kl_term": env_term.item() if not anchor_mode else 0.0,
            "env_shift": env_shift.item(),
            "env_spread": env_spread.item(),
            "env_l2_shift": env_l2_shift.item(),
            "env_spread_l2": env_spread_l2.item(),
            "env_pred_agreement": env_pred_agreement.item(),
            "sigm_active": float(self.fusion_mode == "sigm"),
            "inference_fused": float(self.inference_mode != "e_only"),
            "env_active": float(self.env_active),
            "env_kl_active": float(self.env_kl_active),
            "fused_cls_active": float(self.fused_cls_active),
            "e_only_infer": float(self.inference_mode == "e_only"),
        }

    def predict(self, x):
        if self.objective_mode == "clip_ce":
            return self._clip_ce_logits(x)
        if self.objective_mode == "legacy":
            return super().predict(x)
        return self._predict_from_visual(self._visual(x))

    def encode_eval_visual(self, x):
        self._require_eval_visual_cache_mode()
        with torch.no_grad():
            return self.clip_model.encode_image(x)

    def predict_from_eval_visual(self, raw_visual):
        self._require_eval_visual_cache_mode()
        return self._predict_from_visual(F.normalize(raw_visual.float(), dim=-1))

    def _require_eval_visual_cache_mode(self):
        if self.training or self.objective_mode != "env_anchor" or self.inference_mode != "e_only":
            raise ValueError("Cached visual prediction is only supported for env_anchor E-only evaluation")

    def _predict_from_visual(self, visual):
        causal, _ = self.causal_decomposition(visual)
        class_features = self._class_text_features()
        if self.inference_mode == "e_only":
            # Original env_kl deployment: no text selection/fusion at test time.
            return self._logits(causal[:, None, :], class_features)[:, 0]

        # Inference ablations are explicitly opt-in. Never use target labels.
        interventions, _ = self._select_interventions(
            visual, causal, class_features, labels=None
        )
        prompt_logits = self._logits(interventions, class_features)
        if self.inference_mode == "mean_logits":
            return prompt_logits.mean(dim=1)
        # Log probabilities produce the same argmax as mean softmax probabilities.
        # logsumexp avoids underflow with CLIP's high logit scale.
        return (
            torch.logsumexp(F.log_softmax(prompt_logits, dim=-1), dim=1)
            - math.log(prompt_logits.shape[1])
        )

    def predict_embed(self, x):
        if self.objective_mode == "clip_ce":
            return self._clip_ce_visual(x)
        return super().predict_embed(x)


