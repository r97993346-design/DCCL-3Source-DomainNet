"""Opt-in Prompt learning-rate groups; no changes to model forwards or losses."""
import math
from domainbed.optimizers import get_optimizer

def prompt_module(model):
    if hasattr(model,"text_features") and hasattr(model.text_features,"prompt_learner"):
        return model.text_features.prompt_learner
    if hasattr(model,"prompt_learner"):
        return model.prompt_learner
    return None

def build_prompt_optimizer(model,hparams,parameters=None):
    base_lr=float(hparams["lr"])
    requested=hparams.get("prompt_lr")
    freeze=hparams.get("freeze_prompt",False)
    if not isinstance(freeze,bool):raise ValueError("freeze_prompt must be a boolean")
    rate=base_lr if requested is None else float(requested)
    if not math.isfinite(base_lr) or base_lr<=0 or not math.isfinite(rate) or rate<=0:
        raise ValueError("lr and prompt_lr must be finite and positive; use freeze_prompt to freeze")
    module=prompt_module(model)
    if module is None and (requested is not None or freeze):raise ValueError("Prompt module not found")
    if freeze:module.requires_grad_(False)
    named=list(model.named_parameters())
    names={id(p):name for name,p in named}
    trainable=[p for p in (model.parameters() if parameters is None else parameters) if p.requires_grad]
    prompt_ids={id(p) for p in module.parameters()} if module is not None else set()
    ordinary=[p for p in trainable if id(p) not in prompt_ids]
    context=[p for p in trainable if id(p) in prompt_ids]
    if not trainable:raise ValueError("No trainable parameters remain after freeze_prompt")
    before=[id(p) for p in trainable]
    expected_before={id(p) for p in model.parameters() if p.requires_grad}
    if len(before)!=len(set(before)) or set(before)!=expected_before:raise ValueError("Requested parameters omit or duplicate trainable parameters")
    # Preserve the old single-group ordering/state layout when both options are omitted.
    if requested is None and not freeze:
        optimizer=get_optimizer(hparams["optimizer"],trainable,lr=base_lr,weight_decay=hparams["weight_decay"])
        optimizer.param_groups[0]["group_name"]="all"
    else:
        groups=[]
        if ordinary:groups.append(dict(params=ordinary,lr=base_lr,group_name="non_prompt"))
        if context:groups.append(dict(params=context,lr=rate,group_name="prompt"))
        optimizer=get_optimizer(hparams["optimizer"],groups,lr=base_lr,weight_decay=hparams["weight_decay"])
    actual=[id(p) for g in optimizer.param_groups for p in g["params"]]
    expected={id(p) for p in model.parameters() if p.requires_grad}
    if len(actual)!=len(set(actual)) or set(actual)!=expected:raise ValueError("Optimizer groups omit or duplicate trainable parameters")
    model.prompt_optimizer_report=dict(requested_prompt_lr=requested,effective_prompt_lr=rate if context else 0.,freeze_prompt=freeze,prompt_trainable=bool(context),coverage_verified=True,groups=[dict(name=g["group_name"],initial_lr=g["lr"],tensor_count=len(g["params"]),parameter_count=sum(p.numel() for p in g["params"]),parameter_names=[names[id(p)] for p in g["params"]]) for g in optimizer.param_groups])
    return optimizer
