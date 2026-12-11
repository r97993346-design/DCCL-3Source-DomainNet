"""Observe RD/MCC and decomposition gradients on common, ordered coordinates."""

import torch


PAIRS = (
    ("e_cls", "center_mse"), ("condcov", "center_mse"),
    ("e_cls", "s_uniform"), ("e_cls", "condcov"), ("s_uniform", "condcov"),
    ("rd", "mcc"),
    ("e_cls", "rd"), ("e_cls", "mcc"),
    ("condcov", "rd"), ("condcov", "mcc"),
    ("s_uniform", "rd"), ("s_uniform", "mcc"),
    ("e_cls", "joint"), ("decomposition", "joint"),
)


def _summarize(vectors, terms):
    zero = torch.zeros_like(next(vector for vector in vectors.values() if vector is not None))
    weighted = {
        name: (vectors[name] * weight if vectors[name] is not None else zero)
        for name, (_, weight) in terms.items()
    }
    weighted["joint"] = weighted["rd"] + weighted["mcc"] + weighted["center_mse"]
    weighted["decomposition"] = weighted["e_cls"] + weighted["s_uniform"] + weighted["condcov"]
    weighted["total"] = weighted["decomposition"] + weighted["joint"]
    lengths = {name: float(vector.norm()) for name, vector in weighted.items()}
    denominator = sum(lengths[name] for name in terms)
    norms = {
        name: dict(
            raw=None if vectors[name] is None else float(vectors[name].norm()),
            weighted=lengths[name],
            share_of_component_norms=lengths[name] / denominator if denominator else None,
            ratio_to_total_norm=lengths[name] / lengths["total"] if lengths["total"] else None,
        )
        for name in terms
    }
    norms.update({name: dict(weighted=lengths[name]) for name in ("joint", "decomposition", "total")})
    for name in ("e_cls", "decomposition"):
        norms["joint"][f"ratio_to_{name}"] = lengths["joint"] / lengths[name] if lengths[name] else None
    cosine = {}
    for left, right in PAIRS:
        key = f"{left}_vs_{right}"
        if not lengths[left] or not lengths[right]:
            cosine[key] = None
        else:
            similarity = (weighted[left] / lengths[left]).dot(weighted[right] / lengths[right])
            cosine[key] = float(similarity.clamp(-1, 1))
    return norms, cosine


def joint_gradient_diagnostics(model, causal, spurious, terms):
    # Use the same parameter order for every term. An unused coordinate in a
    # partially connected vector is zero; a fully disconnected vector is None.
    named = [(name, tensor) for name, tensor in model.named_parameters() if tensor.requires_grad]
    e_path = {id(tensor) for tensor in model.causal_decomposition.causal_adapter.parameters()}
    layout = {
        "E": (0,),
        "S": (1,),
        "E_path_parameters": tuple(i for i, (_, tensor) in enumerate(named, 2) if id(tensor) in e_path),
        "trainable_parameters": tuple(range(2, len(named) + 2)),
    }
    targets = (causal, spurious, *(tensor for _, tensor in named))
    vectors = {space: {} for space in layout}
    for name, (loss, weight) in terms.items():
        gradients = (torch.autograd.grad(loss, targets, allow_unused=True, retain_graph=True)
                     if loss.requires_grad and weight else (None,) * len(targets))
        with torch.no_grad():
            for space, indices in layout.items():
                vectors[space][name] = (
                    torch.cat([
                        (gradients[i] if gradients[i] is not None else torch.zeros_like(targets[i]))
                        .detach().float().flatten() for i in indices
                    ]) if any(gradients[i] is not None for i in indices) else None
                )
    record = {"norms": {}, "cosines": {}}
    with torch.no_grad():
        for space, per_term in vectors.items():
            if any(vector is not None for vector in per_term.values()):
                record["norms"][space], record["cosines"][space] = _summarize(per_term, terms)
    return record
