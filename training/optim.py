"""Optimizer parameter groups and the learning-rate schedule.

Groups: backbone vs. new layers (the backbone learning rate is lr * backbone_lr_mult), each
split into decayed weights and non-decayed parameters (biases, normalization layers, gates,
position tables).
"""

import math

import torch.optim as optim

OPTIMIZERS = ("sgd", "adamw")


def param_groups(model, weight_decay, backbone_lr_mult=1.0):
    skip = model.backbone.no_weight_decay_names() if model.backbone is not None else set()
    buckets = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        in_backbone = name.startswith("backbone.")
        no_decay = p.ndim <= 1 or name.removeprefix("backbone.") in skip
        buckets.setdefault((in_backbone, no_decay), []).append(p)
    groups = []
    for (in_backbone, no_decay), params in sorted(buckets.items()):
        groups.append({"params": params, "name": f"{'backbone' if in_backbone else 'new'}/{'no_decay' if no_decay else 'decay'}",
                       "lr_mult": backbone_lr_mult if in_backbone else 1.0,
                       "weight_decay": 0.0 if no_decay else weight_decay})
    return groups


def build_optimizer(name, groups, lr, momentum=0.9):
    if name == "sgd":
        return optim.SGD(groups, lr=lr, momentum=momentum)
    if name == "adamw":
        return optim.AdamW(groups, lr=lr)
    raise ValueError(f"Unknown optimizer '{name}'; choose from {OPTIMIZERS}")


def cosine_with_warmup(step, total_steps, warmup_steps):
    """Learning-rate factor of optimizer step `step`: linear warmup, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
