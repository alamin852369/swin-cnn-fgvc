"""Training objective.

loss = CE(main) + aux * CE(local head) + align * MSE(A, tanh(channel mean of F)) + base * CE(base head)

The auxiliary and alignment terms exist for hybrid modes, the base term for confidence
routing. With detach_align_target the alignment term trains the local branch only, instead of
also pulling the global map towards the local one (the original formulation).
"""

from dataclasses import asdict, dataclass

import torch.nn.functional as F


@dataclass
class LossWeights:
    aux: float = 1.0
    align: float = 1.0
    base: float = 1.0
    detach_align_target: bool = False

    def as_dict(self):
        return asdict(self)


def compute_loss(out, labels, weights):
    """Return (total loss, {term: float})."""
    terms = {"main": F.cross_entropy(out["logits"].float(), labels)}
    loss = terms["main"]
    if "global_map" in out:
        terms["aux"] = F.cross_entropy(out["local_logits"].float(), labels)
        target = out["global_map"].detach() if weights.detach_align_target else out["global_map"]
        terms["align"] = F.mse_loss(out["local_map"].float(), target.float())
        loss = loss + weights.aux * terms["aux"] + weights.align * terms["align"]
    if "base_logits" in out:
        terms["base"] = F.cross_entropy(out["base_logits"].float(), labels)
        loss = loss + weights.base * terms["base"]
    return loss, {k: v.item() for k, v in terms.items()}
