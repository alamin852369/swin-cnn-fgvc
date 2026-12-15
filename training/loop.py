"""One training epoch with gradient accumulation and a per-optimizer-step schedule."""

from tqdm import tqdm

from training.losses import compute_loss
from utils.runtime import autocast, to_placement


def train_one_epoch(model, loader, optimizer, lr_at, state, weights, placement, precision="fp32",
                    accum_steps=1, desc="train", on_step=None):
    """Train for one pass over `loader`.

    lr_at(step) gives the base learning rate of optimizer step `step`; every parameter group
    uses it times its lr_mult. state["step"] counts optimizer steps across epochs. Gradients
    of accum_steps batches add up before each step; the last group of an epoch may be smaller
    and is scaled by its own size. on_step(step, lr, loss, top1), if given, is called after every
    optimizer step with the mean loss and the accuracy (%) of the batches in that step.
    """
    model.train()
    n_batches = len(loader)
    sums, correct, seen = {}, 0, 0
    group_loss, group_correct, group_seen = 0.0, 0, 0
    lr = None
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        batch = to_placement(batch, placement)
        labels = batch["label"]
        with autocast(placement, precision):
            out = model(batch.get("image"), features=batch.get("features"))
        loss, terms = compute_loss(out, labels, weights)
        group_size = min(accum_steps, n_batches - (i // accum_steps) * accum_steps)
        (loss / group_size).backward()
        n = labels.shape[0]
        hits = (out["logits"].argmax(1) == labels).sum().item()
        group_loss, group_correct, group_seen = group_loss + loss.item() * n, group_correct + hits, group_seen + n

        if (i + 1) % accum_steps == 0 or (i + 1) == n_batches:
            lr = lr_at(state["step"])
            for g in optimizer.param_groups:
                g["lr"] = lr * g["lr_mult"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
            if on_step is not None:
                on_step(state["step"], lr, group_loss / group_seen, 100.0 * group_correct / group_seen)
            group_loss, group_correct, group_seen = 0.0, 0, 0

        seen += n
        correct += hits
        sums["loss"] = sums.get("loss", 0.0) + loss.item() * n
        for k, v in terms.items():
            sums[f"loss_{k}"] = sums.get(f"loss_{k}", 0.0) + v * n
    stats = {k: v / max(1, seen) for k, v in sums.items()}
    stats["top1"] = 100.0 * correct / max(1, seen)
    stats["lr"] = lr
    return stats

