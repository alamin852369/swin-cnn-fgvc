"""Tensor placement, numeric precision and data loading shared by every entry point."""

import contextlib

import torch
from torch.utils.data import DataLoader

from utils.repro import seed_worker

PRECISIONS = ("fp32", "bf16")


def default_placement():
    """Where the model and its inputs live: the active PyTorch backend, else the default."""
    backend = getattr(torch, "accelerator", None)
    if backend is not None and backend.is_available():
        return backend.current_accelerator()
    return torch.get_default_device()


def synchronize(placement):
    """Wait for queued work to finish, so wall-clock timings cover the whole forward pass."""
    backend = getattr(torch, "accelerator", None)
    if backend is not None and backend.is_available() and placement.type == backend.current_accelerator().type:
        backend.synchronize()


def autocast(placement, precision):
    """Mixed-precision context for the forward pass; a no-op for fp32."""
    if precision == "fp32":
        return contextlib.nullcontext()
    return torch.autocast(placement.type, dtype=torch.bfloat16)


def default_workers():
    """Number of loader processes: half the intra-op threads, at most 8."""
    return min(8, max(0, torch.get_num_threads() // 2))


def make_loader(dataset, batch_size, shuffle, workers=None, seed=0, drop_last=False):
    """DataLoader whose order and per-worker random streams follow from `seed`.

    Re-seed `loader.generator` at the start of every epoch (see train.py) to make each epoch,
    and so a resumed run, independent of what came before.
    """
    workers = default_workers() if workers is None else workers
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      drop_last=drop_last, generator=generator, worker_init_fn=seed_worker)


def to_placement(batch, placement):
    """Move every tensor of a batch dict to `placement`."""
    return {k: v.to(placement, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
