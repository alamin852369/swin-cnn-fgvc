"""Checkpoint files.

best.pth  weights of the selected epoch (validation accuracy, or the final epoch), with config
last.pth  weights, optimizer, schedule position, random state and history, for --resume

Both load with torch.load(weights_only=True).
"""

import os
from pathlib import Path

import torch


def save_checkpoint(path, model, config, epoch, **extra):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"epoch": epoch, "config": config, "state_dict": model.state_dict(), **extra}, tmp)
    os.replace(tmp, path)
