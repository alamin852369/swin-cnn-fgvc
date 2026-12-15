"""Loading checkpoints, including those written by the original SwinCNN code.

Original checkpoints use the attribute names swin_base_model / cnn_model / out_conv and a
config with use_patch_module / use_fusion_conv (or no config at all: CUB, Swin-L, full model).
They are converted on load; their fusion conv had no padding, which head_conv_padding = 0
reproduces exactly.
"""

import pickle

import torch

from models.hybrid import DEFAULT_CONFIG, FGVCModel

LEGACY_CONFIG = {"dataset": "cub", "num_classes": 200, "backbone": "swin_l", "top_k": 50,
                 "use_patch_module": True, "use_fusion_conv": True}
LEGACY_PREFIXES = (("swin_base_model.features.model.", "backbone.model."),
                   ("cnn_model.", "local_branch."),
                   ("out_conv.", "head_conv."))


def is_legacy(state_dict):
    return any(k.startswith(("swin_base_model.", "cnn_model.", "out_conv.")) for k in state_dict)


def convert_legacy_config(old):
    old = {**LEGACY_CONFIG, **(old or {})}
    return {"dataset": old["dataset"], "num_classes": old["num_classes"], "backbone": old["backbone"],
            "top_k": old["top_k"], "mode": "swin_cnn" if old["use_patch_module"] else "swin_only",
            "head_conv": old["use_fusion_conv"], "head_conv_padding": 0}


def convert_legacy_state(state_dict):
    converted = {}
    for key, value in state_dict.items():
        for old, new in LEGACY_PREFIXES:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        converted[key] = value
    return converted


def read_checkpoint(path, placement=None):
    """torch.load with weights_only=True; files from the original code hold NumPy scalars and
    need the full unpickler. Only load files you trust."""
    try:
        return torch.load(path, map_location=placement, weights_only=True)
    except pickle.UnpicklingError:
        return torch.load(path, map_location=placement, weights_only=False)


def load_checkpoint(path, placement=None):
    """Rebuild the model a checkpoint was trained with and load its weights.

    Returns (model in eval mode, config, raw checkpoint dict).
    """
    ckpt = read_checkpoint(path, placement)
    state_dict, config = ckpt["state_dict"], ckpt.get("config")
    if is_legacy(state_dict):
        config, state_dict = convert_legacy_config(config), convert_legacy_state(state_dict)
    config = {**DEFAULT_CONFIG, **config}
    model = FGVCModel(config, pretrained=False)  # all weights come from the checkpoint
    model.load_state_dict(state_dict)
    if placement is not None:
        model.to(placement)
    model.eval()
    return model, config, ckpt
