"""Access to intermediate representations: forward-hook recording, Grad-CAM and patch maps.

Grad-CAM (Selvaraju et al., 2017) is computed on the global feature map (the backbone output)
for the predicted class, or for given targets, of the chosen head. It is batched: every image's
score depends on that image only, so one backward pass gives all maps.
"""

import torch
import torch.nn.functional as F


class FeatureRecorder:
    """Context manager storing the outputs of named modules during forward passes.

        with FeatureRecorder({"global": model.backbone, "fusion": model.fusion}) as rec:
            model(images)
        rec.outputs["global"]
    """

    def __init__(self, modules, detach=True):
        self.modules = {k: m for k, m in modules.items() if m is not None}
        self.detach = detach
        self.outputs = {}
        self._handles = []

    def _hook(self, name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            self.outputs[name] = value.detach() if self.detach else value
        return hook

    def __enter__(self):
        self._handles = [m.register_forward_hook(self._hook(k)) for k, m in self.modules.items()]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []


def normalize_maps(maps, eps=1e-8):
    """Min-max normalize each map of a (B, H, W) tensor to [0, 1]."""
    flat = maps.flatten(1)
    lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    return ((flat - lo) / (hi - lo + eps)).view_as(maps)


def upsample(maps, size, mode="bilinear"):
    """(B, h, w) -> (B, *size)."""
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(maps.unsqueeze(1).float(), size=size, mode=mode, **kwargs)[:, 0]


def grad_cam(model, images, targets=None, head="logits"):
    """Grad-CAM maps (B, H_in, W_in) in [0, 1] and the detached model outputs.

    Works for frozen backbones too: the hook makes the backbone output a leaf that requires
    grad, so gradients reach the feature map without flowing into the backbone.
    """
    if model.backbone is None:
        raise ValueError("Grad-CAM needs a global branch")
    store = {}

    def hook(module, inputs, output):
        output = output.detach().requires_grad_(True)
        store["features"] = output
        return output

    handle = model.backbone.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out = model(images, route=False)
            logits = out[head].float()
            targets = logits.argmax(1) if targets is None else targets
            score = logits.gather(1, targets[:, None]).sum()
            grad, = torch.autograd.grad(score, store["features"])
    finally:
        handle.remove()
    feats = store["features"].detach().float()
    weights = grad.float().mean(dim=(2, 3), keepdim=True)          # channel weights: pooled gradients
    cam = F.relu((weights * feats).sum(dim=1))                       # (B, h, w)
    cam = normalize_maps(upsample(cam, images.shape[-2:]))
    return cam, {k: v.detach() for k, v in out.items()}


def patch_maps(out, size=None):
    """Local map A of a forward output, min-max normalized; upsampled when size is given."""
    if "local_map" not in out:
        return None
    maps = out["local_map"].detach().float()
    if size is not None:
        maps = upsample(maps, size, mode="nearest")
    return normalize_maps(maps)
