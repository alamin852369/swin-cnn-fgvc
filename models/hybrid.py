"""FGVCModel: global backbone, local patch-wise CNN, and how the two are combined.

Modes (`config["mode"]`):
  swin_cnn                additive fusion of the top-k local map (SwinCNN)
  swin_only               global branch alone (the selected --backbone)
  cnn_only                local patch-wise CNN alone (its pooled class maps are the logits)
  concat_fusion           1x1 conv over the global map and all local class maps
  cross_attention_fusion  gated cross-attention from global positions to local tokens
  confidence_routing      a global-only base head answers when it is confident; images whose
                          normalized predictive entropy exceeds route_threshold are passed to
                          the local branch and the additive-fusion head

Every forward returns a dict:
  logits          prediction of the model (routed at inference for confidence_routing)
  local_logits    auxiliary head of the local branch (pooled class maps)
  local_map       A = tanh(mean of the top-k class maps), (B, H, W)
  global_map      tanh(channel mean of the global map), (B, H, W): alignment target
  base_logits     global-only head of confidence_routing
  refined_logits  fusion head of confidence_routing, for all images (training, route=False)
  routed          bool (B,): images sent to the local branch (routed inference)
"""

import torch
import torch.nn as nn

from models.backbones import STRIDES, Backbone
from models.cnn import PatchCNN
from models.fusion import build_fusion

MODES = {
    "swin_cnn": {"arch": "hybrid", "fusion": "add", "routing": False},
    "swin_only": {"arch": "global", "fusion": None, "routing": False},
    "cnn_only": {"arch": "local", "fusion": None, "routing": False},
    "concat_fusion": {"arch": "hybrid", "fusion": "concat", "routing": False},
    "cross_attention_fusion": {"arch": "hybrid", "fusion": "cross_attention", "routing": False},
    "confidence_routing": {"arch": "hybrid", "fusion": "add", "routing": True},
}

DEFAULT_CONFIG = {
    "dataset": "cub",
    "num_classes": 200,
    "mode": "swin_cnn",
    "backbone": "swin_l",
    "top_k": 50,
    "head_conv": True,          # 3x3 stride-2 conv before pooling (the "fusion conv" ablation)
    "head_conv_padding": 1,     # 1 keeps every border patch; 0 reproduces the original layer
    "attn_dim": 256,
    "attn_heads": 8,
    "route_threshold": 0.5,     # normalized entropy above which an image is routed
    "frozen_backbone": False,
}


def normalized_entropy(logits):
    """Predictive entropy divided by log(num_classes), in [0, 1]."""
    logp = torch.log_softmax(logits.float(), dim=1)
    return -(logp.exp() * logp).sum(1) / torch.log(torch.tensor(float(logits.shape[1])))


class FGVCModel(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        config = {**DEFAULT_CONFIG, **config}
        if config["mode"] not in MODES:
            raise ValueError(f"Unknown mode '{config['mode']}'; choose from {sorted(MODES)}")
        self.config = config
        spec = MODES[config["mode"]]
        self.arch, self.routing = spec["arch"], spec["routing"]
        num_classes = config["num_classes"]
        self.top_k = min(config["top_k"], num_classes)
        self.route_threshold = config["route_threshold"]
        self.frozen_backbone = config["frozen_backbone"] and self.arch != "local"

        self.backbone = self.local_branch = self.fusion = None
        self.head_conv = self.classifier = self.base_classifier = None

        if self.arch == "local":
            stride = STRIDES.get(config["backbone"], 32)
        else:
            self.backbone = Backbone(config["backbone"], pretrained=pretrained)
            channels, stride = self.backbone.out_channels, self.backbone.stride
            if self.frozen_backbone:
                self.backbone.requires_grad_(False)
            if config["head_conv"]:
                self.head_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2,
                                           padding=config["head_conv_padding"])
            self.classifier = nn.Linear(channels, num_classes)
            if self.routing:
                self.base_classifier = nn.Linear(channels, num_classes)
        if self.arch != "global":
            # Patch size = backbone stride, so both branches share one grid
            self.local_branch = PatchCNN(num_classes, patch_size=stride)
        if self.arch == "hybrid":
            self.fusion = build_fusion(spec["fusion"], channels, num_classes,
                                       config["attn_dim"], config["attn_heads"])

    @property
    def needs_images(self):
        """Whether forward reads pixels even when global features are given."""
        return self.local_branch is not None

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_backbone:
            self.backbone.eval()
        return self

    def encode(self, image):
        if self.frozen_backbone:
            with torch.no_grad():
                return self.backbone(image)
        return self.backbone(image)

    def head(self, f):
        if self.head_conv is not None:
            f = self.head_conv(f)
        return self.classifier(f.mean(dim=(2, 3)))

    def local(self, image):
        maps = self.local_branch(image)                                   # (B, K, H, W)
        local_logits = maps.mean(dim=(2, 3))
        idx = local_logits.topk(self.top_k, dim=1).indices                # (B, k)
        top = torch.gather(maps, 1, idx[:, :, None, None].expand(-1, -1, *maps.shape[-2:]))
        return maps, local_logits, torch.tanh(top.mean(dim=1))

    def fuse(self, image, f):
        maps, local_logits, local_map = self.local(image)
        fused = self.fusion(f, maps, local_map)
        return {"logits": self.head(fused), "local_logits": local_logits, "local_map": local_map,
                "global_map": torch.tanh(f.mean(dim=1))}

    def forward(self, image=None, features=None, route=None):
        if self.arch == "local":
            _, local_logits, local_map = self.local(image)
            return {"logits": local_logits, "local_logits": local_logits, "local_map": local_map}

        f = features if features is not None else self.encode(image)
        if self.arch == "global":
            return {"logits": self.head(f)}

        out = {}
        if self.routing:
            base = self.base_classifier(f.mean(dim=(2, 3)))
            out["base_logits"] = base
            if route is None:
                route = not self.training
            if route:
                routed = normalized_entropy(base) > self.route_threshold
                logits = base.clone()
                if routed.any():
                    logits[routed] = self.fuse(image[routed], f[routed])["logits"].to(logits.dtype)
                out.update(logits=logits, routed=routed)
                return out
        out.update(self.fuse(image, f))
        if self.routing:
            out["refined_logits"] = out["logits"]
        return out


def parameter_counts(model):
    """Parameters per component, in total and trainable."""
    parts = {"backbone": [model.backbone], "local_branch": [model.local_branch], "fusion": [model.fusion],
             "head": [model.head_conv, model.classifier, model.base_classifier]}
    counts = {}
    for name, modules in parts.items():
        counts[name] = sum(p.numel() for m in modules if m is not None for p in m.parameters())
    counts["total"] = sum(p.numel() for p in model.parameters())
    counts["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return counts
