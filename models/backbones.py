"""Global branch: a pretrained timm backbone returning its last feature map as (B, C, H, W).

Registered keys (all ImageNet-pretrained, 384 x 384 input):
  swin_l    Swin-L, window 12, IN-22k -> IN-1k   1536 x 12 x 12   (default)
  swin_b    Swin-B, window 12, IN-22k -> IN-1k   1024 x 12 x 12
  vit_b     ViT-B/16, IN-21k -> IN-1k            768 x 24 x 24
  resnet50  ResNet-50 (A1 recipe), IN-1k          2048 x 12 x 12   (convolutional baseline)
Any other timm model can be used as "timm:<model name>".

The layout of forward_features differs per family (channels-last maps for Swin, token
sequences for ViT, channels-first maps for CNNs); Backbone hides that difference.
"""

import timm
import torch.nn as nn

BACKBONES = {
    "swin_l": "swin_large_patch4_window12_384.ms_in22k_ft_in1k",
    "swin_b": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
    "vit_b": "vit_base_patch16_384.augreg_in21k_ft_in1k",
    "resnet50": "resnet50.a1_in1k",
}
# Output stride of each registered backbone (known without building it)
STRIDES = {"swin_l": 32, "swin_b": 32, "vit_b": 16, "resnet50": 32}


def timm_name(key):
    if key.startswith("timm:"):
        return key[len("timm:"):]
    return BACKBONES[key]


class Backbone(nn.Module):
    def __init__(self, key="swin_l", pretrained=True):
        super().__init__()
        self.key = key
        self.model = timm.create_model(timm_name(key), pretrained=pretrained, num_classes=0, global_pool="")
        self.out_channels = self.model.num_features
        self.stride = self.model.feature_info[-1]["reduction"]
        self.num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 0)
        self.channels_last = getattr(self.model, "output_fmt", "NCHW") == "NHWC"

    def forward(self, x):
        f = self.model.forward_features(x)
        if f.ndim == 3:                                  # tokens (B, prefix + H*W, C)
            f = f[:, self.num_prefix_tokens:]
            h, w = x.shape[2] // self.stride, x.shape[3] // self.stride
            return f.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        if self.channels_last:                           # (B, H, W, C)
            return f.permute(0, 3, 1, 2)
        return f                                         # (B, C, H, W)

    def no_weight_decay_names(self):
        """Parameter names timm excludes from weight decay (position tables, tokens)."""
        names = getattr(self.model, "no_weight_decay", lambda: set())()
        return {f"model.{n}" for n in names}
