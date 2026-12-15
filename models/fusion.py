"""Fusion of the global feature map F (B, C, H, W) with the local class maps M (B, K, H, W).

Every module takes (F, M, A), where A (B, H, W) = tanh(mean of the top-k class maps), and
returns a fused map of F's shape, which the shared head (3x3 conv, global pooling, linear)
classifies.

  add              F + A on every channel (SwinCNN). The head is linear in A, so A adds an
                   input-dependent but F-independent term to the logits.
  concat           1x1 conv over [F, tanh(M)]: every class map gets its own learned weight per
                   channel. Initialized to pass F through unchanged.
  cross_attention  every backbone position (query) attends over the local class-map tokens
                   (keys/values) with 2-D sine-cosine positions; the result is added back to F
                   through a tanh gate that starts at 0, so training starts from the global model.
"""

import math

import torch
import torch.nn as nn

FUSIONS = ("add", "concat", "cross_attention")


class AdditiveFusion(nn.Module):
    def forward(self, features, class_maps, local_map):
        return features + local_map.unsqueeze(1)


class ConcatFusion(nn.Module):
    def __init__(self, channels, num_classes):
        super().__init__()
        self.proj = nn.Conv2d(channels + num_classes, channels, kernel_size=1)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[:, :channels, 0, 0] = torch.eye(channels)
            self.proj.bias.zero_()

    def forward(self, features, class_maps, local_map):
        return self.proj(torch.cat([features, torch.tanh(class_maps)], dim=1))


def sincos_2d(h, w, dim, like):
    """Fixed 2-D sine-cosine position codes, (h*w, dim)."""
    if dim % 4:
        raise ValueError("Attention width must be divisible by 4")
    q = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float32) / q))
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    x, y = x.reshape(-1, 1) * omega, y.reshape(-1, 1) * omega
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1).to(like)


class CrossAttentionFusion(nn.Module):
    def __init__(self, channels, num_classes, dim=256, heads=8):
        super().__init__()
        self.dim = dim
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(num_classes)
        self.q = nn.Linear(channels, dim)
        self.kv = nn.Linear(num_classes, dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Linear(dim, channels)
        self.gate = nn.Parameter(torch.zeros(1))
        self.keep_attention = False   # set True to store head-averaged weights in last_attention
        self.last_attention = None

    def forward(self, features, class_maps, local_map):
        b, c, h, w = features.shape
        tokens = features.flatten(2).transpose(1, 2)               # (B, HW, C)
        local_tokens = class_maps.flatten(2).transpose(1, 2)       # (B, HW, K)
        pos = sincos_2d(h, w, self.dim, tokens)
        q = self.q(self.norm_q(tokens)) + pos
        v = self.kv(self.norm_kv(local_tokens))
        o, weights = self.attn(q, v + pos, v, need_weights=self.keep_attention)
        self.last_attention = weights.detach() if self.keep_attention else None
        fused = tokens + torch.tanh(self.gate) * self.out(o)
        return fused.transpose(1, 2).reshape(b, c, h, w)


def build_fusion(kind, channels, num_classes, attn_dim=256, attn_heads=8):
    if kind == "add":
        return AdditiveFusion()
    if kind == "concat":
        return ConcatFusion(channels, num_classes)
    if kind == "cross_attention":
        return CrossAttentionFusion(channels, num_classes, attn_dim, attn_heads)
    raise ValueError(f"Unknown fusion '{kind}'; choose from {FUSIONS}")


def gate_value(fusion):
    """Current tanh gate of a cross-attention fusion (None for the others)."""
    gate = getattr(fusion, "gate", None)
    return None if gate is None else math.tanh(gate.item())
