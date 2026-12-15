"""Controlled perturbations of the evaluation view, for robustness and context-reliance studies.

Corruptions follow the ImageNet-C parameterization (Hendrycks & Dietterich, 2019) at
severities 1-5 and are applied to the [0, 1] center crop before normalization. Random
corruptions draw from a generator seeded by (seed, row index), so every model sees exactly
the same perturbed images.

Box masking needs a box annotation (CUB-200-2011, FGVC-Aircraft). The masked region is set
to the normalization mean, i.e. to zero after normalization:
  object_only     - everything outside the box is masked (no context)
  background_only - the box is masked (context only)

Spec strings: "gaussian_noise:3", "jpeg:5", "mask:object_only".
"""

import io
import math

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from fgvc_data.transforms import MEAN

SEVERITY = {
    "gaussian_noise": (0.08, 0.12, 0.18, 0.26, 0.38),   # noise std
    "gaussian_blur": (1, 2, 3, 4, 6),                   # blur sigma (pixels)
    "contrast": (0.4, 0.3, 0.2, 0.1, 0.05),             # contrast factor
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),            # added intensity
    "pixelate": (0.6, 0.5, 0.4, 0.3, 0.25),             # downsampling factor
    "jpeg": (25, 18, 15, 10, 7),                        # JPEG quality
}
MASKS = ("object_only", "background_only")


class Corruption:
    def __init__(self, name, severity, seed=0):
        if name not in SEVERITY:
            raise ValueError(f"Unknown corruption '{name}'; choose from {sorted(SEVERITY)}")
        if not 1 <= severity <= 5:
            raise ValueError("Severity must be 1-5")
        self.name, self.severity, self.seed = name, severity, seed
        self.level = SEVERITY[name][severity - 1]

    def __repr__(self):
        return f"{self.name}:{self.severity}"

    def __call__(self, x, index, box=None):
        c = self.level
        if self.name == "gaussian_noise":
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
            x = x + c * torch.randn(x.shape, generator=g)
        elif self.name == "gaussian_blur":
            k = 2 * math.ceil(3 * c) + 1
            x = TF.gaussian_blur(x, kernel_size=[k, k], sigma=[float(c), float(c)])
        elif self.name == "contrast":
            m = x.mean(dim=(1, 2), keepdim=True)
            x = (x - m) * c + m
        elif self.name == "brightness":
            x = x + c
        elif self.name == "pixelate":
            h, w = x.shape[-2:]
            small = F.interpolate(x[None], size=(max(1, int(h * c)), max(1, int(w * c))), mode="area")
            x = F.interpolate(small, size=(h, w), mode="nearest")[0]
        elif self.name == "jpeg":
            buffer = io.BytesIO()
            TF.to_pil_image(x.clamp(0, 1)).save(buffer, format="JPEG", quality=int(c))
            buffer.seek(0)
            x = TF.to_tensor(Image.open(buffer).convert("RGB"))
        return x.clamp(0, 1)


class BoxMask:
    def __init__(self, keep):
        if keep not in MASKS:
            raise ValueError(f"Unknown mask '{keep}'; choose from {MASKS}")
        self.keep = keep
        self.fill = torch.tensor(MEAN).view(3, 1, 1)

    def __repr__(self):
        return f"mask:{self.keep}"

    def __call__(self, x, index, box):
        if box is None:
            raise ValueError("Box masking needs a box annotation for every image")
        x0, y0, x1, y1 = box
        inside = torch.zeros(x.shape[-2:], dtype=torch.bool)
        inside[y0:y1, x0:x1] = True
        masked = ~inside if self.keep == "object_only" else inside
        return torch.where(masked, self.fill, x)


def parse_perturbation(spec, seed=0):
    """'gaussian_noise:3' -> Corruption, 'mask:object_only' -> BoxMask."""
    name, _, arg = spec.partition(":")
    if name == "mask":
        return BoxMask(arg)
    return Corruption(name, int(arg or 3), seed)
