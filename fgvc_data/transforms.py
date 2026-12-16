"""Image transforms and the box geometry of the evaluation view.

Every image is resized to img_size x img_size (510 by default) and cropped to crop_size (384):
a random crop with flips and light blur/sharpening for training, a center crop otherwise.
Transforms return tensors in [0, 1]; normalization comes last, after any perturbation.
"""

import torch
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 510
CROP_SIZE = 384


def build_transform(train, img_size=IMG_SIZE, crop_size=CROP_SIZE):
    """PIL image -> float tensor (3, crop_size, crop_size) in [0, 1]."""
    tf = [T.Resize((img_size, img_size), InterpolationMode.BILINEAR)]
    if train:
        tf += [
            T.RandomCrop((crop_size, crop_size)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5))], p=0.1),
            T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.1),
        ]
    else:
        tf.append(T.CenterCrop((crop_size, crop_size)))
    tf.append(T.ToTensor())
    return T.Compose(tf)


normalize = T.Normalize(mean=MEAN, std=STD)


def denormalize(x):
    mean = torch.tensor(MEAN, dtype=x.dtype).view(-1, 1, 1)
    std = torch.tensor(STD, dtype=x.dtype).view(-1, 1, 1)
    return x * std + mean


def box_to_xyxy(raw, fmt):
    """Annotation box -> (x0, y0, x1, y1) in original pixels.

    fmt "xyxy":    [x_min, y_min, x_max, y_max]      (CUB-200-2011 on the Hub)
    fmt "xywh":    [x, y, width, height]            (CUB-200-2011 bounding_boxes.txt)
    fmt "corners": {"xmin", "ymin", "xmax", "ymax"} (FGVC-Aircraft)
    """
    if raw is None:
        return None
    if fmt == "xyxy":
        x0, y0, x1, y1 = (float(v) for v in raw)
        return x0, y0, x1, y1
    if fmt == "xywh":
        x, y, w, h = (float(v) for v in raw)
        return x, y, x + w, y + h
    if fmt == "corners":
        return float(raw["xmin"]), float(raw["ymin"]), float(raw["xmax"]), float(raw["ymax"])
    raise ValueError(f"Unknown box format: {fmt}")


def eval_view_box(box, image_size, img_size=IMG_SIZE, crop_size=CROP_SIZE):
    """Map an (x0, y0, x1, y1) box of the original image into the center-cropped evaluation view.

    image_size is the original (width, height). Returns integer pixel bounds clipped to the
    crop, or None when the box falls outside it.
    """
    if box is None:
        return None
    w, h = image_size
    sx, sy = img_size / w, img_size / h
    off = (img_size - crop_size) / 2
    x0, y0, x1, y1 = box
    x0, x1 = x0 * sx - off, x1 * sx - off
    y0, y1 = y0 * sy - off, y1 * sy - off
    x0, y0 = max(0, int(round(x0))), max(0, int(round(y0)))
    x1, y1 = min(crop_size, int(round(x1))), min(crop_size, int(round(y1)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1
