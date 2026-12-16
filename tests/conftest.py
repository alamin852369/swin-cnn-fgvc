"""Shared fixtures: a tiny dataset with the CUB-200-2011 columns, saved like a Hub download."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NUM_CLASSES = 4
PER_CLASS = {"train": 6, "test": 3}


def make_split(n_per_class, rng):
    images, labels, boxes = [], [], []
    for c in range(NUM_CLASSES):
        for _ in range(n_per_class):
            w, h = int(rng.integers(60, 120)), int(rng.integers(60, 120))
            pixels = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
            pixels[..., c % 3] = 200  # class-dependent colour, so the task is learnable
            images.append(Image.fromarray(pixels))
            labels.append(c)
            boxes.append([w * 0.25, h * 0.25, w * 0.75, h * 0.75])  # [x_min, y_min, x_max, y_max], as on the Hub
    return {"image": images, "label": labels, "bbox": boxes}


@pytest.fixture(scope="session")
def tiny_cub(tmp_path_factory):
    import datasets as hf

    rng = np.random.default_rng(0)
    features = hf.Features({"image": hf.Image(),
                            "label": hf.ClassLabel(names=[f"{i + 1:03d}.Bird_Wren" if i % 2 else f"{i + 1:03d}.Bird_Gull"
                                                          for i in range(NUM_CLASSES)]),
                            "bbox": hf.Sequence(hf.Value("float64"))})
    splits = {name: hf.Dataset.from_dict(make_split(n, rng), features=features) for name, n in PER_CLASS.items()}
    folder = tmp_path_factory.mktemp("tiny_cub")
    hf.DatasetDict(splits).save_to_disk(str(folder))
    return str(folder)


# Arguments that make train.py fast on the tiny dataset
FAST = ["--backbone", "timm:resnet18", "--random-init", "--img-size", "80", "--crop-size", "64",
        "--batch-size", "4", "--accum-steps", "2", "--eval-batch-size", "8", "--num-workers", "0",
        "--warmup-epochs", "1", "--lr", "0.01"]
