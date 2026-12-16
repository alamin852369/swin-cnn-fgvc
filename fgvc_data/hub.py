"""Fine-grained datasets on the Hugging Face Hub, with their official train/test splits.

Each dataset is described by a DatasetSpec: the Hub repository, the label and image columns,
an official validation split if there is one, and the box annotation if there is one. Images
are decoded on demand from the cached Arrow files, so no manual download or folder layout is
needed: the first call downloads the dataset into the Hugging Face cache.

`source` overrides the repository: another Hub id with the same columns, or a local folder
written by `datasets.DatasetDict.save_to_disk` (used by the tests).
"""

import io
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from fgvc_data.transforms import (CROP_SIZE, IMG_SIZE, box_to_xyxy, build_transform, eval_view_box,
                                  normalize)

# Generic CUB-200-2011 categories reported in Table 3 of the presentation
CUB_GROUPS = ("Flycatcher", "Gull", "Sparrow", "Tern", "Vireo", "Warbler", "Wren")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    hub_id: str
    label: str = "label"
    image: str = "image"
    train_split: str = "train"
    test_split: str = "test"
    val_split: str = None          # official validation split, if the benchmark defines one
    bbox: str = None               # box column, if annotated
    bbox_format: str = None        # "xyxy", "xywh" or "corners", see transforms.box_to_xyxy
    extra_splits: tuple = ()       # further evaluation splits shipped with the dataset
    groups: tuple = field(default=())  # generic categories for per-category reports


DATASETS = {
    "cub": DatasetSpec("cub", "CUB-200-2011", "bentrevett/caltech-ucsd-birds-200-2011",
                       bbox="bbox", bbox_format="xyxy", groups=CUB_GROUPS),
    "nabirds": DatasetSpec("nabirds", "NABirds", "zguo0525/nabirds-dataset"),
    "dogs": DatasetSpec("dogs", "Stanford Dogs", "RMASD/stanford-dogs"),
    "flowers": DatasetSpec("flowers", "Oxford Flowers-102", "dpdl-benchmark/oxford_flowers102",
                           val_split="validation"),
    "cars": DatasetSpec("cars", "Stanford Cars", "tanganke/stanford_cars",
                        extra_splits=("contrast", "gaussian_noise", "impulse_noise", "jpeg_compression",
                                      "motion_blur", "pixelate", "spatter")),
    "aircraft": DatasetSpec("aircraft", "FGVC-Aircraft (variant)", "dpdl-benchmark/fgvc_aircraft",
                            label="variant", val_split="validation", bbox="bbox", bbox_format="corners"),
}


def load_split(spec, split, source=None, cache_dir=None, revision=None):
    """One split as a Hugging Face Dataset whose image column yields raw bytes (decoded later)."""
    import datasets as hf

    if source and os.path.isdir(source):
        data = hf.load_from_disk(source)
        if isinstance(data, hf.DatasetDict):
            if split not in data:
                raise KeyError(f"{source} has splits {list(data)}, not '{split}'")
            data = data[split]
    else:
        data = hf.load_dataset(source or spec.hub_id, split=split, cache_dir=cache_dir, revision=revision)
    return data.cast_column(spec.image, hf.Image(decode=False))


def class_names(data, spec):
    return list(data.features[spec.label].names)


def read_labels(data, spec):
    """All labels of a split, read from the label column without decoding any image."""
    return np.asarray(list(data[spec.label]), dtype=np.int64)


def decode_image(value):
    """Image column value with decode=False ({"bytes", "path"}) -> RGB PIL image."""
    if value.get("bytes") is not None:
        image = Image.open(io.BytesIO(value["bytes"]))
    else:
        image = Image.open(value["path"])
    return image.convert("RGB")


class HubImageDataset(Dataset):
    """Rows `indices` of a Hub split as {"image", "label", "index"} samples.

    image is normalized; `perturb(x, index, box)`, if given, acts on the [0, 1] tensor of the
    evaluation view before normalization (see fgvc_data.robustness). `index` is the row in
    the Hub split, so predictions can be matched across runs.
    """

    def __init__(self, data, spec, indices=None, train=False, perturb=None,
                 img_size=IMG_SIZE, crop_size=CROP_SIZE):
        self.data = data
        self.spec = spec
        self.class_names = class_names(data, spec)
        self.num_classes = len(self.class_names)
        all_labels = read_labels(data, spec)
        self.indices = np.arange(len(data)) if indices is None else np.asarray(indices, dtype=np.int64)
        self.labels = all_labels[self.indices]
        self.train = train
        self.perturb = perturb
        self.img_size, self.crop_size = img_size, crop_size
        self.transform = build_transform(train, img_size, crop_size)
        if perturb is not None and train:
            raise ValueError("Perturbations are defined on the evaluation view only")

    def __len__(self):
        return len(self.indices)

    def has_boxes(self):
        return self.spec.bbox is not None and self.spec.bbox in self.data.column_names

    def view_box(self, row, image_size):
        """Annotated box of a row in evaluation-view pixels, or None."""
        if not self.has_boxes():
            return None
        return eval_view_box(box_to_xyxy(row[self.spec.bbox], self.spec.bbox_format), image_size,
                             self.img_size, self.crop_size)

    def __getitem__(self, i):
        index = int(self.indices[i])
        row = self.data[index]
        image = decode_image(row[self.spec.image])
        x = self.transform(image)
        sample = {"label": int(row[self.spec.label]), "index": index}
        if not self.train and self.has_boxes():
            box = self.view_box(row, image.size)
            sample["box"] = np.asarray(box if box is not None else (-1, -1, -1, -1), dtype=np.int64)
            if self.perturb is not None:
                x = self.perturb(x, index, box)
        elif self.perturb is not None:
            x = self.perturb(x, index, None)
        sample["image"] = normalize(x)
        return sample
