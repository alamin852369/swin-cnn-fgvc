"""Backbone feature maps computed once per split, for frozen-backbone studies.

With a frozen backbone the global feature map of the evaluation view does not change during
training, so it can be computed once and read back every epoch. The cache stores, per image,
the backbone map (float16) and, when the model has a patch-wise branch, the 8-bit evaluation
crop that branch reads. Cached training uses the evaluation view only (no augmentation); the
run record states this.

Layout of a cache folder: features.npy, images.npy (optional), labels.npy, indices.npy,
meta.json. The folder is rebuilt when meta.json does not match the requested key.
"""

from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import Dataset
from tqdm import tqdm

from fgvc_data.transforms import denormalize, normalize
from utils.repro import read_json, write_json
from utils.runtime import autocast, make_loader


class FeatureCache(Dataset):
    """Samples {"features", "label", "index"} (+ "image") read from a cache folder."""

    train = False  # always the evaluation view

    def __init__(self, directory, with_images):
        self.directory = Path(directory)
        self.meta = read_json(self.directory / "meta.json")
        self.labels = np.load(self.directory / "labels.npy")
        self.indices = np.load(self.directory / "indices.npy")
        self.class_names = self.meta["class_names"]
        self.num_classes = len(self.class_names)
        self.with_images = with_images
        if with_images and not self.meta["with_images"]:
            raise ValueError(f"{directory} holds no images; rebuild it with images")
        self._features = self._images = None  # file-backed arrays, opened in each loader process

    def __len__(self):
        return len(self.labels)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_features"] = state["_images"] = None
        return state

    def __getitem__(self, i):
        if self._features is None:
            self._features = np.load(self.directory / "features.npy", mmap_mode="r")
            if self.with_images:
                self._images = np.load(self.directory / "images.npy", mmap_mode="r")
        sample = {"features": torch.from_numpy(np.array(self._features[i], dtype=np.float32)),
                  "label": int(self.labels[i]), "index": int(self.indices[i])}
        if self.with_images:
            sample["image"] = normalize(torch.from_numpy(np.array(self._images[i])).float() / 255)
        return sample


@torch.no_grad()
def build_feature_cache(backbone, dataset, directory, key, placement, precision="fp32",
                        batch_size=32, workers=None, with_images=True):
    """Fill `directory` with the backbone maps of `dataset` (evaluation view) unless already done."""
    directory = Path(directory)
    meta_path = directory / "meta.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta.get("key") == key and meta.get("complete") and (meta["with_images"] or not with_images):
            return FeatureCache(directory, with_images)
    directory.mkdir(parents=True, exist_ok=True)
    if dataset.train:
        raise ValueError("Cache the evaluation view: build the dataset with train=False")

    was_training = backbone.training
    backbone.eval()
    loader = make_loader(dataset, batch_size, shuffle=False, workers=workers)
    features = images = None
    pos = 0
    for batch in tqdm(loader, desc=f"caching {directory.name}"):
        x = batch["image"].to(placement)
        with autocast(placement, precision):
            f = backbone(x)
        f = f.float().numpy(force=True).astype(np.float16)
        if features is None:
            features = open_memmap(directory / "features.npy", mode="w+", dtype=np.float16,
                                   shape=(len(dataset),) + f.shape[1:])
            if with_images:
                images = open_memmap(directory / "images.npy", mode="w+", dtype=np.uint8,
                                     shape=(len(dataset),) + tuple(batch["image"].shape[1:]))
        n = f.shape[0]
        features[pos:pos + n] = f
        if with_images:
            u8 = (denormalize(batch["image"]).clamp(0, 1) * 255).round().to(torch.uint8)
            images[pos:pos + n] = u8.numpy()
        pos += n
    features.flush()
    if images is not None:
        images.flush()
    del features, images
    np.save(directory / "labels.npy", dataset.labels)
    np.save(directory / "indices.npy", dataset.indices)
    write_json(meta_path, {"key": key, "size": len(dataset), "with_images": with_images,
                           "class_names": dataset.class_names, "complete": True})
    backbone.train(was_training)
    return FeatureCache(directory, with_images)
