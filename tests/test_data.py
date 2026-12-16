import numpy as np
import pytest
import torch

from fgvc_data import DATASETS, HubImageDataset, load_split, plan_splits, stratified_split, stratified_subset
from fgvc_data.robustness import BoxMask, Corruption, SEVERITY, parse_perturbation
from fgvc_data.transforms import MEAN, STD, box_to_xyxy, eval_view_box


def test_stratified_split_is_disjoint_and_covers_every_class():
    labels = np.repeat(np.arange(5), 10)
    keep, held = stratified_split(labels, 0.2, seed=0)
    assert len(np.intersect1d(keep, held)) == 0
    assert len(keep) + len(held) == len(labels)
    assert all((labels[held] == c).sum() == 2 for c in range(5))
    again, _ = stratified_split(labels, 0.2, seed=0)
    assert np.array_equal(keep, again)


def test_stratified_subset_keeps_every_class():
    labels = np.repeat(np.arange(3), [2, 5, 20])
    subset = stratified_subset(labels, 0.1, seed=1)
    assert set(labels[subset]) == {0, 1, 2}


def test_plan_without_official_validation_holds_out_train_images(tiny_cub):
    plan = plan_splits(DATASETS["cub"], source=tiny_cub, val_fraction=0.34, split_seed=0)
    assert plan.val_data is plan.train_data
    assert len(np.intersect1d(plan.train_indices, plan.val_indices)) == 0
    assert plan.selection.startswith("validation")
    none = plan_splits(DATASETS["cub"], source=tiny_cub, val_fraction=0)
    assert none.val_data is None and none.selection.startswith("final epoch")


def test_dataset_items_and_boxes(tiny_cub):
    data = load_split(DATASETS["cub"], "test", source=tiny_cub)
    ds = HubImageDataset(data, DATASETS["cub"], img_size=80, crop_size=64)
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)
    assert ds.num_classes == 4 and item["label"] == 0
    x0, y0, x1, y1 = item["box"]
    assert 0 <= x0 < x1 <= 64 and 0 <= y0 < y1 <= 64


def test_eval_view_box_geometry():
    # 100x50 image, box covering the centre half -> after resize to 510 and 384 crop
    box = box_to_xyxy([25, 12.5, 50, 25], "xywh")
    x0, y0, x1, y1 = eval_view_box(box, (100, 50))
    assert (x0, x1) == (int(round(25 * 5.1 - 63)), int(round(75 * 5.1 - 63)))
    assert box_to_xyxy({"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}, "corners") == (1, 2, 3, 4)
    assert box_to_xyxy([1, 2, 3, 4], "xyxy") == (1, 2, 3, 4)
    assert box_to_xyxy([1, 2, 3, 4], "xywh") == (1, 2, 4, 6)


@pytest.mark.parametrize("name", sorted(SEVERITY))
def test_corruptions_are_deterministic_and_bounded(name):
    x = torch.rand(3, 32, 32)
    c = Corruption(name, 3, seed=7)
    a, b = c(x, 5), c(x, 5)
    assert torch.equal(a, b)
    assert a.min() >= 0 and a.max() <= 1 and a.shape == x.shape


def test_box_masks():
    x = torch.rand(3, 8, 8)
    obj = BoxMask("object_only")(x, 0, (2, 2, 6, 6))
    ctx = BoxMask("background_only")(x, 0, (2, 2, 6, 6))
    assert torch.equal(obj[:, 2:6, 2:6], x[:, 2:6, 2:6])
    assert torch.allclose(obj[:, 0, 0], torch.tensor(MEAN))
    assert torch.equal(ctx[:, 0, 0], x[:, 0, 0])
    assert torch.allclose(ctx[:, 3, 3], torch.tensor(MEAN))
    assert isinstance(parse_perturbation("mask:object_only"), BoxMask)
    # masked pixels are zero after normalization
    norm = (obj[:, 0, 0] - torch.tensor(MEAN)) / torch.tensor(STD)
    assert torch.allclose(norm, torch.zeros(3), atol=1e-6)


def test_perturbed_dataset_differs_from_clean(tiny_cub):
    data = load_split(DATASETS["cub"], "test", source=tiny_cub)
    clean = HubImageDataset(data, DATASETS["cub"], img_size=80, crop_size=64)
    noisy = HubImageDataset(data, DATASETS["cub"], img_size=80, crop_size=64,
                            perturb=parse_perturbation("gaussian_noise:5"))
    assert not torch.equal(clean[0]["image"], noisy[0]["image"])
    assert torch.equal(noisy[0]["image"], noisy[0]["image"])


def test_data_folder_does_not_hide_the_datasets_library():
    import datasets
    assert hasattr(datasets, "load_dataset")
