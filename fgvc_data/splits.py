"""Train / validation / test partitions without test-set model selection.

Model selection (choosing the epoch to keep) uses a validation set that is disjoint from the
test set:
  * the benchmark's official validation split, when it has one (Flowers-102, FGVC-Aircraft);
  * otherwise a class-stratified fraction of the training split, fixed by `split_seed`;
  * with val_fraction = 0 no selection is made and the final epoch is kept.
The test split is scored once, after training.

`train_fraction` < 1 keeps a class-stratified subset of the remaining training images (learning-
curve studies). The subset depends on split_seed only, so runs with different training seeds
see the same images.
"""

from dataclasses import dataclass

import numpy as np

from fgvc_data.hub import class_names, load_split, read_labels
from utils.repro import fingerprint


def stratified_split(labels, fraction, seed):
    """Split positions 0..N-1 into (keep, held_out), holding out `fraction` of every class.

    A class with at least two images keeps at least one and holds out at least one.
    """
    rng = np.random.default_rng(seed)
    keep, held = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = idx[rng.permutation(len(idx))]
        n_held = 0 if len(idx) < 2 else min(len(idx) - 1, max(1, int(round(fraction * len(idx)))))
        held.append(idx[:n_held])
        keep.append(idx[n_held:])
    return np.sort(np.concatenate(keep)), np.sort(np.concatenate(held))


def stratified_subset(labels, fraction, seed):
    """Positions of a class-stratified subset holding `fraction` of every class (at least one image)."""
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n = max(1, int(round(fraction * len(idx))))
        chosen.append(np.sort(idx[rng.permutation(len(idx))[:n]]))
    return np.sort(np.concatenate(chosen))


@dataclass
class SplitPlan:
    train_data: object
    train_indices: np.ndarray
    val_data: object            # None: no validation set, the final epoch is kept
    val_indices: np.ndarray
    test_split: str
    class_names: list
    selection: str              # how the kept epoch is chosen, for the run record
    record: dict                # sizes and hashes, for the run record


def plan_splits(spec, source=None, cache_dir=None, revision=None, val_fraction=0.1, split_seed=0,
                train_fraction=1.0):
    train_data = load_split(spec, spec.train_split, source, cache_dir, revision)
    labels = read_labels(train_data, spec)
    names = class_names(train_data, spec)
    train_idx = np.arange(len(train_data))
    val_data, val_idx = None, np.zeros(0, dtype=np.int64)

    if val_fraction > 0 and spec.val_split:
        val_data = load_split(spec, spec.val_split, source, cache_dir, revision)
        val_idx = np.arange(len(val_data))
        selection = f"validation: official '{spec.val_split}' split"
    elif val_fraction > 0:
        train_idx, val_idx = stratified_split(labels, val_fraction, split_seed)
        val_data = train_data
        selection = f"validation: stratified {val_fraction:g} of '{spec.train_split}' (split seed {split_seed})"
    else:
        selection = "final epoch (no validation set)"

    if train_fraction < 1.0:
        keep = stratified_subset(labels[train_idx], train_fraction, split_seed)
        train_idx = train_idx[keep]

    record = {
        "source": source or spec.hub_id,
        "revision": revision or "default",
        "num_classes": len(names),
        "class_names_hash": fingerprint(names),
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "train_indices_hash": fingerprint(train_idx.tolist()),
        "val_indices_hash": fingerprint(val_idx.tolist()),
        "test_split": spec.test_split,
    }
    return SplitPlan(train_data, train_idx, val_data, val_idx, spec.test_split, names, selection, record)
