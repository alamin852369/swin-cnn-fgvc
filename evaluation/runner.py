"""Scoring a model on one split: outputs of every head, metrics, and the files they go to.

evaluate_split writes into its output folder:
  metrics.json     metrics per head, branch invocation rates, routing curve, per-category
  predictions.npz  labels, Hub row indices and float16 logits of every head (for compare.py)
  per_class.csv    accuracy per class of the main head
  confusion.csv    confusion matrix of the main head (rows: true class)
  confusion.png    row-normalized confusion matrix
"""

import csv
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from evaluation.metrics import (classification_metrics, confusion_matrix, per_category, per_class_accuracy,
                                route, routing_curve)
from utils.repro import write_json
from utils.runtime import autocast, make_loader, synchronize, to_placement

HEADS = ("logits", "local_logits", "base_logits", "refined_logits")
HEAD_NAMES = {"logits": "main", "local_logits": "local (auxiliary)", "base_logits": "base (global only)",
              "refined_logits": "refined (fusion)"}
DEFAULT_THRESHOLDS = tuple(round(t, 2) for t in np.linspace(0.0, 1.0, 21))


@torch.no_grad()
def collect_outputs(model, loader, placement, precision="fp32", desc="eval"):
    """Logits of every head over a loader, as NumPy arrays.

    Confidence-routing models are run with every image through both heads; the routed
    prediction is then formed at the model's threshold, so that any other threshold can be
    analysed from the same pass (evaluation.metrics.routing_curve).
    """
    model.eval()
    heads, labels, indices, boxes = {}, [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        b = to_placement(batch, placement)
        with autocast(placement, precision):
            out = model(b.get("image"), features=b.get("features"), route=False)
        for k in HEADS:
            if k in out:
                heads.setdefault(k, []).append(out[k].float().numpy(force=True))
        labels.append(batch["label"])
        indices.append(batch["index"])
        if "box" in batch:
            boxes.append(batch["box"])
    result = {"labels": torch.cat(labels).numpy(), "indices": torch.cat(indices).numpy(),
              "heads": {k: np.concatenate(v) for k, v in heads.items()}}
    if boxes:
        result["boxes"] = torch.cat(boxes).numpy()
    if getattr(model, "routing", False):
        h = result["heads"]
        h["logits"], result["routed"] = route(h["base_logits"], h["refined_logits"], model.route_threshold)
    return result


def invocation_rates(model, outputs):
    """Share of images (%) for which each branch is evaluated."""
    if model.arch == "local":
        return {"global": 0.0, "local": 100.0}
    if model.arch == "global":
        return {"global": 100.0, "local": 0.0}
    if model.routing:
        return {"global": 100.0, "local": 100.0 * float(outputs["routed"].mean())}
    return {"global": 100.0, "local": 100.0}


def summarize(model, outputs, class_names, groups=(), thresholds=DEFAULT_THRESHOLDS):
    labels = outputs["labels"]
    metrics = {"heads": {k: classification_metrics(v, labels) for k, v in outputs["heads"].items()},
               "branch_invocation": invocation_rates(model, outputs)}
    if model.routing:
        metrics["route_threshold"] = model.route_threshold
        metrics["routing_curve"] = routing_curve(outputs["heads"]["base_logits"],
                                                 outputs["heads"]["refined_logits"], labels, thresholds)
    if groups:
        pred = outputs["heads"]["logits"].argmax(1)
        metrics["per_category"] = per_category(pred, labels, class_names, groups)
    return metrics


def save_outputs(out_dir, outputs, metrics, class_names, figure=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    arrays = {"labels": outputs["labels"], "indices": outputs["indices"]}
    arrays.update({k: v.astype(np.float16) for k, v in outputs["heads"].items()})
    if "routed" in outputs:
        arrays["routed"] = outputs["routed"]
    np.savez_compressed(out_dir / "predictions.npz", **arrays)

    labels, k = outputs["labels"], len(class_names)
    pred = outputs["heads"]["logits"].argmax(1)
    acc = per_class_accuracy(pred, labels, k)
    counts = np.bincount(labels, minlength=k)
    with open(out_dir / "per_class.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "name", "images", "top1"])
        for i, name in enumerate(class_names):
            writer.writerow([i, name, int(counts[i]), "" if np.isnan(acc[i]) else f"{acc[i]:.2f}"])
    cm = confusion_matrix(pred, labels, k)
    np.savetxt(out_dir / "confusion.csv", cm, fmt="%d", delimiter=",")
    if figure:
        plot_confusion(cm, out_dir / "confusion.png")


def plot_confusion(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros(cm.shape, dtype=float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (row-normalized)", loc="left", fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_split(model, dataset, out_dir, placement, precision="fp32", batch_size=32, workers=None,
                   groups=(), desc="eval", figure=True):
    loader = make_loader(dataset, batch_size, shuffle=False, workers=workers)
    outputs = collect_outputs(model, loader, placement, precision, desc)
    metrics = summarize(model, outputs, dataset.class_names, groups)
    if out_dir is not None:
        save_outputs(out_dir, outputs, metrics, dataset.class_names, figure)
    return metrics, outputs


@torch.no_grad()
def measure_latency(model, dataset, placement, precision="fp32", images=64, warmup=8):
    """Wall-clock forward time per image (batch size 1), routing applied as at deployment."""
    model.eval()
    times, routed = [], 0
    n = min(len(dataset), images + warmup)
    for i in range(n):
        x = dataset[i]["image"].unsqueeze(0).to(placement)
        synchronize(placement)
        start = time.perf_counter()
        with autocast(placement, precision):
            out = model(x)
        synchronize(placement)
        if i >= warmup:
            times.append(1000.0 * (time.perf_counter() - start))
            routed += int(out["routed"].sum()) if "routed" in out else 0
    t = np.asarray(times)
    result = {"images": int(len(t)), "batch_size": 1, "precision": precision,
              "mean_ms": float(t.mean()), "median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90))}
    if model.routing:
        result["routed_share"] = 100.0 * routed / max(1, len(t))
    return result
