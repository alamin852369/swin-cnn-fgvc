"""Classification, calibration and routing metrics computed from logits (NumPy, float64).

Units: accuracies, ECE and confidence in percent; NLL in nats per image; Brier score in [0, 2]
(sum over classes, mean over images); entropies normalized by log(num_classes) to [0, 1].
"""

import math

import numpy as np


def log_softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def normalized_entropy(logits):
    logp = log_softmax(np.asarray(logits, dtype=np.float64))
    return -(np.exp(logp) * logp).sum(axis=1) / math.log(logits.shape[1])


def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval of a binomial proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def expected_calibration_error(confidence, correct, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return ece


def per_class_accuracy(pred, labels, num_classes):
    """Accuracy (%) per class; NaN for classes without images."""
    totals = np.bincount(labels, minlength=num_classes)
    hits = np.bincount(labels[pred == labels], minlength=num_classes)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100.0 * hits / totals


def confusion_matrix(pred, labels, num_classes):
    """Counts, rows = true class, columns = predicted class."""
    return np.bincount(labels * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def classification_metrics(logits, labels, n_bins=15):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n, k = logits.shape
    logp = log_softmax(logits)
    p = np.exp(logp)
    pred = logits.argmax(axis=1)
    correct = pred == labels
    top5 = (np.argsort(-logits, axis=1)[:, :min(5, k)] == labels[:, None]).any(axis=1)
    confidence = p.max(axis=1)
    onehot = np.zeros_like(p)
    onehot[np.arange(n), labels] = 1.0
    entropy = -(p * logp).sum(axis=1) / math.log(k)
    acc = float(correct.mean())
    lo, hi = wilson_interval(int(correct.sum()), n)
    return {
        "n": int(n),
        "top1": 100.0 * acc,
        "top1_se": 100.0 * math.sqrt(acc * (1 - acc) / n),
        "top1_ci95": [100.0 * lo, 100.0 * hi],
        "top5": 100.0 * float(top5.mean()),
        "balanced_top1": float(np.nanmean(per_class_accuracy(pred, labels, k))),
        "nll": float(-logp[np.arange(n), labels].mean()),
        "ece": 100.0 * float(expected_calibration_error(confidence, correct, n_bins)),
        "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
        "mean_confidence": 100.0 * float(confidence.mean()),
        "entropy_correct": float(entropy[correct].mean()) if correct.any() else None,
        "entropy_error": float(entropy[~correct].mean()) if (~correct).any() else None,
    }


def route(base_logits, refined_logits, threshold):
    """Confidence routing: refined logits where the base head's normalized entropy > threshold."""
    routed = normalized_entropy(base_logits) > threshold
    return np.where(routed[:, None], refined_logits, base_logits), routed


def routing_curve(base_logits, refined_logits, labels, thresholds):
    """Accuracy and local-branch invocation rate for each routing threshold."""
    h = normalized_entropy(base_logits)
    base_pred, refined_pred = base_logits.argmax(1), refined_logits.argmax(1)
    rows = []
    for t in thresholds:
        routed = h > t
        pred = np.where(routed, refined_pred, base_pred)
        rows.append({"threshold": float(t), "invocation_rate": 100.0 * float(routed.mean()),
                     "top1": 100.0 * float((pred == labels).mean())})
    return rows


def generic_category(class_name):
    """'037.Acadian_Flycatcher' -> 'flycatcher' (the last word of the class name)."""
    name = class_name.split(".", 1)[-1]
    for sep in ("_", "-", " "):
        name = name.replace(sep, " ")
    return name.split()[-1].lower() if name.split() else ""


def per_category(pred, labels, class_names, groups):
    """Precision, recall and F1 (%) per generic category, micro-averaged over its classes.

    precision = correct predictions / images predicted as any class of the category
    recall    = correct predictions / images whose true class is in the category
    """
    rows = []
    for group in groups:
        ids = np.array([i for i, n in enumerate(class_names) if generic_category(n) == group.lower()])
        if len(ids) == 0:
            continue
        in_true, in_pred = np.isin(labels, ids), np.isin(pred, ids)
        hit = int((in_true & (pred == labels)).sum())
        n_true, n_pred = int(in_true.sum()), int(in_pred.sum())
        precision = 100.0 * hit / n_pred if n_pred else 0.0
        recall = 100.0 * hit / n_true if n_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"category": group, "classes": int(len(ids)), "images": n_true,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows
