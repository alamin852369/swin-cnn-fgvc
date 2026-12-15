"""Agreement, complementarity and paired significance between two classifiers on the same images.

From the correctness of A and B per image (n11 both right, n00 both wrong, n10 only A,
n01 only B):
  disagreement      share of images where the predicted classes differ
  oracle            share where at least one is right (upper bound of any selector)
  complementarity   oracle - max(acc A, acc B): what the weaker model adds
  yules_q           (n11 n00 - n10 n01) / (n11 n00 + n10 n01), in [-1, 1]; low or negative
                    values mean the two err on different images (Kuncheva & Whitaker, 2003)
  mcnemar_p         exact two-sided McNemar test of equal accuracy (binomial on n10 vs n01)
"""

from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def load_predictions(spec):
    """'path/to/predictions.npz[:head]' -> (labels, indices, logits). The head defaults to 'logits'."""
    path, head = spec, "logits"
    if not spec.endswith(".npz") and ":" in Path(spec).name:
        path, head = spec.rsplit(":", 1)
    data = np.load(path)
    if head not in data:
        heads = [k for k in data.files if k.endswith("logits")]
        raise KeyError(f"{path} has no head '{head}'; available: {heads}")
    return data["labels"], data["indices"], data[head].astype(np.float32)


def mcnemar_exact(n10, n01):
    n = n10 + n01
    return 1.0 if n == 0 else float(binomtest(min(n10, n01), n, 0.5).pvalue)


def yules_q(n11, n00, n10, n01):
    den = n11 * n00 + n10 * n01
    return float("nan") if den == 0 else (n11 * n00 - n10 * n01) / den


def pairwise(labels, pred_a, pred_b):
    a, b = pred_a == labels, pred_b == labels
    n11, n00 = int((a & b).sum()), int((~a & ~b).sum())
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    acc_a, acc_b = 100.0 * float(a.mean()), 100.0 * float(b.mean())
    oracle = 100.0 * float((a | b).mean())
    return {"acc_a": acc_a, "acc_b": acc_b, "delta": acc_b - acc_a,
            "disagreement": 100.0 * float((pred_a != pred_b).mean()), "both_right": 100.0 * n11 / len(labels),
            "only_a": 100.0 * n10 / len(labels), "only_b": 100.0 * n01 / len(labels),
            "both_wrong": 100.0 * n00 / len(labels), "oracle": oracle,
            "complementarity": oracle - max(acc_a, acc_b), "yules_q": yules_q(n11, n00, n10, n01),
            "mcnemar_p": mcnemar_exact(n10, n01), "n": int(len(labels))}


def align(a, b):
    """Restrict two (labels, indices, logits) triples to their common images, in the same order."""
    (la, ia, xa), (lb, ib, xb) = a, b
    common, pa, pb = np.intersect1d(ia, ib, return_indices=True)
    if len(common) == 0:
        raise ValueError("The two prediction files share no images")
    if not np.array_equal(la[pa], lb[pb]):
        raise ValueError("Labels differ for the same images: different datasets or splits?")
    return la[pa], xa[pa], xb[pb]
