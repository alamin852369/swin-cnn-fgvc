"""Bar charts of the results reported in the final presentation, written to
figures/RESULTS AND ARCHITECTURE/.

Each figure pairs the values (bars from 0) with the changes between methods (bars from 0, where the
differences are visible). These numbers come from the original code, which kept the epoch with the best test
accuracy; whiskers are ± 1 binomial standard error of the test accuracy, sqrt(p (1 - p) / n_test).

    python scripts/plot_reported_results.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from analysis.figures import BLUE, GRID, INK, MUTED, ORANGE, _finish, _style  # noqa: E402

OUT = ROOT / "figures" / "RESULTS AND ARCHITECTURE"
SOURCE = ("Source: final project presentation (original code; best epoch chosen on the test split). "
          "Whiskers: ± 1 binomial standard error of one test accuracy.")

# dataset: (test images, best previous result, method, SwinCNN)
MAIN = {
    "CUB-200-2011": (5794, 91.8, "CAP, IELT, MP-FGVC", 92.3),
    "Stanford Dogs": (8580, 91.8, "IELT", 93.2),
    "NABirds": (24633, 91.5, "FFVT", 91.8),
    "Oxford Flowers-102": (6149, 99.6, "IELT", 99.6),
}
ABLATION = {  # backbone: [(configuration, accuracy)]
    "Swin": [("backbone only", 91.90), ("+ patch module, addition", 91.60), ("+ patch module, addition, conv", 92.30)],
    "ViT": [("backbone only", 90.30), ("+ patch module, addition", 90.15), ("+ patch module, addition, conv", 91.00)],
}
CATEGORIES = {  # category: (test images, F1 baseline, F1 SwinCNN)
    "Flycatcher": (207, 85.00, 88.24), "Gull": (229, 75.05, 76.52), "Sparrow": (615, 90.89, 91.19),
    "Tern": (209, 80.38, 78.76), "Vireo": (199, 93.70, 94.21), "Warbler": (740, 94.41, 94.27),
    "Wren": (210, 92.53, 93.78),
}


def se(p, n):
    return 100 * math.sqrt(p / 100 * (1 - p / 100) / n)


def _value_labels(ax, bars, fmt="{:.1f}", fontsize=8):
    for bar in bars:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, fmt.format(v), ha="center", va="bottom",
                fontsize=fontsize, color=INK)


def _change_bars(ax, labels, changes, whiskers=None, unit="points"):
    """Bars of a change, from 0: blue for a gain, orange for a loss, value at the bar end."""
    colors = [BLUE if c > 0 else ORANGE if c < 0 else MUTED for c in changes]
    x = range(len(labels))
    ax.bar(x, changes, width=0.6, color=colors, edgecolor="white", linewidth=2,
           yerr=whiskers, capsize=4, error_kw={"elinewidth": 1.2, "ecolor": MUTED})
    ax.axhline(0, color=MUTED, linewidth=1)
    top = max(abs(c) + (w or 0) for c, w in zip(changes, whiskers or [0] * len(changes)))
    for i, c in enumerate(changes):
        off = (whiskers[i] if whiskers else 0) + top * 0.06
        ax.text(i, c + off if c >= 0 else c - off, f"{c:+.2f}", ha="center", va="bottom" if c >= 0 else "top",
                fontsize=9, color=INK)
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylim(-top * 1.5 if min(changes) < 0 else -top * 0.15, top * 1.5)
    ax.set_ylabel(f"Change ({unit})")
    _style(ax)


def main_results():
    names = list(MAIN)
    prev = [v[1] for v in MAIN.values()]
    ours = [v[3] for v in MAIN.values()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    x = range(len(names))
    w = 0.38
    b1 = a.bar([i - w / 2 for i in x], prev, width=w, color=ORANGE, edgecolor="white", linewidth=2,
               label="Best previous method")
    b2 = a.bar([i + w / 2 for i in x], ours, width=w, color=BLUE, edgecolor="white", linewidth=2, label="SwinCNN")
    _value_labels(a, b1)
    _value_labels(a, b2)
    a.set_xticks(list(x), names, fontsize=8)
    a.set_ylim(0, 112)
    a.set_yticks(range(0, 101, 20))
    a.set_ylabel("Top-1 accuracy (%)")
    a.set_title("Accuracy", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK)
    _style(a)
    _change_bars(b, names, [o - p for o, p in zip(ours, prev)], [se(o, v[0]) for o, v in zip(ours, MAIN.values())])
    b.set_title("SwinCNN minus best previous", loc="left", fontsize=10, color=INK)
    _finish(fig, OUT / "reported_accuracy.png", "Reported test accuracy: SwinCNN vs. best previous method", SOURCE)


def ablation():
    configs = ["backbone only", "+ patch module, addition", "+ patch module, addition, conv"]
    short = ["Backbone only", "+ patch, add", "+ patch, add, conv"]
    shades = [MUTED, ORANGE, BLUE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    w = 0.26
    for k, (config, color, label) in enumerate(zip(configs, shades, short)):
        values = [dict(rows)[config] for rows in ABLATION.values()]
        bars = a.bar([i + (k - 1) * w for i in range(len(ABLATION))], values, width=w, color=color,
                     edgecolor="white", linewidth=2, label=label)
        _value_labels(a, bars, "{:.2f}", fontsize=7)
    a.set_xticks(range(len(ABLATION)), [f"{b} backbone" for b in ABLATION], fontsize=9)
    a.set_ylim(0, 112)
    a.set_yticks(range(0, 101, 20))
    a.set_ylabel("Top-1 accuracy on CUB-200-2011 (%)")
    a.set_title("Accuracy", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8, loc="upper left", ncol=3, labelcolor=INK)
    _style(a)
    labels, changes, whiskers = [], [], []
    for backbone, rows in ABLATION.items():
        base = rows[0][1]
        for (config, acc), name in zip(rows[1:], short[1:]):
            labels.append(f"{backbone}\n{name}")
            changes.append(acc - base)
            whiskers.append(se(acc, 5794))
    _change_bars(b, labels, changes, whiskers)
    b.set_title("Change vs. backbone only", loc="left", fontsize=10, color=INK)
    _finish(fig, OUT / "reported_ablation.png", "Reported ablation on CUB-200-2011", SOURCE)


def per_category():
    cats = list(CATEGORIES)
    base = [v[1] for v in CATEGORIES.values()]
    ours = [v[2] for v in CATEGORIES.values()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    x = range(len(cats))
    w = 0.38
    b1 = a.bar([i - w / 2 for i in x], base, width=w, color=ORANGE, edgecolor="white", linewidth=2, label="Baseline")
    b2 = a.bar([i + w / 2 for i in x], ours, width=w, color=BLUE, edgecolor="white", linewidth=2, label="SwinCNN")
    _value_labels(a, b1, fontsize=7)
    _value_labels(a, b2, fontsize=7)
    a.set_xticks(list(x), [f"{c}\n({CATEGORIES[c][0]})" for c in cats], fontsize=8)
    a.set_ylim(0, 112)
    a.set_yticks(range(0, 101, 20))
    a.set_ylabel("F1 (%)")
    a.set_title("F1 per category (test images)", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, labelcolor=INK)
    _style(a)
    _change_bars(b, cats, [o - p for o, p in zip(ours, base)])
    b.set_title("SwinCNN minus baseline", loc="left", fontsize=10, color=INK)
    _finish(fig, OUT / "reported_per_category.png", "Reported F1 per bird category on CUB-200-2011",
            "Source: final project presentation, Table 3 (original code; best epoch chosen on the test split).")


if __name__ == "__main__":
    main_results()
    ablation()
    per_category()
    print(f"Saved reported_accuracy.png, reported_ablation.png, reported_per_category.png to {OUT}")
