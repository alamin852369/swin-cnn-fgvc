"""Result figures: training curves, calibration, per-class accuracy, robustness, routing, and
Grad-CAM / patch-map galleries.

Every chart carries a footnote with the dataset, split, image count and run protocol, so a
figure from a short or partial run cannot be mistaken for a fully trained model.
"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"   # categorical order: first series, second series
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _note_lines(note, width_in):
    return textwrap.wrap(note, width=max(40, int(width_in * 15))) if note else []


def _finish(fig, path, title, note, adjust=None):
    """Title, wrapped footnote, layout and save. `adjust` gives explicit subplot margins
    (fractions of the figure) for grids whose geometry is fixed in advance."""
    width_in, height_in = fig.get_size_inches()
    # title and footnote at fixed distances in inches from the edges, so that tall figures keep them clear
    heading = fig.suptitle(title, x=0.01, y=1 - 0.08 / height_in, ha="left", va="top", fontsize=12, color=INK,
                           fontweight="bold")
    heading.set_in_layout(False)    # its space is the top margin below; counted twice, it left an empty band
    lines = _note_lines(note, width_in)
    if lines:
        fig.text(0.01, 0.05 / height_in, "\n".join(lines), ha="left", va="bottom", fontsize=8, color=MUTED)
    if adjust is None:
        bottom = (0.16 * len(lines) + 0.1) / height_in if lines else 0.0
        fig.tight_layout(rect=(0, bottom, 1, 1 - 0.36 / height_in))
    else:
        fig.subplots_adjust(**adjust)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _moving_average(values, window):
    values = np.asarray(values, dtype=float)
    window = max(1, min(window, len(values)))
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, kernel, mode="valid")


def training_curves(history, path, note="", steps=None, num_classes=None):
    """Training loss and accuracy, one panel each (two scales, two charts).

    With `steps` (rows of steps.csv) the curves follow every optimizer step, with a moving average;
    validation accuracy is marked at the end of each epoch, and `num_classes` adds the chance level.
    Without, they follow epochs.
    """
    if steps:
        return _step_curves(history, steps, path, note, chance=100 / num_classes if num_classes else None)
    epochs = [r["epoch"] for r in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    a.plot(epochs, [r["train_loss"] for r in history], color=BLUE, linewidth=2, marker="o", markersize=6)
    a.set_xlabel("Epoch")
    a.set_ylabel("Training loss")
    _style(a)
    if any("val_top1" in r for r in history):
        b.plot(epochs, [r.get("train_top1") for r in history], color=ORANGE, linewidth=2, marker="o",
               markersize=6, label="Training (augmented)")
        b.plot(epochs, [r.get("val_top1") for r in history], color=BLUE, linewidth=2, marker="o", markersize=6,
               label="Validation")
        b.legend(frameon=False, fontsize=9, labelcolor=INK)
    else:
        b.plot(epochs, [r.get("train_top1") for r in history], color=BLUE, linewidth=2, marker="o", markersize=6)
    b.set_xlabel("Epoch")
    b.set_ylabel("Top-1 accuracy (%)")
    _style(b)
    for ax in (a, b):
        ax.set_xticks(epochs if len(epochs) <= 12 else ax.get_xticks())
    _finish(fig, path, "Training progress", note)


def _step_curves(history, steps, path, note, chance=None):
    by_step = {int(r["step"]): r for r in steps}           # a resumed epoch overwrites its earlier steps
    rows = [by_step[k] for k in sorted(by_step)]
    x = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    acc = np.array([float(r["top1"]) for r in rows])
    window = max(5, len(x) // 15)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(x, loss, color=BLUE, alpha=0.3, linewidth=1, label="Per step")
    a.plot(x, _moving_average(loss, window), color=BLUE, linewidth=2, label=f"Moving average ({window} steps)")
    a.set_xlabel("Optimizer step")
    a.set_ylabel("Training loss")
    a.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(a)
    b.plot(x, _moving_average(acc, window), color=ORANGE, linewidth=2,
           label=f"Training, moving average ({window} steps)")
    ends = {}
    for r in rows:
        ends[int(r["epoch"])] = int(r["step"])
    val = [(ends[h["epoch"]], h["val_top1"]) for h in history if "val_top1" in h and h["epoch"] in ends]
    if val:
        b.plot([v[0] for v in val], [v[1] for v in val], color=BLUE, linewidth=2, marker="o", markersize=8,
               label="Validation (end of epoch)")
        for sx, sv in val:
            b.annotate(f"{sv:.1f}%", (sx, sv), textcoords="offset points", xytext=(-6, 8), ha="right",
                       fontsize=9, color=INK)
    if chance:
        b.axhline(chance, color=MUTED, linewidth=1, linestyle="--", label=f"Chance level (1/{round(100 / chance)} = {chance:.1f}%)")
    b.set_xlabel("Optimizer step")
    b.set_ylabel("Top-1 accuracy (%)")
    shown = [*_moving_average(acc, window), *(v[1] for v in val), chance or 0]
    b.set_ylim(0, accuracy_axis_top(max(shown)))
    b.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    _style(b)
    _finish(fig, path, "Training progress", note)


def accuracy_axis_top(highest):
    """Upper end of an accuracy axis that starts at 0: the full 0-100 range once a curve passes 50%,
    below that the next multiple of 5 above 1.25 x the highest value, so that low accuracies stay legible."""
    if highest > 50:
        return 100
    return float(min(100, max(5, 5 * np.ceil(1.25 * highest / 5))))


def reliability_diagram(logits, labels, path, n_bins=15, note=""):
    """Accuracy against confidence per bin; the diagonal is perfect calibration. Returns the ECE shown.

    The ECE is the one reported in test_metrics.json (evaluation.metrics): each bin's accuracy is
    compared with the mean confidence of its images, not with the bin centre.
    """
    from evaluation.metrics import expected_calibration_error

    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    correct = pred == labels
    edges = np.linspace(0, 1, n_bins + 1)
    centers, accs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            centers.append((lo + hi) / 2)
            accs.append(correct[m].mean())
    ece = expected_calibration_error(conf, correct, n_bins)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Perfect calibration")
    ax.bar(centers, accs, width=0.9 / n_bins, color=BLUE, edgecolor="white", linewidth=1, label="Accuracy in bin")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    ax.text(0.98, 0.04, f"ECE {100 * ece:.2f}%", ha="right", fontsize=10, color=INK, transform=ax.transAxes)
    _style(ax, grid_axis=None)
    _finish(fig, path, "Calibration (reliability diagram)", note)
    return ece


def per_class_accuracy(acc, class_names, path, n=15, note="", dataset=None):
    """The n classes with the lowest accuracy, and the distribution over all classes.

    When more than n classes share the lowest accuracy, any n of them would be an arbitrary pick, so the
    panel lists the n classes with the highest accuracy instead and its title gives the size of the tie.
    """
    title, order = ranked_classes(acc, n)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 0.32 * n + 1.6), gridspec_kw={"width_ratios": [1.5, 1]})
    from analysis.labels import display_name

    names = [display_name(class_names[i], dataset) for i in order]
    a.barh(range(len(order)), acc[order], color=BLUE, height=0.7)
    a.set_yticks(range(len(order)), names, fontsize=8, color=INK)
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xlabel("Top-1 accuracy (%)")
    a.set_title(title, loc="left", fontsize=10, color=INK)
    for y, v in enumerate(acc[order]):
        a.text(v + 1, y, f"{v:.0f}", va="center", fontsize=8, color=MUTED)
    _style(a, grid_axis="x")
    valid = acc[~np.isnan(acc)]
    b.hist(valid, bins=np.linspace(0, 100, 21), color=BLUE, edgecolor="white", linewidth=1)
    b.axvline(valid.mean(), color=ORANGE, linewidth=2, label=f"Mean per class {valid.mean():.1f}%")
    b.set_xlabel("Top-1 accuracy (%)")
    b.set_ylabel("Classes")
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    b.set_title("All classes", loc="left", fontsize=10, color=INK)
    b.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(b)
    _finish(fig, path, "Per-class accuracy", note)


def ranked_classes(acc, n):
    """Panel title and class indices for per_class_accuracy: the n lowest accuracies, or the n highest
    when more than n classes tie at the lowest value. Ties keep the class order."""
    acc = np.asarray(acc, dtype=float)
    valid = ~np.isnan(acc)
    lowest = acc[valid].min()
    tied = int((acc[valid] == lowest).sum())
    if tied <= n:
        return f"Hardest {min(n, int(valid.sum()))} classes", np.argsort(np.where(valid, acc, np.inf), kind="stable")[:n]
    best = np.argsort(np.where(valid, -acc, np.inf), kind="stable")[:n]
    return f"Best {len(best)} classes ({tied} of {int(valid.sum())} classes are at {lowest:.0f}%)", best


def robustness_bars(rows, path, note=""):
    """Top-1 per test condition; the clean accuracy is the reference line."""
    clean = next(r["Top-1"] for r in rows if r["Test set"] == "clean")
    others = [r for r in rows if r["Test set"] != "clean"]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(others) + 1.6))
    ax.barh(range(len(others)), [r["Top-1"] for r in others], color=BLUE, height=0.65)
    ax.axvline(clean, color=ORANGE, linewidth=2, label=f"Clean {clean:.1f}%")
    ax.set_yticks(range(len(others)), [r["Test set"] for r in others], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 accuracy (%)")
    for y, r in enumerate(others):  # values in one column right of the plot, clear of the reference line
        ax.text(102, y, f"{r['Top-1']:.1f} ({r['Δ Top-1']:+.1f})", va="center", fontsize=8, color=MUTED,
                clip_on=False)
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1), labelcolor=INK)
    _style(ax, grid_axis="x")
    _finish(fig, path, "Robustness to corruptions and box masking", note)


def routing_curve(curve, path, threshold=None, note=""):
    """Accuracy against the share of images sent to the local branch."""
    x = [r["invocation_rate"] for r in curve]
    y = [r["top1"] for r in curve]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6)
    if threshold is not None:
        r = min(curve, key=lambda r: abs(r["threshold"] - threshold))
        ax.scatter([r["invocation_rate"]], [r["top1"]], s=90, color=ORANGE, zorder=3,
                   label=f"Operating point (threshold {threshold:g})")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel("Images routed to the local branch (%)")
    ax.set_ylabel("Top-1 accuracy (%)")
    _style(ax)
    _finish(fig, path, "Confidence routing", note)


def gallery(rows, path, title, note=""):
    """Grid of image panels. rows: [(row label, [panel, ...])]; a panel is a dict with
    "image" (H, W, 3), optional "cam" or "patch" map, optional "box" and "caption"."""
    n_rows, n_cols = len(rows), max(len(cells) for _, cells in rows)
    # Geometry in inches: square panels, a caption band above each row, a label column on the left.
    panel, gap, caption, row_gap, label_w, head, pad = 2.3, 0.15, 0.42, 0.08, 0.35, 0.5, 0.1
    lines = max((cell["caption"].count("\n") + 1 for _, cells in rows for cell in cells if cell.get("caption")),
                default=1)
    caption = max(caption, 0.16 * lines + 0.06)
    width = label_w + n_cols * panel + (n_cols - 1) * gap + pad
    note_h = 0.16 * len(_note_lines(note, width)) + 0.15 if note else pad
    height = head + n_rows * (caption + panel) + (n_rows - 1) * row_gap + note_h
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height), squeeze=False)
    adjust = {"left": label_w / width, "right": 1 - pad / width, "top": 1 - (head + caption) / height,
              "bottom": note_h / height, "wspace": gap / panel, "hspace": (caption + row_gap) / panel}
    for r, (label, cells) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(cells):
                continue
            cell = cells[c]
            if "patch" in cell:
                ax.imshow(cell["patch"], cmap="viridis")
                y, x = np.unravel_index(np.argmax(cell["patch"]), cell["patch"].shape)
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
            else:
                ax.imshow(cell["image"])
                if "cam" in cell:
                    ax.imshow(cell["cam"], cmap="jet", alpha=0.5)
                if cell.get("box") is not None:
                    x0, y0, x1, y1 = cell["box"]
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#2ea043", linewidth=1.5))
            if cell.get("caption"):
                ax.set_title(cell["caption"], fontsize=7.5, color=cell.get("caption_color", INK))
        axes[r, 0].text(-0.06, 0.5, label, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=9, color=INK)
    _finish(fig, path, title, note, adjust=adjust)
