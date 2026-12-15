"""Compare classifiers on the same images: accuracy, disagreement, complementarity, McNemar test.

Inputs are predictions.npz files written by train.py (test/) or evaluate.py, optionally with
a head: path.npz:local_logits, path.npz:base_logits (default: logits).

Examples:
    # SwinCNN vs. its global-only baseline
    python compare.py runs/cub/swin_only/seed0/test/predictions.npz runs/cub/swin_cnn/seed0/test/predictions.npz \
        --names swin_only swin_cnn --output results/cub_seed0

    # Global vs. local head of one hybrid model (how complementary are the two branches?)
    python compare.py runs/cub/swin_cnn/seed0/test/predictions.npz:logits \
        runs/cub/swin_cnn/seed0/test/predictions.npz:local_logits --names fused local
"""

import argparse
import itertools

from analysis.complementarity import align, load_predictions, pairwise
from evaluation.tables import to_markdown, write_tables


def main(argv=None):
    p = argparse.ArgumentParser(description="Pairwise comparison of predictions")
    p.add_argument("predictions", nargs="+", help="predictions.npz[:head]")
    p.add_argument("--names", nargs="+", help="One name per input (default: model 1, model 2, ...)")
    p.add_argument("--output", help="Write <output>.md/.tex/.csv")
    args = p.parse_args(argv)
    if len(args.predictions) < 2:
        p.error("Give at least two prediction files")
    names = args.names or [f"model {i + 1}" for i in range(len(args.predictions))]
    if len(names) != len(args.predictions):
        p.error("--names needs one name per input")

    loaded = {n: load_predictions(s) for n, s in zip(names, args.predictions)}
    rows = []
    for a, b in itertools.combinations(names, 2):
        labels, xa, xb = align(loaded[a], loaded[b])
        r = pairwise(labels, xa.argmax(1), xb.argmax(1))
        rows.append({"A": a, "B": b, "Top-1 A": r["acc_a"], "Top-1 B": r["acc_b"], "Δ (B−A)": r["delta"],
                     "Disagree": r["disagreement"], "Only A": r["only_a"], "Only B": r["only_b"],
                     "Oracle": r["oracle"], "Compl.": r["complementarity"], "Yule's Q": r["yules_q"],
                     "McNemar p": r["mcnemar_p"], "Images": r["n"]})
    columns = list(rows[0])
    print(to_markdown(rows, columns, digits=3))
    if args.output:
        write_tables(args.output, rows, columns, caption="Pairwise comparison on the same test images "
                     "(percentages; McNemar: exact two-sided)", digits=3)
        print(f"Saved {args.output}.md/.tex/.csv")


if __name__ == "__main__":
    main()
