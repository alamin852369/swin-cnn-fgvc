"""Run experiment suites over datasets and seeds, then aggregate mean ± std tables.

Each run is one train.py call writing to <root>/<suite>/<dataset>/<name>/seed<k>. Finished runs
(test_metrics.json present) are skipped; interrupted runs resume from their last.pth. The
summary tables (Markdown, LaTeX, CSV) report mean ± sample std over seeds, the protocol of the
runs, and paired comparisons with the suite's reference model on the same test images.

Examples:
    python scripts/run_experiments.py --suite baselines --datasets cub --seeds 0 1 2
    python scripts/run_experiments.py --suite fusion ablation --datasets cub aircraft --seeds 0 1 2 --dry-run
    python scripts/run_experiments.py --suite fusion --datasets cub --aggregate-only

    # Arguments after -- go to every train.py call, e.g. a short pilot on a quarter of the images
    python scripts/run_experiments.py --suite baselines --datasets cub --seeds 0 -- --epochs 10 --train-fraction 0.25
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.complementarity import align, load_predictions, pairwise  # noqa: E402
from evaluation.tables import fmt_mean_std, mean_std, to_markdown, write_tables  # noqa: E402
from utils.repro import read_json  # noqa: E402

SUITES = {
    # Does each branch work alone, and does combining them help?
    "baselines": [
        ("swin_only", ["--mode", "swin_only"]),
        ("cnn_only", ["--mode", "cnn_only"]),
        ("swin_cnn", ["--mode", "swin_cnn"]),
    ],
    # How should the branches be combined?
    "fusion": [
        ("swin_only", ["--mode", "swin_only"]),
        ("swin_cnn", ["--mode", "swin_cnn"]),
        ("concat_fusion", ["--mode", "concat_fusion"]),
        ("cross_attention_fusion", ["--mode", "cross_attention_fusion"]),
        ("confidence_routing", ["--mode", "confidence_routing"]),
    ],
    # Ablation rows of the presentation (Tables 4 and 5) and other backbones
    "ablation": [
        ("swin_l", ["--mode", "swin_only", "--no-head-conv"]),
        ("swin_l_patch", ["--mode", "swin_cnn", "--no-head-conv"]),
        ("swin_l_conv", ["--mode", "swin_only"]),
        ("swin_l_patch_conv", ["--mode", "swin_cnn"]),
        ("swin_b_patch_conv", ["--mode", "swin_cnn", "--backbone", "swin_b"]),
        ("vit_b_patch_conv", ["--mode", "swin_cnn", "--backbone", "vit_b"]),
        ("resnet50", ["--mode", "swin_only", "--backbone", "resnet50"]),
    ],
    # The same comparison with the backbone fixed at its pretrained weights
    "frozen": [
        ("swin_only", ["--mode", "swin_only", "--frozen-backbone", "--cache-features"]),
        ("swin_cnn", ["--mode", "swin_cnn", "--frozen-backbone", "--cache-features"]),
        ("concat_fusion", ["--mode", "concat_fusion", "--frozen-backbone", "--cache-features"]),
        ("cross_attention_fusion", ["--mode", "cross_attention_fusion", "--frozen-backbone", "--cache-features"]),
    ],
}
REFERENCE = {"baselines": "swin_only", "fusion": "swin_only", "ablation": "swin_l", "frozen": "swin_only"}


def run_dir(root, suite, dataset, name, seed):
    return Path(root) / suite / dataset / name / f"seed{seed}"


def launch(args, train_args):
    failures = []
    for suite in args.suite:
        for dataset in args.datasets:
            for name, extra in SUITES[suite]:
                for seed in args.seeds:
                    out = run_dir(args.root, suite, dataset, name, seed)
                    if (out / "test_metrics.json").exists() and not args.force:
                        print(f"done     {out}")
                        continue
                    resume = [] if args.force else ["--resume", "auto"]
                    cmd = [sys.executable, str(ROOT / "train.py"), "--dataset", dataset, "--seed", str(seed),
                           "--output-dir", str(out), *resume, *extra, *train_args]
                    print(("dry-run  " if args.dry_run else "run      ") + " ".join(shlex.quote(c) for c in cmd))
                    if not args.dry_run and subprocess.run(cmd, cwd=ROOT).returncode != 0:
                        failures.append(str(out))
    if failures:
        print("Failed runs:\n  " + "\n  ".join(failures))
    return failures


def aggregate(args):
    columns = ["Dataset", "Model", "Protocol", "Seeds", "Top-1", "Top-5", "Balanced", "NLL", "ECE (%)",
               "Params (M)", "Local calls (%)", "Δ vs ref", "Compl.", "p<0.05"]
    all_rows = []
    for suite in args.suite:
        rows = []
        ref = REFERENCE[suite]
        for dataset in args.datasets:
            for name, _ in SUITES[suite]:
                records, deltas, compls, significant = [], [], [], 0
                for seed in args.seeds:
                    out = run_dir(args.root, suite, dataset, name, seed)
                    if not (out / "test_metrics.json").exists():
                        continue
                    records.append(read_json(out / "test_metrics.json"))
                    ref_pred = run_dir(args.root, suite, dataset, ref, seed) / "test" / "predictions.npz"
                    own_pred = out / "test" / "predictions.npz"
                    if name != ref and ref_pred.exists() and own_pred.exists():
                        labels, xa, xb = align(load_predictions(str(ref_pred)), load_predictions(str(own_pred)))
                        r = pairwise(labels, xa.argmax(1), xb.argmax(1))
                        deltas.append(r["delta"])
                        compls.append(r["complementarity"])
                        significant += r["mcnemar_p"] < 0.05
                if not records:
                    continue
                heads = [r["metrics"]["heads"]["logits"] for r in records]
                tags = sorted({r["protocol"]["tag"] for r in records})
                rows.append({
                    "Dataset": dataset, "Model": name, "Protocol": "; ".join(tags), "Seeds": len(records),
                    "Top-1": fmt_mean_std([h["top1"] for h in heads]),
                    "Top-5": fmt_mean_std([h["top5"] for h in heads]),
                    "Balanced": fmt_mean_std([h["balanced_top1"] for h in heads]),
                    "NLL": fmt_mean_std([h["nll"] for h in heads], 3),
                    "ECE (%)": fmt_mean_std([h["ece"] for h in heads]),
                    "Params (M)": f"{mean_std([r['parameters']['total'] for r in records])[0] / 1e6:.2f}",
                    "Local calls (%)": f"{mean_std([r['metrics']['branch_invocation']['local'] for r in records])[0]:.1f}",
                    "Δ vs ref": fmt_mean_std(deltas) if deltas else ("ref" if name == ref else "–"),
                    "Compl.": fmt_mean_std(compls) if compls else "–",
                    "p<0.05": f"{significant}/{len(deltas)}" if deltas else "–",
                })
        if rows:
            caption = (f"Suite '{suite}': test accuracy (%), mean ± std over seeds. Δ, complementarity and "
                       f"McNemar tests are paired with '{ref}' on the same test images and seeds.")
            write_tables(Path(args.root) / f"summary_{suite}", rows, columns, caption=caption,
                         label=f"tab:{suite}")
            print(f"\n## {suite}\n")
            print(to_markdown(rows, columns))
            all_rows += [{**r, "Model": f"{suite}/{r['Model']}"} for r in rows]
    if all_rows:
        write_tables(Path(args.root) / "summary", all_rows, columns, caption="All suites")
        print(f"Tables written to {Path(args.root)}/summary*.md/.tex/.csv")


def main():
    argv = sys.argv[1:]
    train_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description="Run experiment suites and aggregate results")
    p.add_argument("--suite", nargs="+", default=["baselines"], choices=sorted(SUITES))
    p.add_argument("--datasets", nargs="+", default=["cub"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--root", default=str(ROOT / "runs"), help="Folder of all runs and summary tables")
    p.add_argument("--dry-run", action="store_true", help="Print the commands only")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--force", action="store_true", help="Re-run finished runs")
    args = p.parse_args(argv)

    if not args.aggregate_only:
        launch(args, train_args)
    if not args.dry_run:
        aggregate(args)


if __name__ == "__main__":
    main()
