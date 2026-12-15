"""Evaluate a checkpoint: accuracy, calibration, per-class and per-category results, robustness,
grounding and inference time.

Examples:
    python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth

    # Robustness: ImageNet-C style corruptions (severity 3) and box masking
    python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth --perturb-all --severity 3
    python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth --perturb mask:object_only mask:background_only

    # Corrupted test splits shipped with Stanford Cars
    python evaluate.py --checkpoint runs/cars/swin_cnn/seed0/best.pth --extra-splits

    # Part-level grounding of Grad-CAM and of the patch map (CUB-200-2011, FGVC-Aircraft)
    python evaluate.py --checkpoint runs/cub/swin_cnn/seed0/best.pth --grounding

    # Original-code checkpoints load too (converted on the fly)
    python evaluate.py --checkpoint best_model.pth

Outputs (in --output-dir, default <checkpoint folder>/eval_<split>):
    metrics.json, predictions.npz, per_class.csv, confusion.csv/.png    (see evaluation/runner.py)
    robustness.md/.tex/.csv, grounding.json, latency.json                (when requested)
    summary.md                                                           headline table
"""

import argparse
from pathlib import Path

import numpy as np

from analysis.grounding import grounding_scores
from evaluation.metrics import classification_metrics
from evaluation.runner import HEAD_NAMES, collect_outputs, evaluate_split, measure_latency
from evaluation.tables import to_markdown, write_tables
from fgvc_data import DATA_DIR, DATASETS, HubImageDataset, load_split, plan_splits, stratified_subset
from fgvc_data.hub import read_labels
from fgvc_data.robustness import MASKS, SEVERITY, parse_perturbation
from models import load_checkpoint, parameter_counts
from utils.repro import read_json, write_json
from utils.runtime import PRECISIONS, default_placement, make_loader


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a checkpoint", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", help="test, val (the run's selection split) or any Hub split name")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--data-source", help="Default: the one the checkpoint was trained with")
    p.add_argument("--output-dir")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--precision", default="fp32", choices=PRECISIONS)
    p.add_argument("--groups", nargs="*", help="Generic categories for the per-category report "
                                                 "(default: the dataset's, e.g. the CUB groups of Table 3)")
    p.add_argument("--perturb", nargs="*", default=[], help="e.g. gaussian_noise:3 jpeg:5 mask:object_only")
    p.add_argument("--perturb-all", action="store_true", help="Every corruption at --severity, and box masks if annotated")
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--extra-splits", action="store_true", help="Also score the dataset's extra evaluation splits")
    p.add_argument("--grounding", action="store_true", help="Grad-CAM and patch-map energy / pointing in the box")
    p.add_argument("--grounding-limit", type=int, help="Score at most this many images")
    p.add_argument("--latency-images", type=int, default=32, help="Images timed one by one; 0 skips timing")
    p.add_argument("--max-images", type=int, help="Score a class-stratified subset of this size (recorded in the "
                                                    "metrics); default: the whole split")
    p.add_argument("--no-figure", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    placement = default_placement()
    model, config, ckpt = load_checkpoint(args.checkpoint, placement)
    spec = DATASETS[config["dataset"]]
    data = {"source": None, "revision": None, "val_fraction": 0.1, "split_seed": 0, "train_fraction": 1.0,
            "img_size": 510, "crop_size": 384, **config.get("data", {})}
    source = args.data_source or data["source"]
    hub_cache = str(Path(args.data_dir) / "hub")
    out_dir = Path(args.output_dir or Path(args.checkpoint).parent / f"eval_{args.split}")
    groups = spec.groups if args.groups is None else tuple(args.groups)

    def dataset(hf_data, indices=None, perturb=None):
        return HubImageDataset(hf_data, spec, indices, train=False, perturb=perturb,
                               img_size=data["img_size"], crop_size=data["crop_size"])

    if args.split == "val":
        plan = plan_splits(spec, source, hub_cache, data["revision"], data["val_fraction"], data["split_seed"],
                           data["train_fraction"])
        if plan.val_data is None:
            raise SystemExit("This run had no validation set")
        hf_split, indices = plan.val_data, plan.val_indices
    else:
        split_name = spec.test_split if args.split == "test" else args.split
        hf_split, indices = load_split(spec, split_name, source, hub_cache, data["revision"]), None

    subset = None
    if args.max_images:
        pool = np.arange(len(hf_split)) if indices is None else np.asarray(indices)
        if args.max_images < len(pool):
            labels = read_labels(hf_split, spec)[pool]
            indices = pool[stratified_subset(labels, args.max_images / len(pool), seed=0)]
            subset = {"images": int(len(indices)), "of": int(len(pool)), "sampling": "class-stratified, seed 0"}
    base_ds = dataset(hf_split, indices)
    print(f"{spec.title} | {config['mode']} | {config['backbone']} | split {args.split} ({len(base_ds)} images) | "
          f"checkpoint epoch {ckpt.get('epoch', '?')}")
    metrics, outputs = evaluate_split(model, base_ds, out_dir, placement, args.precision, args.batch_size,
                                      args.num_workers, groups=groups, figure=not args.no_figure)
    metrics["parameters"] = parameter_counts(model)
    if subset:
        metrics["subset"] = subset

    run_config = Path(args.checkpoint).parent / "config.json"
    if run_config.exists():
        metrics["protocol"] = read_json(run_config).get("protocol")

    rows = [{"Head": HEAD_NAMES[k], "Top-1": m["top1"], "±SE": m["top1_se"], "Top-5": m["top5"],
             "NLL": m["nll"], "ECE (%)": m["ece"], "Brier": m["brier"]} for k, m in metrics["heads"].items()]
    summary = ["# Evaluation summary\n"]
    if subset:
        summary.append(f"\nScored on a class-stratified subset: {subset['images']} of {subset['of']} images.\n\n")
    summary.append(to_markdown(rows, list(rows[0]), digits=2))
    inv = metrics["branch_invocation"]
    summary.append(f"\nBranch invocation: global {inv['global']:.1f}%, local {inv['local']:.1f}%\n")
    for k, m in metrics["heads"].items():
        print(f"  {HEAD_NAMES[k]:<20} top-1 {m['top1']:6.2f}% ± {m['top1_se']:.2f}  top-5 {m['top5']:6.2f}%  "
              f"NLL {m['nll']:.3f}  ECE {m['ece']:.2f}%")
    if metrics.get("per_category"):
        summary += ["\n## Per category (main head)\n",
                    to_markdown(metrics["per_category"], ["category", "classes", "images", "precision", "recall", "f1"])]

    # Robustness
    specs = list(args.perturb)
    if args.perturb_all:
        specs += [f"{name}:{args.severity}" for name in SEVERITY]
        if base_ds.has_boxes():
            specs += [f"mask:{m}" for m in MASKS]
    clean = metrics["heads"]["logits"]
    robust_rows = []
    for text in specs:
        pert = parse_perturbation(text)
        out = collect_outputs(model, make_loader(dataset(hf_split, indices, pert), args.batch_size, False,
                                                 args.num_workers), placement, args.precision, desc=text)
        m = classification_metrics(out["heads"]["logits"], out["labels"])
        robust_rows.append({"Test set": text, "Top-1": m["top1"], "Δ Top-1": m["top1"] - clean["top1"],
                            "NLL": m["nll"], "ECE (%)": m["ece"]})
    if args.extra_splits:
        for name in spec.extra_splits:
            m, _ = evaluate_split(model, dataset(load_split(spec, name, source, hub_cache, data["revision"])),
                                  out_dir / f"split_{name}", placement, args.precision, args.batch_size,
                                  args.num_workers, figure=False, desc=name)
            m = m["heads"]["logits"]
            robust_rows.append({"Test set": f"split:{name}", "Top-1": m["top1"], "Δ Top-1": m["top1"] - clean["top1"],
                                "NLL": m["nll"], "ECE (%)": m["ece"]})
    if robust_rows:
        robust_rows.insert(0, {"Test set": "clean", "Top-1": clean["top1"], "Δ Top-1": 0.0, "NLL": clean["nll"],
                               "ECE (%)": clean["ece"]})
        columns = ["Test set", "Top-1", "Δ Top-1", "NLL", "ECE (%)"]
        write_tables(out_dir / "robustness", robust_rows, columns, caption=f"Robustness on {spec.title}")
        metrics["robustness"] = robust_rows
        summary += ["\n## Robustness (main head)\n", to_markdown(robust_rows, columns)]
        print(to_markdown(robust_rows, columns))

    if args.grounding:
        g = grounding_scores(model, base_ds, placement, args.precision, args.batch_size, args.num_workers,
                             args.grounding_limit)
        write_json(out_dir / "grounding.json", g)
        metrics["grounding"] = g
        summary += ["\n## Grounding (% of images or of map mass inside the box)\n",
                    to_markdown([{"Map": "Grad-CAM (global)", "Energy in box": g["gradcam_energy"],
                                  "Pointing": g["gradcam_pointing"]},
                                 {"Map": "Patch map A (local)", "Energy in box": g["patch_energy"],
                                  "Pointing": g["patch_pointing"]},
                                 {"Map": "Uniform map (chance)", "Energy in box": g["box_area"], "Pointing": None}],
                                ["Map", "Energy in box", "Pointing"])]
        print(f"  grounding: {g}")

    if args.latency_images > 0:
        lat = measure_latency(model, base_ds, placement, args.precision, args.latency_images)
        write_json(out_dir / "latency.json", lat)
        metrics["latency"] = lat
        summary.append(f"\nInference time per image (batch 1, {lat['images']} images): "
                       f"median {lat['median_ms']:.1f} ms, mean {lat['mean_ms']:.1f} ms\n")
        print(f"  latency: median {lat['median_ms']:.1f} ms / image")

    write_json(out_dir / "metrics.json", metrics)
    (out_dir / "summary.md").write_text("".join(summary), encoding="utf-8")
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
