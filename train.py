"""Train a fine-grained classifier: SwinCNN, its baselines, fusion variants and ablations.

The epoch to keep is chosen on a validation set disjoint from the test set (see
fgvc_data/splits.py); the test split is scored once, after training, with the kept weights.

Examples:
    # SwinCNN (Swin-L + patch-wise CNN, additive fusion) on CUB-200-2011
    python train.py --dataset cub --mode swin_cnn --seed 0

    # Baselines and fusion variants
    python train.py --dataset cub --mode swin_only
    python train.py --dataset cub --mode cnn_only
    python train.py --dataset cub --mode cross_attention_fusion
    python train.py --dataset cub --mode confidence_routing --route-threshold 0.5

    # Ablation rows of the presentation (Tables 4 and 5)
    python train.py --dataset cub --mode swin_only --no-head-conv     # Swin-L only
    python train.py --dataset cub --mode swin_cnn  --no-head-conv     # + patch module (addition)
    python train.py --dataset cub --mode swin_only                    # + conv
    python train.py --dataset cub --mode swin_cnn --backbone vit_b    # ViT-B/16 backbone

    # Linear-probe style study on a frozen backbone, features cached once, 25% of the images
    python train.py --dataset cub --mode swin_cnn --frozen-backbone --cache-features --train-fraction 0.25

Outputs (in --output-dir, default runs/<dataset>/<mode>/seed<seed>):
    config.json         arguments, model config, protocol, data splits, parameter counts, code version
    history.csv/.jsonl  per-epoch training and validation metrics
    steps.csv           loss, accuracy and learning rate of every optimizer step
    best.pth, last.pth  selected weights; full state for --resume
    test/               metrics.json, predictions.npz, per_class.csv, confusion.csv/.png
    test_metrics.json   test metrics of the selected weights with the protocol, for tables
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

from fgvc_data import DATA_DIR, DATASETS, HubImageDataset, load_split, plan_splits
from fgvc_data.cache import build_feature_cache
from models import BACKBONES, MODES, build_model, parameter_counts
from models.checkpoint import read_checkpoint
from evaluation.metrics import classification_metrics
from evaluation.runner import collect_outputs, evaluate_split
from training import (LossWeights, build_optimizer, cosine_with_warmup, param_groups, save_checkpoint,
                      train_one_epoch)
from training.optim import OPTIMIZERS
from utils.repro import (fingerprint, git_revision, rng_state, seed_everything, set_rng_state, software_versions,
                         write_json)
from utils.runtime import PRECISIONS, default_placement, make_loader


def backbone_key(value):
    if value in BACKBONES or value.startswith("timm:"):
        return value
    raise argparse.ArgumentTypeError(f"choose from {sorted(BACKBONES)} or timm:<model name>")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a fine-grained classifier",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--dataset", default="cub", choices=sorted(DATASETS))
    d.add_argument("--data-dir", default=str(DATA_DIR), help="Where Hub downloads and feature caches are stored")
    d.add_argument("--data-source", help="Other Hub id with the same columns, or a save_to_disk folder")
    d.add_argument("--data-revision", help="Hub revision (branch, tag or commit) to pin")
    d.add_argument("--val-fraction", type=float, default=0.1,
                   help="Validation share of the training split when the benchmark has no validation split; "
                        "0 keeps the final epoch")
    d.add_argument("--split-seed", type=int, default=0, help="Seed of the validation split and training subset")
    d.add_argument("--train-fraction", type=float, default=1.0, help="Stratified share of training images to use")
    d.add_argument("--img-size", type=int, default=510, help="Resize before cropping")
    d.add_argument("--crop-size", type=int, default=384, help="Network input size")

    m = p.add_argument_group("model")
    m.add_argument("--mode", default="swin_cnn", choices=sorted(MODES))
    m.add_argument("--backbone", default="swin_l", type=backbone_key,
                   help=f"{', '.join(sorted(BACKBONES))} or timm:<model name>")
    m.add_argument("--top-k", type=int, default=50, help="Class maps averaged into the local map A")
    m.add_argument("--no-head-conv", action="store_true", help="Drop the 3x3 conv before pooling")
    m.add_argument("--head-conv-padding", type=int, default=1, choices=(0, 1),
                   help="1 keeps the border patches; 0 matches the original layer")
    m.add_argument("--attn-dim", type=int, default=256, help="Width of the cross-attention fusion")
    m.add_argument("--attn-heads", type=int, default=8)
    m.add_argument("--route-threshold", type=float, default=0.5,
                   help="confidence_routing: normalized entropy above which the local branch is used")
    m.add_argument("--frozen-backbone", action="store_true", help="Keep the backbone at its pretrained weights")
    m.add_argument("--cache-features", action="store_true",
                   help="With --frozen-backbone: compute backbone maps once (evaluation view, no augmentation)")
    m.add_argument("--random-init", action="store_true", help="Start the backbone from random weights")

    o = p.add_argument_group("objective and optimization")
    o.add_argument("--aux-weight", type=float, default=1.0, help="Weight of the local-head cross-entropy")
    o.add_argument("--align-weight", type=float, default=1.0, help="Weight of the map-alignment MSE")
    o.add_argument("--base-weight", type=float, default=1.0, help="confidence_routing: weight of the base head")
    o.add_argument("--detach-align-target", action="store_true",
                   help="Alignment trains the local branch only (global map is a fixed target)")
    o.add_argument("--optimizer", default="sgd", choices=OPTIMIZERS)
    o.add_argument("--lr", type=float, default=5e-4)
    o.add_argument("--backbone-lr-mult", type=float, default=1.0, help="Backbone learning rate = lr x this")
    o.add_argument("--momentum", type=float, default=0.9)
    o.add_argument("--weight-decay", type=float, default=1e-8, help="Not applied to biases and normalization")
    o.add_argument("--epochs", type=int, default=100)
    o.add_argument("--warmup-epochs", type=float, default=5)
    o.add_argument("--batch-size", type=int, default=8)
    o.add_argument("--accum-steps", type=int, default=4, help="Batches per optimizer step")
    o.add_argument("--precision", default="fp32", choices=PRECISIONS)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--deterministic", action="store_true", help="Require deterministic kernels")

    r = p.add_argument_group("run")
    r.add_argument("--output-dir", help="Default: runs/<dataset>/<mode>/seed<seed>")
    r.add_argument("--resume", help="last.pth to continue from, or 'auto' to use the one in --output-dir")
    r.add_argument("--num-workers", type=int, help="Loader processes")
    r.add_argument("--eval-batch-size", type=int, default=16)
    r.add_argument("--no-test", action="store_true", help="Skip the final test evaluation")
    args = p.parse_args(argv)

    if args.cache_features and not args.frozen_backbone:
        p.error("--cache-features needs --frozen-backbone")
    if args.cache_features and args.mode == "cnn_only":
        p.error("cnn_only has no backbone to cache")
    if not 0 < args.train_fraction <= 1:
        p.error("--train-fraction must be in (0, 1]")
    return args


def describe_protocol(args, selection):
    if args.mode == "cnn_only":
        training = "local branch trained from scratch"
    elif args.cache_features:
        training = "frozen backbone, cached features"
    elif args.frozen_backbone:
        training = "frozen backbone"
    else:
        training = "full fine-tuning"
    regime = training
    if args.random_init and args.mode != "cnn_only":
        training += ", random initialization"
    protocol = {
        "training": training,
        "selection": selection,
        "train_fraction": args.train_fraction,
        "epochs": args.epochs,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "precision": args.precision,
        "effective_batch": args.batch_size * args.accum_steps,
        "augmentation": "none (evaluation view)" if args.cache_features
                        else "random crop, horizontal flip, blur p=0.1, sharpen p=0.1",
        "test_evaluations": 1,
    }
    short = {"full fine-tuning": "FT", "frozen backbone": "frozen", "frozen backbone, cached features": "frozen+cache",
             "local branch trained from scratch": "scratch"}
    parts = [short[regime] + (" (rand-init)" if training != regime else ""),
             "val" if selection.startswith("validation") else "last", f"{args.epochs} ep"]
    if args.train_fraction < 1:
        parts.insert(2, f"{args.train_fraction:g} train")
    protocol["tag"] = " · ".join(parts)
    return protocol


def write_history(out_dir, history):
    columns = []
    for row in history:
        columns += [k for k in row if k not in columns]
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    with open(out_dir / "history.jsonl", "w", encoding="utf-8") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed, args.deterministic)
    placement = default_placement()
    spec = DATASETS[args.dataset]
    hub_cache = str(Path(args.data_dir) / "hub")
    out_dir = Path(args.output_dir or Path("runs") / args.dataset / args.mode / f"seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = plan_splits(spec, args.data_source, hub_cache, args.data_revision, args.val_fraction,
                       args.split_seed, args.train_fraction)
    protocol = describe_protocol(args, plan.selection)
    data_config = {"source": args.data_source, "revision": args.data_revision, "val_fraction": args.val_fraction,
                   "split_seed": args.split_seed, "train_fraction": args.train_fraction,
                   "img_size": args.img_size, "crop_size": args.crop_size}
    config = {
        "dataset": args.dataset, "num_classes": len(plan.class_names), "mode": args.mode,
        "backbone": args.backbone, "top_k": args.top_k, "head_conv": not args.no_head_conv,
        "head_conv_padding": args.head_conv_padding, "attn_dim": args.attn_dim, "attn_heads": args.attn_heads,
        "route_threshold": args.route_threshold, "frozen_backbone": args.frozen_backbone, "data": data_config,
    }
    model = build_model(config, pretrained=not args.random_init).to(placement)
    weights = LossWeights(args.aux_weight, args.align_weight, args.base_weight, args.detach_align_target)

    def hub_dataset(data, indices, train):
        return HubImageDataset(data, spec, indices, train=train, img_size=args.img_size, crop_size=args.crop_size)

    def cached(dataset, split_name, indices_hash):
        key = {"dataset": args.dataset, "source": args.data_source or spec.hub_id, "revision": args.data_revision,
               "split": split_name, "indices": indices_hash, "backbone": args.backbone,
               "pretrained": not args.random_init, "img_size": args.img_size, "crop_size": args.crop_size}
        folder = Path(args.data_dir) / "feature_cache" / args.dataset / args.backbone.replace(":", "_") / \
            f"{split_name}-{fingerprint(sorted(key.items()))}"
        return build_feature_cache(model.backbone, dataset, folder, key, placement, args.precision,
                                   args.eval_batch_size, args.num_workers, with_images=model.needs_images)

    train_ds = hub_dataset(plan.train_data, plan.train_indices, train=not args.cache_features)
    val_ds = hub_dataset(plan.val_data, plan.val_indices, train=False) if plan.val_data is not None else None
    if args.cache_features:
        train_ds = cached(train_ds, "train", plan.record["train_indices_hash"])
        if val_ds is not None:
            val_ds = cached(val_ds, "val", plan.record["val_indices_hash"])

    train_loader = make_loader(train_ds, args.batch_size, shuffle=True, workers=args.num_workers, seed=args.seed,
                               drop_last=len(train_ds) > args.batch_size)
    val_loader = (make_loader(val_ds, args.eval_batch_size, shuffle=False, workers=args.num_workers)
                  if val_ds is not None else None)

    optimizer = build_optimizer(args.optimizer, param_groups(model, args.weight_decay, args.backbone_lr_mult),
                                args.lr, args.momentum)
    steps_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_epochs * steps_per_epoch))

    def lr_at(step):
        return args.lr * cosine_with_warmup(step, total_steps, warmup_steps)

    state = {"step": 0}
    start_epoch, history = 0, []
    best = {"epoch": None, "val_top1": float("-inf")}
    resume = out_dir / "last.pth" if args.resume == "auto" else (Path(args.resume) if args.resume else None)
    if resume is not None and resume.exists():
        ckpt = read_checkpoint(resume, placement)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        state["step"], start_epoch = ckpt["step"], ckpt["epoch"]
        best, history = ckpt["best"], ckpt["history"]
        set_rng_state(ckpt["rng"])
        print(f"Resumed from {resume} at epoch {start_epoch}")
    elif args.resume not in (None, "auto"):
        raise FileNotFoundError(args.resume)
    if start_epoch == 0 and (out_dir / "steps.csv").exists():
        (out_dir / "steps.csv").unlink()  # a fresh run starts a fresh step log

    params = parameter_counts(model)
    write_json(out_dir / "config.json", {
        "args": vars(args), "model": config, "protocol": protocol, "data": plan.record,
        "loss_weights": weights.as_dict(), "parameters": params, "steps_per_epoch": steps_per_epoch,
        "code": git_revision(), "software": software_versions(),
    })
    print(f"{spec.title} | {args.mode} | {args.backbone} | {protocol['tag']}")
    print(f"Images: train {len(train_ds)}, validation {len(val_ds) if val_ds is not None else 0} "
          f"({plan.selection}); parameters {params['total'] / 1e6:.1f}M, trainable {params['trainable'] / 1e6:.1f}M")

    for epoch in range(start_epoch, args.epochs):
        train_loader.generator.manual_seed(args.seed * 100_003 + epoch)
        start = time.perf_counter()
        with open(out_dir / "steps.csv", "a", newline="", encoding="utf-8") as step_file:
            step_log = csv.writer(step_file)
            if step_file.tell() == 0:
                step_log.writerow(["epoch", "step", "lr", "loss", "top1"])

            def on_step(step, lr, loss, top1):
                step_log.writerow([epoch + 1, step, f"{lr:.6g}", f"{loss:.5f}", f"{top1:.2f}"])
                step_file.flush()

            stats = train_one_epoch(model, train_loader, optimizer, lr_at, state, weights, placement,
                                    args.precision, args.accum_steps, desc=f"epoch {epoch + 1}/{args.epochs}",
                                    on_step=on_step)
        row = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in stats.items()}}
        if val_loader is not None:
            outputs = collect_outputs(model, val_loader, placement, args.precision, desc="validation")
            for head, logits in outputs["heads"].items():
                m = classification_metrics(logits, outputs["labels"])
                prefix = "val" if head == "logits" else f"val_{head.removesuffix('_logits')}"
                row.update({f"{prefix}_top1": m["top1"], f"{prefix}_nll": m["nll"]})
                if head == "logits":
                    row["val_ece"] = m["ece"]
            improved = row["val_top1"] > best["val_top1"]
        else:
            improved = epoch + 1 == args.epochs
        row["seconds"] = time.perf_counter() - start
        history.append(row)
        write_history(out_dir, history)

        if improved:
            best = {"epoch": epoch + 1, "val_top1": row.get("val_top1", float("nan")), "val_nll": row.get("val_nll")}
            save_checkpoint(out_dir / "best.pth", model, config, epoch + 1, selection=plan.selection, best=best)
        save_checkpoint(out_dir / "last.pth", model, config, epoch + 1, optimizer_state=optimizer.state_dict(),
                        step=state["step"], best=best, history=history, rng=rng_state())
        val_text = (f", val top-1 {row['val_top1']:.2f}% nll {row['val_nll']:.3f}" if "val_top1" in row else "")
        print(f"[{epoch + 1}/{args.epochs}] train loss {stats['loss']:.4f} top-1 {stats['top1']:.2f}%"
              f"{val_text}{'  *' if improved else ''}")

    if args.no_test:
        return
    # Test split: scored once, with the selected weights
    model.load_state_dict(read_checkpoint(out_dir / "best.pth", placement)["state_dict"])
    test_ds = hub_dataset(load_split(spec, plan.test_split, args.data_source, hub_cache, args.data_revision),
                          None, train=False)
    if args.cache_features:
        test_ds = cached(test_ds, "test", fingerprint(range(len(test_ds))))
    metrics, _ = evaluate_split(model, test_ds, out_dir / "test", placement, args.precision, args.eval_batch_size,
                                args.num_workers, groups=spec.groups, desc="test")
    write_json(out_dir / "test_metrics.json", {
        "dataset": args.dataset, "split": plan.test_split, "mode": args.mode, "backbone": args.backbone,
        "checkpoint": "best.pth", "epoch": best["epoch"], "selection": plan.selection, "protocol": protocol,
        "parameters": params, "metrics": metrics,
    })
    main_head = metrics["heads"]["logits"]
    print(f"Test ({plan.test_split}, epoch {best['epoch']}): top-1 {main_head['top1']:.2f}% "
          f"± {main_head['top1_se']:.2f} (SE), top-5 {main_head['top5']:.2f}%, ECE {main_head['ece']:.2f}%")


if __name__ == "__main__":
    main()
