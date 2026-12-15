"""Result figures of a training run, written to figures/results/<dataset>_<mode>_seed<k>/.

From the run folder (no model needed):
  training_curves.png     training loss and top-1 per optimizer step, validation top-1 per epoch
  reliability.png         calibration of the test predictions
  per_class.png           hardest classes and the per-class accuracy distribution
  confusion.png           row-normalized test confusion matrix
  robustness.png          corruptions / box masking   (after evaluate.py --perturb...)
  routing.png             accuracy vs. local-branch use (confidence_routing runs)
With --gallery N (loads best.pth and N test images):
  gallery.png             test images with box, local patch map A, and Grad-CAM, true vs. predicted class

Every figure's footnote states the dataset, split, image count and run protocol.

Examples:
    python plot_results.py --run runs/cub/swin_cnn/seed0 --gallery 6
    python plot_results.py --run runs/cub/confidence_routing/seed0 --output figures/results/routing_demo
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from analysis import figures
from analysis.hooks import grad_cam
from evaluation.metrics import per_class_accuracy
from fgvc_data import DATA_DIR, DATASETS, HubImageDataset, load_split
from fgvc_data.transforms import denormalize
from models import load_checkpoint
from utils.repro import REPO_ROOT, read_json
from utils.runtime import default_placement


def short_name(name):
    return name.split(".", 1)[-1].replace("_", " ")


def main(argv=None):
    p = argparse.ArgumentParser(description="Result figures of a training run")
    p.add_argument("--run", required=True, help="Run folder written by train.py")
    p.add_argument("--eval-dir", help="evaluate.py output folder (default: <run>/eval_test)")
    p.add_argument("--output", help="Default: figures/results/<dataset>_<mode>_seed<seed>")
    p.add_argument("--gallery", type=int, default=0, help="Number of test images in the Grad-CAM gallery")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    args = p.parse_args(argv)

    run = Path(args.run)
    config = read_json(run / "config.json")
    a, protocol = config["args"], config["protocol"]
    spec = DATASETS[a["dataset"]]
    out = Path(args.output or REPO_ROOT / "figures" / "results" / f"{a['dataset']}_{a['mode']}_seed{a['seed']}")
    out.mkdir(parents=True, exist_ok=True)
    made = []

    def note(split, n):
        return (f"{spec.title} · {split} ({n} images) · {a['mode']} · {a['backbone']} · "
                f"protocol: {protocol['training']}, {protocol['epochs']} epoch(s), {protocol['selection']}")

    history = [json.loads(line) for line in (run / "history.jsonl").read_text(encoding="utf-8").splitlines() if line]
    steps = None
    if (run / "steps.csv").exists():
        with open(run / "steps.csv", encoding="utf-8", newline="") as f:
            steps = list(csv.DictReader(f))
    if history:
        figures.training_curves(history, out / "training_curves.png",
                                note("train / validation", config["data"]["train_size"]), steps=steps)
        made.append("training_curves.png")

    pred_file = run / "test" / "predictions.npz"
    if pred_file.exists():
        data = np.load(pred_file)
        labels, logits = data["labels"], data["logits"].astype(np.float64)
        n = len(labels)
        figures.reliability_diagram(logits, labels, out / "reliability.png", note=note("test", n))
        names = load_class_names(run)
        acc = per_class_accuracy(logits.argmax(1), labels, len(names))
        figures.per_class_accuracy(acc, names, out / "per_class.png", note=note("test", n))
        shutil.copyfile(run / "test" / "confusion.png", out / "confusion.png")
        made += ["reliability.png", "per_class.png", "confusion.png"]
        test_record = read_json(run / "test_metrics.json")
        if "routing_curve" in test_record["metrics"]:
            figures.routing_curve(test_record["metrics"]["routing_curve"], out / "routing.png",
                                  test_record["metrics"]["route_threshold"], note("test", n))
            made.append("routing.png")

    eval_dir = Path(args.eval_dir or run / "eval_test")
    if (eval_dir / "metrics.json").exists():
        metrics = read_json(eval_dir / "metrics.json")
        if metrics.get("robustness"):
            n = metrics["heads"]["logits"]["n"]
            split = "test, class-stratified subset" if metrics.get("subset") else "test"
            figures.robustness_bars(metrics["robustness"], out / "robustness.png", note(split, n))
            made.append("robustness.png")

    if args.gallery > 0:
        made.append(make_gallery(run, a, spec, args, out, note))

    print(f"Saved to {out}: {', '.join(made)}")


def load_class_names(run):
    with open(run / "test" / "per_class.csv", encoding="utf-8", newline="") as f:
        return [row["name"] for row in csv.DictReader(f)]


def make_gallery(run, a, spec, args, out, note):
    placement = default_placement()
    model, config, _ = load_checkpoint(run / "best.pth", placement)
    data_cfg = config.get("data", {})
    hf_split = load_split(spec, spec.test_split, a.get("data_source"), str(Path(args.data_dir) / "hub"),
                          a.get("data_revision"))
    ds = HubImageDataset(hf_split, spec, img_size=data_cfg.get("img_size", 510), crop_size=data_cfg.get("crop_size", 384))
    picks = np.linspace(0, len(ds) - 1, args.gallery).round().astype(int)
    images, patches, cams = [], [], []
    for i in picks:
        sample = ds[int(i)]
        x = sample["image"].unsqueeze(0).to(placement)
        if model.backbone is not None:
            cam, outp = grad_cam(model, x)
            cam = cam[0].numpy(force=True)
        else:
            with torch.no_grad():
                outp = model(x)
            cam = None
        pred = int(outp["logits"].argmax(1))
        ok = pred == sample["label"]
        box = sample.get("box")
        box = tuple(int(v) for v in box) if box is not None and box[0] >= 0 else None
        caption = (f"true: {short_name(ds.class_names[sample['label']])[:24]}\n"
                   f"pred: {short_name(ds.class_names[pred])[:24]} {'(correct)' if ok else '(wrong)'}")
        img = denormalize(sample["image"]).clamp(0, 1).permute(1, 2, 0).numpy()
        images.append({"image": img, "box": box, "caption": caption, "caption_color": "#1f2328" if ok else "#cf222e"})
        if "local_map" in outp:
            patches.append({"patch": outp["local_map"][0].float().numpy(force=True)})
        if cam is not None:
            cams.append({"image": img, "cam": cam})
    rows = [("Test image (box: annotation)", images)]
    if patches:
        rows.append(("Patch map A (local branch)", patches))
    if cams:
        rows.append(("Grad-CAM (global map)", cams))
    figures.gallery(rows, out / "gallery.png", "Where the model looks", note("test", len(picks)))
    return "gallery.png"


if __name__ == "__main__":
    main()
