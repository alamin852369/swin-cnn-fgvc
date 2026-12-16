"""Real images of a benchmark as the models see them, written to figures/results/<dataset>_examples/.

  inputs.png         the original test photos at the --inputs evenly spaced positions that
                     plot_results.py --gallery uses, with class and box annotation
  samples.png        test images (evaluation view) with their box annotation and class
  perturbations.png  one test image under every robustness perturbation of evaluate.py

    python scripts/plot_examples.py --dataset cub
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from analysis.figures import gallery  # noqa: E402
from analysis.labels import display_name  # noqa: E402
from fgvc_data import DATA_DIR, DATASETS, HubImageDataset, load_split  # noqa: E402
from fgvc_data.hub import decode_image  # noqa: E402
from fgvc_data.transforms import box_to_xyxy  # noqa: E402
from fgvc_data.robustness import MASKS, SEVERITY, parse_perturbation  # noqa: E402
from fgvc_data.transforms import denormalize  # noqa: E402


def to_display(sample):
    return denormalize(sample["image"]).clamp(0, 1).permute(1, 2, 0).numpy()


def box_of(sample):
    box = sample.get("box")
    return tuple(int(v) for v in box) if box is not None and box[0] >= 0 else None


def main(argv=None):
    p = argparse.ArgumentParser(description="Real benchmark images and perturbations")
    p.add_argument("--dataset", default="cub", choices=sorted(DATASETS))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--data-source")
    p.add_argument("--samples", type=int, default=20, help="Test images with boxes in samples.png (same positions as inputs.png)")
    p.add_argument("--inputs", type=int, default=20, help="Original photos in inputs.png (0: none)")
    p.add_argument("--inputs-cols", type=int, default=5)
    p.add_argument("--no-boxes", action="store_true", help="Leave out the box annotation in inputs.png")
    p.add_argument("--index", type=int, default=0, help="Test image shown under the perturbations")
    p.add_argument("--severity", type=int, default=3)
    p.add_argument("--output")
    args = p.parse_args(argv)

    spec = DATASETS[args.dataset]
    data = load_split(spec, spec.test_split, args.data_source, str(Path(args.data_dir) / "hub"))
    out = Path(args.output or ROOT / "figures" / "results" / f"{args.dataset}_examples")
    out.mkdir(parents=True, exist_ok=True)
    clean = HubImageDataset(data, spec)
    view = "evaluation view: resize to 510 x 510, center crop 384 x 384"

    made = []
    if args.inputs > 0:
        picks = np.linspace(0, len(clean) - 1, args.inputs).round().astype(int)
        panels = []
        for i in picks:
            row = data[int(i)]
            photo = np.asarray(decode_image(row[spec.image]))
            box = (tuple(int(v) for v in box_to_xyxy(row[spec.bbox], spec.bbox_format))
                   if spec.bbox and row.get(spec.bbox) is not None and not args.no_boxes else None)
            name = display_name(clean.class_names[row[spec.label]], spec.name)
            panels.append({"image": photo, "box": box, "caption": f"test #{int(i)}\n{name}"})
        cols = max(1, args.inputs_cols)
        rows = [("", panels[k:k + cols]) for k in range(0, len(panels), cols)]
        gallery(rows, out / "inputs.png", f"{spec.title}: the {len(panels)} input images of the result gallery",
                f"{spec.title} test split from the Hugging Face Hub ({spec.hub_id}), {len(clean)} images · "
                f"{len(panels)} photos at evenly spaced positions of the split (the rule of plot_results.py "
                "--gallery), shown as stored" + ("" if args.no_boxes else " · green: annotated box"))
        made.append("inputs.png")

    picks = np.linspace(0, len(clean) - 1, args.samples).round().astype(int)
    panels = []
    for i in picks:
        s = clean[int(i)]
        name = display_name(clean.class_names[s["label"]], spec.name)
        panels.append({"image": to_display(s), "box": box_of(s), "caption": f"test #{int(i)}\n{name}"})
    cols = max(1, args.inputs_cols)
    rows = [("", panels[k:k + cols]) for k in range(0, len(panels), cols)]
    gallery(rows, out / "samples.png", f"{spec.title}: the {len(panels)} test images as the model sees them, with box annotation",
            f"{spec.title} test split from the Hugging Face Hub ({spec.hub_id}) · {len(panels)} images at evenly spaced "
            f"positions of the split · {view} · green: annotated box")

    specs = ["clean"] + [f"{name}:{args.severity}" for name in SEVERITY]
    if clean.has_boxes():
        specs += [f"mask:{m}" for m in MASKS]
    panels = []
    for text in specs:
        ds = clean if text == "clean" else HubImageDataset(data, spec, perturb=parse_perturbation(text))
        s = ds[args.index]
        panels.append({"image": to_display(s), "caption": text.replace("_", " ")})
    half = (len(panels) + 1) // 2
    rows = [("", panels[:half]), ("", panels[half:])]
    gallery(rows, out / "perturbations.png", "Robustness test conditions (evaluate.py --perturb-all)",
            f"{spec.title} test image {args.index} · corruptions at severity {args.severity} (ImageNet-C "
            f"parameters) · masks set the region to the normalization mean · {view}")
    made += ["samples.png", "perturbations.png"]
    print(f"Saved {', '.join(made)} to {out}")


if __name__ == "__main__":
    main()
