"""Real images of a benchmark as the models see them, written to figures/results/<dataset>_examples/.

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
from fgvc_data import DATA_DIR, DATASETS, HubImageDataset, load_split  # noqa: E402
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
    p.add_argument("--samples", type=int, default=8)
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

    picks = np.linspace(0, len(clean) - 1, args.samples).round().astype(int)
    panels = []
    for i in picks:
        s = clean[int(i)]
        name = clean.class_names[s["label"]].split(".", 1)[-1].replace("_", " ")
        panels.append({"image": to_display(s), "box": box_of(s), "caption": name[:30]})
    half = (len(panels) + 1) // 2
    rows = [("", panels[:half]), ("", panels[half:])]
    gallery(rows, out / "samples.png", f"{spec.title}: test images with box annotation",
            f"{spec.title} test split from the Hugging Face Hub ({spec.hub_id}) · {view} · green: annotated box")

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
    print(f"Saved samples.png and perturbations.png to {out}")


if __name__ == "__main__":
    main()
