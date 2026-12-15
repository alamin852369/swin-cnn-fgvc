"""Patch-wise feature maps and Grad-CAM for trained checkpoints (Figs. 5 and 6 of the presentation).

Each image is resized and center-cropped like the test set. Grad-CAM uses the global feature
map and the predicted class; the patch-wise map is the local map A, with its strongest cell
boxed in red.

Examples:
    # Fig. 5: input, patch-wise feature map and Grad-CAM of one model
    python visualize.py --checkpoints runs/cub/swin_cnn/seed0/best.pth --images a.jpg b.jpg c.jpg --output fig5.png

    # Fig. 6: Grad-CAM of the global-only baseline and of SwinCNN on the same images
    python visualize.py --checkpoints runs/cub/swin_only/seed0/best.pth runs/cub/swin_cnn/seed0/best.pth \
        --names Baseline Proposed --no-patch-maps --images a.jpg b.jpg c.jpg --output fig6.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from analysis.hooks import grad_cam  # noqa: E402
from fgvc_data.transforms import build_transform, normalize  # noqa: E402
from models import load_checkpoint  # noqa: E402
from utils.runtime import default_placement  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description="Patch-wise feature maps and Grad-CAM")
    p.add_argument("--checkpoints", nargs="+", required=True, help="One row group per checkpoint")
    p.add_argument("--names", nargs="+", help="Row label per checkpoint (default: Model 1, Model 2, ...)")
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--output", default="figures/results/gradcam.png")
    p.add_argument("--no-patch-maps", action="store_true", help="Only show Grad-CAM rows")
    args = p.parse_args(argv)

    names = args.names or [f"Model {i + 1}" for i in range(len(args.checkpoints))]
    if len(names) != len(args.checkpoints):
        p.error("--names needs one name per checkpoint")

    placement = default_placement()
    view = build_transform(train=False)
    crops = [view(Image.open(path).convert("RGB")) for path in args.images]      # [0, 1] tensors
    inputs = [normalize(c).unsqueeze(0).to(placement) for c in crops]
    displays = [c.permute(1, 2, 0).numpy() for c in crops]

    rows = [("Input image", [("image", d) for d in displays])]
    for ckpt_path, name in zip(args.checkpoints, names):
        model, _, _ = load_checkpoint(ckpt_path, placement)
        cams, patches = [], []
        for x in inputs:
            if model.backbone is not None:
                cam, out = grad_cam(model, x)
                cams.append(cam[0].numpy(force=True))
            else:
                with torch.no_grad():
                    out = model(x)
            patches.append(out["local_map"][0].float().numpy(force=True) if "local_map" in out else None)
        if not args.no_patch_maps and patches[0] is not None:
            rows.append((f"{name}: patch-wise feature map", [("patch", pm) for pm in patches]))
        if cams:
            rows.append((f"{name}: Grad-CAM", [("cam", (d, cam)) for d, cam in zip(displays, cams)]))
        del model

    fig, axes = plt.subplots(len(rows), len(inputs), figsize=(2.6 * len(inputs), 2.9 * len(rows)), squeeze=False)
    for r, (title, cells) in enumerate(rows):
        for c, (kind, data) in enumerate(cells):
            ax = axes[r, c]
            ax.axis("off")
            if kind == "image":
                ax.imshow(data)
            elif kind == "patch":
                ax.imshow(data, cmap="viridis")
                y, x = np.unravel_index(np.argmax(data), data.shape)
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
            else:
                img, cam = data
                ax.imshow(img)
                ax.imshow(cam, cmap="jet", alpha=0.5)
        axes[r, 0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
