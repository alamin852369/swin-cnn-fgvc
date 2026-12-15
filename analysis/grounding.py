"""Part-level grounding: does the evidence fall on the annotated object?

For every evaluation image with a box annotation (CUB-200-2011, FGVC-Aircraft):
  energy    share of a map's mass inside the box (Grad-CAM energy, Wang et al., 2020)
  pointing  whether the map's maximum lies inside the box (pointing game, Zhang et al., 2018)
Both are reported for Grad-CAM on the global map and for the local patch map A. The mean box
area share is the energy a uniform map would score (the chance level).
"""

import numpy as np
import torch
from tqdm import tqdm

from analysis.hooks import grad_cam, patch_maps
from utils.runtime import autocast, make_loader, to_placement


def box_scores(maps, boxes):
    """Energy-in-box and pointing hit per map; maps (B, H, W), boxes (B, 4) as x0, y0, x1, y1."""
    energy, hits, area = [], [], []
    for m, (x0, y0, x1, y1) in zip(maps, boxes.tolist()):
        total = float(m.sum())
        inside = float(m[y0:y1, x0:x1].sum())
        energy.append(inside / total if total > 0 else float("nan"))
        y, x = divmod(int(m.argmax()), m.shape[1])
        hits.append(float(x0 <= x < x1 and y0 <= y < y1))
        area.append((x1 - x0) * (y1 - y0) / (m.shape[0] * m.shape[1]))
    return energy, hits, area


def grounding_scores(model, dataset, placement, precision="fp32", batch_size=16, workers=None, limit=None):
    if not dataset.has_boxes():
        raise ValueError(f"{dataset.spec.title} has no box annotation")
    loader = make_loader(dataset, batch_size, shuffle=False, workers=workers)
    model.eval()
    scores = {"gradcam_energy": [], "gradcam_pointing": [], "patch_energy": [], "patch_pointing": [],
              "box_area": []}
    seen = 0
    for batch in tqdm(loader, desc="grounding", leave=False):
        valid = batch["box"][:, 0] >= 0
        if not valid.any():
            continue
        b = to_placement({"image": batch["image"][valid]}, placement)
        boxes = batch["box"][valid]
        with autocast(placement, precision):
            if model.backbone is not None:
                cams, out = grad_cam(model, b["image"])
            else:
                with torch.no_grad():
                    cams, out = None, model(b["image"])
        size = b["image"].shape[-2:]
        if cams is not None:
            e, p, area = box_scores(cams.float().numpy(force=True), boxes)
            scores["gradcam_energy"] += e
            scores["gradcam_pointing"] += p
        pm = patch_maps(out, size)
        if pm is not None:
            e, p, area = box_scores(pm.float().numpy(force=True), boxes)
            scores["patch_energy"] += e
            scores["patch_pointing"] += p
        scores["box_area"] += area
        seen += int(valid.sum())
        if limit is not None and seen >= limit:
            break
    summary = {"images": seen}
    for k, v in scores.items():
        summary[k] = 100.0 * float(np.nanmean(v)) if v else None
    return summary
