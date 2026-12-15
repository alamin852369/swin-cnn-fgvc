"""Interpretation: hooks and Grad-CAM, part-level grounding, branch complementarity statistics."""

from analysis.complementarity import align, load_predictions, mcnemar_exact, pairwise, yules_q
from analysis.grounding import box_scores, grounding_scores
from analysis.hooks import FeatureRecorder, grad_cam, normalize_maps, patch_maps

__all__ = ["FeatureRecorder", "align", "box_scores", "grad_cam", "grounding_scores", "load_predictions",
           "mcnemar_exact", "normalize_maps", "pairwise", "patch_maps", "yules_q"]
