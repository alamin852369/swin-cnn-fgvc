"""Fine-grained datasets from the Hugging Face Hub, leakage-free splits and evaluation perturbations.

Downloads are stored under the repository's datasets/ folder by default (DATA_DIR).
"""

from utils.repro import REPO_ROOT

from fgvc_data.hub import CUB_GROUPS, DATASETS, DatasetSpec, HubImageDataset, load_split  # noqa: E402
from fgvc_data.splits import SplitPlan, plan_splits, stratified_split, stratified_subset  # noqa: E402

DATA_DIR = REPO_ROOT / "datasets"

__all__ = ["CUB_GROUPS", "DATASETS", "DATA_DIR", "DatasetSpec", "HubImageDataset", "SplitPlan",
           "load_split", "plan_splits", "stratified_split", "stratified_subset"]
