"""Networks: global backbones, the local patch-wise CNN, fusion modules and the hybrid model."""

from models.backbones import BACKBONES, Backbone
from models.checkpoint import convert_legacy_config, convert_legacy_state, load_checkpoint
from models.fusion import FUSIONS, build_fusion
from models.hybrid import DEFAULT_CONFIG, MODES, FGVCModel, normalized_entropy, parameter_counts


def build_model(config, pretrained=True):
    return FGVCModel(config, pretrained=pretrained)


__all__ = ["BACKBONES", "DEFAULT_CONFIG", "FUSIONS", "MODES", "Backbone", "FGVCModel", "build_fusion",
           "build_model", "convert_legacy_config", "convert_legacy_state", "load_checkpoint",
           "normalized_entropy", "parameter_counts"]
