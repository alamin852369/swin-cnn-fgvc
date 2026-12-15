import pytest
import torch

from models import MODES, build_model, convert_legacy_config, convert_legacy_state, load_checkpoint
from models.checkpoint import is_legacy

TINY = {"backbone": "timm:resnet18", "num_classes": 6, "top_k": 3}


def tiny(mode, **kw):
    torch.manual_seed(0)
    return build_model({**TINY, "mode": mode, **kw}, pretrained=False)


@pytest.mark.parametrize("mode", sorted(MODES))
def test_every_mode_trains_and_predicts(mode):
    model = tiny(mode)
    x = torch.randn(3, 3, 128, 128)
    out = model(x)
    assert out["logits"].shape == (3, 6)
    out["logits"].sum().backward()
    model.eval()
    with torch.no_grad():
        assert model(x)["logits"].shape == (3, 6)


def test_additive_fusion_adds_a_feature_independent_term():
    """With additive fusion the head is linear in A: logits(F, A) - logits(F, 0) does not depend on F."""
    model = tiny("swin_cnn", head_conv_padding=0).eval()
    f1, f2 = torch.randn(2, 512, 4, 4), torch.randn(2, 512, 4, 4)
    a = torch.randn(2, 4, 4)
    head = model.head
    d1 = head(f1 + a[:, None]) - head(f1)
    d2 = head(f2 + a[:, None]) - head(f2)
    assert torch.allclose(d1, d2, atol=1e-4)


@pytest.mark.parametrize("padding, border_matters", [(0, False), (1, True)])
def test_head_conv_padding_and_border_patches(padding, border_matters):
    model = tiny("swin_only", head_conv_padding=padding).eval()
    f = torch.randn(1, 512, 12, 12)
    g = f.clone()
    g[..., -1, :] += 5.0  # change the last row only
    g[..., :, -1] += 5.0  # and the last column
    changed = not torch.allclose(model.head(f), model.head(g))
    assert changed == border_matters


def test_cross_attention_starts_as_the_global_model():
    model = tiny("cross_attention_fusion").eval()
    f = torch.randn(2, 512, 4, 4)
    maps = torch.randn(2, 6, 4, 4)
    assert torch.allclose(model.fusion(f, maps, maps.mean(1)), f)


def test_concat_fusion_starts_as_the_global_model():
    model = tiny("concat_fusion").eval()
    f = torch.randn(2, 512, 4, 4)
    maps = torch.randn(2, 6, 4, 4)
    assert torch.allclose(model.fusion(f, maps, maps.mean(1)), f, atol=1e-5)


def test_routing_thresholds():
    x = torch.randn(4, 3, 128, 128)
    for threshold, expected in ((1.1, 0), (-0.1, 4)):
        model = tiny("confidence_routing", route_threshold=threshold).eval()
        with torch.no_grad():
            out = model(x)
        assert int(out["routed"].sum()) == expected
        if expected == 0:
            assert torch.allclose(out["logits"], out["base_logits"])


def test_frozen_backbone_gets_no_gradient():
    model = tiny("swin_cnn", frozen_backbone=True)
    model.train()
    assert not model.backbone.training
    model(torch.randn(2, 3, 128, 128))["logits"].sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.classifier.weight.grad is not None


def test_cached_features_match_end_to_end():
    model = tiny("swin_cnn").eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        direct = model(x)["logits"]
        cached = model(x, features=model.backbone(x))["logits"]
    assert torch.allclose(direct, cached, atol=1e-5)


def test_legacy_checkpoint_conversion(tmp_path):
    """A state dict with the original attribute names loads into the new model unchanged."""
    model = tiny("swin_cnn", head_conv_padding=0).eval()
    legacy = {}
    for k, v in model.state_dict().items():
        k = k.replace("backbone.model.", "swin_base_model.features.model.")
        k = k.replace("local_branch.", "cnn_model.").replace("head_conv.", "out_conv.")
        legacy[k] = v
    assert is_legacy(legacy)
    assert convert_legacy_state(legacy).keys() == model.state_dict().keys()
    old_config = {"dataset": "cub", "num_classes": 6, "backbone": "timm:resnet18", "top_k": 3,
                  "use_patch_module": True, "use_fusion_conv": True}
    assert convert_legacy_config(old_config)["head_conv_padding"] == 0
    path = tmp_path / "legacy.pth"
    torch.save({"epoch": 3, "config": old_config, "state_dict": legacy}, path)
    loaded, config, _ = load_checkpoint(path)
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(loaded(x)["logits"], model(x)["logits"], atol=1e-5)
    assert config["mode"] == "swin_cnn"
