"""End to end on the tiny dataset: train, resume, evaluate, compare, aggregate."""

import json

import numpy as np
import pytest
import torch
from conftest import FAST

import compare
import evaluate
import train


def run(tmp_path, tiny_cub, name, *extra):
    out = tmp_path / name
    train.main(["--dataset", "cub", "--data-source", tiny_cub, "--output-dir", str(out), "--epochs", "2",
                "--val-fraction", "0.34", *FAST, *extra])
    return out


@pytest.mark.parametrize("mode", ["swin_cnn", "swin_only", "cnn_only", "cross_attention_fusion", "confidence_routing"])
def test_train_writes_the_run_record(tmp_path, tiny_cub, mode):
    out = run(tmp_path, tiny_cub, mode, "--mode", mode)
    for f in ("config.json", "history.csv", "history.jsonl", "best.pth", "last.pth", "test_metrics.json",
              "test/metrics.json", "test/predictions.npz", "test/confusion.png", "test/per_class.csv"):
        assert (out / f).exists(), f
    record = json.loads((out / "test_metrics.json").read_text(encoding="utf-8"))
    assert record["protocol"]["selection"].startswith("validation")
    assert record["protocol"]["test_evaluations"] == 1
    assert 0 <= record["metrics"]["heads"]["logits"]["top1"] <= 100
    history = [json.loads(line) for line in (out / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(history) == 2 and "val_top1" in history[0]
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["data"]["train_size"] + config["data"]["val_size"] == 24
    torch.load(out / "last.pth", weights_only=True)


def test_resume_matches_an_uninterrupted_run(tmp_path, tiny_cub, monkeypatch):
    common = ["--dataset", "cub", "--data-source", tiny_cub, "--val-fraction", "0.34", "--epochs", "3", *FAST]
    full = tmp_path / "full"
    train.main(common + ["--output-dir", str(full), "--no-test"])

    # Interrupt a second run during its third epoch, then resume it
    calls = {"n": 0}
    original = train.train_one_epoch

    def interrupted(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    part = tmp_path / "part"
    monkeypatch.setattr(train, "train_one_epoch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train.main(common + ["--output-dir", str(part), "--no-test"])
    assert torch.load(part / "last.pth", weights_only=True)["epoch"] == 2
    monkeypatch.setattr(train, "train_one_epoch", original)
    train.main(common + ["--output-dir", str(part), "--no-test", "--resume", "auto"])

    a = torch.load(full / "last.pth", weights_only=True)
    b = torch.load(part / "last.pth", weights_only=True)
    assert b["epoch"] == 3 and len(b["history"]) == 3
    for k in a["state_dict"]:
        assert torch.allclose(a["state_dict"][k].float(), b["state_dict"][k].float(), atol=1e-6), k


def test_cached_features_protocol(tmp_path, tiny_cub):
    out = run(tmp_path, tiny_cub, "cached", "--mode", "swin_cnn", "--frozen-backbone", "--cache-features",
              "--data-dir", str(tmp_path / "data"), "--train-fraction", "0.5")
    record = json.loads((out / "test_metrics.json").read_text(encoding="utf-8"))
    assert record["protocol"]["training"].startswith("frozen backbone, cached features")
    assert record["protocol"]["tag"].startswith("frozen+cache")
    assert record["protocol"]["augmentation"].startswith("none")
    assert "0.5 train" in record["protocol"]["tag"]
    assert any((tmp_path / "data" / "feature_cache").rglob("features.npy"))


def test_evaluate_and_compare(tmp_path, tiny_cub, capsys):
    a = run(tmp_path, tiny_cub, "a", "--mode", "swin_only")
    b = run(tmp_path, tiny_cub, "b", "--mode", "swin_cnn")
    evaluate.main(["--checkpoint", str(b / "best.pth"), "--data-source", tiny_cub, "--batch-size", "8",
                   "--num-workers", "0", "--perturb", "gaussian_noise:2", "mask:object_only", "--grounding",
                   "--latency-images", "3"])
    out = b / "eval_test"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert {"heads", "robustness", "grounding", "latency", "branch_invocation"} <= metrics.keys()
    assert metrics["grounding"]["images"] == 12
    assert (out / "robustness.tex").exists() and (out / "summary.md").exists()
    evaluate.main(["--checkpoint", str(b / "best.pth"), "--data-source", tiny_cub, "--split", "val",
                   "--num-workers", "0", "--latency-images", "0", "--no-figure"])
    assert (b / "eval_val" / "metrics.json").exists()
    compare.main([str(a / "test" / "predictions.npz"), str(b / "test" / "predictions.npz"),
                  str(b / "test" / "predictions.npz:local_logits"), "--names", "global", "fused", "local",
                  "--output", str(tmp_path / "cmp")])
    assert (tmp_path / "cmp.tex").exists()
    rows = (tmp_path / "cmp.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 4  # header + 3 pairs
    preds = np.load(b / "test" / "predictions.npz")
    assert preds["logits"].shape == (12, 4)
