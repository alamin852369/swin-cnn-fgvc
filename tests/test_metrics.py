import math

import numpy as np

from analysis.complementarity import mcnemar_exact, pairwise, yules_q
from evaluation.metrics import (classification_metrics, confusion_matrix, expected_calibration_error, per_category,
                                routing_curve, wilson_interval)
from evaluation.tables import fmt_mean_std, to_latex


def test_perfect_predictions():
    labels = np.arange(10) % 5
    logits = np.full((10, 5), -20.0)
    logits[np.arange(10), labels] = 20.0
    m = classification_metrics(logits, labels)
    assert m["top1"] == 100 and m["top5"] == 100 and m["nll"] < 1e-6 and m["ece"] < 1e-4
    assert m["entropy_error"] is None


def test_uniform_predictions():
    labels = np.arange(8) % 4
    m = classification_metrics(np.zeros((8, 4)), labels)
    assert math.isclose(m["nll"], math.log(4))
    assert math.isclose(m["brier"], 0.75)  # (1 - 1/4)^2 + 3 (1/4)^2


def test_ece_of_overconfident_model():
    conf = np.full(100, 0.9)
    correct = np.r_[np.ones(60), np.zeros(40)].astype(bool)
    assert math.isclose(expected_calibration_error(conf, correct), 0.3)


def test_wilson_and_confusion():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    cm = confusion_matrix(np.array([0, 1, 1]), np.array([0, 1, 0]), 2)
    assert cm.tolist() == [[1, 1], [0, 1]]


def test_per_category_uses_the_last_word():
    names = ["001.Acadian_Flycatcher", "002.Herring_Gull", "003.Ring_Gull"]
    rows = per_category(np.array([1, 2, 0]), np.array([1, 2, 0]), names, ["Gull", "Flycatcher"])
    assert rows[0]["category"] == "Gull" and rows[0]["classes"] == 2 and rows[0]["f1"] == 100


def test_routing_curve_endpoints():
    labels = np.array([0, 1])
    base = np.array([[5.0, 0.0], [5.0, 0.0]])
    refined = np.array([[0.0, 5.0], [0.0, 5.0]])
    curve = routing_curve(base, refined, labels, [-0.01, 1.0])
    assert curve[0]["invocation_rate"] == 100 and curve[1]["invocation_rate"] == 0


def test_pairwise_statistics():
    labels = np.zeros(20, dtype=int)
    a = np.r_[np.zeros(15), np.ones(5)].astype(int)       # 15 right
    b = np.r_[np.ones(5), np.zeros(15)].astype(int)       # 15 right, different errors
    r = pairwise(labels, a, b)
    assert r["oracle"] == 100 and math.isclose(r["complementarity"], 25)
    assert r["yules_q"] == -1
    assert mcnemar_exact(5, 5) == 1.0 and mcnemar_exact(10, 0) < 0.01
    assert math.isnan(yules_q(0, 0, 0, 0))


def test_tables():
    assert fmt_mean_std([1.0, 3.0]) == "2.00 ± 1.41"
    assert fmt_mean_std([2.0]) == "2.00"
    tex = to_latex([{"Model": "swin_cnn", "Top-1": "91.0 ± 0.1"}], ["Model", "Top-1"])
    assert r"swin\_cnn" in tex and r"$\pm$" in tex


def test_reliability_figure_shows_the_reported_ece(tmp_path):
    from analysis.figures import reliability_diagram

    # flat outputs: every confidence lies in the first bin, far from its centre, while 2 of 40 are right
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 0.01, size=(40, 200))
    labels = logits.argmax(1)
    labels[2:] = (labels[2:] + 1) % 200
    reported = classification_metrics(logits, labels)["ece"]
    shown = 100 * reliability_diagram(logits, labels, tmp_path / "reliability.png")
    assert abs(shown - reported) < 1e-9 and (tmp_path / "reliability.png").exists()


def test_cub_class_names_are_printed_as_english_names():
    from analysis.labels import display_name

    expected = {"001.Black_footed_Albatross": "Black-footed Albatross", "009.Brewer_Blackbird": "Brewer's Blackbird",
                "124.Le_Conte_Sparrow": "Le Conte's Sparrow", "141.Artic_Tern": "Arctic Tern",
                "126.Nelson_Sharp_tailed_Sparrow": "Nelson's Sharp-tailed Sparrow", "146.Forsters_Tern": "Forster's Tern",
                "159.Black_and_white_Warbler": "Black-and-white Warbler", "022.Chuck_will_Widow": "Chuck-will's-widow",
                "103.Sayornis": "Sayornis", "200.Common_Yellowthroat": "Common Yellowthroat"}
    assert {raw: display_name(raw, "cub") for raw in expected} == expected
    assert display_name("globe_thistle", "flowers") == "globe thistle"  # CUB rules only for CUB


def test_accuracy_axis_starts_at_zero_and_fits_low_values():
    from analysis.figures import accuracy_axis_top

    assert accuracy_axis_top(3.5) == 5 and accuracy_axis_top(0.0) == 5
    assert accuracy_axis_top(9.0) == 15 and accuracy_axis_top(40.0) == 50
    assert accuracy_axis_top(50.5) == 100 and accuracy_axis_top(99.0) == 100


def test_per_class_panel_does_not_pick_from_a_tie():
    from analysis.figures import ranked_classes

    spread = np.array([50.0, 10.0, np.nan, 0.0, 30.0])
    title, order = ranked_classes(spread, 2)
    assert title == "Hardest 2 classes" and order.tolist() == [3, 1]
    tied = np.array([0.0, 80.0, 0.0, 0.0, 20.0, np.nan])
    title, order = ranked_classes(tied, 2)
    assert title == "Best 2 classes (3 of 5 classes are at 0%)" and order.tolist() == [1, 4]
