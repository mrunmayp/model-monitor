"""The statistics, checked against values worked out by hand or known cases."""

import numpy as np
import pytest

from monitor_server import metrics


def test_ece_by_hand():
    # Bin 0.9-1.0: confidence 0.95, half right -> gap 0.45. Bin 0.6-0.7: 0.65, all right -> 0.35
    assert metrics.calibration_error([0.95, 0.95, 0.65, 0.65], [1, 0, 1, 1]) == pytest.approx(0.40)
    assert metrics.calibration_error([1.0], [1]) == 0
    assert metrics.calibration_error([], []) is None


def test_wilson_interval():
    low, high = metrics.wilson_interval(90, 100)
    assert (low, high) == (pytest.approx(0.8256, abs=1e-3), pytest.approx(0.9448, abs=1e-3))
    assert metrics.wilson_interval(0, 0) == (None, None)
    assert metrics.wilson_interval(5, 5)[1] == 1.0


def test_summary_uses_only_known_labels():
    s = metrics.summarize(["a", "a", "b"], [0.9, 0.8, 0.7], [1, None, 3], ["a", "b", None])
    assert (s["predictions"], s["labeled"], s["accuracy"]) == (3, 2, 0.5)
    assert s["latency_p50_ms"] == 2
    assert s["overconfidence"] == pytest.approx(0.35)
    assert s["label_share"] == {"a": 0.6667, "b": 0.3333}


def test_empty_window():
    s = metrics.summarize([], [], [], [])
    assert s["predictions"] == 0
    assert s["accuracy"] is s["ece"] is s["latency_p95_ms"] is s["mean_confidence"] is None


def test_psi_by_hand():
    # Shares 50/50 -> 75/25: 0.25*ln(1.5) - 0.25*ln(0.5) = 0.2747 (large counts hide the +0.5)
    assert metrics.psi([5e6, 5e6], [7.5e6, 2.5e6]) == pytest.approx(0.2747, abs=1e-4)
    assert metrics.psi([10, 20], [10, 20]) == 0


rng = np.random.default_rng(0)
NORMAL = rng.normal(0, 1, 1000).tolist()


def test_same_distribution_is_stable():
    assert metrics.compare(NORMAL, rng.normal(0, 1, 1000).tolist())["level"] == "stable"


@pytest.mark.parametrize("current", [
    rng.normal(1.5, 1, 500).tolist(),  # shifted
    rng.normal(0, 4, 500).tolist(),    # same mean, wider
    NORMAL[:250] + [None] * 250,       # half the values went missing
    ["1.0"] * 500,                     # the type changed from number to text
])  # fmt: skip
def test_numeric_drift_is_major(current):
    assert metrics.compare(NORMAL, current)["level"] == "major"


def test_categories():
    reference = ["en"] * 800 + ["es"] * 200
    assert metrics.compare(reference, ["en"] * 160 + ["es"] * 40)["level"] == "stable"
    assert metrics.compare(reference, ["en"] * 100 + ["fr"] * 100)["level"] == "major"


def test_type_change_is_seen_even_with_many_rare_categories():
    reference = [f"word{i}" for i in range(500)]
    assert metrics.compare(reference, [5.0] * 100)["level"] == "major"


def test_constant_feature():
    assert metrics.compare([1.0] * 200, [1.0] * 100)["level"] == "stable"
    assert metrics.compare([1.0] * 200, [0.0] * 100)["level"] == "major"


def test_feature_that_only_exists_now():
    assert metrics.compare([None] * 200, [1.0] * 100)["level"] == "major"


def test_too_little_data_is_not_judged():
    assert metrics.compare(NORMAL, [9.0] * 29)["level"] == "not_enough_data"


def test_small_window_needs_a_bigger_psi():
    assert metrics.psi_noise_limit(10, 1000, 50) > 0.25 > metrics.psi_noise_limit(10, 1000, 1000)


def right(count, total):
    return [True] * count + [False] * (total - count)


@pytest.mark.parametrize("current, level", [
    (right(92, 100), "stable"),
    (right(88, 100), "stable"),       # 4 points lower, but could be luck with 100 labels
    (right(8800, 10_000), "moderate"),  # the same 4 points with many labels: real
    (right(70, 100), "major"),
    (right(100, 100), "stable"),      # better is not a drop
    (right(9900, 10_000)[:29], "not_enough_data"),
    ([None] * 500, "not_enough_data"),
])  # fmt: skip
def test_accuracy_drop(current, level):
    assert metrics.accuracy_drop(right(1840, 2000), current)["level"] == level


def test_tiny_drop_is_ignored_even_when_certain():
    result = metrics.accuracy_drop(right(92_000, 100_000), right(91_000, 100_000))
    assert result["p_value"] < 0.001
    assert result["level"] == "stable"
