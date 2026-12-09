"""Unit tests for elasticity_abupt.metrics against hand-computed values."""

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from elasticity_abupt import metrics


def test_relative_l2_scalar_and_vector() -> None:
    true = np.array([3.0, 4.0])  # ||true|| = 5
    assert metrics.relative_l2(np.array([3.0, 5.0]), true) == pytest.approx(0.2)
    true_v = np.array([[1.0, 0.0], [0.0, 1.0]])  # Frobenius norm sqrt(2)
    pred_v = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert metrics.relative_l2(pred_v, true_v) == pytest.approx(1 / math.sqrt(2))


def test_relative_l2_zero_truth_and_shape_check() -> None:
    assert metrics.relative_l2(np.zeros(3), np.zeros(3)) == 0.0
    assert metrics.relative_l2(np.ones(3), np.zeros(3)) == math.inf
    with pytest.raises(ValueError):
        metrics.relative_l2(np.zeros(3), np.zeros(4))


def test_max_value_and_argmax_distance() -> None:
    coords = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
    true = np.array([1.0, 2.0, 0.5])  # max 2 at node 1
    pred = np.array([2.2, 1.0, 0.0])  # max 2.2 at node 0
    assert metrics.max_value_rel_error(pred, true) == pytest.approx(0.1)
    assert metrics.argmax_distance(pred, true, coords) == pytest.approx(5.0)
    assert metrics.argmax_distance(true, true, coords) == 0.0


def test_peak_abs_uses_magnitude() -> None:
    true = np.array([1.0, -3.0, 2.0])  # peak |.| = 3 (compressive)
    pred = np.array([3.3, -1.0, 0.0])  # peak |.| = 3.3 at another node
    assert metrics.peak_abs(true) == 3.0
    assert metrics.peak_abs_rel_error(pred, true) == pytest.approx(0.1)


def test_coverage_count_closed_interval() -> None:
    true = np.array([0.0, 1.0, 2.0, 3.0])
    mean = np.zeros(4)
    std = np.ones(4)
    count = metrics.coverage_count(true, mean, std, k=2.0)  # |err| <= 2 for 0, 1, 2
    assert (count.covered, count.total) == (3, 4)
    total = count + metrics.CoverageCount(1, 4)
    assert total.fraction == pytest.approx(0.5)
    assert math.isnan(metrics.CoverageCount(0, 0).fraction)
    with pytest.raises(ValueError):
        metrics.coverage_count(true, mean, -std, k=2.0)


def test_gaussian_coverage_reference() -> None:
    assert metrics.gaussian_coverage(2.0) == pytest.approx(0.9544997, abs=1e-6)
    assert metrics.gaussian_coverage(1.0) == pytest.approx(0.6826895, abs=1e-6)


def test_spearman_hand_computed() -> None:
    # ranks x = 1..5, ranks y = 2,1,4,3,5 -> sum d^2 = 4 -> rho = 1 - 6*4/(5*24) = 0.8
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([20.0, 10.0, 40.0, 30.0, 50.0])
    assert metrics.spearman_rho(x, y) == pytest.approx(0.8)
    assert metrics.spearman_rho(x, -y) == pytest.approx(-0.8)
    assert metrics.spearman_rho(x, np.exp(x)) == pytest.approx(1.0)


def test_spearman_ties_match_scipy() -> None:
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 30).astype(float)
    y = x + rng.integers(0, 3, 30)
    assert metrics.spearman_rho(x, y) == pytest.approx(spearmanr(x, y).statistic)


def test_spearman_degenerate() -> None:
    assert math.isnan(metrics.spearman_rho(np.ones(4), np.arange(4.0)))
    assert math.isnan(metrics.spearman_rho(np.ones(1), np.ones(1)))


def test_auroc_hand_computed() -> None:
    assert metrics.auroc([0.1, 0.2], [0.3, 0.4]) == 1.0
    assert metrics.auroc([0.3, 0.4], [0.1, 0.2]) == 0.0
    # pairs (pos, neg): (0.25, 0.1)>, (0.25, 0.3)<, (0.35, 0.1)>, (0.35, 0.3)> -> 3/4
    assert metrics.auroc([0.1, 0.3], [0.25, 0.35]) == pytest.approx(0.75)
    # one tie counts 1/2: pairs (0.2,0.2)=, (0.2,0.1)>, -> (0.5 + 1) / 2
    assert metrics.auroc([0.2, 0.1], [0.2]) == pytest.approx(0.75)
    assert math.isnan(metrics.auroc([], [1.0]))


def test_auroc_matches_pairwise_definition() -> None:
    rng = np.random.default_rng(1)
    neg, pos = rng.normal(size=17).round(1), rng.normal(0.5, size=11).round(1)
    diff = pos[:, None] - neg[None, :]
    expected = np.mean((diff > 0) + 0.5 * (diff == 0))
    assert metrics.auroc(neg, pos) == pytest.approx(expected)


def test_summarize() -> None:
    s = metrics.summarize(np.array([1.0, 2.0, 6.0]))
    assert s == {"mean": 3.0, "median": 2.0, "min": 1.0, "max": 6.0}
    assert math.isnan(metrics.summarize(np.array([]))["mean"])
