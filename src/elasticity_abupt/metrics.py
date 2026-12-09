"""Accuracy, engineering-QoI and uncertainty-quality metrics (AGENTS.md Phase 3).

All functions are pure numpy/scipy and method-agnostic: they take ground truth and a
predictive mean (and std where relevant) for one sample or a set of per-sample scores.

Definitions (choices made where the project spec leaves room are marked *):

* Relative L2 error: ``||pred - true||_2 / ||true||_2`` over all nodes of one sample
  (*discrete nodal norm, not a mesh-weighted integral; vector fields use the Frobenius
  norm over nodes and components).
* Max von Mises error: ``|max(pred) - max(true)| / max(true)`` where each maximum is
  taken over all nodes of the field independently.
* Argmax distance: Euclidean distance between the node coordinates of ``argmax(pred)``
  and ``argmax(true)`` (*ties resolved by the first index, as ``numpy.argmax``).
* Peak hoop stress error: *peak = ``max_i |sigma_tt_i|`` over all hole-boundary nodes
  (all holes); error = ``|peak(pred) - peak(true)| / peak(true)``. The absolute value is
  used because the governing hoop stress can be compressive under shear-dominated loads.
* Spearman rho: Pearson correlation of average ranks (ties share their mean rank).
* AUROC: probability that a randomly chosen positive (OOD) sample has a higher score
  than a randomly chosen negative (ID) sample, ties counting 1/2 (Mann-Whitney U).
* Coverage: fraction of nodal values with ``|true - mean| <= k * std`` (*pooled over all
  nodes, components and samples of a split, i.e. a node-level -- not sample-averaged --
  frequency).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


def relative_l2(pred: np.ndarray, true: np.ndarray) -> float:
    """Relative discrete L2 error ``||pred - true|| / ||true||`` over all entries.

    Args:
        pred: Predicted nodal values, shape ``(N,)`` or ``(N, d)``.
        true: Ground-truth nodal values, same shape.

    Returns:
        The relative error; ``inf`` if ``true`` is identically zero and ``pred`` is not.
    """
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    _check_same_shape(pred, true)
    num, den = np.linalg.norm(pred - true), np.linalg.norm(true)
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return float(num / den)


def max_value_rel_error(pred: np.ndarray, true: np.ndarray) -> float:
    """``|max(pred) - max(true)| / |max(true)|`` (maxima taken independently)."""
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    true_max = float(np.max(true))
    return abs(float(np.max(pred)) - true_max) / abs(true_max)


def argmax_distance(pred: np.ndarray, true: np.ndarray, coords: np.ndarray) -> float:
    """Euclidean distance between the locations of the predicted and true maxima.

    Args:
        pred: Predicted nodal scalar field ``(N,)``.
        true: True nodal scalar field ``(N,)``.
        coords: Node coordinates ``(N, dim)``.
    """
    coords = np.asarray(coords, dtype=float)
    _check_same_shape(np.asarray(pred), np.asarray(true))
    return float(np.linalg.norm(coords[np.argmax(pred)] - coords[np.argmax(true)]))


def peak_abs(values: np.ndarray) -> float:
    """Peak magnitude ``max_i |v_i|`` of a nodal field."""
    return float(np.max(np.abs(np.asarray(values, dtype=float))))


def peak_abs_rel_error(pred: np.ndarray, true: np.ndarray) -> float:
    """``|peak_abs(pred) - peak_abs(true)| / peak_abs(true)`` (peaks located independently)."""
    true_peak = peak_abs(true)
    return abs(peak_abs(pred) - true_peak) / true_peak


@dataclass(frozen=True)
class CoverageCount:
    """Numerator/denominator of a node-level coverage frequency (summable over samples)."""

    covered: int
    total: int

    def __add__(self, other: CoverageCount) -> CoverageCount:
        return CoverageCount(self.covered + other.covered, self.total + other.total)

    @property
    def fraction(self) -> float:
        """Covered fraction (``nan`` for an empty count)."""
        return self.covered / self.total if self.total else math.nan


def coverage_count(true: np.ndarray, mean: np.ndarray, std: np.ndarray, k: float) -> CoverageCount:
    """Count nodal values inside the interval ``mean +/- k * std`` (closed interval).

    Args:
        true: Ground truth, any shape.
        mean: Predictive mean, same shape.
        std: Predictive standard deviation (>= 0), same shape.
        k: Interval half-width in standard deviations.
    """
    true, mean, std = (np.asarray(a, dtype=float) for a in (true, mean, std))
    _check_same_shape(true, mean)
    _check_same_shape(true, std)
    if np.any(std < 0):
        raise ValueError("std must be non-negative")
    inside = np.abs(true - mean) <= k * std
    return CoverageCount(int(inside.sum()), int(inside.size))


def gaussian_coverage(k: float) -> float:
    """Nominal probability mass of ``N(0, 1)`` within ``+/- k`` (reference for coverage)."""
    return math.erf(k / math.sqrt(2.0))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties).

    Returns:
        ``rho`` in [-1, 1], or ``nan`` if fewer than two samples or a constant input.
    """
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    _check_same_shape(x, y)
    if x.size < 2:
        return math.nan
    rx, ry = rankdata(x) - (x.size + 1) / 2, rankdata(y) - (y.size + 1) / 2
    den = math.sqrt(float(np.sum(rx**2) * np.sum(ry**2)))
    if den == 0.0:
        return math.nan
    return float(np.sum(rx * ry) / den)


def auroc(scores_negative: np.ndarray, scores_positive: np.ndarray) -> float:
    """Area under the ROC curve for separating positives (high score) from negatives.

    Computed exactly via the Mann-Whitney U statistic with average ranks, which equals
    ``P(s_pos > s_neg) + 0.5 * P(s_pos == s_neg)``.

    Args:
        scores_negative: Scores of the negative class (here: ID test samples).
        scores_positive: Scores of the positive class (here: OOD samples).

    Returns:
        AUROC in [0, 1]; ``nan`` if either class is empty.
    """
    neg = np.asarray(scores_negative, dtype=float).ravel()
    pos = np.asarray(scores_positive, dtype=float).ravel()
    if neg.size == 0 or pos.size == 0:
        return math.nan
    ranks = rankdata(np.concatenate([neg, pos]))
    u_pos = float(np.sum(ranks[neg.size :])) - pos.size * (pos.size + 1) / 2
    return u_pos / (pos.size * neg.size)


def summarize(values: np.ndarray) -> dict[str, float]:
    """Mean, median, min and max of per-sample values."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"mean": math.nan, "median": math.nan, "min": math.nan, "max": math.nan}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _check_same_shape(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
