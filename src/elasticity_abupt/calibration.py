"""Post-hoc recalibration of the predictive std on a held-out calibration split.

Each field's std gets a single scale factor ``s``, fitted on the validation split, so
that ``mean +/- k * s * std`` reaches a target coverage (the nominal Gaussian coverage of
``+/- k`` std). ``s`` is the split-conformal quantile of the normalised residuals
``z = |true - mean| / std`` pooled over all nodes, components and samples of the
calibration split:

    q = z_(ceil((n + 1) * target)),    s = q / k

(``z_(i)`` is the i-th smallest of the ``n`` values). This is the conformal recipe
applied to nodes. Its coverage guarantee needs exchangeable calibration and test values.
Nodes of one sample are correlated, so the guarantee is only approximate at node level.
OOD samples are not exchangeable with the validation samples, so nothing is guaranteed
for them; reporting OOD coverage after calibration shows how far the ID calibration
carries over.

The validation split was already used for model selection (checkpoint choice), not for
calibration, so it is still held out from the scale fit's point of view but not
independent of the trained models; the test and OOD splits stay untouched.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def normalised_residuals(true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """``|true - mean| / std`` per value (flattened).

    A zero std gives ``0`` where the error is zero too and ``inf`` otherwise (no finite
    scale can cover such a value).
    """
    true, mean, std = (np.asarray(a, dtype=float).ravel() for a in (true, mean, std))
    if true.shape != mean.shape or true.shape != std.shape:
        raise ValueError("true, mean and std must have the same shape")
    if np.any(std < 0):
        raise ValueError("std must be non-negative")
    err = np.abs(true - mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, err / std, np.where(err > 0, np.inf, 0.0))
    return z


def conformal_quantile(z: np.ndarray, target: float) -> float:
    """Split-conformal quantile ``z_(ceil((n + 1) * target))`` of the scores ``z``.

    Returns ``inf`` if that rank exceeds ``n`` (too few calibration values for the
    target) and ``nan`` for an empty input.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target must lie in (0, 1)")
    z = np.sort(np.asarray(z, dtype=float).ravel())
    if z.size == 0:
        return math.nan
    rank = math.ceil((z.size + 1) * target)
    return float(z[rank - 1]) if rank <= z.size else math.inf


def std_scale(residuals: Iterable[np.ndarray], target: float, k: float) -> float:
    """Scale factor ``s`` so that ``+/- k * s * std`` covers ``target`` of the residuals.

    Args:
        residuals: Normalised residuals (:func:`normalised_residuals`) of every
            calibration sample.
        target: Target coverage, e.g. ``metrics.gaussian_coverage(k)``.
        k: Interval half-width in (scaled) standard deviations.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    parts = [np.asarray(r, dtype=float).ravel() for r in residuals]
    z = np.concatenate(parts) if parts else np.empty(0)
    return conformal_quantile(z, target) / k
