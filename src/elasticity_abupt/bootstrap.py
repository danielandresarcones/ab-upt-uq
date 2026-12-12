"""Percentile bootstrap confidence intervals over evaluation samples.

The evaluation sets are small (50 ID test samples, 100 OOD samples), so every summary
statistic in ``metrics.json`` gets a confidence interval from resampling the samples
with replacement. Groups (ID and OOD) are resampled independently (stratified), so
statistics that compare them, such as the AUROC, keep both group sizes.

What the intervals cover: the variability from *which test samples* were drawn. They do
not cover retraining variability (other data draws, other member seeds), which would
need repeated pipeline runs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

#: A statistic of the resampled groups: receives one index array per group.
Statistic = Callable[[Sequence[np.ndarray]], float]


def resample_indices(sizes: Sequence[int], n_resamples: int, seed: int) -> list[list[np.ndarray]]:
    """Stratified bootstrap index sets: ``n_resamples`` draws of one array per group.

    Drawing the indices once and reusing them for every statistic makes all intervals of
    a method share the same resamples (and keeps them reproducible from ``seed``).
    """
    rng = np.random.default_rng(seed)
    return [[rng.integers(0, n, size=n) for n in sizes] for _ in range(n_resamples)]


def percentile_ci(
    stat: Statistic, resamples: Sequence[Sequence[np.ndarray]], confidence: float
) -> list[float]:
    """Percentile interval ``[low, high]`` of ``stat`` over the bootstrap resamples.

    Resamples where the statistic is undefined (``nan``, e.g. a constant resample for a
    rank correlation) are dropped; if none is left the interval is ``[nan, nan]``.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    values = np.asarray([stat(idx) for idx in resamples], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [math.nan, math.nan]
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return [float(low), float(high)]
