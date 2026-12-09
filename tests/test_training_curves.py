"""Tests for reading Noether tracker entries into training curves."""

from pathlib import Path

import numpy as np
import pytest
import torch

from elasticity_abupt.training_curves import (
    curves_from_entries,
    load_curves,
    plot_training_curves,
    updates_per_epoch,
)


def _entries(n_epochs: int = 4, updates: int = 10) -> dict[str, dict[int, float]]:
    last = n_epochs * updates
    return {
        "epoch": {1: 0, last: n_epochs},
        "loss/online/total/E1": {e * updates: 1.0 / e for e in range(1, n_epochs + 1)},
        "loss/val/total": {2 * updates: 0.6, 4 * updates: 0.4},
    }


def test_updates_per_epoch() -> None:
    assert updates_per_epoch({1: 0, 40: 4}) == 10
    with pytest.raises(ValueError):
        updates_per_epoch({1: 0})


def test_curves_convert_updates_to_epochs() -> None:
    c = curves_from_entries(_entries(), seed=3)
    np.testing.assert_allclose(c.train_epoch, [1, 2, 3, 4])
    np.testing.assert_allclose(c.train_loss, [1.0, 0.5, 1 / 3, 0.25])
    np.testing.assert_allclose(c.val_epoch, [2, 4])
    assert c.seed == 3


def test_load_and_plot(tmp_path: Path) -> None:
    tracker = tmp_path / "models" / "seed0" / "train" / "tracker"
    tracker.mkdir(parents=True)
    torch.save(_entries(), tracker / "entries.th")
    curves = [load_curves(tmp_path / "models", 0)]
    paths = plot_training_curves(curves, tmp_path / "fig" / "training_curves")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
