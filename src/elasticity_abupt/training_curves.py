"""Training curves of all ensemble members from Noether's tracker files.

Noether's built-in tracker stores every logged scalar in
``models/seed{seed}/train/tracker/entries.th`` as ``{key: {update: value}}``. We read the
per-epoch training loss (``loss/online/total/E1``, mean over the epoch's updates) and the
validation loss (``loss/val/total``), convert update counts to epochs with the logged
``epoch`` entry, and plot both on a log axis, one colour per member.

Command line (Snakemake rule ``training_curves``)::

    python -m elasticity_abupt.training_curves --models-dir results/full/models \\
        --seeds 0 1 2 3 4 --out results/full/figures/training_curves
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from elasticity_abupt.plotting import save_figure

TRAIN_KEY = "loss/online/total/E1"
VAL_KEY = "loss/val/total"


@dataclass(frozen=True)
class Curves:
    """Loss curves of one member, indexed by epoch."""

    seed: int
    train_epoch: np.ndarray
    train_loss: np.ndarray
    val_epoch: np.ndarray
    val_loss: np.ndarray


def updates_per_epoch(epoch_entries: dict[int, float]) -> float:
    """Number of optimiser updates per epoch, from the ``epoch`` tracker entry."""
    last_update = max(epoch_entries)
    last_epoch = epoch_entries[last_update]
    if last_epoch <= 0:
        raise ValueError("tracker has no completed epoch")
    return last_update / last_epoch


def curves_from_entries(entries: dict[str, dict[int, float]], seed: int) -> Curves:
    """Extract train/val loss vs. epoch from a tracker ``entries`` dictionary."""
    per_epoch = updates_per_epoch(entries["epoch"])

    def series(key: str) -> tuple[np.ndarray, np.ndarray]:
        items = sorted(entries[key].items())
        updates = np.array([u for u, _ in items], dtype=float)
        values = np.array([v for _, v in items], dtype=float)
        return updates / per_epoch, values

    train_epoch, train_loss = series(TRAIN_KEY)
    val_epoch, val_loss = series(VAL_KEY)
    return Curves(seed, train_epoch, train_loss, val_epoch, val_loss)


def load_curves(models_dir: Path, seed: int) -> Curves:
    """Read the tracker file of member ``seed``."""
    path = Path(models_dir) / f"seed{seed}" / "train" / "tracker" / "entries.th"
    entries = torch.load(path, weights_only=False)
    return curves_from_entries(entries, seed)


def plot_training_curves(curves: list[Curves], stem: Path) -> list[Path]:
    """Train (solid) and validation (dashed, markers) loss of every member."""
    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, max(len(curves), 1)))
    for colour, c in zip(colours, curves, strict=True):
        ax.plot(c.train_epoch, c.train_loss, color=colour, lw=1.2, label=f"seed {c.seed}")
        ax.plot(c.val_epoch, c.val_loss, color=colour, lw=1.0, ls="--", marker="o", ms=2.5)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted MSE (normalised targets)")
    ax.set_title("AB-UPT training: train (solid) and ID validation (dashed)", fontsize=9)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=7, frameon=False, ncols=2)
    return save_figure(fig, stem)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="output stem (no suffix)")
    args = parser.parse_args(argv)
    curves = [load_curves(args.models_dir, s) for s in args.seeds]
    for path in plot_training_curves(curves, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
