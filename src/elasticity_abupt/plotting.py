"""Publication figures for the UQ evaluation (matplotlib, colourblind-safe).

* Key figure: per-sample predicted uncertainty vs. actual relative error, one panel per
  UQ method, ID and OOD distinguished by colour *and* marker shape (Okabe-Ito blue /
  vermillion, circles / triangles), Spearman rho per group in the legend.
* Example fields: rows = (ID, OOD) sample, columns = true von Mises, predicted mean,
  absolute error, predicted std. P2 node values are plotted with Gouraud shading on the
  linear (vertex-only) triangulation ``mesh/cells_linear``; edge-midpoint values are not
  drawn. True and predicted fields share one colour scale, error and std share another,
  so the std can be read directly against the error it should explain.

Every figure is saved as 300 dpi PNG and as vector PDF.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter, NullLocator
from matplotlib.tri import Triangulation

from elasticity_abupt.uq_io import GroundTruth, UQPrediction

#: Okabe-Ito colours: ID = blue, OOD = vermillion.
GROUP_STYLE: dict[str, dict[str, object]] = {
    "id": {"color": "#0072B2", "marker": "o"},
    "ood": {"color": "#D55E00", "marker": "^"},
}

#: Human-readable method names (fallback: the method key itself).
METHOD_LABELS: dict[str, str] = {
    "ensemble": "Deep ensemble",
    "gaussian_nll": "Gaussian-NLL head (baseline)",
    "transolver_ensemble": "Transolver ensemble (baseline)",
    "fe_stress_ensemble": "AB-UPT + FE stresses (ensemble)",
}

RC_PARAMS: dict[str, object] = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


@dataclass(frozen=True)
class ScatterGroup:
    """Per-sample points of one group (ID or OOD) for one method."""

    label: str
    uncertainty: np.ndarray
    error: np.ndarray
    rho: float


@dataclass(frozen=True)
class ScatterPanel:
    """One method's panel of the key figure."""

    method: str
    groups: dict[str, ScatterGroup]  # keys "id" / "ood"
    pooled_rho: float
    auroc: float
    title: str | None = None
    """Panel title (default: the method's display name)."""


def method_label(method: str) -> str:
    """Display name of a UQ method."""
    return METHOD_LABELS.get(method, method)


def save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    """Save ``fig`` as ``{stem}.png`` (300 dpi) and ``{stem}.pdf``; close it."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, bbox_inches="tight", metadata=_metadata(path))
    plt.close(fig)
    return paths


def _metadata(path: Path) -> dict[str, object]:
    """Fixed file metadata so repeated runs give byte-stable outputs where possible."""
    if path.suffix == ".pdf":
        return {"CreationDate": None, "ModDate": None}
    return {"Software": None}


def _use_log(values: np.ndarray) -> bool:
    """Log scale if all values are positive and they span more than one decade."""
    values = values[np.isfinite(values)]
    return values.size > 0 and bool(np.all(values > 0)) and values.max() / values.min() > 10


def _fmt_rho(rho: float) -> str:
    return "n/a" if not np.isfinite(rho) else f"{rho:.2f}"


def plot_uncertainty_vs_error(
    panels: Sequence[ScatterPanel],
    stem: Path,
    x_label: str = "Predicted uncertainty: mean nodal std of von Mises",
    y_label: str = "Relative L2 error of von Mises",
) -> list[Path]:
    """Key figure: per-sample uncertainty vs. error, one panel per method.

    Args:
        panels: One panel per UQ method (shared y axis = error).
        stem: Output path without suffix.
        x_label: Label of the uncertainty axis.
        y_label: Label of the error axis.

    Returns:
        Paths of the written PNG and PDF.
    """
    with plt.rc_context(RC_PARAMS):
        n = len(panels)
        fig, axes = plt.subplots(
            1, n, figsize=(3.4 * n, 3.0), sharey=True, squeeze=False, layout="constrained"
        )
        all_err = np.concatenate([g.error for p in panels for g in p.groups.values()])
        for ax, panel in zip(axes[0], panels, strict=True):
            _draw_scatter_panel(ax, panel)
            ax.set_xlabel(x_label)
        axes[0, 0].set_ylabel(y_label)
        if _use_log(all_err):
            axes[0, 0].set_yscale("log")
            axes[0, 0].yaxis.set_minor_formatter(NullFormatter())
        return save_figure(fig, stem)


def plot_score_comparison(
    panels: Sequence[ScatterPanel],
    x_labels: Sequence[str],
    stem: Path,
    y_label: str = "Relative L2 error of von Mises",
) -> list[Path]:
    """Several per-sample scores of one method vs. its error, one panel per score.

    Unlike :func:`plot_uncertainty_vs_error` the x axes differ per panel (scores have
    different units), so each panel gets its own label; the error axis is shared.
    """
    with plt.rc_context(RC_PARAMS):
        n = len(panels)
        fig, axes = plt.subplots(
            1, n, figsize=(3.4 * n, 3.0), sharey=True, squeeze=False, layout="constrained"
        )
        for ax, panel, label in zip(axes[0], panels, x_labels, strict=True):
            _draw_scatter_panel(ax, panel)
            ax.set_xlabel(label)
            if ax.get_xscale() == "linear":
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))
        axes[0, 0].set_ylabel(y_label)
        all_err = np.concatenate([g.error for p in panels for g in p.groups.values()])
        if _use_log(all_err):
            axes[0, 0].set_yscale("log")
            axes[0, 0].yaxis.set_minor_formatter(NullFormatter())
        return save_figure(fig, stem)


def plot_energy_check(
    estimator: Mapping[str, ScatterGroup], ceiling: ScatterPanel, stem: Path
) -> list[Path]:
    """Left: AMG energy estimate vs exact energy error (y = x dashed); right: exact
    energy error vs the von Mises error (``ceiling``, the best any energy indicator can do).
    """
    with plt.rc_context(RC_PARAMS):
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
        _draw_scatter_panel(ax0, ScatterPanel("", dict(estimator), float("nan"), float("nan")))
        lo = min(min(g.uncertainty.min(), g.error.min()) for g in estimator.values())
        hi = max(max(g.uncertainty.max(), g.error.max()) for g in estimator.values())
        ax0.plot([lo, hi], [lo, hi], ls="--", lw=0.8, color="0.4", label="y = x", zorder=2)
        ax0.set_xscale("log")
        ax0.set_yscale("log")
        for axis in (ax0.xaxis, ax0.yaxis):
            axis.set_minor_formatter(NullFormatter())
        ax0.set_xlabel("AMG estimate sqrt(rᵀBr / fᵀBf)")
        ax0.set_ylabel("exact ||u_h - û||_K / ||u_h||_K")
        ax0.set_title("Energy-norm estimator vs exact", fontsize=8)
        ax0.legend(loc="lower right", fontsize="small")
        _draw_scatter_panel(ax1, ceiling)
        ax1.set_xlabel("exact relative energy-norm error")
        ax1.set_ylabel("Relative L2 error of von Mises")
        all_err = np.concatenate([g.error for g in ceiling.groups.values()])
        if _use_log(all_err):
            ax1.set_yscale("log")
            ax1.yaxis.set_minor_formatter(NullFormatter())
        return save_figure(fig, stem)


def _draw_scatter_panel(ax: plt.Axes, panel: ScatterPanel) -> None:
    unc = np.concatenate([g.uncertainty for g in panel.groups.values()])
    for key, group in panel.groups.items():
        style = GROUP_STYLE[key]
        ax.scatter(
            group.uncertainty,
            group.error,
            s=22,
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.85,
            label=f"{group.label}: n = {group.error.size}, ρ = {_fmt_rho(group.rho)}",
            zorder=3,
        )
    if _use_log(unc):
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="0.9", linewidth=0.5, zorder=0)
    ax.set_title(
        f"{panel.title or method_label(panel.method)}\n"
        f"pooled ρ = {_fmt_rho(panel.pooled_rho)},  AUROC ID vs OOD = {_fmt_rho(panel.auroc)}",
        fontsize=8,
    )
    ax.legend(loc="best", frameon=True, framealpha=0.85, edgecolor="none", handletextpad=0.3)


#: Line styles of :func:`plot_metrics_vs_k` (Okabe-Ito; a ``_dashed`` suffix = recalibrated).
K_STYLES: dict[str, dict[str, object]] = {
    "id": {"color": "#0072B2", "marker": "o"},
    "ood": {"color": "#D55E00", "marker": "^"},
    "ood_alt": {"color": "#CC79A7", "marker": "s"},
}


@dataclass(frozen=True)
class KSeries:
    """One metric against the number of fine-tuning shots, with an interval per point."""

    label: str
    shots: np.ndarray
    values: np.ndarray
    low: np.ndarray
    high: np.ndarray
    style: str = "ood"
    """Key of :data:`K_STYLES`, optionally with the suffix ``_dashed``."""


@dataclass(frozen=True)
class KPanel:
    """One panel of :func:`plot_metrics_vs_k`."""

    title: str
    y_label: str
    series: Sequence[KSeries]
    log_y: bool = False
    hline: float | None = None
    """Reference value drawn as a grey dotted line (e.g. nominal coverage, rho = 0)."""


def plot_metrics_vs_k(panels: Sequence[KPanel], stem: Path, title: str = "") -> list[Path]:
    """Metrics against the number of fine-tuning shots k, one panel per metric (2 columns).

    The x axis is symmetric-log so that k = 0 (no fine-tuning) sits next to the
    logarithmically spaced shots; error bars are the bootstrap intervals.
    """
    with plt.rc_context(RC_PARAMS):
        ncols = 2
        nrows = -(-len(panels) // ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(7.0, 2.8 * nrows), squeeze=False, layout="constrained"
        )
        for ax, panel in zip(axes.flat, panels, strict=False):
            _draw_k_panel(ax, panel)
        for ax in list(axes.flat)[len(panels) :]:
            ax.set_visible(False)
        if title:
            fig.suptitle(title, fontsize=9)
        return save_figure(fig, stem)


def _draw_k_panel(ax: plt.Axes, panel: KPanel) -> None:
    shots = np.unique(np.concatenate([s.shots for s in panel.series]))
    for series in panel.series:
        base, dashed = series.style.removesuffix("_dashed"), series.style.endswith("_dashed")
        style = K_STYLES[base]
        yerr = np.vstack([series.values - series.low, series.high - series.values])
        ax.errorbar(
            series.shots,
            series.values,
            yerr=np.where(np.isfinite(yerr), yerr, 0.0),
            color=style["color"],
            marker=style["marker"],
            markersize=4,
            markerfacecolor="white" if dashed else style["color"],
            linestyle="--" if dashed else "-",
            linewidth=1.0,
            capsize=2,
            elinewidth=0.6,
            label=series.label,
        )
    if panel.hline is not None:
        ax.axhline(panel.hline, color="0.5", linestyle=":", linewidth=0.8, zorder=1)
    positive = shots[shots > 0]
    ax.set_xscale("symlog", linthresh=float(positive.min()) if positive.size else 1.0)
    ax.set_xticks(shots)
    ax.set_xticklabels([f"{int(k)}" for k in shots])
    ax.xaxis.set_minor_locator(NullLocator())
    if panel.log_y:
        ax.set_yscale("log")
    ax.set_xlabel("fine-tuning shots k (family-C samples)")
    ax.set_ylabel(panel.y_label)
    ax.set_title(panel.title, fontsize=8)
    ax.grid(True, which="major", color="0.9", linewidth=0.5, zorder=0)
    ax.legend(loc="best", frameon=True, framealpha=0.85, edgecolor="none", fontsize=6)


@dataclass(frozen=True)
class ExampleRow:
    """One example sample: ground truth, prediction and a row label."""

    label: str
    truth: GroundTruth
    prediction: UQPrediction
    field: str = "volume/von_mises"


def plot_examples(rows: Sequence[ExampleRow], stem: Path, title: str = "") -> list[Path]:
    """Example-field figure: rows = samples, cols = true, mean, |error|, std.

    Args:
        rows: Samples to show (typically one ID and one OOD sample).
        stem: Output path without suffix.
        title: Optional figure title (e.g. the method name).
    """
    columns = ("True von Mises", "Predicted mean", "|Error|", "Predicted std")
    with plt.rc_context(RC_PARAMS):
        fig, axes = plt.subplots(
            len(rows), 4, figsize=(7.2, 1.3 * len(rows) + 0.4), squeeze=False, layout="constrained"
        )
        for i, row in enumerate(rows):
            _draw_example_row(axes[i], row)
            axes[i, 0].set_ylabel(row.label, fontsize=8)
        for j, name in enumerate(columns):
            axes[0, j].set_title(name)
        if title:
            fig.suptitle(title, fontsize=9)
        return save_figure(fig, stem)


def _draw_example_row(axes: Sequence[plt.Axes], row: ExampleRow) -> None:
    gt = row.truth
    tri = Triangulation(gt.nodes[:, 0], gt.nodes[:, 1], gt.cells_linear)
    true = gt.fields[row.field]
    mean, std = row.prediction.mean[row.field], row.prediction.std[row.field]
    err = np.abs(mean - true)
    field_lim = (min(true.min(), mean.min()), max(true.max(), mean.max()))
    unc_lim = (0.0, max(err.max(), std.max()))
    values: list[tuple[np.ndarray, str, tuple[float, float]]] = [
        (true, "viridis", field_lim),
        (mean, "viridis", field_lim),
        (err, "magma", unc_lim),
        (std, "magma", unc_lim),
    ]
    for ax, (vals, cmap, (vmin, vmax)) in zip(axes, values, strict=True):
        art = ax.tripcolor(tri, vals, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
        art.set_rasterized(True)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = ax.figure.colorbar(art, ax=ax, orientation="horizontal", fraction=0.08, pad=0.04)
        cbar.ax.tick_params(labelsize=6, length=2)
        cbar.outline.set_linewidth(0.4)
        cbar.locator = MaxNLocator(3)
        cbar.update_ticks()


def example_title(method: str, extra: Mapping[str, str] | None = None) -> str:
    """Title for an example figure, e.g. ``"Deep ensemble: von Mises"``."""
    suffix = "".join(f", {k} {v}" for k, v in (extra or {}).items())
    return f"{method_label(method)}: von Mises{suffix}"
