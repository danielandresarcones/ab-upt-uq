"""Method-agnostic UQ evaluation: metrics.json, per-sample CSVs and figures (Phase 3).

Every UQ method is evaluated identically from its contract-§7 outputs
(``results/{run}/methods/{method}/{split}/{sample_id}.h5``: per-field mean and std);
ground truth is read from the §1 raw files. For each method and for the ID split
(``test``) and the OOD split (``ood``) this computes:

* relative L2 error per field and sample (see :mod:`elasticity_abupt.metrics`),
  summarised by mean/median/min/max;
* engineering QoIs: relative error of the max (volume) von Mises, distance between the
  predicted and true argmax locations, relative error of the peak ``|hoop stress|``;
* three per-sample uncertainty scores from the predicted von Mises std on all volume
  nodes: ``mean_std_von_mises`` (the primary score, project spec), ``max_std_von_mises``
  and the load-normalised ``rel_mean_std_von_mises`` = mean std / mean |predicted von
  Mises| (label-free: uses predictions only; removes the scaling of the std with the
  load magnitude, since the error it is compared with is relative);
* Spearman rho between each uncertainty score and the per-sample error
  (= relative L2 of volume von Mises), per split and pooled over ID + OOD;
* node-level empirical coverage of ``mean +/- k std`` per field (pooled over nodes,
  components and samples), with the Gaussian nominal value for reference;
* AUROC of each uncertainty score for separating ID (negative) from OOD (positive).

Figures: ``key_uncertainty_vs_error`` (one panel per method, primary score),
``key_uncertainty_vs_error_normalised`` (same, load-normalised score) and ``examples_id_ood``
(primary = first method; further methods get ``examples_id_ood_{method}``). The example
samples are the ones with the median per-sample von Mises error of the *primary*
method in each split (lower median for an even count), reused for all methods.

Command line (Snakemake rule ``evaluate``)::

    python -m elasticity_abupt.evaluate --data-dir data/full --results-dir results/full \
        --methods ensemble --seeds 0 1 2 3 4 --coverage-k 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from elasticity_abupt import metrics, plotting
from elasticity_abupt.uq_io import (
    FIELDS,
    GroundTruth,
    UQPrediction,
    method_output_path,
    raw_sample_path,
    read_ground_truth,
    read_method_output,
)

#: Per-sample error used for the uncertainty-error correlation and example selection.
ERROR_FIELD = "volume/von_mises"
#: Per-sample uncertainty scores (primary first).
UNCERTAINTY_SCORES: tuple[str, ...] = (
    "mean_std_von_mises",
    "max_std_von_mises",
    "rel_mean_std_von_mises",
)
#: Label-free physics residual ||K u_hat - f|| / ||f|| (optional, Phase 3b).
RESIDUAL_SCORE = "physics_residual"
#: Label-free AMG estimate of the relative energy-norm error (dual norm of the residual).
ENERGY_SCORE = "energy_residual_amg"
#: Exact relative energy-norm error w.r.t. the FE solution: a *reference* that uses the FE
#: solution (not label-free), i.e. the ceiling of any energy-norm indicator.
ENERGY_REFERENCE = "energy_error_exact"
#: Residual-CSV column -> per-sample score name.
RESIDUAL_SCORE_COLUMNS: dict[str, str] = {
    "residual": RESIDUAL_SCORE,
    "residual_energy_amg": ENERGY_SCORE,
    "energy_error_exact": ENERGY_REFERENCE,
}
#: Residual-CSV columns kept as per-sample diagnostics (not scores).
RESIDUAL_DIAGNOSTIC_COLUMNS: tuple[str, ...] = ("energy_floor_bf16", "time_amg_s", "time_lu_s")
#: Panels of the residual-vs-std figure: (score, title, x-axis label).
RESIDUAL_FIGURE_PANELS: tuple[tuple[str, str, str], ...] = (
    ("mean_std_von_mises", "Ensemble std", "mean nodal std of von Mises"),
    ("rel_mean_std_von_mises", "Ensemble std, load-normalised", "mean std / mean predicted vM"),
    (RESIDUAL_SCORE, "Physics residual (ℓ2)", "||K û - f|| / ||f||"),
    (ENERGY_SCORE, "Physics residual (energy, AMG)", "sqrt(rᵀBr / fᵀBf), B = AMG"),
)
#: Key-figure file stem and x-axis label per plotted score.
SCORE_FIGURES: dict[str, tuple[str, str]] = {
    "mean_std_von_mises": (
        "key_uncertainty_vs_error",
        "Predicted uncertainty:\nmean nodal std of von Mises",
    ),
    "rel_mean_std_von_mises": (
        "key_uncertainty_vs_error_normalised",
        "Load-normalised uncertainty:\nmean std / mean predicted von Mises",
    ),
}
QOIS: tuple[str, ...] = ("max_von_mises_rel_error", "argmax_distance", "peak_hoop_rel_error")

DEFINITIONS: dict[str, str] = {
    "rel_l2": "||pred_mean - true||_2 / ||true||_2 over all nodes of a sample (nodal, unweighted)",
    "max_von_mises_rel_error": "|max(pred) - max(true)| / max(true), volume von Mises, all nodes",
    "argmax_distance": "Euclidean distance between nodes of argmax(pred) and argmax(true), "
    "volume von Mises (plate width = 2)",
    "peak_hoop_rel_error": "|max|pred hoop|| - max|true hoop|| / max|true hoop| over all "
    "hole-boundary nodes",
    "mean_std_von_mises": "mean over volume nodes of the predicted von Mises std",
    "max_std_von_mises": "max over volume nodes of the predicted von Mises std",
    "rel_mean_std_von_mises": (
        "mean over volume nodes of the predicted von Mises std divided by the mean over "
        "volume nodes of |predicted mean von Mises| (label-free, load-normalised)"
    ),
    "physics_residual": (
        "||K u_hat - f||_2 / ||f||_2 of the predicted mean displacement, with the stored FE "
        "system (Dirichlet conditions applied) and u_hat interpolated into the P2 space "
        "with dolfinx (label-free; elasticity_abupt.system)"
    ),
    "energy_residual_amg": (
        "sqrt(r^T B r / f^T B f) with r = f - K u_hat and B = AMG V-cycle(s) (PETSc GAMG, "
        "rigid-body near-null space): label-free estimate of the relative energy-norm "
        "error ||u_h - u_hat||_K / ||u_h||_K (elasticity_abupt.dual_norm)"
    ),
    "energy_error_exact": (
        "sqrt(r^T K^-1 r / f^T K^-1 f) = ||u_h - u_hat||_K / ||u_h||_K, exact relative "
        "energy-norm error w.r.t. the FE solution (sparse LU). REFERENCE, not label-free: "
        "the ceiling of any energy-norm error indicator"
    ),
    "energy_effectivity": "energy_residual_amg / energy_error_exact per sample",
    "energy_floor_bf16": (
        "energy_error_exact of the FE solution itself after a bfloat16 round trip of its "
        "normalised nodal values: the floor a perfect model with bf16 outputs would show"
    ),
    "spearman": "Spearman rho(uncertainty score, rel_l2 of volume von Mises) across samples",
    "coverage": "fraction of nodal values (all nodes, components, samples of a split) with "
    "|true - mean| <= k * std",
    "auroc": "AUROC of the uncertainty score, OOD = positive, ID test = negative",
}


@dataclass(frozen=True)
class SampleResult:
    """All per-sample quantities of one method on one sample."""

    sample_id: str
    split: str
    rel_l2: dict[str, float]
    qoi: dict[str, float]
    uncertainty: dict[str, float]
    coverage: dict[str, metrics.CoverageCount]
    diagnostics: dict[str, float] = field(default_factory=dict)
    """Per-sample quantities that are neither errors nor scores (e.g. timings)."""

    @property
    def error(self) -> float:
        """Per-sample error used against the uncertainty (rel. L2 of volume von Mises)."""
        return self.rel_l2[ERROR_FIELD]

    def flat(self) -> dict[str, object]:
        """Flat record for the per-sample CSV."""
        row: dict[str, object] = {"sample_id": self.sample_id, "split": self.split}
        row.update({f"rel_l2:{k}": v for k, v in self.rel_l2.items()})
        row.update(self.qoi)
        row.update(self.uncertainty)
        row.update({f"coverage:{k}": c.fraction for k, c in self.coverage.items()})
        row.update(self.diagnostics)
        return row


def uncertainty_scores(std_von_mises: np.ndarray, mean_von_mises: np.ndarray) -> dict[str, float]:
    """Per-sample uncertainty scores from the nodal von Mises std and predicted mean.

    Only predictions are used (no ground truth), so every score is available at
    deployment time. The load-normalised score is ``nan`` if the predicted field is zero.
    """
    std_von_mises = np.asarray(std_von_mises, dtype=float)
    scale = float(np.mean(np.abs(np.asarray(mean_von_mises, dtype=float))))
    mean_std = float(np.mean(std_von_mises))
    return {
        "mean_std_von_mises": mean_std,
        "max_std_von_mises": float(np.max(std_von_mises)),
        "rel_mean_std_von_mises": mean_std / scale if scale > 0 else float("nan"),
    }


def evaluate_sample(gt: GroundTruth, pred: UQPrediction, k: float) -> SampleResult:
    """Compute all per-sample metrics of one prediction against its ground truth."""
    true, mean, std = gt.fields, pred.mean, pred.std
    for name in FIELDS:
        if mean[name].shape != true[name].shape or std[name].shape != true[name].shape:
            raise ValueError(f"{pred.sample_id} {name}: prediction shape != ground truth")
    vm = "volume/von_mises"
    qoi = {
        "max_von_mises_rel_error": metrics.max_value_rel_error(mean[vm], true[vm]),
        "argmax_distance": metrics.argmax_distance(mean[vm], true[vm], gt.nodes),
        "peak_hoop_rel_error": metrics.peak_abs_rel_error(
            mean["surface/hoop_stress"], true["surface/hoop_stress"]
        ),
    }
    return SampleResult(
        sample_id=pred.sample_id,
        split=pred.split,
        rel_l2={n: metrics.relative_l2(mean[n], true[n]) for n in FIELDS},
        qoi=qoi,
        uncertainty=uncertainty_scores(std[vm], mean[vm]),
        coverage={n: metrics.coverage_count(true[n], mean[n], std[n], k) for n in FIELDS},
    )


def evaluate_split(
    method_dir: Path, data_dir: Path, split: str, sample_ids: Sequence[str], k: float
) -> list[SampleResult]:
    """Evaluate one method on every sample of one split."""
    results = []
    for sample_id in sample_ids:
        pred = read_method_output(method_output_path(method_dir, split, sample_id))
        if pred.sample_id != sample_id:
            raise ValueError(f"{method_dir}/{split}: file of {sample_id} holds {pred.sample_id}")
        gt = read_ground_truth(raw_sample_path(data_dir, sample_id))
        results.append(evaluate_sample(gt, pred, k))
    return results


def score_names(results: Sequence[SampleResult]) -> list[str]:
    """Per-sample score names present in ``results`` (std-based scores first)."""
    names = list(UNCERTAINTY_SCORES)
    extra = sorted({k for r in results for k in r.uncertainty} - set(names))
    return names + extra


def attach_residuals(results: Sequence[SampleResult], csv_path: Path) -> None:
    """Add the residual scores and diagnostics (:mod:`elasticity_abupt.system`) to results.

    Columns of :data:`RESIDUAL_SCORE_COLUMNS` become scores, those of
    :data:`RESIDUAL_DIAGNOSTIC_COLUMNS` diagnostics; columns absent from the CSV are
    skipped. With both energy columns the per-sample effectivity is added as well.
    """
    with Path(csv_path).open() as fh:
        rows = {row["sample_id"]: row for row in csv.DictReader(fh)}
    for r in results:
        if r.sample_id not in rows:
            raise KeyError(f"no physics residual for {r.sample_id} in {csv_path}")
        row = rows[r.sample_id]
        for column, score in RESIDUAL_SCORE_COLUMNS.items():
            if column in row:
                r.uncertainty[score] = float(row[column])
        for column in RESIDUAL_DIAGNOSTIC_COLUMNS:
            if column in row:
                r.diagnostics[column] = float(row[column])
        if ENERGY_SCORE in r.uncertainty and ENERGY_REFERENCE in r.uncertainty:
            r.diagnostics["energy_effectivity"] = (
                r.uncertainty[ENERGY_SCORE] / r.uncertainty[ENERGY_REFERENCE]
            )


def _array(results: Sequence[SampleResult], getter) -> np.ndarray:
    return np.asarray([getter(r) for r in results], dtype=float)


def summarize_split(results: Sequence[SampleResult]) -> dict[str, object]:
    """Aggregate per-sample results of one split into JSON-ready summaries."""
    errors = _array(results, lambda r: r.error)
    coverage = {}
    for name in FIELDS:
        total = sum((r.coverage[name] for r in results), metrics.CoverageCount(0, 0))
        coverage[name] = total.fraction
    return {
        "n_samples": len(results),
        "rel_l2": {
            n: metrics.summarize(_array(results, lambda r, n=n: r.rel_l2[n])) for n in FIELDS
        },
        "qoi": {q: metrics.summarize(_array(results, lambda r, q=q: r.qoi[q])) for q in QOIS},
        "uncertainty": {
            s: metrics.summarize(_array(results, lambda r, s=s: r.uncertainty[s]))
            for s in score_names(results)
        },
        "spearman": {
            s: metrics.spearman_rho(_array(results, lambda r, s=s: r.uncertainty[s]), errors)
            for s in score_names(results)
        },
        "coverage": coverage,
        "diagnostics": {
            d: metrics.summarize(_array(results, lambda r, d=d: r.diagnostics[d]))
            for d in sorted({k for r in results for k in r.diagnostics})
        },
    }


def summarize_method(
    id_results: Sequence[SampleResult], ood_results: Sequence[SampleResult]
) -> dict[str, object]:
    """Per-split summaries plus pooled Spearman and ID-vs-OOD AUROC for one method."""
    pooled = [*id_results, *ood_results]
    pooled_err = _array(pooled, lambda r: r.error)
    return {
        "splits": {"id": summarize_split(id_results), "ood": summarize_split(ood_results)},
        "pooled": {
            "n_samples": len(pooled),
            "spearman": {
                s: metrics.spearman_rho(_array(pooled, lambda r, s=s: r.uncertainty[s]), pooled_err)
                for s in score_names(pooled)
            },
        },
        "auroc_id_vs_ood": {
            s: metrics.auroc(
                _array(id_results, lambda r, s=s: r.uncertainty[s]),
                _array(ood_results, lambda r, s=s: r.uncertainty[s]),
            )
            for s in score_names(pooled)
        },
    }


def median_error_sample(results: Sequence[SampleResult]) -> str:
    """Sample id with the (lower) median per-sample error; ties broken by sample id."""
    ordered = sorted(results, key=lambda r: (r.error, r.sample_id))
    return ordered[(len(ordered) - 1) // 2].sample_id


def to_jsonable(obj: object) -> object:
    """Recursively replace non-finite floats by ``None`` (strict JSON) and numpy scalars."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_per_sample_csv(path: Path, results: Sequence[SampleResult]) -> None:
    """Write one row per (split, sample) with all per-sample quantities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.flat() for r in results]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class EvaluationConfig:
    """Inputs of :func:`run_evaluation` (mirrors ``config.evaluation``)."""

    data_dir: Path
    results_dir: Path
    methods: Sequence[str]
    seeds: Sequence[int]
    coverage_k: float = 2.0
    id_split: str = "test"
    ood_split: str = "ood"
    run_name: str = ""
    residual: bool = False
    """Read ``results/{run}/residual/{method}.csv`` and add the ``physics_residual`` score."""
    benchmark: Path | None = None
    """``benchmark.json`` of :mod:`elasticity_abupt.benchmark`, embedded as ``benchmark``."""


def run_evaluation(cfg: EvaluationConfig) -> dict[str, object]:
    """Evaluate all methods, write metrics.json, per-sample CSVs and figures.

    Returns:
        The (JSON-ready) metrics dictionary that was written.
    """
    splits = json.loads((Path(cfg.data_dir) / "splits.json").read_text())
    results_dir = Path(cfg.results_dir)
    per_method: dict[str, tuple[list[SampleResult], list[SampleResult]]] = {}
    for method in cfg.methods:
        method_dir = results_dir / "methods" / method
        split_results = tuple(
            evaluate_split(method_dir, cfg.data_dir, s, splits[s], cfg.coverage_k)
            for s in (cfg.id_split, cfg.ood_split)
        )
        per_method[method] = split_results
        if cfg.residual:
            csv_path = results_dir / "residual" / f"{method}.csv"
            attach_residuals([*split_results[0], *split_results[1]], csv_path)
        write_per_sample_csv(
            results_dir / "per_sample" / f"{method}.csv", [*split_results[0], *split_results[1]]
        )

    out = {
        "run": cfg.run_name,
        "seeds": list(cfg.seeds),
        "n_members": len(cfg.seeds),
        "methods": list(cfg.methods),
        "primary_method": cfg.methods[0],
        "splits": {"id": cfg.id_split, "ood": cfg.ood_split},
        "coverage_k": cfg.coverage_k,
        "nominal_gaussian_coverage": metrics.gaussian_coverage(cfg.coverage_k),
        "error_field": ERROR_FIELD,
        "definitions": DEFINITIONS,
        "results": {m: summarize_method(*per_method[m]) for m in cfg.methods},
    }
    out["examples"] = make_figures(cfg, per_method, out["results"])
    if cfg.benchmark is not None:
        bench = json.loads(Path(cfg.benchmark).read_text())
        out["benchmark"] = {k: v for k, v in bench.items() if k != "samples"}
    if cfg.residual:
        primary = cfg.methods[0]
        panels = [
            _scatter_panel(cfg, primary, per_method[primary], out["results"][primary], score, title)
            for score, title, _ in RESIDUAL_FIGURE_PANELS
        ]
        labels = [label for _, _, label in RESIDUAL_FIGURE_PANELS]
        plotting.plot_score_comparison(panels, labels, results_dir / "figures" / "residual_vs_std")
        _energy_figure(cfg, primary, per_method[primary], out["results"][primary])
    out = to_jsonable(out)
    (results_dir / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _energy_figure(
    cfg: EvaluationConfig,
    method: str,
    results: tuple[list[SampleResult], list[SampleResult]],
    summary: dict,
) -> None:
    """Estimator check (AMG vs exact energy error) and the ceiling panel for ``method``."""
    groups = {
        key: plotting.ScatterGroup(
            label=label,
            uncertainty=_array(res, lambda r: r.uncertainty[ENERGY_SCORE]),
            error=_array(res, lambda r: r.uncertainty[ENERGY_REFERENCE]),
            rho=metrics.spearman_rho(
                _array(res, lambda r: r.uncertainty[ENERGY_SCORE]),
                _array(res, lambda r: r.uncertainty[ENERGY_REFERENCE]),
            ),
        )
        for key, label, res in (
            ("id", f"ID ({cfg.id_split})", results[0]),
            ("ood", "OOD", results[1]),
        )
    }
    ceiling = _scatter_panel(
        cfg, method, results, summary, ENERGY_REFERENCE, "Exact energy-norm error (reference)"
    )
    plotting.plot_energy_check(
        groups, ceiling, Path(cfg.results_dir) / "figures" / "energy_norm_check"
    )


def _scatter_panel(
    cfg: EvaluationConfig,
    method: str,
    results: tuple[list[SampleResult], list[SampleResult]],
    summary: dict,
    score: str,
    title: str | None = None,
) -> plotting.ScatterPanel:
    """One key-figure panel (ID and OOD groups) for ``method`` and uncertainty ``score``."""
    id_res, ood_res = results
    groups = {
        key: plotting.ScatterGroup(
            label=label,
            uncertainty=_array(res, lambda r, s=score: r.uncertainty[s]),
            error=_array(res, lambda r: r.error),
            rho=summary["splits"][key]["spearman"][score],
        )
        for key, label, res in (
            ("id", f"ID ({cfg.id_split})", id_res),
            ("ood", "OOD", ood_res),
        )
    }
    return plotting.ScatterPanel(
        method,
        groups,
        summary["pooled"]["spearman"][score],
        summary["auroc_id_vs_ood"][score],
        title=title,
    )


def make_figures(
    cfg: EvaluationConfig,
    per_method: dict[str, tuple[list[SampleResult], list[SampleResult]]],
    summaries: dict[str, dict],
) -> dict[str, str]:
    """Write the key figure and example figures; return the chosen example sample ids."""
    fig_dir = Path(cfg.results_dir) / "figures"
    for score, (stem, x_label) in SCORE_FIGURES.items():
        panels = [
            _scatter_panel(cfg, method, results, summaries[method], score)
            for method, results in per_method.items()
        ]
        plotting.plot_uncertainty_vs_error(panels, fig_dir / stem, x_label=x_label)

    primary = cfg.methods[0]
    examples = {
        "id": median_error_sample(per_method[primary][0]),
        "ood": median_error_sample(per_method[primary][1]),
    }
    truths = {
        key: read_ground_truth(raw_sample_path(cfg.data_dir, sid)) for key, sid in examples.items()
    }
    for method in cfg.methods:
        method_dir = Path(cfg.results_dir) / "methods" / method
        rows = [
            plotting.ExampleRow(
                f"{key.upper()}: {sid}",
                truths[key],
                read_method_output(method_output_path(method_dir, split, sid)),
            )
            for key, sid, split in (
                ("id", examples["id"], cfg.id_split),
                ("ood", examples["ood"], cfg.ood_split),
            )
        ]
        stem = "examples_id_ood" if method == primary else f"examples_id_ood_{method}"
        plotting.plot_examples(rows, fig_dir / stem, title=plotting.example_title(method))
    return examples


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["ensemble"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[])
    parser.add_argument("--coverage-k", type=float, default=2.0)
    parser.add_argument("--id-split", default="test")
    parser.add_argument("--ood-split", default="ood")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--residual", action="store_true", help="add physics_residual score")
    parser.add_argument("--benchmark", type=Path, default=None, help="benchmark.json to embed")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    a = _parse_args(argv)
    cfg = EvaluationConfig(
        a.data_dir,
        a.results_dir,
        a.methods,
        a.seeds,
        a.coverage_k,
        a.id_split,
        a.ood_split,
        a.run_name,
        a.residual,
        a.benchmark,
    )
    run_evaluation(cfg)
    print(f"wrote {a.results_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
