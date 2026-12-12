"""Few-shot fine-tuning to the OOD family: evaluation against the number of shots k.

Every fine-tuned ensemble is an ordinary UQ method (``finetune_k{k}``, contract §7;
``k = 0`` is the plain ``ensemble``), so each one is evaluated exactly like the main
methods with :mod:`elasticity_abupt.evaluate`: ID test split (does fine-tuning make the
model forget A+B?), OOD split (the C0000.. test set, never used for fine-tuning or
selection), per-field std recalibration on the ID validation split, bootstrap intervals.

One diagnostic is added for **ensemble collapse**: the spread-to-error ratio
``sum(std) / sum(|mean - true|)`` over all nodes and samples of a split (= mean nodal std /
mean nodal absolute error), per field. If fine-tuning pulls the members onto each other
faster than it reduces the error, this ratio drops with k and the ensemble becomes
confidently wrong; if spread and error shrink in step, it stays flat.

Outputs: ``results/{run}/finetune/finetune.json`` (embedded in ``metrics.json`` as
``finetune`` by the ``evaluate`` rule), per-sample CSVs ``results/{run}/per_sample/
finetune_k{k}.csv`` and the figure ``results/{run}/figures/finetune_vs_k.{png,pdf}``.

Command line (Snakemake rule ``evaluate_finetune``)::

    python -m elasticity_abupt.finetune_eval --data-dir data/full --results-dir results/full \\
        --shots 0 5 10 20 40 --out results/full/finetune/finetune.json --bootstrap 2000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from elasticity_abupt import bootstrap, metrics, plotting
from elasticity_abupt.evaluate import (
    ERROR_FIELD,
    HOOP_FIELD,
    BootstrapConfig,
    _read_pair,
    evaluate_split,
    fit_std_scales,
    summarize_method,
    to_jsonable,
    write_per_sample_csv,
)
from elasticity_abupt.finetune import method_name

#: Fields of the collapse diagnostic and the figure: plate-wide von Mises, hole hoop stress.
SPREAD_FIELDS: tuple[str, ...] = (ERROR_FIELD, HOOP_FIELD)
FIELD_LABELS = {ERROR_FIELD: "σ_vM", HOOP_FIELD: "σ_tt (hole)"}
DEFINITIONS = {
    "spread_to_error": "sum(std) / sum(|mean - true|) over all nodes and samples of a split "
    "(mean nodal ensemble std / mean nodal absolute error); falls with k if the members "
    "collapse faster than the error shrinks",
    "shots": "k = number of distinct family-C pool samples used for fine-tuning (k = 0: the "
    "plain A+B ensemble)",
}


@dataclass(frozen=True)
class FinetuneEvalConfig:
    """Inputs of :func:`run_finetune_evaluation` (mirrors ``config.evaluation``)."""

    data_dir: Path
    results_dir: Path
    shots: Sequence[int]
    out: Path
    coverage_k: float = 2.0
    id_split: str = "test"
    ood_split: str = "ood"
    calibration_split: str | None = "val"
    bootstrap: BootstrapConfig | None = None


def spread_error_sums(
    method_dir: Path, data_dir: Path, split: str, sample_ids: Sequence[str], field: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per sample: ``sum(std)`` and ``sum(|mean - true|)`` of ``field`` over its nodes."""
    spread, error = [], []
    for sid in sample_ids:
        gt, pred = _read_pair(method_dir, data_dir, split, sid)
        spread.append(float(np.sum(pred.std[field])))
        error.append(float(np.sum(np.abs(pred.mean[field] - gt.fields[field]))))
    return np.asarray(spread), np.asarray(error)


def spread_to_error(
    spread: np.ndarray, error: np.ndarray, boot: BootstrapConfig | None
) -> dict[str, object]:
    """Pooled ratio ``sum(spread) / sum(error)`` and its bootstrap interval over samples."""
    out: dict[str, object] = {"ratio": float(spread.sum() / error.sum())}
    if boot is not None:
        resamples = bootstrap.resample_indices([len(spread)], boot.n_resamples, boot.seed)
        out["ci"] = bootstrap.percentile_ci(
            lambda idx: float(spread[idx[0]].sum() / error[idx[0]].sum()),
            resamples,
            boot.confidence,
        )
    return out


def evaluate_shot(cfg: FinetuneEvalConfig, splits: Mapping[str, list[str]], shots: int) -> dict:
    """Full method summary (as in ``metrics.json``) plus the collapse diagnostic for one k."""
    method = method_name(shots)
    method_dir = Path(cfg.results_dir) / "methods" / method
    scales = None
    if cfg.calibration_split is not None:
        scales = fit_std_scales(
            method_dir,
            cfg.data_dir,
            cfg.calibration_split,
            splits[cfg.calibration_split],
            cfg.coverage_k,
        )
    id_res, ood_res = (
        evaluate_split(method_dir, cfg.data_dir, s, splits[s], cfg.coverage_k, scales)
        for s in (cfg.id_split, cfg.ood_split)
    )
    if shots > 0:  # the k = 0 CSV is the main evaluation's per_sample/ensemble.csv
        write_per_sample_csv(
            Path(cfg.results_dir) / "per_sample" / f"{method}.csv", [*id_res, *ood_res]
        )
    summary = summarize_method(id_res, ood_res, cfg.bootstrap)
    summary["method"] = method
    if scales is not None:
        summary["calibration"] = {"split": cfg.calibration_split, "scale": scales}
    summary["spread_to_error"] = {
        key: {
            f: spread_to_error(
                *spread_error_sums(method_dir, cfg.data_dir, split, splits[split], f),
                cfg.bootstrap,
            )
            for f in SPREAD_FIELDS
        }
        for key, split in (("id", cfg.id_split), ("ood", cfg.ood_split))
    }
    return summary


def run_finetune_evaluation(cfg: FinetuneEvalConfig) -> dict[str, object]:
    """Evaluate every shot, write ``finetune.json`` and the figure; return the JSON."""
    splits = json.loads((Path(cfg.data_dir) / "splits.json").read_text())
    ft_splits = json.loads((Path(cfg.data_dir) / "splits_finetune.json").read_text())
    shots = sorted(int(k) for k in cfg.shots)
    out = {
        "shots": shots,
        "methods": {str(k): method_name(k) for k in shots},
        "pool": {"ft_train": len(ft_splits["ft_train"]), "ft_val": len(ft_splits["ft_val"])},
        "repeats": ft_splits["repeats"],
        "splits": {"id": cfg.id_split, "ood": cfg.ood_split},
        "coverage_k": cfg.coverage_k,
        "nominal_gaussian_coverage": metrics.gaussian_coverage(cfg.coverage_k),
        "definitions": DEFINITIONS,
        "results": {str(k): evaluate_shot(cfg, splits, k) for k in shots},
    }
    out = to_jsonable(out)
    plot_finetune(out, Path(cfg.results_dir) / "figures" / "finetune_vs_k")
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.out).write_text(json.dumps(out, indent=2) + "\n")
    return out


def _get(node: object, path: Sequence[str]) -> object:
    """``node[path[0]][path[1]]...`` or ``None`` if a key is missing."""
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def _num(value: object) -> float:
    """JSON number or ``None`` (non-finite in ``metrics.json``) -> float."""
    return float("nan") if value is None else float(value)  # type: ignore[arg-type]


def _series(
    out: Mapping, label: str, value_path: Sequence[str], ci_path: Sequence[str], style: str
) -> plotting.KSeries:
    """One curve against k: values and bootstrap intervals from the per-shot summaries."""
    results = [out["results"][str(k)] for k in out["shots"]]
    cis = [_get(r, ci_path) or [None, None] for r in results]
    return plotting.KSeries(
        label=label,
        shots=np.asarray(out["shots"], dtype=float),
        values=np.asarray([_num(_get(r, value_path)) for r in results]),
        low=np.asarray([_num(c[0]) for c in cis]),
        high=np.asarray([_num(c[1]) for c in cis]),
        style=style,
    )


def plot_finetune(out: Mapping, stem: Path) -> list[Path]:
    """Four panels against k: error, spread-to-error ratio, Spearman rho, coverage."""
    vm, hoop = ERROR_FIELD, HOOP_FIELD

    def rel_l2(group: str, field: str, style: str, note: str = "") -> plotting.KSeries:
        label = f"{group.upper()} {FIELD_LABELS[field]}{note}"
        path = ["splits", group, "rel_l2", field]
        return _series(out, label, [*path, "mean"], ["ci", *path], style)

    def ratio(group: str, field: str, style: str) -> plotting.KSeries:
        path = ["spread_to_error", group, field]
        label = f"{group.upper()} {FIELD_LABELS[field]}"
        return _series(out, label, [*path, "ratio"], [*path, "ci"], style)

    def rho(error: str, score: str, label: str, style: str) -> plotting.KSeries:
        path = ["splits", "ood", "spearman_by_error", error, score]
        return _series(out, label, path, ["ci", *path], style)

    def coverage(field: str, calibrated: bool, style: str) -> plotting.KSeries:
        key = "coverage_calibrated" if calibrated else "coverage"
        label = f"{FIELD_LABELS[field]} {'recalibrated' if calibrated else 'raw'}"
        path = ["splits", "ood", key, field]
        return _series(out, label, path, ["ci", *path], style)

    panels = [
        plotting.KPanel(
            "Accuracy",
            "relative L2 error (mean over samples)",
            [
                rel_l2("ood", vm, "ood"),
                rel_l2("ood", hoop, "ood_alt"),
                rel_l2("id", vm, "id", " (forgetting)"),
            ],
            log_y=True,
        ),
        plotting.KPanel(
            "Ensemble spread vs error",
            "mean nodal std / mean nodal |error|",
            [ratio("ood", vm, "ood"), ratio("ood", hoop, "ood_alt"), ratio("id", vm, "id")],
        ),
        plotting.KPanel(
            "Does uncertainty rank the error? (OOD)",
            "Spearman ρ (load-normalised std vs rel. L2)",
            [
                rho("rel_l2_von_mises", "rel_mean_std_von_mises", "σ_vM, plate", "ood"),
                rho("rel_l2_hoop", "rel_mean_std_hoop", "σ_tt, hole", "ood_alt"),
            ],
            hline=0.0,
        ),
        plotting.KPanel(
            f"Coverage of ±{out['coverage_k']:g}σ (OOD)",
            "fraction of nodal values covered",
            [
                coverage(hoop, False, "ood_alt"),
                coverage(hoop, True, "ood_alt_dashed"),
                coverage(vm, False, "ood"),
                coverage(vm, True, "ood_dashed"),
            ],
            hline=float(out["nominal_gaussian_coverage"]),
        ),
    ]
    return plotting.plot_metrics_vs_k(
        panels,
        stem,
        title="A+B ensemble fine-tuned on k family-C samples; OOD = held-out C test set",
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--shots", nargs="+", type=int, required=True, help="incl. 0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coverage-k", type=float, default=2.0)
    parser.add_argument("--id-split", default="test")
    parser.add_argument("--ood-split", default="ood")
    parser.add_argument("--calibration-split", default=None)
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N")
    parser.add_argument("--bootstrap-confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    a = _parse_args(argv)
    boot = (
        BootstrapConfig(a.bootstrap, a.bootstrap_confidence, a.bootstrap_seed)
        if a.bootstrap > 0
        else None
    )
    cfg = FinetuneEvalConfig(
        a.data_dir,
        a.results_dir,
        a.shots,
        a.out,
        a.coverage_k,
        a.id_split,
        a.ood_split,
        a.calibration_split,
        boot,
    )
    run_finetune_evaluation(cfg)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
