"""Render markdown results tables from ``metrics.json`` (never hand-write numbers).

The README's results section is generated from the output of this module::

    python -m elasticity_abupt.report results/metrics.json --output results/results_table.md

Accuracy columns are means over the samples of a split (medians, min and max are in
``metrics.json``); all values are copied from ``metrics.json`` and only rounded.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from elasticity_abupt.plotting import method_label

SPLIT_LABELS = {"id": "ID", "ood": "OOD", "pooled": "ID + OOD"}
COVERAGE_FIELDS = {
    "volume/displacement": "u",
    "volume/von_mises": "σ_vM",
    "surface/hoop_stress": "σ_tt (hole)",
}


def fmt(value: float | None, spec: str = ".3g") -> str:
    """Format a number (default: 3 significant digits); ``None`` (non-finite) -> ``n/a``."""
    if value is None:
        return "n/a"
    return format(value, spec)


def fmt_ci(value: float | None, ci: Sequence[float | None] | None, spec: str = ".2f") -> str:
    """``value [low, high]``; just ``value`` when no interval is available."""
    if not ci:
        return fmt(value, spec)
    return f"{fmt(value, spec)} [{fmt(ci[0], spec)}, {fmt(ci[1], spec)}]"


def _ci(res: dict, *path: str) -> list[float | None] | None:
    """Bootstrap interval at ``res["ci"][path...]`` or ``None`` if absent."""
    node = res.get("ci")
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def accuracy_table(metrics: dict) -> list[str]:
    """Per method and split: relative L2 errors and engineering-QoI errors (means)."""
    header = [
        "Method", "Split", "n", "rel. L2 u", "rel. L2 σ_vM", "rel. L2 σ_tt (hole)",
        "rel. err. max σ_vM", "dist. argmax σ_vM", "rel. err. peak abs(σ_tt)",
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        for split in ("id", "ood"):
            s = metrics["results"][method]["splits"][split]
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    str(s["n_samples"]),
                    fmt(s["rel_l2"]["volume/displacement"]["mean"]),
                    fmt(s["rel_l2"]["volume/von_mises"]["mean"]),
                    fmt(s["rel_l2"]["surface/hoop_stress"]["mean"]),
                    fmt(s["qoi"]["max_von_mises_rel_error"]["mean"]),
                    fmt(s["qoi"]["argmax_distance"]["mean"]),
                    fmt(s["qoi"]["peak_hoop_rel_error"]["mean"]),
                ]
            )
    return _table(header, rows)


def uncertainty_table(metrics: dict) -> list[str]:
    """Per method and split: Spearman rho (all scores) and node-level coverage."""
    k = metrics["coverage_k"]
    header = [
        "Method", "Split", "n", "Spearman ρ (mean std)", "Spearman ρ (max std)",
        "Spearman ρ (load-norm. std)", "Spearman ρ (residual ℓ2)",
        "Spearman ρ (residual energy, AMG)",
        *(f"coverage ±{fmt(k)}σ {name}" for name in COVERAGE_FIELDS.values()),
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        res = metrics["results"][method]
        for split in ("id", "ood", "pooled"):
            s = res["pooled"] if split == "pooled" else res["splits"][split]
            coverage = [
                fmt(s["coverage"][f], ".3f") if "coverage" in s else "–" for f in COVERAGE_FIELDS
            ]
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    str(s["n_samples"]),
                    fmt(s["spearman"]["mean_std_von_mises"], ".2f"),
                    fmt(s["spearman"]["max_std_von_mises"], ".2f"),
                    fmt(s["spearman"]["rel_mean_std_von_mises"], ".2f"),
                    fmt(s["spearman"].get("physics_residual"), ".2f"),
                    fmt(s["spearman"].get("energy_residual_amg"), ".2f"),
                    *coverage,
                ]
            )
    return _table(header, rows)


def auroc_table(metrics: dict) -> list[str]:
    """Per method: AUROC of each uncertainty score for ID-vs-OOD separation."""
    header = [
        "Method", "AUROC (mean std)", "AUROC (max std)", "AUROC (load-norm. std)",
        "AUROC (residual ℓ2)", "AUROC (residual energy, AMG)",
    ]  # fmt: skip
    rows = [
        [
            method_label(m),
            fmt(metrics["results"][m]["auroc_id_vs_ood"]["mean_std_von_mises"], ".2f"),
            fmt(metrics["results"][m]["auroc_id_vs_ood"]["max_std_von_mises"], ".2f"),
            fmt(metrics["results"][m]["auroc_id_vs_ood"]["rel_mean_std_von_mises"], ".2f"),
            fmt(metrics["results"][m]["auroc_id_vs_ood"].get("physics_residual"), ".2f"),
            fmt(metrics["results"][m]["auroc_id_vs_ood"].get("energy_residual_amg"), ".2f"),
        ]
        for m in metrics["methods"]
    ]
    return _table(header, rows)


def energy_table(metrics: dict) -> list[str]:
    """Per method and split: AMG effectivity, the exact energy error as a (labelled)
    reference predictor, and timings. Empty if the run has no energy-norm data."""
    header = [
        "Method", "Split", "effectivity AMG / exact, median [min, max]",
        "Spearman ρ (exact energy err., reference)", "median exact energy err.",
        "median bf16 floor", "median time AMG [s]", "median time LU [s]",
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        res = metrics["results"][method]
        for split in ("id", "ood"):
            s = res["splits"][split]
            diag = s.get("diagnostics", {})
            if "energy_effectivity" not in diag:
                continue
            eff = diag["energy_effectivity"]
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    f"{fmt(eff['median'], '.2f')} [{fmt(eff['min'], '.2f')}, "
                    f"{fmt(eff['max'], '.2f')}]",
                    fmt(s["spearman"].get("energy_error_exact"), ".2f"),
                    fmt(s["uncertainty"]["energy_error_exact"]["median"], ".3g"),
                    fmt(diag["energy_floor_bf16"]["median"], ".3g")
                    if "energy_floor_bf16" in diag
                    else "n/a",
                    fmt(diag["time_amg_s"]["median"], ".3f"),
                    fmt(diag["time_lu_s"]["median"], ".3f"),
                ]
            )
    return _table(header, rows) if rows else []


def ci_table(metrics: dict) -> list[str]:
    """Headline numbers with bootstrap intervals: von Mises error, rank correlation and
    ID-vs-OOD AUROC of the primary and load-normalised scores. Empty without ``ci``."""
    header = [
        "Method", "Split", "rel. L2 σ_vM", "Spearman ρ (mean std)",
        "Spearman ρ (load-norm. std)", "AUROC (mean std)", "AUROC (load-norm. std)",
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        res = metrics["results"][method]
        if "ci" not in res:
            continue
        for split in ("id", "ood", "pooled"):
            s = res["pooled"] if split == "pooled" else res["splits"][split]
            ci_root = ("pooled",) if split == "pooled" else ("splits", split)
            rho = s["spearman"] if split == "pooled" else s["spearman_by_error"]["rel_l2_von_mises"]
            rho_path = (
                ("spearman",) if split == "pooled" else ("spearman_by_error", "rel_l2_von_mises")
            )
            auroc = res["auroc_id_vs_ood"]
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    "–"
                    if split == "pooled"
                    else fmt_ci(
                        s["rel_l2"]["volume/von_mises"]["mean"],
                        _ci(res, *ci_root, "rel_l2", "volume/von_mises"),
                        ".3g",
                    ),
                    *(
                        fmt_ci(rho[sc], _ci(res, *ci_root, *rho_path, sc))
                        for sc in ("mean_std_von_mises", "rel_mean_std_von_mises")
                    ),
                    *(
                        fmt_ci(auroc[sc], _ci(res, "auroc_id_vs_ood", sc))
                        if split == "pooled"
                        else "–"
                        for sc in ("mean_std_von_mises", "rel_mean_std_von_mises")
                    ),
                ]
            )
    return _table(header, rows) if rows else []


def calibration_table(metrics: dict) -> list[str]:
    """Per method and split: fitted std scale and node coverage before -> after scaling
    (with the bootstrap interval of the calibrated coverage). Empty without calibration."""
    k = fmt(metrics["coverage_k"])
    header = [
        "Method", "Split", *(f"std scale {n}" for n in COVERAGE_FIELDS.values()),
        *(f"coverage ±{k}σ {n}: raw → calibrated" for n in COVERAGE_FIELDS.values()),
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        res = metrics["results"][method]
        if "calibration" not in res:
            continue
        scale = res["calibration"]["scale"]
        for split in ("id", "ood"):
            s = res["splits"][split]
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    *(fmt(scale.get(f), ".3g") for f in COVERAGE_FIELDS),
                    *(
                        f"{fmt(s['coverage'][f], '.3f')} → "
                        + fmt_ci(
                            s.get("coverage_calibrated", {}).get(f),
                            _ci(res, "splits", split, "coverage_calibrated", f),
                            ".3f",
                        )
                        for f in COVERAGE_FIELDS
                    ),
                ]
            )
    return _table(header, rows) if rows else []


#: Scores shown in the local-uncertainty table: (score key, column label).
LOCAL_SCORES: tuple[tuple[str, str], ...] = (
    ("rel_mean_std_von_mises", "load-norm. std σ_vM (plate)"),
    ("mean_std_hoop", "std σ_tt (hole)"),
    ("rel_mean_std_hoop", "load-norm. std σ_tt (hole)"),
)


def local_table(metrics: dict) -> list[str]:
    """Per method and split: Spearman ρ of plate-wide vs hole-boundary scores against the
    hole errors, and the AUROC of the hole scores. Empty if no hole scores were computed."""
    header = [
        "Method", "Split",
        *(f"ρ vs rel. L2 σ_tt: {label}" for _, label in LOCAL_SCORES),
        *(f"ρ vs err. peak abs(σ_tt): {label}" for _, label in LOCAL_SCORES),
        *(f"AUROC: {label}" for _, label in LOCAL_SCORES[1:]),
    ]  # fmt: skip
    rows = []
    for method in metrics["methods"]:
        res = metrics["results"][method]
        for split in ("id", "ood"):
            by_error = res["splits"][split].get("spearman_by_error")
            if not by_error or "rel_mean_std_hoop" not in by_error["rel_l2_hoop"]:
                continue
            path = ("splits", split, "spearman_by_error")
            rows.append(
                [
                    method_label(method),
                    SPLIT_LABELS[split],
                    *(
                        fmt_ci(by_error[target][sc], _ci(res, *path, target, sc))
                        for target in ("rel_l2_hoop", "peak_hoop_rel_error")
                        for sc, _ in LOCAL_SCORES
                    ),
                    *(
                        fmt_ci(res["auroc_id_vs_ood"][sc], _ci(res, "auroc_id_vs_ood", sc))
                        if split == "id"
                        else "–"
                        for sc, _ in LOCAL_SCORES[1:]
                    ),
                ]
            )
    return _table(header, rows) if rows else []


PIPELINE_LABELS = {
    "fe_reference": "FE solve (reference)",
    "ensemble": "Deep ensemble",
    "gaussian_nll": "Gaussian-NLL head (baseline)",
    "transolver_ensemble": "Transolver ensemble (baseline)",
    "fe_stress_ensemble": "AB-UPT + FE stresses (ensemble)",
}
COMPONENT_LABELS = {
    "mesh_s": "meshing",
    "fe_solve_s": "FE assembly + solve + stress projection",
    "operator_s": "assembly of M, C",
    "forward_s": "network forward passes (all members)",
    "fe_layer_s": "FE stress layer (all members)",
}


def benchmark_table(metrics: dict) -> list[str]:
    """Median inference cost per sample of each pipeline and its speed-up vs FE."""
    bench = metrics.get("benchmark")
    if not bench:
        return []
    header = ["Pipeline", "median time per sample [s]", "speed-up vs FE", "components"]
    rows = [
        [
            PIPELINE_LABELS.get(name, name),
            fmt(p["median_s"], ".3g"),
            f"{fmt(p['speedup_vs_fe'], '.3g')}x",
            " + ".join(COMPONENT_LABELS.get(c, c) for c in p["components"]),
        ]
        for name, p in bench["pipelines"].items()
    ]
    return _table(header, rows)


def render_results_table(metrics: dict) -> str:
    """Full markdown block: provenance line plus accuracy, uncertainty and AUROC tables."""
    seeds = ", ".join(str(s) for s in metrics["seeds"])
    lines = [
        "<!-- Generated by `python -m elasticity_abupt.report` from metrics.json. Do not edit. -->",
        f"Run `{metrics['run']}`, ensemble seeds [{seeds}], ID split "
        f"`{metrics['splits']['id']}`, OOD split `{metrics['splits']['ood']}`. "
        f"Nominal Gaussian coverage of ±{fmt(metrics['coverage_k'])}σ: "
        f"{fmt(metrics['nominal_gaussian_coverage'])}.",
        "",
        "**Accuracy** (mean over samples)",
        "",
        *accuracy_table(metrics),
        "",
        "**Uncertainty quality** (ρ against the per-sample relative L2 error of σ_vM; "
        "coverage pooled over nodes)",
        "",
        *uncertainty_table(metrics),
        "",
        "**ID-vs-OOD detection**",
        "",
        *auroc_table(metrics),
    ]
    ci = ci_table(metrics)
    if ci:
        first = next(metrics["results"][m]["ci"] for m in metrics["methods"])
        lines += [
            "",
            f"**Confidence intervals** ({fmt(100 * first['confidence'], '.0f')}% percentile "
            f"bootstrap over the evaluation samples, {first['n_resamples']} resamples, ID and "
            "OOD resampled independently; they cover the choice of test samples, not "
            "retraining)",
            "",
            *ci,
        ]
    calib = calibration_table(metrics)
    if calib:
        first = next(
            metrics["results"][m]["calibration"]
            for m in metrics["methods"]
            if "calibration" in metrics["results"][m]
        )
        lines += [
            "",
            f"**Calibration** (one std scale per field fitted on the `{first['split']}` split, "
            f"{first['n_samples']} samples, split-conformal quantile for the nominal "
            f"{fmt(first['target_coverage'], '.3f')} coverage; interval on the calibrated "
            "coverage)",
            "",
            *calib,
        ]
    local = local_table(metrics)
    if local:
        lines += [
            "",
            "**Local (hole) uncertainty** (Spearman ρ of plate-wide and hole-boundary scores "
            "against the hole errors; AUROC for ID vs OOD, shown once per method)",
            "",
            *local,
        ]
    bench = benchmark_table(metrics)
    if bench:
        hw = metrics["benchmark"]["hardware"]
        lines += [
            "",
            f"**Inference cost** (median over {metrics['benchmark']['n_samples']} samples of "
            f"{', '.join(metrics['benchmark']['splits'])}; CPU `{hw['cpu']}` single-threaded "
            f"for FE work, GPU `{hw['gpu']}`)",
            "",
            *bench,
        ]
    energy = energy_table(metrics)
    if energy:
        lines += [
            "",
            "**Energy-norm check** (AMG estimate vs exact energy-norm error; the exact error "
            "uses the FE solution and is the ceiling of any energy-norm indicator)",
            "",
            *energy,
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: render ``metrics.json`` to markdown (stdout or ``--output``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    text = render_results_table(json.loads(args.metrics.read_text()))
    if args.output is None:
        print(text, end="")
    else:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
