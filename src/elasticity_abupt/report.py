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
