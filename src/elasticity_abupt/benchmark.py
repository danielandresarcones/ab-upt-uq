"""Inference-cost comparison: FE solve vs AB-UPT vs AB-UPT with FE-derived stresses.

Per sample of the benchmark set (the first ``n_samples`` of each evaluated split), on
this machine:

* ``mesh_s``: gmsh geometry + meshing (:func:`elasticity_abupt.solver.make_mesh`);
* ``fe_solve_s``: FE assembly + LU solve + stress projection
  (:func:`elasticity_abupt.solver.solve`, the data-generation solve);
* ``operator_s``: assembly of the FE stress operators ``M``, ``C``
  (:func:`elasticity_abupt.fe_operators.assemble_stress_operator`);
* ``forward_s`` / ``fe_layer_s``: network forward pass over all nodes and FE stress
  layer, measured inside the prediction callback (CUDA-synchronised) and read from the
  prediction-file attributes of every ensemble member.

Pipelines compared (median per sample)::

    FE reference           = mesh + fe_solve
    AB-UPT ensemble        = members x forward            (+ query points; here the mesh)
    AB-UPT + FE stresses   = mesh + operator + members x (forward + fe_layer)

The surrogate needs only boundary points and query points, so meshing is listed
separately; the FE-stress variant cannot avoid it. Forms are JIT-compiled once before
timing (warm-up sample, not reported). Timings depend on the hardware, which is recorded.

Command line (Snakemake rule ``benchmark``)::

    python -m elasticity_abupt.benchmark --config config/config.yaml --data-dir data/full \\
        --results-dir results/full --methods ensemble fe_stress_ensemble ...
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py

#: Prediction directory of the members of each ensemble method (below results/{run}).
MEMBER_DIRS: dict[str, str] = {
    "ensemble": "predictions",
    "transolver_ensemble": "predictions_transolver",
    "fe_stress_ensemble": "predictions_fe_stress",
}
#: Which cost components each pipeline needs.
PIPELINES: dict[str, tuple[str, ...]] = {
    "fe_reference": ("mesh_s", "fe_solve_s"),
    "ensemble": ("forward_s",),
    "transolver_ensemble": ("forward_s",),
    "fe_stress_ensemble": ("mesh_s", "operator_s", "forward_s", "fe_layer_s"),
}


def time_fe(cfg: Mapping[str, Any], sample_id: str) -> dict[str, float]:
    """Meshing, FE solve and stress-operator assembly times of one sample (seconds)."""
    from elasticity_abupt.fe_operators import assemble_stress_operator
    from elasticity_abupt.generate import draw_sample
    from elasticity_abupt.solver import Material, make_mesh, solve, variational_problem

    phys, mcfg = cfg["physics"], cfg["mesh"]
    spec = draw_sample(cfg, sample_id[0], int(sample_id[1:]))
    mat = Material(phys["youngs_modulus"], phys["poisson_ratio"])
    degree, pin = int(phys["element_degree"]), tuple(phys["pin_point"])
    t0 = time.perf_counter()
    fm = make_mesh(spec.geometry, mcfg["h_global"], mcfg["h_hole"], mcfg["size_transition"])
    t1 = time.perf_counter()
    solve(fm, spec.traction, mat, degree, pin)
    t2 = time.perf_counter()
    assemble_stress_operator(variational_problem(fm, spec.traction, mat, degree, pin), mat)
    t3 = time.perf_counter()
    return {"mesh_s": t1 - t0, "fe_solve_s": t2 - t1, "operator_s": t3 - t2}


def member_times(results_dir: Path, method: str, split: str, sample_id: str) -> dict[str, float]:
    """Summed forward and FE-layer times over the members of an ensemble method."""
    base = Path(results_dir) / MEMBER_DIRS[method]
    totals = {"forward_s": 0.0, "fe_layer_s": 0.0, "members": 0.0}
    for member in sorted(base.glob("seed*")):
        with h5py.File(member / split / f"{sample_id}.h5", "r") as f:
            totals["forward_s"] += float(f.attrs["time_forward_s"])
            totals["fe_layer_s"] += float(f.attrs.get("time_fe_layer_s", 0.0))
        totals["members"] += 1
    return totals


def hardware() -> dict[str, str]:
    """CPU and GPU description of this machine."""
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "gpu": gpu}


def run_benchmark(
    cfg: Mapping[str, Any],
    data_dir: Path,
    results_dir: Path,
    methods: Sequence[str],
    splits: Sequence[str],
    n_samples: int,
) -> dict[str, Any]:
    """Time every pipeline on the benchmark samples; returns the JSON-ready summary."""
    manifest = json.loads((Path(data_dir) / "splits.json").read_text())
    samples = [(s, sid) for s in splits for sid in manifest[s][:n_samples]]
    time_fe(cfg, samples[0][1])  # warm-up: JIT compilation of the forms, gmsh start-up
    rows = []
    for split, sid in samples:
        row: dict[str, Any] = {"sample_id": sid, "split": split, **time_fe(cfg, sid)}
        for method in methods:
            if method in MEMBER_DIRS:
                t = member_times(results_dir, method, split, sid)
                row[f"{method}:forward_s"] = t["forward_s"]
                row[f"{method}:fe_layer_s"] = t["fe_layer_s"]
                row[f"{method}:members"] = t["members"]
        rows.append(row)
    pipelines: dict[str, dict[str, float]] = {}
    for name, parts in PIPELINES.items():
        if name != "fe_reference" and name not in methods:
            continue
        totals = []
        for row in rows:
            total = 0.0
            for part in parts:
                key = part if part in ("mesh_s", "fe_solve_s", "operator_s") else f"{name}:{part}"
                total += row[key]
            totals.append(total)
        pipelines[name] = {"median_s": statistics.median(totals), "components": list(parts)}
    reference = pipelines["fe_reference"]["median_s"]
    for p in pipelines.values():
        p["speedup_vs_fe"] = reference / p["median_s"]
    components = {
        key: statistics.median(r[key] for r in rows)
        for key in rows[0]
        if key.endswith("_s") and isinstance(rows[0][key], float)
    }
    return {
        "hardware": hardware(),
        "n_samples": len(rows),
        "splits": list(splits),
        "median_components_s": components,
        "pipelines": pipelines,
        "samples": rows,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (Snakemake rule ``benchmark``)."""
    from elasticity_abupt.generate import load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "ood"])
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = run_benchmark(
        load_config(args.config),
        args.data_dir,
        args.results_dir,
        args.methods,
        args.splits,
        args.n_samples,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["pipelines"], indent=2))


if __name__ == "__main__":
    main()
