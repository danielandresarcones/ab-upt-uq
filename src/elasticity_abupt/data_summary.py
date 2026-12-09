"""Summarise generated FE samples (mesh sizes, timings, peak stresses) per family.

Command line (Snakemake rule ``data_summary``)::

    python -m elasticity_abupt.data_summary --out data/full/data_summary.json RAW_FILES...

``frac_global_max_at_pin``: how often the domain-wide max von Mises lies within
``PIN_RADIUS`` of the pinned node ``(0, 0)``. With the equilibrating left-edge shear the pin
reaction is zero (see ``solver.py``), so a maximum there is not a support artefact: the pin
sits at the bottom-left corner, where the bending stress from ``t_y`` (cantilever root)
peaks. The statistic shows how often bending, rather than the hole, governs the maximum.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

#: Radius around ``pin_point`` used to attribute the global maximum to the pin.
PIN_RADIUS = 0.1


def _sample_stats(path: str | Path) -> dict[str, float | str | bool]:
    """Scalar statistics of one raw sample file."""
    with h5py.File(path, "r") as f:
        nodes = f["mesh/nodes"][()]
        vm = f["fields/von_mises"][()]
        hole_vm = f["hole_fields/von_mises"][()]
        i_max = int(np.argmax(vm))
        pin = np.asarray(f.attrs.get("pin_point", [0.0, 0.0]))
        return {
            "family": str(f.attrs["family"]),
            "n_nodes": int(f.attrs["n_nodes"]),
            "n_cells": int(f.attrs["n_cells"]),
            "n_hole_nodes": int(f["hole/node_ids"].shape[0]),
            "mesh_size": float(f.attrs["mesh_size"]),
            "solve_time_s": float(f.attrs["solve_time_s"]),
            "mesh_time_s": float(f.attrs.get("mesh_time_s", np.nan)),
            "max_von_mises": float(vm[i_max]),
            "max_hole_von_mises": float(hole_vm.max()),
            "global_max_at_pin": bool(np.linalg.norm(nodes[i_max] - pin) < PIN_RADIUS),
        }


def _describe(values: list[float]) -> dict[str, float]:
    """min / mean / max of a list."""
    arr = np.asarray(values, dtype=float)
    return {"min": float(arr.min()), "mean": float(arr.mean()), "max": float(arr.max())}


def summarise(paths: list[str], out: str | Path) -> dict:
    """Aggregate per-family statistics of the given sample files and write JSON."""
    per_family: dict[str, list[dict]] = defaultdict(list)
    for p in paths:
        s = _sample_stats(p)
        per_family[s.pop("family")].append(s)
    summary: dict = {"pin_radius": PIN_RADIUS, "families": {}}
    for fam, rows in sorted(per_family.items()):
        fam_sum: dict = {"n_samples": len(rows)}
        for key in rows[0]:
            if key == "global_max_at_pin":
                fam_sum["frac_global_max_at_pin"] = float(np.mean([r[key] for r in rows]))
            else:
                fam_sum[key] = _describe([r[key] for r in rows])
        fam_sum["total_solve_time_s"] = float(sum(r["solve_time_s"] for r in rows))
        summary["families"][fam] = fam_sum
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Summarise raw FE samples.")
    ap.add_argument("--out", required=True)
    ap.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    summarise(args.paths, args.out)


if __name__ == "__main__":
    main()
