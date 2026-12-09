"""Generate one FE sample (geometry -> mesh -> solve -> HDF5) per contract §1.

Command line (used by the Snakemake rule ``generate_sample``)::

    python -m elasticity_abupt.generate --config config/config.yaml \
        [--config config/smoke.yaml] --family A --index 7 --out data/full/raw/A/A0007.h5

Each sample is fully determined by ``(master seed, family, index)``: the per-sample seed
initialises one random generator that first draws the geometry (rejection sampling) and
then the traction ``t_x ~ U(traction_x)``, ``t_y ~ U(traction_y)``.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from .geometry import PlateGeometry, sample_geometry, sample_seed
from .solver import (
    BoundaryData,
    FESolution,
    Material,
    extract_boundary,
    hoop_stress,
    make_mesh,
    mean_edge_length,
    solve,
)


@dataclass(frozen=True)
class SampleSpec:
    """Random inputs of one sample."""

    family: str
    index: int
    seed: int
    geometry: PlateGeometry
    traction: tuple[float, float]

    @property
    def sample_id(self) -> str:
        """Identifier ``{family}{index:04d}``."""
        return sample_id(self.family, self.index)


def sample_id(family: str, index: int) -> str:
    """Sample identifier, e.g. ``A0007``."""
    return f"{family}{index:04d}"


def load_config(paths: list[str | Path]) -> dict[str, Any]:
    """Load YAML config files; later files override earlier ones (recursive merge)."""
    cfg: dict[str, Any] = {}
    for p in paths:
        _deep_update(cfg, yaml.safe_load(Path(p).read_text()) or {})
    return cfg


def _deep_update(base: dict, new: dict) -> None:
    """Recursive in-place dict update (same semantics as Snakemake's ``--configfile``)."""
    for key, val in new.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = val


def draw_sample(cfg: dict[str, Any], family: str, index: int) -> SampleSpec:
    """Draw geometry and load of sample ``(family, index)`` deterministically."""
    phys = cfg["physics"]
    seed = sample_seed(int(cfg["seed"]), family, index)
    rng = np.random.default_rng(seed)
    geom = sample_geometry(family, rng, cfg["geometry"], phys["plate_width"], phys["plate_height"])
    traction = (
        float(rng.uniform(*phys["traction_x"])),
        float(rng.uniform(*phys["traction_y"])),
    )
    return SampleSpec(family, index, seed, geom, traction)


def run_sample(cfg: dict[str, Any], spec: SampleSpec) -> tuple[FESolution, BoundaryData, dict]:
    """Mesh and solve one sample; return the nodal solution, boundary data and metadata."""
    phys, mcfg = cfg["physics"], cfg["mesh"]
    degree = int(phys["element_degree"])
    mat = Material(phys["youngs_modulus"], phys["poisson_ratio"])
    fm = make_mesh(spec.geometry, mcfg["h_global"], mcfg["h_hole"], mcfg["size_transition"])
    sol = solve(fm, spec.traction, mat, degree, tuple(phys["pin_point"]))
    bnd = extract_boundary(fm, sol.nodes, degree)
    meta = {
        "family": spec.family,
        "sample_id": spec.sample_id,
        "seed": spec.seed,
        "n_nodes": sol.nodes.shape[0],
        "n_cells": sol.cells.shape[0],
        "element_degree": degree,
        "youngs_modulus": mat.youngs_modulus,
        "poisson_ratio": mat.poisson_ratio,
        "h_global": float(mcfg["h_global"]),
        "h_hole": float(mcfg["h_hole"]),
        "mesh_size": mean_edge_length(sol.nodes, sol.cells[:, :3]),
        "solve_time_s": sol.solve_time_s,
        "mesh_time_s": fm.mesh_time_s,
        "pin_point": np.asarray(phys["pin_point"], dtype=np.float64),
    }
    return sol, bnd, meta


def write_sample_h5(
    path: str | Path,
    spec: SampleSpec,
    sol: FESolution,
    bnd: BoundaryData,
    meta: dict[str, Any],
) -> None:
    """Write one sample in the layout of contract §1 (atomically via a temp file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".h5.tmp")
    f64, i64 = np.float64, np.int64
    hole_stress = sol.stress[bnd.hole_node_ids]
    with h5py.File(tmp, "w") as f:
        for key, val in meta.items():
            f.attrs[key] = val
        f["mesh/nodes"] = sol.nodes.astype(f64)
        f["mesh/cells"] = sol.cells.astype(i64)
        f["mesh/cells_linear"] = sol.cells[:, :3].astype(i64)
        f["boundary/node_ids"] = bnd.node_ids.astype(i64)
        f["boundary/type"] = bnd.types.astype(i64)
        f["boundary/normals"] = bnd.normals.astype(f64)
        f["hole/node_ids"] = bnd.hole_node_ids.astype(i64)
        f["hole/hole_index"] = bnd.hole_index.astype(i64)
        f["hole/normals"] = bnd.hole_normals.astype(f64)
        f["hole/tangents"] = bnd.hole_tangents.astype(f64)
        f["load/traction"] = np.asarray(spec.traction, dtype=f64)
        params = f.create_group("geometry/params")
        for key, val in spec.geometry.params().items():
            params.attrs[key] = np.asarray(val, dtype=f64)
        f["fields/displacement"] = sol.displacement.astype(f64)
        f["fields/stress"] = sol.stress.astype(f64)
        f["fields/von_mises"] = sol.von_mises.astype(f64)
        f["hole_fields/hoop_stress"] = hoop_stress(hole_stress, bnd.hole_tangents).astype(f64)
        f["hole_fields/von_mises"] = sol.von_mises[bnd.hole_node_ids].astype(f64)
    os.replace(tmp, path)


def generate(cfg: dict[str, Any], family: str, index: int, out: str | Path) -> dict[str, Any]:
    """Draw, solve and write sample ``(family, index)``; return its metadata."""
    spec = draw_sample(cfg, family, index)
    sol, bnd, meta = run_sample(cfg, spec)
    write_sample_h5(out, spec, sol, bnd, meta)
    return meta


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", action="append", required=True, help="YAML config (repeatable)")
    ap.add_argument("--family", required=True, choices=["A", "B", "C"])
    ap.add_argument("--index", required=True, type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    meta = generate(load_config(args.config), args.family, args.index, args.out)
    print(
        f"{meta['sample_id']}: {meta['n_nodes']} nodes, {meta['n_cells']} cells, "
        f"mesh {meta['mesh_time_s']:.2f}s, solve {meta['solve_time_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
