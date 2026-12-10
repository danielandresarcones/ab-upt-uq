"""Assembled FE system per sample and the label-free physics residual (Phase 3b b).

For every sample we store the stiffness matrix ``K`` and load vector ``f`` of the exact
problem that produced the data (:func:`elasticity_abupt.solver.variational_problem`), with
the Dirichlet conditions applied the dolfinx way: constrained rows/columns of ``K`` are
replaced by the identity (``assemble_matrix(..., bcs, diag=1)``) and ``f`` is lifted and
set to the boundary values (``apply_lifting`` + ``set_bc``). The FE solution ``u_h``
satisfies ``K u_h = f``.

A surrogate predicts nodal displacements on the P2 node set (contract §1). To evaluate
``K u_hat - f`` the prediction must live in the vector P2 space ``V`` of ``K``. We use
dolfinx interpolation: each predicted component defines a function in the scalar P2 space
``S`` on the same mesh (its dofs are exactly the nodes, checked against the stored node
coordinates), and ``u_hat.sub(c).interpolate(s_c)`` interpolates it into ``V``. For this
pair of spaces interpolation is a permutation of dof values, so we evaluate the
interpolation operator once with dolfinx (by interpolating the node indices) and store it
as ``interp/node`` and ``interp/component`` per ``V`` dof; applying it is then exact and
needs no mesh at evaluation time.

Residual indicator (label-free, needs no ground truth)::

    r(u_hat) = ||K u_hat - f||_2 / ||f||_2

As a check of the whole chain, ``r(u_h)`` of the stored FE solution is written to the
file (``residual_fe``, round-off level).

The residual CSV also carries the energy-norm quantities of
:mod:`elasticity_abupt.dual_norm`: the label-free AMG estimate ``residual_energy_amg`` and
the exact reference ``energy_error_exact`` (with their timings).

Command lines (Snakemake rules ``assemble_system`` and ``physics_residual``)::

    python -m elasticity_abupt.system assemble --config config/config.yaml \\
        --family A --index 7 --raw data/full/raw/A/A0007.h5 --out data/full/system/A/A0007.h5
    python -m elasticity_abupt.system residual --data-dir data/full \\
        --results-dir results/full --methods ensemble ... --splits test ood --amg-cycles 1
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.sparse as sp

from elasticity_abupt.uq_io import family_of, method_output_path

#: Tolerance for matching regenerated node coordinates to the stored sample.
NODE_TOLERANCE = 1e-10


@dataclass(frozen=True)
class LinearSystem:
    """``K`` (CSR, Dirichlet applied), ``f`` and the nodal -> ``V`` interpolation operator."""

    K: sp.csr_matrix
    f: np.ndarray
    interp_node: np.ndarray  # (n_dofs,) node index of every V dof
    interp_component: np.ndarray  # (n_dofs,) displacement component of every V dof

    def to_dofs(self, nodal: np.ndarray) -> np.ndarray:
        """Apply the stored interpolation operator: nodal ``(N, 2)`` -> ``V`` dof vector."""
        return np.asarray(nodal, dtype=np.float64)[self.interp_node, self.interp_component]

    def residual(self, nodal_displacement: np.ndarray) -> float:
        """Relative residual ``||K u - f|| / ||f||`` of a nodal displacement field."""
        u = self.to_dofs(nodal_displacement)
        return float(np.linalg.norm(self.K @ u - self.f) / np.linalg.norm(self.f))


# --------------------------------------------------------------------------------------
# Assembly (dolfinx)
# --------------------------------------------------------------------------------------


def interpolation_operator(V: Any, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Node index and component of every ``V`` dof, evaluated by dolfinx interpolation.

    Args:
        V: Vector P2 space of the system.
        nodes: Stored node coordinates ``(N, 2)`` (contract §1 order).

    Raises:
        RuntimeError: If the scalar P2 dofs do not coincide with the stored nodes.
    """
    from dolfinx import fem

    S = fem.functionspace(V.mesh, ("Lagrange", V.ufl_element().degree))
    coords = S.tabulate_dof_coordinates()[:, :2]
    if coords.shape != nodes.shape or np.max(np.abs(coords - nodes)) > NODE_TOLERANCE:
        raise RuntimeError("regenerated mesh does not reproduce the stored P2 node set")
    node_index = fem.Function(S)
    node_index.x.array[:] = np.arange(len(nodes), dtype=np.float64)
    node = np.full(V.dofmap.index_map.size_local * V.dofmap.index_map_bs, -1.0)
    component = np.full_like(node, -1.0)
    for c in range(2):
        u = fem.Function(V)
        u.x.array[:] = -1.0
        u.sub(c).interpolate(node_index)
        hit = u.x.array >= 0.0
        node[hit], component[hit] = u.x.array[hit], c
    if (node < 0).any():
        raise RuntimeError("interpolation did not reach every dof of V")
    return np.rint(node).astype(np.int64), component.astype(np.int64)


def assemble_linear_system(vp: Any, nodes: np.ndarray) -> LinearSystem:
    """Assemble ``K`` and ``f`` of a :class:`~elasticity_abupt.solver.VariationalProblem`."""
    from dolfinx import fem
    from dolfinx.fem import petsc

    a, L = fem.form(vp.a), fem.form(vp.L)
    A = petsc.assemble_matrix(a, bcs=vp.bcs, diag=1.0)
    A.assemble()
    indptr, indices, data = A.getValuesCSR()
    K = sp.csr_matrix((data, indices, indptr), shape=A.getSize())
    b = petsc.assemble_vector(L)
    petsc.apply_lifting(b, [a], bcs=[vp.bcs])
    b.ghostUpdate()
    petsc.set_bc(b, vp.bcs)
    f = b.getArray().copy()
    A.destroy()
    b.destroy()
    node, component = interpolation_operator(vp.V, nodes)
    return LinearSystem(K, f, node, component)


def assemble_sample(cfg: dict[str, Any], family: str, index: int, raw: Path) -> LinearSystem:
    """Regenerate sample ``(family, index)`` and assemble its system (checked vs ``raw``)."""
    from elasticity_abupt.generate import draw_sample
    from elasticity_abupt.solver import Material, make_mesh, variational_problem

    phys, mcfg = cfg["physics"], cfg["mesh"]
    spec = draw_sample(cfg, family, index)
    fm = make_mesh(spec.geometry, mcfg["h_global"], mcfg["h_hole"], mcfg["size_transition"])
    mat = Material(phys["youngs_modulus"], phys["poisson_ratio"])
    vp = variational_problem(
        fm, spec.traction, mat, int(phys["element_degree"]), tuple(phys["pin_point"])
    )
    with h5py.File(raw, "r") as f:
        nodes = f["mesh/nodes"][()]
    return assemble_linear_system(vp, nodes)


# --------------------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------------------


def write_system(path: Path, system: LinearSystem, attrs: dict[str, Any]) -> None:
    """Write ``K`` (CSR arrays), ``f`` and the interpolation operator (gzip-compressed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.h5")
    gz = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    with h5py.File(tmp, "w") as f:
        f.attrs.update(attrs)
        f.create_dataset("K/data", data=system.K.data, **gz)
        f.create_dataset("K/indices", data=system.K.indices.astype(np.int32), **gz)
        f.create_dataset("K/indptr", data=system.K.indptr.astype(np.int64), **gz)
        f["K"].attrs["shape"] = np.asarray(system.K.shape, dtype=np.int64)
        f.create_dataset("f", data=system.f, **gz)
        f.create_dataset("interp/node", data=system.interp_node, **gz)
        f.create_dataset("interp/component", data=system.interp_component.astype(np.int8), **gz)
    tmp.replace(path)


def read_system(path: Path) -> LinearSystem:
    """Read a system file written by :func:`write_system`."""
    with h5py.File(path, "r") as f:
        shape = tuple(int(n) for n in f["K"].attrs["shape"])
        K = sp.csr_matrix((f["K/data"][()], f["K/indices"][()], f["K/indptr"][()]), shape=shape)
        return LinearSystem(
            K,
            f["f"][()],
            f["interp/node"][()].astype(np.int64),
            f["interp/component"][()].astype(np.int64),
        )


def system_path(data_dir: Path, sample_id: str) -> Path:
    """Path of a sample's system file below ``data/{run}``."""
    return Path(data_dir) / "system" / family_of(sample_id) / f"{sample_id}.h5"


# --------------------------------------------------------------------------------------
# Residual of predictions
# --------------------------------------------------------------------------------------


#: Columns of ``results/{run}/residual/{method}.csv`` (contract §9).
RESIDUAL_COLUMNS: tuple[str, ...] = (
    "sample_id", "split", "residual", "residual_energy_amg", "energy_error_exact",
    "energy_floor_bf16", "time_amg_s", "time_lu_s",
)  # fmt: skip


def sample_residuals(
    data_dir: Path, sample_id: str, u_hat: np.ndarray, amg_cycles: int = 1
) -> dict[str, float]:
    """ℓ2 residual and energy-norm quantities of a nodal displacement on one sample.

    ``energy_floor_bf16`` is the exact energy-norm error of the *FE solution* after a
    bfloat16 round trip of its normalised values (train-split statistics): the error a
    perfect model would show if its outputs were bf16.
    """
    from elasticity_abupt.dual_norm import bf16_roundtrip, dual_norms, exact_energy_error

    system = read_system(system_path(data_dir, sample_id))
    raw = Path(data_dir) / "raw" / family_of(sample_id) / f"{sample_id}.h5"
    with h5py.File(raw, "r") as f:
        nodes, u_fe = f["mesh/nodes"][()], f["fields/displacement"][()]
    stats = json.loads((Path(data_dir) / "norm_stats.json").read_text())
    u_bf16 = bf16_roundtrip(
        u_fe,
        np.asarray(stats["volume_displacement_mean"]),
        np.asarray(stats["volume_displacement_std"]),
    )
    energy = dual_norms(
        system.K,
        system.f,
        system.to_dofs(u_hat),
        nodes[system.interp_node],
        system.interp_component,
        amg_cycles,
    )
    return {
        "residual": system.residual(u_hat),
        "residual_energy_amg": energy.estimate,
        "energy_error_exact": energy.exact,
        "energy_floor_bf16": exact_energy_error(system.K, system.f, system.to_dofs(u_bf16)),
        "time_amg_s": energy.time_amg_s,
        "time_lu_s": energy.time_lu_s,
    }


def method_residuals(
    data_dir: Path,
    results_dir: Path,
    method: str,
    split: str,
    sample_ids: Sequence[str],
    amg_cycles: int = 1,
) -> list[dict[str, Any]]:
    """Residuals of the predicted mean displacement of ``method`` for every sample."""
    rows = []
    method_dir = Path(results_dir) / "methods" / method
    for sid in sample_ids:
        with h5py.File(method_output_path(method_dir, split, sid), "r") as f:
            u_hat = f["volume/displacement/mean"][()]
        rows.append(
            {"sample_id": sid, "split": split, **sample_residuals(data_dir, sid, u_hat, amg_cycles)}
        )
    return rows


def write_residuals(
    data_dir: Path,
    results_dir: Path,
    methods: Sequence[str],
    splits: Sequence[str],
    amg_cycles: int = 1,
) -> Path:
    """``results/{run}/residual/{method}.csv`` for every method; returns the directory."""
    manifest = json.loads((Path(data_dir) / "splits.json").read_text())
    out_dir = Path(results_dir) / "residual"
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        rows = [
            row
            for split in splits
            for row in method_residuals(
                data_dir, results_dir, method, split, manifest[split], amg_cycles
            )
        ]
        with (out_dir / f"{method}.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(RESIDUAL_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
    return out_dir


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _assemble_cli(args: argparse.Namespace) -> None:
    from elasticity_abupt.generate import load_config, sample_id

    cfg = load_config(args.config)
    system = assemble_sample(cfg, args.family, args.index, args.raw)
    with h5py.File(args.raw, "r") as f:
        u_fe = f["fields/displacement"][()]
    attrs = {
        "sample_id": sample_id(args.family, args.index),
        "n_dofs": system.K.shape[0],
        "nnz": system.K.nnz,
        "residual_fe": system.residual(u_fe),
    }
    write_system(args.out, system, attrs)
    print(json.dumps(attrs))


def _residual_cli(args: argparse.Namespace) -> None:
    out = write_residuals(
        args.data_dir, args.results_dir, args.methods, args.splits, args.amg_cycles
    )
    print(f"wrote residuals to {out}")


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (sub-commands ``assemble`` and ``residual``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    asm = sub.add_parser("assemble", help="assemble and store one sample's K and f")
    asm.add_argument("--config", nargs="+", required=True)
    asm.add_argument("--family", required=True)
    asm.add_argument("--index", type=int, required=True)
    asm.add_argument("--raw", type=Path, required=True)
    asm.add_argument("--out", type=Path, required=True)
    asm.set_defaults(func=_assemble_cli)
    res = sub.add_parser("residual", help="residual of every method's mean displacement")
    res.add_argument("--data-dir", type=Path, required=True)
    res.add_argument("--results-dir", type=Path, required=True)
    res.add_argument("--methods", nargs="+", required=True)
    res.add_argument("--splits", nargs="+", default=["test", "ood"])
    res.add_argument("--amg-cycles", type=int, default=1, help="V-cycles in the AMG dual norm")
    res.set_defaults(func=_residual_cli)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
