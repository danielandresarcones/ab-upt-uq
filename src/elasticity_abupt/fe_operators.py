"""Per-geometry FE operators for FE-derived stresses (FE-stress experiment).

The solver recovers nodal stresses by a global L2 projection
(:func:`elasticity_abupt.solver.project_stress`): find ``s`` in ``[P2]^3`` with
``(s, q) = (sigma_voigt(u), q)`` for all ``q``. The map ``u -> s`` is linear,

    M s_c = (C u)_c,   c in (xx, yy, xy),

with ``M`` the scalar P2 mass matrix and ``C`` the rectangular matrix of the form
``(sigma_voigt(u), q)`` (trial ``u`` in the displacement space ``V``, test ``q`` in the
blocked space ``[P2]^3``). Both are assembled here with dolfinx from the *same* UFL stress
expression as the solver, so applying them to the FE displacement reproduces the stored
FE stresses to solver precision (tested). A neural network that predicts nodal
displacements can then be given stresses through the FE discretisation instead of a
separate stress head (:mod:`elasticity_abupt.fe_layer`).

Ordering: ``V`` and ``[P2]^3`` dofs are blocked per node in the stored node order
(contract §1; checked via the interpolation operator of :mod:`elasticity_abupt.system`),
i.e. ``u`` dof ``2 i + c`` and stress dof ``3 i + c``.

Also stored: the Dirichlet dofs of ``V`` (``u_x`` on the left edge, ``u_y`` at the pin),
so a predicted displacement can satisfy the essential conditions by construction.

Command line (Snakemake rule ``assemble_stress_operator``)::

    python -m elasticity_abupt.fe_operators --config config/config.yaml \\
        --family A --index 7 --raw data/full/raw/A/A0007.h5 --out data/full/stress_op/A/A0007.h5
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.sparse as sp

from elasticity_abupt.uq_io import family_of

#: Tolerance for the stored-stress reproduction check at assembly time (relative).
REPRODUCTION_TOLERANCE = 1e-8


@dataclass(frozen=True)
class StressOperator:
    """``M`` (n x n), ``C`` (3n x 2n) and the Dirichlet dofs of one geometry."""

    M: sp.csr_matrix
    C: sp.csr_matrix
    dirichlet_dofs: np.ndarray  # indices into the 2n displacement dofs

    @property
    def n_nodes(self) -> int:
        """Number of P2 nodes."""
        return int(self.M.shape[0])

    def stress(self, u_nodal: np.ndarray) -> np.ndarray:
        """Nodal Voigt stresses ``(n, 3)`` of a nodal displacement ``(n, 2)`` (scipy LU)."""
        import scipy.sparse.linalg as spla

        b = (self.C @ np.asarray(u_nodal, dtype=np.float64).reshape(-1)).reshape(-1, 3)
        return spla.splu(self.M.tocsc()).solve(b)


# --------------------------------------------------------------------------------------
# Assembly (dolfinx)
# --------------------------------------------------------------------------------------


def _to_scipy(A: Any) -> sp.csr_matrix:
    """PETSc AIJ matrix -> scipy CSR (destroys ``A``)."""
    A.assemble()
    indptr, indices, data = A.getValuesCSR()
    out = sp.csr_matrix((data, indices, indptr), shape=A.getSize())
    A.destroy()
    return out


def assemble_stress_operator(vp: Any, mat: Any) -> StressOperator:
    """Assemble ``M``, ``C`` and collect the Dirichlet dofs of a variational problem.

    Args:
        vp: :class:`elasticity_abupt.solver.VariationalProblem` of the sample.
        mat: :class:`elasticity_abupt.solver.Material`.
    """
    import ufl
    from dolfinx import fem
    from dolfinx.fem import petsc

    # The solver's stress expression (shared, not re-implemented).
    from elasticity_abupt.solver import _sigma

    V = vp.V
    degree = V.ufl_element().degree
    Q = fem.functionspace(V.mesh, ("Lagrange", degree))
    S = fem.functionspace(V.mesh, ("Lagrange", degree, (3,)))
    p, q = ufl.TrialFunction(Q), ufl.TestFunction(Q)
    u, w = ufl.TrialFunction(V), ufl.TestFunction(S)
    sig = _sigma(u, mat)
    voigt = ufl.as_vector([sig[0, 0], sig[1, 1], sig[0, 1]])
    M = _to_scipy(petsc.assemble_matrix(fem.form(ufl.inner(p, q) * ufl.dx)))
    C = _to_scipy(petsc.assemble_matrix(fem.form(ufl.inner(voigt, w) * ufl.dx)))
    dofs = np.unique(np.concatenate([bc.dof_indices()[0] for bc in vp.bcs]))
    return StressOperator(M, C, dofs.astype(np.int64))


def assemble_sample_operator(
    cfg: dict[str, Any], family: str, index: int, raw: Path
) -> StressOperator:
    """Regenerate sample ``(family, index)``, assemble its operator and check it.

    Raises:
        RuntimeError: If the operator applied to the stored FE displacement does not
            reproduce the stored nodal stresses (ordering or form mismatch).
    """
    from elasticity_abupt.generate import draw_sample
    from elasticity_abupt.solver import Material, make_mesh, variational_problem

    phys, mcfg = cfg["physics"], cfg["mesh"]
    spec = draw_sample(cfg, family, index)
    fm = make_mesh(spec.geometry, mcfg["h_global"], mcfg["h_hole"], mcfg["size_transition"])
    mat = Material(phys["youngs_modulus"], phys["poisson_ratio"])
    vp = variational_problem(
        fm, spec.traction, mat, int(phys["element_degree"]), tuple(phys["pin_point"])
    )
    op = assemble_stress_operator(vp, mat)
    with h5py.File(raw, "r") as f:
        u_fe, s_fe = f["fields/displacement"][()], f["fields/stress"][()]
    err = np.max(np.abs(op.stress(u_fe) - s_fe)) / np.max(np.abs(s_fe))
    if err > REPRODUCTION_TOLERANCE:
        raise RuntimeError(f"stress operator does not reproduce the FE stresses ({err:.2e})")
    if np.any(np.abs(u_fe.reshape(-1)[op.dirichlet_dofs]) > 1e-12):
        raise RuntimeError("stored FE displacement is non-zero at a Dirichlet dof")
    return op


# --------------------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------------------


def _write_csr(f: h5py.File, name: str, A: sp.csr_matrix, gz: dict[str, Any]) -> None:
    f.create_dataset(f"{name}/data", data=A.data, **gz)
    f.create_dataset(f"{name}/indices", data=A.indices.astype(np.int32), **gz)
    f.create_dataset(f"{name}/indptr", data=A.indptr.astype(np.int64), **gz)
    f[name].attrs["shape"] = np.asarray(A.shape, dtype=np.int64)


def _read_csr(f: h5py.File, name: str) -> sp.csr_matrix:
    shape = tuple(int(n) for n in f[name].attrs["shape"])
    return sp.csr_matrix(
        (f[f"{name}/data"][()], f[f"{name}/indices"][()], f[f"{name}/indptr"][()]), shape=shape
    )


def write_operator(path: Path, op: StressOperator, attrs: dict[str, Any]) -> None:
    """Write ``M``, ``C`` (CSR arrays) and the Dirichlet dofs (gzip, atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.h5")
    gz = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    with h5py.File(tmp, "w") as f:
        f.attrs.update(attrs)
        _write_csr(f, "M", op.M, gz)
        _write_csr(f, "C", op.C, gz)
        f.create_dataset("dirichlet_dofs", data=op.dirichlet_dofs)
    tmp.replace(path)


def read_operator(path: Path) -> StressOperator:
    """Read a file written by :func:`write_operator`."""
    with h5py.File(path, "r") as f:
        return StressOperator(
            _read_csr(f, "M"), _read_csr(f, "C"), f["dirichlet_dofs"][()].astype(np.int64)
        )


def operator_path(data_dir: Path, sample_id: str) -> Path:
    """Path of a sample's stress-operator file below ``data/{run}``."""
    return Path(data_dir) / "stress_op" / family_of(sample_id) / f"{sample_id}.h5"


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Assemble and store one sample's stress operator."""
    from elasticity_abupt.generate import load_config, sample_id

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    op = assemble_sample_operator(cfg, args.family, args.index, args.raw)
    attrs = {
        "sample_id": sample_id(args.family, args.index),
        "n_nodes": op.n_nodes,
        "nnz_M": op.M.nnz,
        "nnz_C": op.C.nnz,
        "n_dirichlet": len(op.dirichlet_dofs),
    }
    write_operator(args.out, op, attrs)
    print(json.dumps(attrs))


if __name__ == "__main__":
    main()
