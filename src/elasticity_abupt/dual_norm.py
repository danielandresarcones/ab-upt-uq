"""Energy-norm (dual-norm) error estimates from the stored FE system (Phase 3b extension).

For any displacement ``u_hat`` in the P2 space ``V`` the residual ``r = f - K u_hat`` and
the FE solution ``u_h = K^{-1} f`` satisfy the identity

    ||u_h - u_hat||_K^2 = r^T K^{-1} r,

i.e. the dual norm of the residual *is* the energy-norm error w.r.t. the FE solution.
Evaluating it exactly costs one solve with ``K``. This module provides

* :func:`exact_energy_error` -- the identity above with a sparse LU solve (a reference;
  it uses the FE solution implicitly, so it is *not* label-free), and
* :class:`AMGDualNorm` -- the label-free estimate ``r^T B r`` with ``B`` = ``cycles``
  V-cycles of PETSc's smoothed-aggregation AMG (GAMG, rigid-body near-null space).
  ``B`` is spectrally equivalent to ``K^{-1}``, so the estimate bounds the energy error
  from both sides up to constants that depend on the preconditioner, not on the mesh.

Both are reported relative to the energy of the solution,
``||u_h||_K = sqrt(f^T K^{-1} f)`` (estimated as ``sqrt(f^T B f)`` for the AMG version).

Note on Dirichlet rows: ``K`` stores identity rows/columns at constrained dofs and ``f``
the prescribed (zero) values there, so a prediction that violates the Dirichlet
conditions contributes ``u_hat`` at those dofs to the residual.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

#: PETSc options for the AMG preconditioner (deterministic in serial).
GAMG_OPTIONS: dict[str, str] = {
    "pc_type": "gamg",
    "pc_gamg_type": "agg",
    "mg_levels_ksp_type": "chebyshev",
    "mg_levels_pc_type": "jacobi",
}


@dataclass(frozen=True)
class DualNormResult:
    """Relative energy-norm quantities of one prediction."""

    estimate: float  # sqrt(r^T B r / f^T B f), label-free
    exact: float  # sqrt(r^T K^-1 r / f^T K^-1 f), reference
    time_amg_s: float  # AMG setup + application
    time_lu_s: float  # LU factorisation + solves

    @property
    def effectivity(self) -> float:
        """``estimate / exact`` (1 = perfect estimator)."""
        return self.estimate / self.exact


def rigid_body_modes(coords: np.ndarray, component: np.ndarray) -> np.ndarray:
    """Orthonormal 2D rigid-body modes ``(n_dofs, 3)``: two translations and a rotation.

    Args:
        coords: Coordinates ``(n_dofs, 2)`` of the node each dof belongs to.
        component: Displacement component ``(n_dofs,)`` of each dof (0 = x, 1 = y).
    """
    x, y = coords[:, 0], coords[:, 1]
    modes = np.zeros((len(component), 3))
    modes[component == 0, 0] = 1.0
    modes[component == 1, 1] = 1.0
    modes[:, 2] = np.where(component == 0, -y, x)
    q, _ = np.linalg.qr(modes)
    return q


class AMGDualNorm:
    """``B`` = ``cycles`` stationary iterations with one GAMG V-cycle each, ``B ~ K^{-1}``.

    ``B`` is symmetric positive definite for a symmetric V-cycle (Chebyshev/Jacobi
    smoothing), so ``r^T B r`` is a valid squared norm.
    """

    def __init__(
        self, K: sp.csr_matrix, coords: np.ndarray, component: np.ndarray, cycles: int = 1
    ) -> None:
        from petsc4py import PETSc

        if cycles < 1:
            raise ValueError("cycles must be >= 1")
        self.K, self.cycles = K, cycles
        csr = (
            K.indptr.astype(PETSc.IntType),
            K.indices.astype(PETSc.IntType),
            K.data.astype(PETSc.ScalarType),
        )
        self._A = PETSc.Mat().createAIJ(size=K.shape, csr=csr, comm=PETSc.COMM_SELF)
        self._A.setBlockSize(2)
        vecs = []
        for mode in rigid_body_modes(coords, component).T:
            v = self._A.createVecRight()
            v.setArray(mode)
            vecs.append(v)
        self._A.setNearNullSpace(PETSc.NullSpace().create(vectors=vecs, comm=PETSc.COMM_SELF))
        opts = PETSc.Options()
        prefix = "dual_norm_"
        for key, value in GAMG_OPTIONS.items():
            opts[prefix + key] = value
        self._pc = PETSc.PC().create(PETSc.COMM_SELF)
        self._pc.setOptionsPrefix(prefix)
        self._pc.setOperators(self._A)
        self._pc.setFromOptions()
        self._pc.setUp()
        for key in GAMG_OPTIONS:
            opts.delValue(prefix + key)
        self._x, self._y = self._A.createVecs()

    def _vcycle(self, r: np.ndarray) -> np.ndarray:
        self._x.setArray(r)
        self._pc.apply(self._x, self._y)
        return self._y.getArray().copy()

    def apply(self, r: np.ndarray) -> np.ndarray:
        """``B r``: ``cycles`` preconditioned Richardson steps for ``K z = r`` from ``z = 0``."""
        z = self._vcycle(r)
        for _ in range(self.cycles - 1):
            z = z + self._vcycle(r - self.K @ z)
        return z

    def norm2(self, r: np.ndarray) -> float:
        """``r^T B r``."""
        return float(r @ self.apply(r))

    def destroy(self) -> None:
        """Free the PETSc objects."""
        for obj in (self._pc, self._A, self._x, self._y):
            obj.destroy()


def bf16_roundtrip(u: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """``u`` after normalising, rounding to bfloat16 and de-normalising (as a bf16 model
    output would be): a relative quantisation of ``2^-8`` per normalised value."""
    import torch

    z = torch.as_tensor((np.asarray(u) - mean) / std, dtype=torch.float32)
    return z.to(torch.bfloat16).to(torch.float64).numpy() * std + mean


def exact_energy_error(K: sp.csr_matrix, f: np.ndarray, u_hat: np.ndarray) -> float:
    """``sqrt(r^T K^-1 r / f^T K^-1 f)``: relative energy-norm error w.r.t. the FE solution."""
    lu = spla.splu(K.tocsc())
    r = f - K @ u_hat
    return float(np.sqrt((r @ lu.solve(r)) / (f @ lu.solve(f))))


def dual_norms(
    K: sp.csr_matrix,
    f: np.ndarray,
    u_hat: np.ndarray,
    coords: np.ndarray,
    component: np.ndarray,
    cycles: int = 1,
) -> DualNormResult:
    """AMG estimate and exact reference of the relative energy-norm error of ``u_hat``.

    Args:
        K, f: Stored FE system (Dirichlet applied).
        u_hat: Prediction as a ``V`` dof vector.
        coords: Coordinates ``(n_dofs, 2)`` of each dof's node.
        component: Component ``(n_dofs,)`` of each dof.
        cycles: AMG V-cycles in ``B``.
    """
    r = f - K @ u_hat
    t0 = time.perf_counter()
    amg = AMGDualNorm(K, coords, component, cycles)
    estimate = np.sqrt(amg.norm2(r) / amg.norm2(f))
    t1 = time.perf_counter()
    amg.destroy()
    t2 = time.perf_counter()
    exact = exact_energy_error(K, f, u_hat)
    t3 = time.perf_counter()
    return DualNormResult(float(estimate), exact, t1 - t0, t3 - t2)
