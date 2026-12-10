"""Differentiable FE stress recovery in PyTorch (FE-stress experiment).

Turns a predicted nodal displacement into nodal stresses with the operators of
:mod:`elasticity_abupt.fe_operators` (the solver's own L2 projection):

    u (n, 2) --[Dirichlet dofs := 0]--> b = C u --> s = M^{-1} b (n, 3) --> von Mises, hoop

* ``C u`` is a sparse matrix product (CSR, any device).
* ``M^{-1} b`` is a Jacobi-preconditioned conjugate-gradient solve wrapped in a custom
  autograd function. ``M`` is symmetric, so the backward pass is the same solve applied
  to the incoming gradient. The Jacobi-preconditioned P2 mass matrix is well conditioned
  independently of the mesh size, so a few tens of iterations reach the tolerance.
* The Dirichlet conditions are imposed by construction (masking), so the FE-derived
  stresses are those of a displacement that satisfies the essential conditions exactly.

The FE *solution* never enters this layer; it is only the training target.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch

from elasticity_abupt.fe_operators import StressOperator

#: Relative residual tolerance and iteration cap of the mass-matrix CG solve.
CG_TOLERANCE = 1e-10
CG_MAX_ITERATIONS = 500
#: Added under the square root of von Mises (finite gradient at zero stress).
VM_EPS = 1e-12


def csr_tensor(A: sp.csr_matrix, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """scipy CSR -> torch sparse CSR tensor (int32 indices; invariants checked)."""
    A = sp.csr_matrix(A)  # copy; canonical form = sorted indices, no duplicates
    A.sum_duplicates()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(
            torch.as_tensor(A.indptr, dtype=torch.int32),
            torch.as_tensor(A.indices, dtype=torch.int32),
            torch.as_tensor(A.data, dtype=dtype),
            size=A.shape,
            device=device,
            check_invariants=True,
        )


def pcg(
    M: torch.Tensor,
    b: torch.Tensor,
    diag_inv: torch.Tensor,
    tol: float = CG_TOLERANCE,
    max_iter: int = CG_MAX_ITERATIONS,
) -> torch.Tensor:
    """Solve ``M X = B`` column-wise with Jacobi-preconditioned CG (``M`` SPD, sparse).

    Args:
        M: Sparse SPD matrix ``(n, n)``.
        b: Right-hand sides ``(n, k)`` (zero columns give zero solutions).
        diag_inv: ``1 / diag(M)`` as ``(n, 1)``.

    Raises:
        RuntimeError: If the relative residual of some column stays above ``tol``.
    """
    x = torch.zeros_like(b)
    r = b.clone()
    z = diag_inv * r
    p = z.clone()
    rz = (r * z).sum(0)
    b_norm = torch.linalg.vector_norm(b, dim=0).clamp_min(torch.finfo(b.dtype).tiny)
    for _ in range(max_iter):
        if bool((torch.linalg.vector_norm(r, dim=0) <= tol * b_norm).all()):
            return x
        Mp = M @ p
        pMp = (p * Mp).sum(0)
        alpha = torch.where(pMp != 0, rz / torch.where(pMp != 0, pMp, 1.0), 0.0)
        x = x + alpha * p
        r = r - alpha * Mp
        z = diag_inv * r
        rz_new = (r * z).sum(0)
        beta = torch.where(rz != 0, rz_new / torch.where(rz != 0, rz, 1.0), 0.0)
        p = z + beta * p
        rz = rz_new
    if bool((torch.linalg.vector_norm(r, dim=0) <= tol * b_norm).all()):
        return x
    raise RuntimeError(f"mass-matrix CG did not converge in {max_iter} iterations")


class SPDSolve(torch.autograd.Function):
    """``x = M^{-1} b`` with gradient ``M^{-1} grad_x`` (``M`` symmetric and constant)."""

    @staticmethod
    def forward(ctx, b: torch.Tensor, M: torch.Tensor, diag_inv: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(diag_inv)
        ctx.M = M
        return pcg(M, b, diag_inv)

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor) -> tuple[torch.Tensor, None, None]:  # type: ignore[override]
        (diag_inv,) = ctx.saved_tensors
        return pcg(ctx.M, grad_x.contiguous(), diag_inv), None, None


@dataclass
class FEStressLayer:
    """FE operators of one geometry as tensors, with differentiable stress recovery."""

    M: torch.Tensor
    C: torch.Tensor
    diag_inv: torch.Tensor  # (n, 1)
    free_mask: torch.Tensor  # (2n,) 0 at Dirichlet dofs, 1 elsewhere
    hole_ids: torch.Tensor  # (Nh,) node indices of the hole boundary
    hole_tangents: torch.Tensor  # (Nh, 2)

    @classmethod
    def from_operator(
        cls,
        op: StressOperator,
        hole_ids: np.ndarray,
        hole_tangents: np.ndarray,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> FEStressLayer:
        """Move a :class:`StressOperator` (plus the hole node set) to ``device``."""
        mask = np.ones(op.C.shape[1])
        mask[op.dirichlet_dofs] = 0.0
        return cls(
            M=csr_tensor(op.M, device, dtype),
            C=csr_tensor(op.C, device, dtype),
            diag_inv=torch.as_tensor(1.0 / op.M.diagonal(), dtype=dtype, device=device)[:, None],
            free_mask=torch.as_tensor(mask, dtype=dtype, device=device),
            hole_ids=torch.as_tensor(hole_ids, dtype=torch.int64, device=device),
            hole_tangents=torch.as_tensor(hole_tangents, dtype=dtype, device=device),
        )

    def apply_dirichlet(self, u: torch.Tensor) -> torch.Tensor:
        """Nodal displacement ``(n, 2)`` with the Dirichlet dofs set to zero."""
        return (u.reshape(-1) * self.free_mask).reshape(-1, 2)

    def stress(self, u: torch.Tensor) -> torch.Tensor:
        """Nodal Voigt stresses ``(n, 3)`` of a nodal displacement ``(n, 2)``."""
        b = (self.C @ self.apply_dirichlet(u).reshape(-1, 1)).reshape(-1, 3)
        return SPDSolve.apply(b, self.M, self.diag_inv)

    def fields(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """FE-derived ``displacement`` (BCs applied), ``stress``, ``von_mises``, ``hoop``."""
        u = u.to(self.M.dtype)
        s = self.stress(u)
        return {
            "displacement": self.apply_dirichlet(u),
            "stress": s,
            "von_mises": von_mises(s),
            "hoop": hoop(s[self.hole_ids], self.hole_tangents),
        }


def von_mises(s: torch.Tensor) -> torch.Tensor:
    """Plane-stress von Mises of Voigt stresses ``(..., 3)`` (as in the solver)."""
    sxx, syy, sxy = s[..., 0], s[..., 1], s[..., 2]
    return torch.sqrt(torch.clamp(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, min=0.0) + VM_EPS)


def hoop(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``sigma_tt = t . sigma . t`` for Voigt stresses ``(n, 3)`` and tangents ``(n, 2)``."""
    tx, ty = t[:, 0], t[:, 1]
    return s[:, 0] * tx**2 + s[:, 1] * ty**2 + 2.0 * s[:, 2] * tx * ty
