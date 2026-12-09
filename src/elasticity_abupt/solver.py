"""Plane-stress linear elasticity on a plate with holes (dolfinx 0.10, serial).

Problem (nondimensional, fixed by the project specification)
-----------------------------------------------------------
Plate ``[0, W] x [0, H]`` with holes, Young's modulus ``E``, Poisson ratio ``nu``,
plane stress::

    -div sigma(u) = 0,                 sigma = lambda* tr(eps) I + 2 mu eps,
    lambda* = E nu / (1 - nu^2),       mu = E / (2 (1 + nu)),

with boundary conditions

* left edge ``x = 0``:   ``u_x = 0`` (roller) plus an equilibrating parabolic shear
  traction ``sigma n = (0, tau(y))`` with ``tau(y) = -6 t_y (y/H)(1 - y/H)``,
* pin point:              ``u_y = 0`` at a single node, the bottom-left corner ``(0, 0)``
  (removes the remaining rigid-body translation in y),
* right edge ``x = W``:  traction ``sigma n = (t_x, t_y)``,
* top/bottom edges and hole boundaries: traction free.

Why the equilibrating shear (design decision, 2026-12-09): with only the roller and the
pin, the vertical resultant ``t_y * H`` would be reacted by the single pinned node as a
point force, giving a non-convergent point-load stress singularity that dominated the
global von Mises maximum in ~85 % of samples. ``tau(y)`` integrates to ``-t_y * H`` over
the left edge (holes never touch it), so the vertical load is balanced exactly: the pin
reaction is zero and the pin only removes the rigid translation. The moment of the two
shear resultants is carried by the roller's normal reaction, as at a cantilever support.
The parabolic profile (the classical shear distribution at a cantilever support) vanishes
at the corners, so it is compatible with the traction-free top/bottom edges; a uniform
profile would jump there and leave a weak, non-convergent corner stress peak.

Discretisation
--------------
Continuous P2 Lagrange displacement on second-order (curved, 6-node) triangles from gmsh,
so mesh nodes and P2 degrees of freedom coincide and hole-boundary nodes lie exactly on
the hole. The linear system is solved with a direct LU factorisation (MUMPS).

Stress recovery (projection to nodes)
-------------------------------------
``sigma(u_h)`` is discontinuous between elements. Nodal stresses are obtained by a
**global L2 projection** onto the same continuous P2 space as the displacement, done for
the three independent components ``(sigma_xx, sigma_yy, sigma_xy)``:
find ``s_h`` in ``[P2]^3`` with ``(s_h, q) = (sigma_voigt(u_h), q)`` for all ``q``.
The consistent mass matrix is solved directly (LU). Von Mises and hoop stress are then
computed pointwise from the projected nodal components:

* plane-stress von Mises: ``sqrt(sxx^2 - sxx syy + syy^2 + 3 sxy^2)``,
* hoop stress on hole nodes: ``sigma_tt = t . sigma . t`` with ``t`` the unit tangent.

``solve_time_s`` is the wall time for assembly + displacement solve + stress projection
(meshing excluded).

Node and cell ordering
----------------------
Nodes are the dofs of the scalar P2 space (vertices and edge midpoints). Cells follow
the basix/DOLFINx P2 triangle layout: vertices ``v0, v1, v2`` followed by the midpoints of
edges ``e0 = (v1, v2)``, ``e1 = (v0, v2)``, ``e2 = (v0, v1)``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import gmsh
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI

from .geometry import (
    BOTTOM,
    HOLE_MARKER_OFFSET,
    LEFT,
    RIGHT,
    TOP,
    PlateGeometry,
    build_gmsh_model,
    gmsh_session,
)

#: Boundary type flags stored in ``boundary/type`` (contract §1).
CLAMPED, LOADED, FREE_OUTER, FREE_HOLE = 0, 1, 2, 3

_LU_OPTIONS = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "ksp_error_if_not_converged": True,
}


@dataclass(frozen=True)
class Material:
    """Isotropic linear elastic material (plane stress)."""

    youngs_modulus: float = 1.0
    poisson_ratio: float = 0.3

    @property
    def mu(self) -> float:
        """Shear modulus."""
        return self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lmbda_plane_stress(self) -> float:
        """Effective first Lamé parameter for plane stress."""
        e, nu = self.youngs_modulus, self.poisson_ratio
        return e * nu / (1.0 - nu**2)


@dataclass
class FEMesh:
    """A dolfinx mesh with its facet markers and the geometry it was built from."""

    domain: mesh.Mesh
    facet_tags: mesh.MeshTags
    geometry: PlateGeometry
    mesh_time_s: float


@dataclass
class FESolution:
    """Nodal FE results on the P2 node set."""

    nodes: np.ndarray  # (N, 2)
    cells: np.ndarray  # (M, 6)
    displacement: np.ndarray  # (N, 2)
    stress: np.ndarray  # (N, 3) sxx, syy, sxy
    von_mises: np.ndarray  # (N,)
    solve_time_s: float


# --------------------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------------------
def make_mesh(
    geom: PlateGeometry, h_global: float, h_hole: float, size_transition: float = 0.3
) -> FEMesh:
    """Mesh ``geom`` with gmsh (second-order triangles) and import it into dolfinx."""
    t0 = time.perf_counter()
    with gmsh_session():
        build_gmsh_model(geom, h_global, h_hole, size_transition, order=2)
        data = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
    return FEMesh(data.mesh, data.facet_tags, geom, time.perf_counter() - t0)


# --------------------------------------------------------------------------------------
# Elasticity solve
# --------------------------------------------------------------------------------------
def _epsilon(u: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
    """Small-strain tensor."""
    return ufl.sym(ufl.grad(u))


def _sigma(u: ufl.core.expr.Expr, mat: Material) -> ufl.core.expr.Expr:
    """Plane-stress Cauchy stress."""
    eps = _epsilon(u)
    return mat.lmbda_plane_stress * ufl.tr(eps) * ufl.Identity(2) + 2.0 * mat.mu * eps


def _boundary_conditions(
    V: fem.FunctionSpace, fm: FEMesh, pin_point: tuple[float, float]
) -> list[fem.DirichletBC]:
    """``u_x = 0`` on the left edge and ``u_y = 0`` at the pin vertex."""
    left_facets = fm.facet_tags.find(LEFT)
    dofs_x = fem.locate_dofs_topological(V.sub(0), 1, left_facets)
    px, py = pin_point
    pin_vertices = mesh.locate_entities_boundary(
        fm.domain, 0, lambda x: np.isclose(x[0], px) & np.isclose(x[1], py)
    )
    if pin_vertices.size != 1:
        raise RuntimeError(f"Expected exactly one pin vertex at {pin_point}, got {pin_vertices}")
    dofs_y = fem.locate_dofs_topological(V.sub(1), 0, pin_vertices)
    zero = np.float64(0.0)
    return [fem.dirichletbc(zero, dofs_x, V.sub(0)), fem.dirichletbc(zero, dofs_y, V.sub(1))]


def _left_edge_shear(fm: FEMesh, t_y: float) -> ufl.core.expr.Expr:
    """Parabolic shear traction on the left edge that balances the vertical load ``t_y * H``.

    ``tau(y) = -6 t_y (y/H)(1 - y/H)`` integrates to ``-t_y * H`` and vanishes at the
    corners, so the pin reaction is zero (see module docstring).
    """
    eta = ufl.SpatialCoordinate(fm.domain)[1] / fm.geometry.height
    return ufl.as_vector((0.0, -6.0 * t_y * eta * (1.0 - eta)))


@dataclass
class VariationalProblem:
    """Displacement space, bilinear/linear forms (UFL) and Dirichlet conditions."""

    V: fem.FunctionSpace
    a: ufl.Form
    L: ufl.Form
    bcs: list[fem.DirichletBC]


def variational_problem(
    fm: FEMesh,
    traction: tuple[float, float],
    mat: Material,
    degree: int = 2,
    pin_point: tuple[float, float] = (0.0, 0.0),
) -> VariationalProblem:
    """The plane-stress problem of the module docstring (shared by solve and assembly)."""
    V = fem.functionspace(fm.domain, ("Lagrange", degree, (2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    ds = ufl.Measure("ds", domain=fm.domain, subdomain_data=fm.facet_tags)
    t = fem.Constant(fm.domain, np.asarray(traction, dtype=np.float64))
    a = ufl.inner(_sigma(u, mat), _epsilon(v)) * ufl.dx
    t_left = _left_edge_shear(fm, traction[1])
    L = ufl.dot(t, v) * ds(RIGHT) + ufl.dot(t_left, v) * ds(LEFT)
    return VariationalProblem(V, a, L, _boundary_conditions(V, fm, pin_point))


def solve_displacement(
    fm: FEMesh,
    traction: tuple[float, float],
    mat: Material,
    degree: int = 2,
    pin_point: tuple[float, float] = (0.0, 0.0),
) -> fem.Function:
    """Solve the plane-stress problem and return the P2 displacement."""
    vp = variational_problem(fm, traction, mat, degree, pin_point)
    problem = LinearProblem(
        vp.a,
        vp.L,
        bcs=vp.bcs,
        petsc_options_prefix="elasticity_",
        petsc_options=_LU_OPTIONS,
    )
    return problem.solve()


def project_stress(u: fem.Function, mat: Material) -> fem.Function:
    """Global L2 projection of ``(sxx, syy, sxy)`` onto continuous ``[P_k]^3``."""
    domain = u.function_space.mesh
    degree = u.function_space.element.basix_element.degree
    S = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    s, q = ufl.TrialFunction(S), ufl.TestFunction(S)
    sig = _sigma(u, mat)
    voigt = ufl.as_vector([sig[0, 0], sig[1, 1], sig[0, 1]])
    problem = LinearProblem(
        ufl.inner(s, q) * ufl.dx,
        ufl.inner(voigt, q) * ufl.dx,
        petsc_options_prefix="projection_",
        petsc_options=_LU_OPTIONS,
    )
    return problem.solve()


def von_mises_plane_stress(stress: np.ndarray) -> np.ndarray:
    """Plane-stress von Mises from ``(..., 3)`` arrays of ``(sxx, syy, sxy)``."""
    sxx, syy, sxy = stress[..., 0], stress[..., 1], stress[..., 2]
    return np.sqrt(np.maximum(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, 0.0))


def solve(
    fm: FEMesh,
    traction: tuple[float, float],
    mat: Material,
    degree: int = 2,
    pin_point: tuple[float, float] = (0.0, 0.0),
) -> FESolution:
    """Solve, project the stresses and return nodal arrays on the P2 node set."""
    t0 = time.perf_counter()
    u = solve_displacement(fm, traction, mat, degree, pin_point)
    s = project_stress(u, mat)
    solve_time = time.perf_counter() - t0

    V, S = u.function_space, s.function_space
    nodes = V.tabulate_dof_coordinates()[:, :2].copy()
    if not np.allclose(S.tabulate_dof_coordinates()[:, :2], nodes):
        raise RuntimeError("Displacement and stress spaces have different node orderings")
    stress = s.x.array.reshape(-1, 3).copy()
    return FESolution(
        nodes=nodes,
        cells=V.dofmap.list.astype(np.int64),
        displacement=u.x.array.reshape(-1, 2).copy(),
        stress=stress,
        von_mises=von_mises_plane_stress(stress),
        solve_time_s=solve_time,
    )


# --------------------------------------------------------------------------------------
# Boundary and hole node sets
# --------------------------------------------------------------------------------------
@dataclass
class BoundaryData:
    """Boundary and hole node sets with types, normals and tangents (contract §1)."""

    node_ids: np.ndarray  # (Nb,)
    types: np.ndarray  # (Nb,)
    normals: np.ndarray  # (Nb, 2) outward of the solid
    hole_node_ids: np.ndarray  # (Nh,) counter-clockwise per hole
    hole_index: np.ndarray  # (Nh,)
    hole_normals: np.ndarray  # (Nh, 2) out of the solid = into the hole
    hole_tangents: np.ndarray  # (Nh, 2) counter-clockwise unit tangents


#: Outer edges in order of decreasing priority for shared corner nodes:
#: a corner on the left edge is "clamped", a corner on the right edge is "loaded".
_OUTER_EDGES: tuple[tuple[int, int, tuple[float, float]], ...] = (
    (LEFT, CLAMPED, (-1.0, 0.0)),
    (RIGHT, LOADED, (1.0, 0.0)),
    (BOTTOM, FREE_OUTER, (0.0, -1.0)),
    (TOP, FREE_OUTER, (0.0, 1.0)),
)


def _marker_dofs(fm: FEMesh, degree: int, nodes: np.ndarray) -> dict[int, np.ndarray]:
    """Node indices (scalar P_k dofs) on the closure of the facets of each marker."""
    V = fem.functionspace(fm.domain, ("Lagrange", degree))
    if not np.allclose(V.tabulate_dof_coordinates()[:, :2], nodes):
        raise RuntimeError("Scalar and vector spaces have different node orderings")
    return {
        int(m): fem.locate_dofs_topological(V, 1, fm.facet_tags.find(m)).astype(np.int64)
        for m in np.unique(fm.facet_tags.values)
    }


def extract_boundary(fm: FEMesh, nodes: np.ndarray, degree: int = 2) -> BoundaryData:
    """Classify boundary nodes and compute normals, hole ordering and tangents.

    Corner nodes shared by two outer edges get the type and normal of the edge with
    the higher priority (left/clamped > right/loaded > top/bottom traction-free).
    """
    dofs = _marker_dofs(fm, degree, nodes)
    ids: list[np.ndarray] = []
    types: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    seen: set[int] = set()
    for marker, btype, normal in _OUTER_EDGES:
        new = np.array([d for d in dofs[marker] if d not in seen], dtype=np.int64)
        seen.update(new.tolist())
        ids.append(new)
        types.append(np.full(new.size, btype, dtype=np.int64))
        normals.append(np.tile(normal, (new.size, 1)))

    h_ids, h_idx, h_nrm = [], [], []
    for i, hole in enumerate(fm.geometry.holes):
        d = dofs[HOLE_MARKER_OFFSET + i]
        d = d[np.argsort(hole.parametric_angle(nodes[d]), kind="stable")]
        h_ids.append(d)
        h_idx.append(np.full(d.size, i, dtype=np.int64))
        h_nrm.append(hole.outward_normals(nodes[d]))
    hole_ids = np.concatenate(h_ids) if h_ids else np.zeros(0, dtype=np.int64)
    hole_normals = np.concatenate(h_nrm) if h_nrm else np.zeros((0, 2))
    # n points into the hole, m = -n out of it; the CCW tangent of the hole is rot90(m).
    hole_tangents = np.stack([hole_normals[:, 1], -hole_normals[:, 0]], axis=1)

    return BoundaryData(
        node_ids=np.concatenate([*ids, hole_ids]),
        types=np.concatenate([*types, np.full(hole_ids.size, FREE_HOLE, dtype=np.int64)]),
        normals=np.concatenate([*normals, hole_normals]),
        hole_node_ids=hole_ids,
        hole_index=np.concatenate(h_idx) if h_idx else np.zeros(0, dtype=np.int64),
        hole_normals=hole_normals,
        hole_tangents=hole_tangents,
    )


def hoop_stress(stress: np.ndarray, tangents: np.ndarray) -> np.ndarray:
    """``sigma_tt = t . sigma . t`` for Voigt stresses ``(n, 3)`` and unit tangents ``(n, 2)``."""
    tx, ty = tangents[:, 0], tangents[:, 1]
    return stress[:, 0] * tx**2 + stress[:, 1] * ty**2 + 2.0 * stress[:, 2] * tx * ty


def mean_edge_length(nodes: np.ndarray, cells_linear: np.ndarray) -> float:
    """Mean length of the unique straight vertex-to-vertex edges of the mesh."""
    pairs = [cells_linear[:, [0, 1]], cells_linear[:, [1, 2]], cells_linear[:, [0, 2]]]
    edges = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
    return float(np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1).mean())
