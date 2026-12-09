"""Geometry families, constrained random sampling and gmsh meshing.

The domain is the rectangular plate ``[0, W] x [0, H]`` (``W = 2``, ``H = 1`` in the
project setup) with one or more holes cut out:

* family ``A``: one circular hole (in distribution),
* family ``B``: two circular holes (in distribution),
* family ``C``: one elliptical hole with random aspect ratio and orientation
  (out of distribution; never used for training or model selection).

Hole parameters are drawn by rejection sampling with a per-sample random generator.
Every accepted geometry satisfies

* ``min_ligament``: the distance from every hole to the outer boundary, and
* ``min_clearance``: the distance between any two holes.

Distances are computed exactly for circles. For ellipses the distance to the straight
plate edges is exact (axis-aligned extent of a rotated ellipse) and the hole-to-hole
distance is evaluated on densely sampled boundary points (only needed if an ellipse is
ever combined with another hole).

Meshing uses the gmsh OpenCASCADE kernel (boolean cut of the holes from the plate)
with second-order (6-node, curved) triangles, so that the P2 nodes on hole boundaries
lie exactly on the curved hole. The element size is ``h_hole`` on the hole boundaries
and grows linearly to ``h_global`` over the distance ``size_transition``.

Physical groups (curve tags, see :data:`BOUNDARY_MARKERS`): left edge, right edge,
top and bottom edges, and one group per hole (``HOLE_MARKER_OFFSET + hole_index``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import gmsh
import numpy as np

#: Facet markers of the outer boundary (gmsh physical curve tags).
LEFT, RIGHT, BOTTOM, TOP = 1, 2, 3, 4
BOUNDARY_MARKERS: dict[str, int] = {"left": LEFT, "right": RIGHT, "bottom": BOTTOM, "top": TOP}
#: Hole ``i`` is tagged ``HOLE_MARKER_OFFSET + i``.
HOLE_MARKER_OFFSET = 10
#: Physical tag of the 2D solid.
DOMAIN_MARKER = 1

FAMILIES: tuple[str, ...] = ("A", "B", "C")


# --------------------------------------------------------------------------------------
# Hole primitives
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ellipse:
    """An elliptical hole (a circle is the special case ``a == b``).

    Attributes:
        cx, cy: centre coordinates.
        a: semi-axis along the local x' axis (semi-major for ellipses).
        b: semi-axis along the local y' axis.
        angle: rotation of the local x' axis w.r.t. the global x axis [rad].
    """

    cx: float
    cy: float
    a: float
    b: float
    angle: float = 0.0

    @property
    def is_circle(self) -> bool:
        """Whether the hole is a circle."""
        return math.isclose(self.a, self.b)

    @property
    def center(self) -> np.ndarray:
        """Centre as a ``(2,)`` array."""
        return np.array([self.cx, self.cy])

    def half_extents(self) -> tuple[float, float]:
        """Exact half-widths of the axis-aligned bounding box of the rotated ellipse."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        hx = math.sqrt((self.a * c) ** 2 + (self.b * s) ** 2)
        hy = math.sqrt((self.a * s) ** 2 + (self.b * c) ** 2)
        return hx, hy

    def to_local(self, xy: np.ndarray) -> np.ndarray:
        """Map global points ``(n, 2)`` to the hole's local (unrotated, centred) frame."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        d = np.asarray(xy, dtype=float) - self.center
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)

    def boundary_points(self, n: int = 720) -> np.ndarray:
        """Return ``n`` points on the hole boundary, counter-clockwise, shape ``(n, 2)``."""
        phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        c, s = math.cos(self.angle), math.sin(self.angle)
        xl, yl = self.a * np.cos(phi), self.b * np.sin(phi)
        return np.stack([self.cx + c * xl - s * yl, self.cy + s * xl + c * yl], axis=1)

    def outward_normals(self, xy: np.ndarray) -> np.ndarray:
        """Unit normals pointing *out of the solid*, i.e. into the hole, at points ``xy``.

        Uses the gradient of the implicit function ``(x'/a)^2 + (y'/b)^2``, which is exact
        for points on the ellipse and a smooth extension elsewhere.
        """
        loc = self.to_local(xy)
        g_loc = np.stack([loc[:, 0] / self.a**2, loc[:, 1] / self.b**2], axis=1)
        c, s = math.cos(self.angle), math.sin(self.angle)
        g = np.stack([c * g_loc[:, 0] - s * g_loc[:, 1], s * g_loc[:, 0] + c * g_loc[:, 1]], 1)
        return -g / np.linalg.norm(g, axis=1, keepdims=True)

    def parametric_angle(self, xy: np.ndarray) -> np.ndarray:
        """Parametric angle in ``[0, 2 pi)``; increasing angle = counter-clockwise."""
        loc = self.to_local(xy)
        return np.mod(np.arctan2(loc[:, 1] / self.b, loc[:, 0] / self.a), 2.0 * np.pi)


@dataclass(frozen=True)
class PlateGeometry:
    """A rectangular plate ``[0, width] x [0, height]`` with holes."""

    width: float
    height: float
    holes: tuple[Ellipse, ...]
    family: str = ""

    def params(self) -> dict[str, Any]:
        """Family-specific parameters, as stored under ``geometry/params`` (contract §1)."""
        if self.family == "C":
            (h,) = self.holes
            return {
                "center": np.array([h.cx, h.cy]),
                "semi_major": h.a,
                "semi_minor": h.b,
                "angle_deg": math.degrees(h.angle),
            }
        return {
            "centers": np.array([[h.cx, h.cy] for h in self.holes]).reshape(-1, 2),
            "radii": np.array([h.a for h in self.holes]),
        }


# --------------------------------------------------------------------------------------
# Distances and constraints
# --------------------------------------------------------------------------------------
def distance_to_outer_boundary(hole: Ellipse, width: float, height: float) -> float:
    """Minimum distance from a hole to the plate edges (negative if it crosses an edge)."""
    hx, hy = hole.half_extents()
    return min(hole.cx - hx, width - hole.cx - hx, hole.cy - hy, height - hole.cy - hy)


def distance_between_holes(h1: Ellipse, h2: Ellipse, n: int = 1440) -> float:
    """Minimum distance between two holes (negative if they overlap).

    Exact for two circles; otherwise evaluated on ``n`` boundary points of each hole
    (an overlap is detected by testing boundary points for containment).
    """
    if h1.is_circle and h2.is_circle:
        return float(np.linalg.norm(h1.center - h2.center) - h1.a - h2.a)
    p1, p2 = h1.boundary_points(n), h2.boundary_points(n)
    if _inside(h2, p1).any() or _inside(h1, p2).any():
        return -1.0
    diff = p1[:, None, :] - p2[None, :, :]
    return float(np.sqrt((diff**2).sum(-1)).min())


def _inside(hole: Ellipse, xy: np.ndarray) -> np.ndarray:
    """Boolean mask of points strictly inside ``hole``."""
    loc = hole.to_local(xy)
    return (loc[:, 0] / hole.a) ** 2 + (loc[:, 1] / hole.b) ** 2 < 1.0


def satisfies_constraints(
    holes: Sequence[Ellipse],
    width: float,
    height: float,
    min_ligament: float,
    min_clearance: float,
) -> bool:
    """Check the ligament (hole-edge) and clearance (hole-hole) constraints."""
    if any(distance_to_outer_boundary(h, width, height) < min_ligament for h in holes):
        return False
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            if distance_between_holes(holes[i], holes[j]) < min_clearance:
                return False
    return True


# --------------------------------------------------------------------------------------
# Random sampling per family
# --------------------------------------------------------------------------------------
def _uniform(rng: np.random.Generator, bounds: Sequence[float]) -> float:
    """Draw from ``U(bounds[0], bounds[1])``."""
    return float(rng.uniform(bounds[0], bounds[1]))


def _random_center(rng: np.random.Generator, width: float, height: float) -> tuple[float, float]:
    """Uniform random point in the plate."""
    return float(rng.uniform(0.0, width)), float(rng.uniform(0.0, height))


def _draw_family_a(rng: np.random.Generator, cfg: dict, width: float, height: float):
    """One circular hole."""
    r = _uniform(rng, cfg["family_A"]["radius"])
    return (Ellipse(*_random_center(rng, width, height), r, r),)


def _draw_family_b(rng: np.random.Generator, cfg: dict, width: float, height: float):
    """Two circular holes."""
    holes = []
    for _ in range(2):
        r = _uniform(rng, cfg["family_B"]["radius"])
        holes.append(Ellipse(*_random_center(rng, width, height), r, r))
    return tuple(holes)


def _draw_family_c(rng: np.random.Generator, cfg: dict, width: float, height: float):
    """One elliptical hole with random aspect ratio and orientation."""
    c = cfg["family_C"]
    a = _uniform(rng, c["semi_major"])
    b = a / _uniform(rng, c["aspect_ratio"])
    angle = math.radians(_uniform(rng, c["angle_deg"]))
    return (Ellipse(*_random_center(rng, width, height), a, b, angle),)


_DRAWERS: dict[str, Callable[..., tuple[Ellipse, ...]]] = {
    "A": _draw_family_a,
    "B": _draw_family_b,
    "C": _draw_family_c,
}


def sample_geometry(
    family: str,
    rng: np.random.Generator,
    geometry_cfg: dict,
    width: float,
    height: float,
    max_tries: int = 100_000,
) -> PlateGeometry:
    """Draw a random plate geometry of ``family`` by rejection sampling.

    Args:
        family: ``"A"``, ``"B"`` or ``"C"``.
        rng: per-sample random generator (consumed deterministically).
        geometry_cfg: the ``geometry`` section of the config.
        width, height: plate dimensions.
        max_tries: safety bound on the number of rejection steps.

    Raises:
        RuntimeError: if no admissible geometry is found within ``max_tries``.
    """
    draw = _DRAWERS[family]
    for _ in range(max_tries):
        holes = draw(rng, geometry_cfg, width, height)
        if satisfies_constraints(
            holes, width, height, geometry_cfg["min_ligament"], geometry_cfg["min_clearance"]
        ):
            return PlateGeometry(width, height, holes, family)
    raise RuntimeError(f"No admissible geometry for family {family} in {max_tries} tries")


def sample_seed(master_seed: int, family: str, index: int) -> int:
    """Deterministic per-sample seed from the master seed, the family and the index."""
    ss = np.random.SeedSequence(entropy=master_seed, spawn_key=(FAMILIES.index(family), index))
    return int(ss.generate_state(1, dtype=np.uint32)[0])


# --------------------------------------------------------------------------------------
# gmsh model construction
# --------------------------------------------------------------------------------------
def _add_hole(hole: Ellipse) -> int:
    """Add a (possibly rotated) disk to the OCC model and return its surface tag."""
    x_axis = [math.cos(hole.angle), math.sin(hole.angle), 0.0]
    return gmsh.model.occ.addDisk(
        hole.cx, hole.cy, 0.0, hole.a, hole.b, zAxis=[0, 0, 1], xAxis=x_axis
    )


def _classify_curve(tag: int, geom: PlateGeometry, tol: float) -> int:
    """Return the physical marker of a boundary curve of the cut plate."""
    xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, tag)
    if xmax < tol:
        return LEFT
    if xmin > geom.width - tol:
        return RIGHT
    if ymax < tol:
        return BOTTOM
    if ymin > geom.height - tol:
        return TOP
    centre = np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0])
    dists = [np.linalg.norm(centre - h.center) for h in geom.holes]
    return HOLE_MARKER_OFFSET + int(np.argmin(dists))


def _marker_name(marker: int) -> str:
    """Human-readable name of a facet marker."""
    names = {v: k for k, v in BOUNDARY_MARKERS.items()}
    return names.get(marker, f"hole{marker - HOLE_MARKER_OFFSET}")


def _set_size_field(hole_curves: list[int], h_hole: float, h_global: float, transition: float):
    """Refine linearly from ``h_hole`` on the hole curves to ``h_global`` far away."""
    if not hole_curves:
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_global)
        return
    dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist, "CurvesList", hole_curves)
    gmsh.model.mesh.field.setNumber(dist, "Sampling", 400)
    thr = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(thr, "InField", dist)
    gmsh.model.mesh.field.setNumber(thr, "SizeMin", h_hole)
    gmsh.model.mesh.field.setNumber(thr, "SizeMax", h_global)
    gmsh.model.mesh.field.setNumber(thr, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(thr, "DistMax", transition)
    gmsh.model.mesh.field.setAsBackgroundMesh(thr)
    for opt in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber(f"Mesh.{opt}", 0)


def build_gmsh_model(
    geom: PlateGeometry,
    h_global: float,
    h_hole: float,
    size_transition: float = 0.3,
    order: int = 2,
) -> None:
    """Create and mesh the plate in the *current* gmsh model.

    gmsh must be initialised by the caller (see :func:`gmsh_session`).
    """
    gmsh.model.add("plate")
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    occ = gmsh.model.occ
    plate = occ.addRectangle(0.0, 0.0, 0.0, geom.width, geom.height)
    if geom.holes:
        tools = [(2, _add_hole(h)) for h in geom.holes]
        out, _ = occ.cut([(2, plate)], tools)
        surfaces = [t for d, t in out if d == 2]
    else:
        surfaces = [plate]
    occ.synchronize()
    if len(surfaces) != 1:
        raise RuntimeError(f"Expected one surface after the boolean cut, got {surfaces}")

    curves = [abs(t) for _, t in gmsh.model.getBoundary([(2, surfaces[0])], oriented=False)]
    tol = 1e-6 * max(geom.width, geom.height)
    groups: dict[int, list[int]] = {}
    for c in curves:
        groups.setdefault(_classify_curve(c, geom, tol), []).append(c)
    gmsh.model.addPhysicalGroup(2, surfaces, DOMAIN_MARKER, name="solid")
    for marker, tags in sorted(groups.items()):
        gmsh.model.addPhysicalGroup(1, tags, marker, name=_marker_name(marker))

    hole_curves = [c for m, tags in groups.items() if m >= HOLE_MARKER_OFFSET for c in tags]
    _set_size_field(hole_curves, h_hole, h_global, size_transition)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(order)


@contextmanager
def gmsh_session() -> Iterator[None]:
    """Initialise gmsh for the duration of the ``with`` block and finalise it afterwards."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        yield
    finally:
        gmsh.finalize()
