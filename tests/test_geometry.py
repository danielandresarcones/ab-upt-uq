"""Tests for geometry sampling, constraints and meshing."""

from __future__ import annotations

import math
from pathlib import Path

import gmsh
import numpy as np
import pytest
import yaml

from elasticity_abupt.geometry import (
    BOUNDARY_MARKERS,
    HOLE_MARKER_OFFSET,
    Ellipse,
    PlateGeometry,
    build_gmsh_model,
    distance_between_holes,
    distance_to_outer_boundary,
    gmsh_session,
    sample_geometry,
    sample_seed,
)

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "config" / "config.yaml").read_text())
GEOM = CONFIG["geometry"]
W, H = CONFIG["physics"]["plate_width"], CONFIG["physics"]["plate_height"]


def _brute_force_edge_distance(hole: Ellipse) -> float:
    """Distance hole <-> plate edges from densely sampled boundary points."""
    p = hole.boundary_points(20_000)
    return float(min(p[:, 0].min(), (W - p[:, 0]).min(), p[:, 1].min(), (H - p[:, 1]).min()))


def _draw(family: str, index: int) -> PlateGeometry:
    rng = np.random.default_rng(sample_seed(CONFIG["seed"], family, index))
    return sample_geometry(family, rng, GEOM, W, H)


@pytest.mark.parametrize("family", ["A", "B", "C"])
def test_constraints_hold_over_many_draws(family: str) -> None:
    n_holes = {"A": 1, "B": 2, "C": 1}[family]
    for i in range(300):
        g = _draw(family, i)
        assert len(g.holes) == n_holes
        for h in g.holes:
            # independent brute-force check (tiny slack for the discrete sampling)
            assert _brute_force_edge_distance(h) >= GEOM["min_ligament"] - 1e-9
        if n_holes == 2:
            h1, h2 = g.holes
            assert np.linalg.norm(h1.center - h2.center) - h1.a - h2.a >= GEOM["min_clearance"]


@pytest.mark.parametrize("family", ["A", "B", "C"])
def test_parameter_ranges(family: str) -> None:
    for i in range(100):
        g = _draw(family, i)
        for h in g.holes:
            if family == "C":
                c = GEOM["family_C"]
                assert c["semi_major"][0] <= h.a <= c["semi_major"][1]
                assert c["aspect_ratio"][0] <= h.a / h.b <= c["aspect_ratio"][1]
                assert 0.0 <= math.degrees(h.angle) <= 180.0
            else:
                lo, hi = GEOM[f"family_{family}"]["radius"]
                assert h.is_circle and lo <= h.a <= hi


def test_sampling_is_deterministic_and_seeds_differ() -> None:
    assert _draw("C", 3) == _draw("C", 3)
    seeds = {sample_seed(CONFIG["seed"], f, i) for f in "ABC" for i in range(250)}
    assert len(seeds) == 750
    assert sample_seed(1, "A", 0) != sample_seed(2, "A", 0)


def test_ellipse_edge_distance_is_exact() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(0.1, 0.3)
        h = Ellipse(
            rng.uniform(0.4, 1.6), rng.uniform(0.35, 0.65), a, a / 2.5, rng.uniform(0, np.pi)
        )
        assert distance_to_outer_boundary(h, W, H) == pytest.approx(
            _brute_force_edge_distance(h), abs=1e-6
        )


def test_hole_distance_detects_overlap_and_matches_circles() -> None:
    c1, c2 = Ellipse(0.5, 0.5, 0.1, 0.1), Ellipse(0.8, 0.5, 0.1, 0.1)
    assert distance_between_holes(c1, c2) == pytest.approx(0.1)
    e1 = Ellipse(0.5, 0.5, 0.2, 0.05, 0.0)
    e2 = Ellipse(0.65, 0.5, 0.2, 0.05, math.pi / 2)  # crosses e1
    assert distance_between_holes(e1, e2) < 0
    # ellipse vs circle: sampled distance close to the true gap along the x axis
    e3, c3 = Ellipse(0.5, 0.5, 0.2, 0.05, 0.0), Ellipse(0.9, 0.5, 0.1, 0.1)
    assert distance_between_holes(e3, c3) == pytest.approx(0.1, abs=1e-3)


def test_ellipse_normals_point_into_hole_and_are_unit() -> None:
    h = Ellipse(1.0, 0.5, 0.2, 0.08, 0.7)
    p = h.boundary_points(64)
    n = h.outward_normals(p)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.all(np.einsum("ij,ij->i", n, h.center - p) > 0)
    ang = h.parametric_angle(p)
    assert np.all(np.diff(ang[1:]) > 0)  # boundary_points are counter-clockwise


@pytest.mark.fem
@pytest.mark.parametrize("family", ["A", "B", "C"])
def test_mesh_has_physical_groups_and_curved_hole_nodes(family: str) -> None:
    g = _draw(family, 0)
    with gmsh_session():
        build_gmsh_model(g, h_global=0.1, h_hole=0.03)
        groups = {tag for dim, tag in gmsh.model.getPhysicalGroups(1)}
        expected = set(BOUNDARY_MARKERS.values()) | {
            HOLE_MARKER_OFFSET + i for i in range(len(g.holes))
        }
        assert groups == expected
        for i, hole in enumerate(g.holes):
            _, coords = gmsh.model.mesh.getNodesForPhysicalGroup(1, HOLE_MARKER_OFFSET + i)
            xy = coords.reshape(-1, 3)[:, :2]
            loc = hole.to_local(xy)
            level = (loc[:, 0] / hole.a) ** 2 + (loc[:, 1] / hole.b) ** 2
            # all nodes, including second-order midpoints, lie on the exact curve
            np.testing.assert_allclose(level, 1.0, atol=1e-6)
