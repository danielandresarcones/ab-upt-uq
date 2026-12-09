"""HDF5 sample schema (contract §1) and consistency of the stored boundary data."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from elasticity_abupt.generate import draw_sample, generate, load_config
from elasticity_abupt.solver import CLAMPED, FREE_HOLE, FREE_OUTER, LOADED, von_mises_plane_stress

pytestmark = pytest.mark.fem

ROOT = Path(__file__).parents[1]
CFG = load_config([ROOT / "config" / "config.yaml", ROOT / "config" / "smoke.yaml"])

ATTRS = [
    "family", "sample_id", "seed", "n_nodes", "n_cells", "element_degree", "youngs_modulus",
    "poisson_ratio", "h_global", "h_hole", "mesh_size", "solve_time_s",
]  # fmt: skip
PARAM_KEYS = {
    "A": {"centers", "radii"},
    "B": {"centers", "radii"},
    "C": {"center", "semi_major", "semi_minor", "angle_deg"},
}


@pytest.fixture(scope="module", params=["A", "B", "C"])
def sample(request, tmp_path_factory) -> tuple[str, h5py.File]:
    family = request.param
    path = tmp_path_factory.mktemp("raw") / f"{family}0001.h5"
    generate(CFG, family, 1, path)
    with h5py.File(path, "r") as f:
        yield family, f


def test_attributes_and_shapes(sample) -> None:
    family, f = sample
    for key in ATTRS:
        assert key in f.attrs, key
    assert f.attrs["family"] == family and f.attrs["sample_id"] == f"{family}0001"
    n, m = int(f.attrs["n_nodes"]), int(f.attrs["n_cells"])
    nb, nh = f["boundary/node_ids"].shape[0], f["hole/node_ids"].shape[0]
    expected = {
        "mesh/nodes": (n, 2),
        "mesh/cells": (m, 6),
        "mesh/cells_linear": (m, 3),
        "boundary/node_ids": (nb,),
        "boundary/type": (nb,),
        "boundary/normals": (nb, 2),
        "hole/node_ids": (nh,),
        "hole/hole_index": (nh,),
        "hole/normals": (nh, 2),
        "hole/tangents": (nh, 2),
        "load/traction": (2,),
        "fields/displacement": (n, 2),
        "fields/stress": (n, 3),
        "fields/von_mises": (n,),
        "hole_fields/hoop_stress": (nh,),
        "hole_fields/von_mises": (nh,),
    }
    for key, shape in expected.items():
        assert f[key].shape == shape, key
        kind = np.dtype(f[key].dtype).kind
        assert f[key].dtype == (np.int64 if kind in "iu" else np.float64), key
    assert set(f["geometry/params"].attrs.keys()) == PARAM_KEYS[family]
    assert f.attrs["element_degree"] == 2 and f.attrs["mesh_size"] > 0


def test_mesh_consistency(sample) -> None:
    _, f = sample
    nodes, cells = f["mesh/nodes"][()], f["mesh/cells"][()]
    np.testing.assert_array_equal(f["mesh/cells_linear"][()], cells[:, :3])
    assert cells.min() == 0 and cells.max() == nodes.shape[0] - 1
    # basix P2 layout: dofs 3, 4, 5 are on edges (v1 v2), (v0 v2), (v0 v1)
    v = nodes[cells[:, :3]]
    for k, (i, j) in zip(range(3, 6), [(1, 2), (0, 2), (0, 1)], strict=True):
        mid = 0.5 * (v[:, i] + v[:, j])
        # curved edges on the holes move the midpoint slightly off the chord
        assert np.abs(nodes[cells[:, k]] - mid).max() < 0.01


def test_boundary_types_and_normals(sample) -> None:
    family, f = sample
    nodes = f["mesh/nodes"][()]
    ids, types, normals = (f[f"boundary/{k}"][()] for k in ("node_ids", "type", "normals"))
    assert len(np.unique(ids)) == ids.size
    xy = nodes[ids]
    np.testing.assert_allclose(xy[types == CLAMPED, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(xy[types == LOADED, 0], 2.0, atol=1e-12)
    free = xy[types == FREE_OUTER]
    assert np.all(np.isclose(free[:, 1], 0.0) | np.isclose(free[:, 1], 1.0))
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    np.testing.assert_array_equal(ids[types == FREE_HOLE], f["hole/node_ids"][()])
    n_holes = {"A": 1, "B": 2, "C": 1}[family]
    assert set(np.unique(f["hole/hole_index"][()])) == set(range(n_holes))


def test_hole_ordering_normals_tangents(sample) -> None:
    _, f = sample
    nodes = f["mesh/nodes"][()]
    hid, hidx = f["hole/node_ids"][()], f["hole/hole_index"][()]
    n, t = f["hole/normals"][()], f["hole/tangents"][()]
    np.testing.assert_allclose(np.einsum("ij,ij->i", n, t), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0)
    for i in np.unique(hidx):
        p = nodes[hid[hidx == i]]
        centre = p.mean(axis=0)
        # normals point out of the solid, i.e. towards the hole centre
        assert np.all(np.einsum("ij,ij->i", n[hidx == i], centre - p) > 0)
        # counter-clockwise ordering: monotonically increasing polar angle (unwrapped)
        ang = np.unwrap(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))
        assert np.all(np.diff(ang) > 0)
        # shoelace area of the ordered polygon is positive for CCW
        x, y = p[:, 0], p[:, 1]
        assert 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0


def test_fields_consistency(sample) -> None:
    family, f = sample
    stress = f["fields/stress"][()]
    np.testing.assert_allclose(f["fields/von_mises"][()], von_mises_plane_stress(stress))
    hid, t = f["hole/node_ids"][()], f["hole/tangents"][()]
    s = stress[hid]
    hoop = np.einsum("ni,nij,nj->n", t, np.stack(
        [np.stack([s[:, 0], s[:, 2]], 1), np.stack([s[:, 2], s[:, 1]], 1)], 1), t)  # fmt: skip
    np.testing.assert_allclose(f["hole_fields/hoop_stress"][()], hoop)
    np.testing.assert_allclose(f["hole_fields/von_mises"][()], f["fields/von_mises"][()][hid])
    # traction-free hole: |sigma_tt| dominates; it approximates von Mises there
    assert np.abs(hoop).max() == pytest.approx(f["hole_fields/von_mises"][()].max(), rel=0.1)
    # stored load and pin condition
    spec = draw_sample(CFG, family, 1)
    np.testing.assert_allclose(f["load/traction"][()], spec.traction)
    nodes, u = f["mesh/nodes"][()], f["fields/displacement"][()]
    np.testing.assert_allclose(u[np.isclose(nodes[:, 0], 0.0), 0], 0.0, atol=1e-12)
    pin = np.flatnonzero(np.linalg.norm(nodes, axis=1) < 1e-12)
    assert pin.size == 1 and abs(u[pin[0], 1]) < 1e-12


def test_data_summary(tmp_path) -> None:
    from elasticity_abupt.data_summary import summarise

    paths = [tmp_path / f"A000{i}.h5" for i in range(2)]
    for i, p in enumerate(paths):
        generate(CFG, "A", i, p)
    s = summarise([str(p) for p in paths], tmp_path / "summary.json")
    fam = s["families"]["A"]
    assert fam["n_samples"] == 2 and fam["n_nodes"]["min"] > 0
    assert 0.0 <= fam["frac_global_max_at_pin"] <= 1.0


def test_generation_is_reproducible(tmp_path) -> None:
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    generate(CFG, "C", 2, a)
    generate(CFG, "C", 2, b)
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        for key in ("mesh/nodes", "mesh/cells", "fields/displacement", "fields/stress"):
            np.testing.assert_array_equal(fa[key][()], fb[key][()])
