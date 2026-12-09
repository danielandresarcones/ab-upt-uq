"""Synthetic raw FE samples written exactly in the layout of `docs/contracts.md` §1.

The surrogate stage is developed in parallel with the FE pipeline, so its tests run on
fake samples: a P2 triangulation of a 2 x 1 plate with one circular hole (scipy Delaunay
on a jittered grid), with smooth, plausible but *not* physically exact fields
(Kirsch-like stress concentration around the hole). Only shapes, dtypes, ordering
conventions and value ranges matter for these tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import Delaunay

PLATE_W, PLATE_H = 2.0, 1.0
TOL = 1e-9


def _vertices(rng: np.random.Generator, center: np.ndarray, radius: float, h: float) -> np.ndarray:
    """Jittered interior grid + exact boundary points of the plate and the hole."""
    xs = np.arange(0.0, PLATE_W + TOL, h)
    ys = np.arange(0.0, PLATE_H + TOL, h)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    interior = (pts[:, 0] > TOL) & (pts[:, 0] < PLATE_W - TOL)
    interior &= (pts[:, 1] > TOL) & (pts[:, 1] < PLATE_H - TOL)
    pts[interior] += rng.uniform(-0.2 * h, 0.2 * h, size=(interior.sum(), 2))
    keep = np.linalg.norm(pts - center, axis=1) > radius + 0.5 * h
    n_hole = max(16, int(np.ceil(2 * np.pi * radius / (0.5 * h))))
    theta = np.linspace(0.0, 2 * np.pi, n_hole, endpoint=False)
    hole = center + radius * np.column_stack([np.cos(theta), np.sin(theta)])
    return np.vstack([pts[keep], hole])


def _p2_mesh(
    verts: np.ndarray, center: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Delaunay triangulation minus the hole, promoted to P2 (edge midpoints appended)."""
    tri = Delaunay(verts).simplices
    centroids = verts[tri].mean(axis=1)
    tri = tri[np.linalg.norm(centroids - center, axis=1) > radius]
    # counter-clockwise orientation
    a, b, c = (verts[tri[:, i]] for i in range(3))
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri[cross < 0] = tri[cross < 0][:, [0, 2, 1]]
    edge_ids: dict[tuple[int, int], int] = {}
    mids: list[np.ndarray] = []
    cells = np.empty((len(tri), 6), dtype=np.int64)
    for k, (i, j, m) in enumerate(tri):
        cells[k, :3] = (i, j, m)
        for slot, (p, q) in enumerate(((j, m), (m, i), (i, j))):
            key = (min(p, q), max(p, q))
            if key not in edge_ids:
                edge_ids[key] = len(verts) + len(mids)
                mids.append(0.5 * (verts[p] + verts[q]))
            cells[k, 3 + slot] = edge_ids[key]
    # Midpoints of hole edges are pulled onto the circle (curved P2 boundary).
    mids_arr = np.asarray(mids)
    d = mids_arr - center
    r = np.linalg.norm(d, axis=1)
    on_hole = r < radius + 1e-3 * radius + 0.05 * radius
    mids_arr[on_hole] = center + radius * d[on_hole] / r[on_hole, None]
    nodes = np.vstack([verts, mids_arr])
    used = np.unique(cells)
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[cells], remap[cells[:, :3]]


def _fields(
    nodes: np.ndarray, center: np.ndarray, radius: float, traction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Kirsch-like stress concentration + linear displacement (plausible, not exact)."""
    d = nodes - center
    r2 = np.maximum((d**2).sum(axis=1), radius**2)
    th = np.arctan2(d[:, 1], d[:, 0])
    a2 = radius**2 / r2
    s0 = traction[0]
    sxx = s0 * (1 - a2 * (1.5 * np.cos(2 * th) + np.cos(4 * th)) + 1.5 * a2**2 * np.cos(4 * th))
    syy = s0 * (-a2 * (0.5 * np.cos(2 * th) - np.cos(4 * th)) - 1.5 * a2**2 * np.cos(4 * th))
    sxy = s0 * (-a2 * (0.5 * np.sin(2 * th) + np.sin(4 * th)) + 1.5 * a2**2 * np.sin(4 * th))
    sxy = sxy + traction[1] * (1 - (2 * nodes[:, 1] - 1) ** 2)
    stress = np.column_stack([sxx, syy, sxy])
    u = np.column_stack([traction[0] * nodes[:, 0], traction[1] * nodes[:, 0] ** 2 / 2])
    return u, stress


def von_mises(stress: np.ndarray) -> np.ndarray:
    """Plane-stress von Mises from (sxx, syy, sxy)."""
    sxx, syy, sxy = stress.T
    return np.sqrt(sxx**2 - sxx * syy + syy**2 + 3 * sxy**2)


def _boundary(nodes: np.ndarray, center: np.ndarray, radius: float) -> dict[str, np.ndarray]:
    """Boundary ids, types (0 clamped, 1 loaded, 2 free outer, 3 hole) and outward normals."""
    x, y = nodes[:, 0], nodes[:, 1]
    d = nodes - center
    r = np.linalg.norm(d, axis=1)
    on_hole = np.abs(r - radius) < 1e-6
    left, right = x < TOL, x > PLATE_W - TOL
    bottom, top = y < TOL, y > PLATE_H - TOL
    outer = left | right | bottom | top
    ids = np.flatnonzero(outer | on_hole)
    btype = np.full(len(ids), 2, dtype=np.int64)
    btype[right[ids]] = 1
    btype[left[ids]] = 0
    btype[on_hole[ids]] = 3
    normals = np.zeros((len(ids), 2))
    normals[left[ids]] = (-1.0, 0.0)
    normals[right[ids]] = (1.0, 0.0)
    normals[bottom[ids] & ~left[ids] & ~right[ids]] = (0.0, -1.0)
    normals[top[ids] & ~left[ids] & ~right[ids]] = (0.0, 1.0)
    hole_sel = on_hole[ids]
    normals[hole_sel] = -d[ids[hole_sel]] / r[ids[hole_sel], None]  # out of the solid
    hole_ids = np.flatnonzero(on_hole)
    order = np.argsort(np.arctan2(d[hole_ids, 1], d[hole_ids, 0]))
    hole_ids = hole_ids[order]
    hole_normals = -d[hole_ids] / r[hole_ids, None]
    hole_tangents = np.column_stack([-hole_normals[:, 1], hole_normals[:, 0]])
    return {
        "ids": ids,
        "type": btype,
        "normals": normals,
        "hole_ids": hole_ids,
        "hole_normals": hole_normals,
        "hole_tangents": hole_tangents,
    }


def write_synthetic_sample(path: Path, sample_id: str, seed: int, h: float = 0.1) -> None:
    """Write one synthetic sample to ``path`` in the contract §1 layout."""
    rng = np.random.default_rng(seed)
    radius = float(rng.uniform(0.1, 0.25))
    center = np.array([rng.uniform(0.5, 1.5), rng.uniform(radius + 0.1, PLATE_H - radius - 0.1)])
    traction = np.array([rng.uniform(0.5, 1.5), rng.uniform(-0.3, 0.3)])
    nodes, cells, cells_linear = _p2_mesh(_vertices(rng, center, radius, h), center, radius)
    u, stress = _fields(nodes, center, radius, traction)
    vm = von_mises(stress)
    bnd = _boundary(nodes, center, radius)
    t = bnd["hole_tangents"]
    s = stress[bnd["hole_ids"]]
    hoop = t[:, 0] ** 2 * s[:, 0] + t[:, 1] ** 2 * s[:, 1] + 2 * t[:, 0] * t[:, 1] * s[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update(
            family=sample_id[0],
            sample_id=sample_id,
            seed=seed,
            n_nodes=len(nodes),
            n_cells=len(cells),
            element_degree=2,
            youngs_modulus=1.0,
            poisson_ratio=0.3,
            h_global=h,
            h_hole=h / 2,
            mesh_size=h,
            solve_time_s=0.0,
        )
        f["mesh/nodes"] = nodes
        f["mesh/cells"] = cells
        f["mesh/cells_linear"] = cells_linear
        f["boundary/node_ids"] = bnd["ids"]
        f["boundary/type"] = bnd["type"]
        f["boundary/normals"] = bnd["normals"]
        f["hole/node_ids"] = bnd["hole_ids"]
        f["hole/hole_index"] = np.zeros(len(bnd["hole_ids"]), dtype=np.int64)
        f["hole/normals"] = bnd["hole_normals"]
        f["hole/tangents"] = bnd["hole_tangents"]
        f["load/traction"] = traction
        g = f.create_group("geometry/params")
        g.attrs["centers"] = center[None, :]
        g.attrs["radii"] = np.array([radius])
        f["fields/displacement"] = u
        f["fields/stress"] = stress
        f["fields/von_mises"] = vm
        f["hole_fields/hoop_stress"] = hoop
        f["hole_fields/von_mises"] = vm[bnd["hole_ids"]]


def write_synthetic_dataset(
    data_dir: Path, n_per_family: dict[str, int] | None = None, h: float = 0.1
) -> dict[str, list[str]]:
    """Write raw samples + ``splits.json`` under ``data_dir`` (``raw/{family}/{id}.h5``).

    Families A and B go to train/val/test (all synthetic samples have one hole; only
    the file layout matters), family C to ``ood``.
    """
    n_per_family = n_per_family or {"A": 4, "B": 3, "C": 2}
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": [], "ood": []}
    seed = 0
    for family, n in n_per_family.items():
        for i in range(n):
            sid = f"{family}{i:04d}"
            write_synthetic_sample(data_dir / "raw" / family / f"{sid}.h5", sid, seed, h)
            seed += 1
            if family == "C":
                splits["ood"].append(sid)
            elif i == n - 1:
                splits["test"].append(sid)
            elif i == n - 2:
                splits["val"].append(sid)
            else:
                splits["train"].append(sid)
    (data_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    return splits


def write_exported_dataset(
    data_dir: Path, n_per_family: dict[str, int] | None = None, h: float = 0.1
) -> Path:
    """Synthetic raw samples + Noether export (``noether/``, ``norm_stats.json``)."""
    from elasticity_abupt.export import export_dataset

    write_synthetic_dataset(data_dir, n_per_family, h)
    export_dataset(
        data_dir / "raw",
        data_dir / "splits.json",
        data_dir / "noether",
        data_dir / "norm_stats.json",
    )
    return data_dir
