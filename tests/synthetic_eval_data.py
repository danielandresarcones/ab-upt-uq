"""Synthetic fixtures for the ensemble / UQ-evaluation tests.

Writes files that follow ``docs/contracts.md`` exactly, without running FEniCSx or a
model:

* §1 raw samples ``data/{run}/raw/{family}/{sample_id}.h5`` on a small structured P2
  mesh of the 2 x 1 plate with one circular hole (cells inside the hole are removed);
* §2 split manifest ``data/{run}/splits.json``;
* §5 member predictions ``results/{run}/predictions/seed{seed}/{split}/{sample_id}.h5``
  plus the per-seed sentinel ``done.txt``;
* §7 method outputs ``results/{run}/methods/{method}/{split}/{sample_id}.h5`` written
  directly (as a non-ensemble baseline would).

The ground-truth fields are smooth analytic functions; predictions are the truth times
``(1 + bias)`` plus a member-specific perturbation, so both the error and the ensemble
spread are controlled per split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

PLATE_W, PLATE_H = 2.0, 1.0


@dataclass(frozen=True)
class P2Mesh:
    """A P2 triangle mesh with hole-boundary bookkeeping."""

    nodes: np.ndarray  # (N, 2)
    cells: np.ndarray  # (M, 6)
    hole_ids: np.ndarray  # (Nh,) counter-clockwise around the hole centre
    center: np.ndarray  # (2,)
    radius: float

    @property
    def cells_linear(self) -> np.ndarray:
        """Vertex-only connectivity (M, 3)."""
        return self.cells[:, :3]


def make_p2_plate_with_hole(
    nx: int = 16, ny: int = 8, center: tuple[float, float] = (1.0, 0.5), radius: float = 0.2
) -> P2Mesh:
    """Build a structured P2 mesh of the plate and remove the cells inside a circle.

    Args:
        nx: Number of coarse cells along x.
        ny: Number of coarse cells along y.
        center: Hole centre.
        radius: Hole radius; cells whose centroid lies inside are removed.

    Returns:
        The compacted mesh (only nodes used by a cell are kept).
    """
    fx, fy = 2 * nx + 1, 2 * ny + 1
    xs, ys = np.linspace(0, PLATE_W, fx), np.linspace(0, PLATE_H, fy)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)

    def idx(i: int, j: int) -> int:
        return i * fy + j

    cells = []
    for i in range(0, fx - 1, 2):
        for j in range(0, fy - 1, 2):
            a, b, c, d = idx(i, j), idx(i + 2, j), idx(i + 2, j + 2), idx(i, j + 2)
            cells.append([a, b, c, idx(i + 1, j), idx(i + 2, j + 1), idx(i + 1, j + 1)])
            cells.append([a, c, d, idx(i + 1, j + 1), idx(i + 1, j + 2), idx(i, j + 1)])
    cells_arr = np.asarray(cells, dtype=np.int64)
    centroids = grid[cells_arr[:, :3]].mean(axis=1)
    keep = np.linalg.norm(centroids - np.asarray(center), axis=1) > radius
    cells_arr = cells_arr[keep]

    used, inverse = np.unique(cells_arr, return_inverse=True)
    nodes = grid[used]
    cells_arr = inverse.reshape(cells_arr.shape).astype(np.int64)
    hole_ids = _hole_boundary_nodes(nodes, cells_arr, np.asarray(center))
    return P2Mesh(nodes, cells_arr, hole_ids, np.asarray(center, dtype=float), radius)


def _hole_boundary_nodes(nodes: np.ndarray, cells: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Nodes on boundary edges that are not on the outer rectangle, sorted CCW."""
    edges: dict[tuple[int, int], list[int]] = {}
    local = [(0, 1, 3), (1, 2, 4), (2, 0, 5)]
    for cell in cells:
        for a, b, m in local:
            key = (min(cell[a], cell[b]), max(cell[a], cell[b]))
            edges.setdefault(key, []).append(int(cell[m]))
    ids: set[int] = set()
    for (a, b), mids in edges.items():
        if len(mids) != 1:
            continue
        pts = nodes[[a, b, mids[0]]]
        on_outer = np.all(np.isclose(pts[:, 0], 0) | np.isclose(pts[:, 0], PLATE_W)) or np.all(
            np.isclose(pts[:, 1], 0) | np.isclose(pts[:, 1], PLATE_H)
        )
        if not on_outer:
            ids.update([a, b, mids[0]])
    hole = np.asarray(sorted(ids), dtype=np.int64)
    rel = nodes[hole] - center
    return hole[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]


def true_fields(mesh: P2Mesh, traction: np.ndarray) -> dict[str, np.ndarray]:
    """Smooth analytic stand-ins for the FE fields (positive von Mises, peak at the hole)."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    r = np.linalg.norm(mesh.nodes - mesh.center, axis=1)
    load = float(np.linalg.norm(traction))
    von_mises = load * (1.0 + 2.0 * np.exp(-((r - mesh.radius) ** 2) / 0.02) + 0.1 * x)
    displacement = np.stack([traction[0] * x, traction[1] * x + 0.1 * y * x], axis=1)
    rel = mesh.nodes[mesh.hole_ids] - mesh.center
    theta = np.arctan2(rel[:, 1], rel[:, 0])
    hoop = load * (1.0 - 2.0 * np.cos(2.0 * theta))
    return {
        "volume/displacement": displacement,
        "volume/von_mises": von_mises,
        "surface/hoop_stress": hoop,
        "surface/von_mises": np.abs(hoop),
    }


def write_raw_sample(path: Path, sample_id: str, mesh: P2Mesh, traction: np.ndarray) -> None:
    """Write one §1 raw sample file with synthetic (non-physical) fields."""
    fields = true_fields(mesh, traction)
    n = len(mesh.nodes)
    rel = mesh.nodes[mesh.hole_ids] - mesh.center
    normals = -rel / np.linalg.norm(rel, axis=1, keepdims=True)  # out of solid = into hole
    tangents = np.stack([-normals[:, 1], normals[:, 0]], axis=1)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    outer = np.isclose(x, 0) | np.isclose(x, PLATE_W) | np.isclose(y, 0) | np.isclose(y, PLATE_H)
    outer_ids = np.flatnonzero(outer)
    outer_type = np.where(
        np.isclose(x[outer_ids], 0), 0, np.where(np.isclose(x[outer_ids], PLATE_W), 1, 2)
    )
    outer_normals = np.zeros((len(outer_ids), 2))
    outer_normals[outer_type == 0] = [-1.0, 0.0]
    outer_normals[outer_type == 1] = [1.0, 0.0]
    top = outer_type == 2
    outer_normals[top] = np.stack([np.zeros(top.sum()), np.sign(y[outer_ids][top] - 0.5)], 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        attrs = {
            "family": sample_id[:-4],
            "sample_id": sample_id,
            "seed": 0,
            "n_nodes": n,
            "n_cells": len(mesh.cells),
            "element_degree": 2,
            "youngs_modulus": 1.0,
            "poisson_ratio": 0.3,
            "h_global": 0.125,
            "h_hole": 0.125,
            "mesh_size": 0.125,
            "solve_time_s": 0.0,
        }
        f.attrs.update(attrs)
        f["mesh/nodes"] = mesh.nodes
        f["mesh/cells"] = mesh.cells
        f["mesh/cells_linear"] = mesh.cells_linear
        f["boundary/node_ids"] = np.concatenate([outer_ids, mesh.hole_ids]).astype(np.int64)
        f["boundary/type"] = np.concatenate([outer_type, np.full(len(mesh.hole_ids), 3)])
        f["boundary/normals"] = np.concatenate([outer_normals, normals])
        f["hole/node_ids"] = mesh.hole_ids
        f["hole/hole_index"] = np.zeros(len(mesh.hole_ids), dtype=np.int64)
        f["hole/normals"] = normals
        f["hole/tangents"] = tangents
        f["load/traction"] = traction
        geo = f.create_group("geometry/params")
        geo.attrs["centers"] = mesh.center[None, :]
        geo.attrs["radii"] = np.array([mesh.radius])
        f["fields/displacement"] = fields["volume/displacement"]
        f["fields/stress"] = np.zeros((n, 3))
        f["fields/von_mises"] = fields["volume/von_mises"]
        f["hole_fields/hoop_stress"] = fields["surface/hoop_stress"]
        f["hole_fields/von_mises"] = fields["surface/von_mises"]


@dataclass(frozen=True)
class SplitSpec:
    """Controls the synthetic predictions of one split.

    The prediction of member ``s`` at node ``i`` of sample ``j`` is
    ``true * (1 + bias * scale_j) + spread * scale_j * |true| * z_{s,i}`` where ``scale_j``
    increases linearly over the samples of the split (so error and spread are monotone in
    the sample index) and ``z`` is a fixed standard-normal draw.
    """

    family: str
    n_samples: int
    bias: float
    spread: float


@dataclass
class SyntheticRun:
    """Paths and parameters of a generated synthetic run."""

    root: Path
    run: str
    seeds: list[int]
    splits: dict[str, list[str]] = field(default_factory=dict)

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / self.run

    @property
    def results_dir(self) -> Path:
        return self.root / "results" / self.run


DEFAULT_SPECS: dict[str, SplitSpec] = {
    "test": SplitSpec("A", 4, bias=0.02, spread=0.02),
    "ood": SplitSpec("C", 4, bias=0.20, spread=0.10),
}


def _scales(n: int) -> np.ndarray:
    return np.linspace(0.5, 1.5, n)


def member_predictions(
    truth: dict[str, np.ndarray], seed: int, scale: float, spec: SplitSpec, sample_index: int
) -> dict[str, np.ndarray]:
    """Synthetic prediction of one ensemble member for one sample."""
    rng = np.random.default_rng([seed, sample_index, 7])
    out = {}
    for name, value in truth.items():
        z = rng.standard_normal(value.shape)
        out[name] = value * (1 + spec.bias * scale) + spec.spread * scale * np.abs(value) * z
    return out


def write_prediction(
    path: Path, sample_id: str, split: str, preds: dict[str, np.ndarray], attrs: dict
) -> None:
    """Write a §5 member prediction file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update({"sample_id": sample_id, "family": sample_id[:-4], "split": split, **attrs})
        for name, value in preds.items():
            f[name] = value


def write_method_file(
    path: Path,
    sample_id: str,
    split: str,
    method: str,
    mean: dict[str, np.ndarray],
    std: dict[str, np.ndarray],
) -> None:
    """Write a §7 method output file (mean + std per field)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update({"method": method, "split": split, "sample_id": sample_id})
        for name in mean:
            f[f"{name}/mean"] = mean[name]
            f[f"{name}/std"] = std[name]


def make_synthetic_run(
    root: Path,
    run: str = "synthetic",
    seeds: tuple[int, ...] = (0, 1),
    specs: dict[str, SplitSpec] | None = None,
    n_train: int = 2,
) -> SyntheticRun:
    """Write raw samples, the split manifest and per-seed member predictions.

    Args:
        root: Directory that plays the role of the repository root.
        run: Run name (``data/{run}``, ``results/{run}``).
        seeds: Ensemble member seeds.
        specs: Per-split prediction controls (default: :data:`DEFAULT_SPECS`).
        n_train: Number of (unused) training samples listed in the manifest.

    Returns:
        The generated run description.
    """
    specs = specs or DEFAULT_SPECS
    out = SyntheticRun(Path(root), run, list(seeds))
    counters: dict[str, int] = {}
    manifest: dict[str, list[str]] = {"train": [], "val": [], "test": [], "ood": []}
    for split, spec in [("train", SplitSpec("A", n_train, 0.0, 0.0)), *specs.items()]:
        for j in range(spec.n_samples):
            k = counters.get(spec.family, 0)
            counters[spec.family] = k + 1
            sample_id = f"{spec.family}{k:04d}"
            manifest[split].append(sample_id)
            mesh = make_p2_plate_with_hole(center=(0.7 + 0.1 * j, 0.5), radius=0.15 + 0.02 * j)
            traction = np.array([0.5 + 0.25 * j, 0.1 * (-1) ** j])
            raw_path = out.data_dir / "raw" / spec.family / f"{sample_id}.h5"
            write_raw_sample(raw_path, sample_id, mesh, traction)
            if split == "train":
                continue
            truth = true_fields(mesh, traction)
            scale = float(_scales(spec.n_samples)[j])
            for seed in seeds:
                preds = member_predictions(truth, seed, scale, spec, j)
                path = out.results_dir / "predictions" / f"seed{seed}" / split / f"{sample_id}.h5"
                write_prediction(path, sample_id, split, preds, {"seed": seed})
    out.data_dir.mkdir(parents=True, exist_ok=True)
    (out.data_dir / "splits.json").write_text(json.dumps(manifest, indent=2))
    for seed in seeds:
        (out.results_dir / "predictions" / f"seed{seed}" / "done.txt").write_text("ok\n")
    out.splits = manifest
    return out


def write_direct_method(
    synth: SyntheticRun, method: str, std_factor: float = 1.0, bias: float = 0.05
) -> Path:
    """Write §7 outputs for a non-ensemble method directly (e.g. a single-model baseline).

    Written for val (if listed), test and ood. Mean = truth * (1 + b) with
    ``b = bias * scale_j`` (x3 on OOD) and
    std = ``std_factor * |b * truth|`` + 1e-6, so every relative error equals ``b`` exactly
    and ``mean +/- 2 std`` covers the truth everywhere iff ``std_factor >= 1/2``.

    Returns:
        The method directory (with its ``done.txt`` sentinel).
    """
    method_dir = synth.results_dir / "methods" / method
    for split in ("val", "test", "ood"):
        ids = synth.splits[split]
        for sample_id, scale in zip(ids, _scales(len(ids)), strict=True):
            raw = synth.data_dir / "raw" / sample_id[:-4] / f"{sample_id}.h5"
            truth = read_truth(raw)
            split_bias = scale * (bias if split == "test" else 3 * bias)
            mean = {k: v * (1 + split_bias) for k, v in truth.items()}
            std = {k: std_factor * np.abs(split_bias * v) + 1e-6 for k, v in truth.items()}
            path = method_dir / split / f"{sample_id}.h5"
            write_method_file(path, sample_id, split, method, mean, std)
    (method_dir / "done.txt").write_text("ok\n")
    return method_dir


def read_truth(raw_path: Path) -> dict[str, np.ndarray]:
    """Read the ground truth of a raw file keyed by the §5 field names."""
    with h5py.File(raw_path, "r") as f:
        return {
            "volume/displacement": f["fields/displacement"][()],
            "volume/von_mises": f["fields/von_mises"][()],
            "surface/hoop_stress": f["hole_fields/hoop_stress"][()],
            "surface/von_mises": f["hole_fields/von_mises"][()],
        }
