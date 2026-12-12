"""Export raw FE samples (HDF5, contract §1) to the Noether-ready dataset (contract §4).

Output layout (generated only by the Snakemake ``export`` rule):

* ``{out_dir}/{sample_id}.pt``: ``dict[str, torch.Tensor]`` (float32, physical units) with
  the keys in :data:`SAMPLE_KEYS`, loadable with ``torch.load(..., weights_only=True)``.
* ``{out_dir}/index.json``: the split manifest restricted to exported samples plus
  per-sample point counts (used to validate anchor counts before training).
* ``{stats_path}``: normalisation statistics computed from the **train split only**
  (contract §3), using Noether's ``FieldNormalizer`` key convention
  (``{key}_mean``, ``{key}_std``; ``raw_pos_min``/``raw_pos_max`` for coordinates).

Mapping onto AB-UPT (see ``docs/adaptation_plan.md``): geometry = all boundary nodes
(features: one-hot boundary type + outward normal); surface = hole-boundary nodes;
volume = all mesh nodes; conditioning = applied traction.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import torch

NUM_BOUNDARY_TYPES = 4
"""Boundary types of contract §1: clamped, loaded, traction-free outer, traction-free hole."""

GEOMETRY_FEATURE_DIM = NUM_BOUNDARY_TYPES + 2
"""One-hot boundary type + 2D outward normal."""

NODE_FEATURE_DIM = NUM_BOUNDARY_TYPES + 1 + 2
"""Per mesh node: one-hot of (interior, 4 boundary types) + outward normal (0 inside)."""

POSITION_KEYS = ("geometry_position", "surface_position", "volume_position")
FIELD_KEYS = (
    "surface_hoop_stress",
    "surface_von_mises",
    "volume_displacement",
    "volume_von_mises",
    "traction",
)
SAMPLE_KEYS = (
    *POSITION_KEYS,
    "geometry_features",
    *FIELD_KEYS,
    "volume_node_features",
    "surface_normals",
)
SPLITS = ("train", "val", "test", "ood")
POSITION_MARGIN = 0.01
"""Relative padding of the coordinate range used for position normalisation."""


def raw_sample_path(raw_dir: Path, sample_id: str) -> Path:
    """Path of a raw sample; the family is the first character of the id (contract §1)."""
    return Path(raw_dir) / sample_id[0] / f"{sample_id}.h5"


def _column(a: np.ndarray) -> np.ndarray:
    """Ensure a 2D ``(n, d)`` array (scalars per node become ``(n, 1)``)."""
    return a[:, None] if a.ndim == 1 else a


def read_raw_sample(path: Path) -> dict[str, np.ndarray]:
    """Read one raw HDF5 sample and map it onto the AB-UPT inputs/targets (float64)."""
    with h5py.File(path, "r") as f:
        nodes = f["mesh/nodes"][:]
        b_ids = f["boundary/node_ids"][:]
        b_type = f["boundary/type"][:].astype(np.int64)
        b_normals = f["boundary/normals"][:]
        h_ids = f["hole/node_ids"][:]
        sample = {
            "geometry_position": nodes[b_ids],
            "geometry_features": np.concatenate(
                [np.eye(NUM_BOUNDARY_TYPES)[b_type], b_normals], axis=1
            ),
            "surface_position": nodes[h_ids],
            "surface_hoop_stress": _column(f["hole_fields/hoop_stress"][:]),
            "surface_von_mises": _column(f["hole_fields/von_mises"][:]),
            "volume_position": nodes,
            "volume_displacement": f["fields/displacement"][:],
            "volume_von_mises": _column(f["fields/von_mises"][:]),
            "traction": f["load/traction"][:].reshape(2),
            # Transolver baseline (point features per node; AB-UPT does not use them)
            "volume_node_features": node_features(len(nodes), b_ids, b_type, b_normals),
            "surface_normals": f["hole/normals"][:],
        }
    return sample


def node_features(
    n_nodes: int, boundary_ids: np.ndarray, boundary_type: np.ndarray, normals: np.ndarray
) -> np.ndarray:
    """``(N, 7)``: one-hot (interior, clamped, loaded, free outer, hole) + outward normal."""
    features = np.zeros((n_nodes, NODE_FEATURE_DIM))
    features[:, 0] = 1.0
    features[boundary_ids, 0] = 0.0
    features[boundary_ids, 1 + boundary_type] = 1.0
    features[boundary_ids, NUM_BOUNDARY_TYPES + 1 :] = normals
    return features


def to_tensors(sample: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Convert a sample dict to contiguous float32 tensors."""
    return {
        k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in sample.items()
    }


class _RunningMoments:
    """Streaming per-component mean/std (float64, pooled over all points of all samples)."""

    def __init__(self) -> None:
        self.n = 0
        self.s1: np.ndarray | None = None
        self.s2: np.ndarray | None = None

    def update(self, x: np.ndarray) -> None:
        x = np.atleast_2d(x).astype(np.float64)
        self.n += x.shape[0]
        self.s1 = x.sum(0) if self.s1 is None else self.s1 + x.sum(0)
        self.s2 = (x**2).sum(0) if self.s2 is None else self.s2 + (x**2).sum(0)

    def result(self) -> tuple[list[float], list[float]]:
        assert self.s1 is not None and self.s2 is not None and self.n > 0
        mean = self.s1 / self.n
        var = np.maximum(self.s2 / self.n - mean**2, 0.0)
        return mean.tolist(), np.sqrt(var).tolist()


def compute_norm_stats(samples: Iterable[dict[str, np.ndarray]]) -> dict[str, list[float] | int]:
    """Normalisation statistics over the given (training) samples.

    Coordinates get one scalar min/max over all points (isotropic scaling keeps the
    plate's aspect ratio), widened by :data:`POSITION_MARGIN` of the range: Noether's
    position normaliser rejects values outside ``[0, scale]``, and other splits' corner
    coordinates can differ from the train extremes by round-off. Fields and the
    traction get per-component mean/std.
    """
    moments = {key: _RunningMoments() for key in FIELD_KEYS}
    pos_min, pos_max, count = np.inf, -np.inf, 0
    for sample in samples:
        count += 1
        for key in POSITION_KEYS:
            pos_min = min(pos_min, float(sample[key].min()))
            pos_max = max(pos_max, float(sample[key].max()))
        for key in FIELD_KEYS:
            moments[key].update(sample[key])
    if count == 0:
        raise ValueError("Cannot compute normalisation statistics from an empty training split.")
    margin = POSITION_MARGIN * (pos_max - pos_min)
    stats: dict[str, list[float] | int] = {
        "raw_pos_min": [pos_min - margin],
        "raw_pos_max": [pos_max + margin],
        "num_train_samples": count,
    }
    for key, mom in moments.items():
        stats[f"{key}_mean"], stats[f"{key}_std"] = mom.result()
    return stats


def export_sample(raw_dir: Path, sample_id: str, out_dir: Path) -> dict[str, int]:
    """Write ``{out_dir}/{sample_id}.pt`` and return its point counts (``index.json``)."""
    sample = read_raw_sample(raw_sample_path(raw_dir, sample_id))
    torch.save(to_tensors(sample), Path(out_dir) / f"{sample_id}.pt")
    return {
        "n_nodes": int(sample["volume_position"].shape[0]),
        "n_hole": int(sample["surface_position"].shape[0]),
        "n_boundary": int(sample["geometry_position"].shape[0]),
    }


def export_dataset(raw_dir: Path, splits_path: Path, out_dir: Path, stats_path: Path) -> dict:
    """Export all samples listed in ``splits.json`` and write train-only statistics.

    Returns:
        The ``index.json`` content that was written.
    """
    raw_dir, out_dir, stats_path = Path(raw_dir), Path(out_dir), Path(stats_path)
    splits = json.loads(Path(splits_path).read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [sid for split in SPLITS for sid in splits.get(split, [])]
    counts = {sid: export_sample(raw_dir, sid, out_dir) for sid in ids}
    # Stream the train split a second time instead of holding it in memory.
    train = splits.get("train", [])
    stats = compute_norm_stats(read_raw_sample(raw_sample_path(raw_dir, s)) for s in train)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2))
    index = {"splits": {s: list(splits.get(s, [])) for s in SPLITS}, "counts": counts}
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    return index


def main(argv: list[str] | None = None) -> None:
    """CLI entry point used by the Snakemake ``export`` rule."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    args = parser.parse_args(argv)
    index = export_dataset(args.raw_dir, args.splits, args.out_dir, args.stats)
    n = {s: len(ids) for s, ids in index["splits"].items()}
    print(f"exported {sum(n.values())} samples {n} -> {args.out_dir}")


if __name__ == "__main__":
    main()
