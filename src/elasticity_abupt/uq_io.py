"""Readers/writers for ground truth, member predictions and UQ method outputs.

Implements the file layouts of ``docs/contracts.md``: §1 (raw samples, read-only here),
§5 (per-member predictions) and §7 (method-agnostic ``mean``/``std`` outputs). Any UQ
method (deep ensemble, single-model baseline, ...) that writes §7 files with
:func:`write_method_output` can be evaluated by :mod:`elasticity_abupt.evaluate`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

#: Predicted fields (contract §5 dataset paths).
FIELDS: tuple[str, ...] = (
    "volume/displacement",
    "volume/von_mises",
    "surface/hoop_stress",
    "surface/von_mises",
)

#: Where each predicted field's ground truth lives in a raw §1 file.
RAW_FIELD_PATHS: dict[str, str] = {
    "volume/displacement": "fields/displacement",
    "volume/von_mises": "fields/von_mises",
    "surface/hoop_stress": "hole_fields/hoop_stress",
    "surface/von_mises": "hole_fields/von_mises",
}


FAMILY_LETTERS = "ABC"
KEY_STRIDE = 100_000


def encode_sample_key(sample_id: str) -> int:
    """``"B0123"`` -> ``100123``: unique integer per sample, independent of the split."""
    return FAMILY_LETTERS.index(sample_id[0]) * KEY_STRIDE + int(sample_id[1:])


def decode_sample_key(key: int) -> str:
    """Inverse of :func:`encode_sample_key`."""
    return f"{FAMILY_LETTERS[int(key) // KEY_STRIDE]}{int(key) % KEY_STRIDE:04d}"


def family_of(sample_id: str) -> str:
    """Family prefix of a sample id ``"{family}{index:04d}"`` (e.g. ``"A0007" -> "A"``)."""
    return sample_id[:-4]


def raw_sample_path(data_dir: Path, sample_id: str) -> Path:
    """Path of the §1 raw file of ``sample_id`` below ``data/{run}``."""
    return Path(data_dir) / "raw" / family_of(sample_id) / f"{sample_id}.h5"


def member_prediction_path(
    results_dir: Path, seed: int, split: str, sample_id: str, predictions: str = "predictions"
) -> Path:
    """Path of a §5 member prediction below ``results/{run}``.

    ``predictions`` is the members' directory: ``predictions`` (AB-UPT) or
    ``predictions_transolver`` (Transolver baseline).
    """
    return Path(results_dir) / predictions / f"seed{seed}" / split / f"{sample_id}.h5"


def method_output_path(method_dir: Path, split: str, sample_id: str) -> Path:
    """Path of a §7 method output below ``results/{run}/methods/{method}``."""
    return Path(method_dir) / split / f"{sample_id}.h5"


@dataclass(frozen=True)
class GroundTruth:
    """Ground truth and geometry of one sample, read from its raw file."""

    sample_id: str
    nodes: np.ndarray  # (N, 2)
    cells_linear: np.ndarray  # (M, 3)
    hole_node_ids: np.ndarray  # (Nh,)
    fields: dict[str, np.ndarray]  # keyed by FIELDS

    @property
    def hole_coords(self) -> np.ndarray:
        """Coordinates of the hole-boundary nodes (Nh, 2)."""
        return self.nodes[self.hole_node_ids]


def read_ground_truth(path: Path) -> GroundTruth:
    """Read a §1 raw sample file."""
    with h5py.File(path, "r") as f:
        return GroundTruth(
            sample_id=str(f.attrs["sample_id"]),
            nodes=f["mesh/nodes"][()],
            cells_linear=f["mesh/cells_linear"][()],
            hole_node_ids=f["hole/node_ids"][()],
            fields={name: f[raw][()] for name, raw in RAW_FIELD_PATHS.items()},
        )


def read_member_prediction(path: Path) -> dict[str, np.ndarray]:
    """Read the four predicted fields of a §5 member prediction file."""
    with h5py.File(path, "r") as f:
        missing = [name for name in FIELDS if name not in f]
        if missing:
            raise KeyError(f"{path}: missing datasets {missing}")
        return {name: f[name][()] for name in FIELDS}


@dataclass(frozen=True)
class UQPrediction:
    """Predictive mean and standard deviation per field for one sample (contract §7)."""

    sample_id: str
    split: str
    method: str
    mean: dict[str, np.ndarray]
    std: dict[str, np.ndarray]


def write_method_output(
    path: Path, prediction: UQPrediction, extra_attrs: Mapping[str, object] | None = None
) -> None:
    """Write one §7 file with ``{field}/mean`` and ``{field}/std`` datasets.

    Args:
        path: Output file (parent directories are created).
        prediction: Mean/std per field in physical units.
        extra_attrs: Optional additional file attributes (e.g. ensemble seeds).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["method"] = prediction.method
        f.attrs["split"] = prediction.split
        f.attrs["sample_id"] = prediction.sample_id
        f.attrs.update(dict(extra_attrs or {}))
        for name in FIELDS:
            f[f"{name}/mean"] = prediction.mean[name]
            f[f"{name}/std"] = prediction.std[name]


def read_method_output(path: Path) -> UQPrediction:
    """Read one §7 method output file."""
    with h5py.File(path, "r") as f:
        return UQPrediction(
            sample_id=str(f.attrs["sample_id"]),
            split=str(f.attrs["split"]),
            method=str(f.attrs["method"]),
            mean={name: f[f"{name}/mean"][()] for name in FIELDS},
            std={name: f[f"{name}/std"][()] for name in FIELDS},
        )
