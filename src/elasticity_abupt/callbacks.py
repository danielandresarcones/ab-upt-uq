"""Noether callback that writes per-node predictions in the contract §5 layout.

Inference follows AB-UPT's anchor/query scheme (as in the aero recipe's
``QueryInferenceCallback``): per sample a seeded random subset of nodes with the
*training* anchor count is used as anchors, and **every** node is passed as a query
(in chunks). Queries attend only to anchors, so each node's prediction depends only on
its own position, the anchors, the geometry and the load; meshes with more nodes than
anchors are handled naturally. Predictions are de-normalised with the dataset's own
normalisers and written in the raw node order.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from noether.core.callbacks.periodic import PeriodicDataIteratorCallback
from noether.core.schemas.callbacks import PeriodicDataIteratorCallbackConfig
from pydantic import Field

from elasticity_abupt.uq_io import FIELDS, family_of

# model output key -> HDF5 dataset path in the prediction file (contract §5)
OUTPUT_PATHS = {path.replace("/", "_"): path for path in FIELDS}
DOMAINS = ("surface", "volume")


class PredictionWriterCallbackConfig(PeriodicDataIteratorCallbackConfig):
    """Configuration of :class:`PredictionWriterCallback`."""

    kind: str | None = "elasticity_abupt.callbacks.PredictionWriterCallback"
    batch_size: int = Field(1)
    """Only 1 is supported (meshes have different sizes)."""
    output_dir: str
    """Directory for ``{sample_id}.h5`` files."""
    split_name: str
    """Split name stored in the file attributes."""
    member_seed: int
    """Ensemble member seed stored in the file attributes."""
    num_surface_anchors: int
    """Surface anchors per sample (= training anchor count)."""
    num_volume_anchors: int
    """Volume anchors per sample (= training anchor count)."""
    query_chunk_size: int = Field(4096, ge=1)
    """Maximum number of query points per domain and forward pass."""
    anchor_seed: int = 0
    """Seed of the anchor subsets (sample index is added)."""
    forward_properties: list[str]
    """Batch keys forwarded to the model besides anchors/queries."""


def select_anchor_indices(
    n_points: int, n_anchors: int, generator: torch.Generator
) -> torch.Tensor:
    """Random subset of ``min(n_points, n_anchors)`` point indices (seeded)."""
    return torch.randperm(n_points, generator=generator)[: min(n_points, n_anchors)]


def chunked_query_inference(
    model: torch.nn.Module,
    base_inputs: dict[str, torch.Tensor],
    queries: dict[str, torch.Tensor],
    chunk_size: int,
    autocast: Any,
) -> dict[str, torch.Tensor]:
    """Predict at all query positions with fixed anchors, ``chunk_size`` queries at a time.

    Args:
        model: AB-UPT model returning ``query_{domain}_{field}`` outputs.
        base_inputs: Geometry, conditioning and ``{domain}_anchor_position`` tensors.
        queries: ``{domain: (1, Nq, 2)}`` query positions.
        chunk_size: Maximum number of queries per domain per forward pass.
        autocast: Context manager for mixed precision.

    Returns:
        ``{"{domain}_{field}": (1, Nq, d)}`` float32 predictions at the queries, in order.
    """
    n_chunks = max(math.ceil(q.shape[1] / chunk_size) for q in queries.values())
    parts: dict[str, list[torch.Tensor]] = {}
    for i in range(n_chunks):
        inputs = dict(base_inputs)
        for domain, q in queries.items():
            chunk = q[:, i * chunk_size : (i + 1) * chunk_size]
            if chunk.shape[1] > 0:
                inputs[f"query_{domain}_position"] = chunk
        with autocast:
            out = model(**inputs)
        for key, value in out.items():
            if key.startswith("query_"):
                parts.setdefault(key.removeprefix("query_"), []).append(value.float())
    return {key: torch.cat(chunks, dim=1) for key, chunks in parts.items()}


def write_prediction_file(path: Path, arrays: dict[str, np.ndarray], attrs: dict[str, Any]) -> None:
    """Write one prediction file (contract §5); scalar fields are stored as 1D arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update(attrs)
        for key, h5_path in OUTPUT_PATHS.items():
            value = arrays[key].astype(np.float64)
            f[h5_path] = value[:, 0] if value.shape[1] == 1 else value


def _unwrap(dataset: Any) -> Any:
    """Return the innermost Noether dataset (wrappers keep it in ``dataset``/``_dataset``)."""
    while not hasattr(dataset, "sample_ids"):
        dataset = getattr(dataset, "dataset", None) or dataset._dataset
    return dataset


class PredictionWriterCallback(PeriodicDataIteratorCallback):
    """Writes de-normalised predictions at all nodes for every sample of a split."""

    def __init__(self, callback_config: PredictionWriterCallbackConfig, **kwargs: Any) -> None:
        super().__init__(callback_config, **kwargs)
        self.cfg = callback_config
        self.dataset = _unwrap(self.data_container.get_dataset(self.dataset_key))
        self._counter = 0

    def process_data(
        self, batch: dict[str, torch.Tensor], *, trainer_model: torch.nn.Module
    ) -> Any:
        """Predict one sample (batch size 1) and write its file."""
        index = self._counter
        self._counter += 1
        sample_id = self.dataset.sample_ids[index]
        generator = torch.Generator().manual_seed(self.cfg.anchor_seed + index)
        n_anchors = {"surface": self.cfg.num_surface_anchors, "volume": self.cfg.num_volume_anchors}
        base = {k: batch[k] for k in self.cfg.forward_properties if k in batch}
        queries: dict[str, torch.Tensor] = {}
        for domain in DOMAINS:
            positions = batch[f"{domain}_anchor_position"]  # all nodes (inference pipeline)
            idx = select_anchor_indices(positions.shape[1], n_anchors[domain], generator)
            base[f"{domain}_anchor_position"] = positions[:, idx.to(positions.device)]
            queries[domain] = positions
        preds = chunked_query_inference(
            trainer_model, base, queries, self.cfg.query_chunk_size, self.trainer.autocast_context
        )
        arrays = {
            key: self.dataset.denormalize(key, preds[key][0]).cpu().numpy() for key in OUTPUT_PATHS
        }
        attrs = {
            "sample_id": sample_id,
            "family": family_of(sample_id),
            "seed": self.cfg.member_seed,
            "split": self.cfg.split_name,
        }
        write_prediction_file(Path(self.cfg.output_dir) / f"{sample_id}.h5", arrays, attrs)
        return {"num_written": torch.ones(1)}

    def process_results(self, results: Any, **_: Any) -> None:
        """Log how many files were written."""
        self.logger.info(f"wrote {self._counter} prediction files to {self.cfg.output_dir}")
        self._counter = 0
