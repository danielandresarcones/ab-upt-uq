"""Noether callback that writes per-node predictions in the contract §5 layout.

Inference follows AB-UPT's anchor/query scheme (as in the aero recipe's
``QueryInferenceCallback``): per sample a seeded random subset of nodes with the
*training* anchor count is used as anchors, and **every** node is passed as a query
(in chunks). Queries attend only to anchors, so each node's prediction depends only on
its own position, the anchors, the geometry and the load; meshes with more nodes than
anchors are handled naturally. Predictions are de-normalised with the dataset's own
normalisers and written in the raw node order.

Two output modes:

* ``member`` (ensemble members): one pass, contract §5 prediction file. With
  ``model_type: transolver`` the pass is a plain Transolver forward on all nodes (no
  anchors/queries; Transolver needs every point at once).
* ``method`` (``gaussian_nll`` baseline, see :mod:`elasticity_abupt.nll`): ``K`` passes
  with different anchor subsets of ``anchor_fraction`` x the training anchor count; the
  model's ``{field}_logvar`` outputs are turned into physical variances and combined by
  the law of total variance; contract §7 method file (mean, std) plus the aleatoric and
  anchor-resampling std components as extra datasets.

With ``stress_source: fe`` (FE-stress experiment, :mod:`elasticity_abupt.fe_stress`) only
the network's displacement is used: the Dirichlet dofs are set to zero and all stresses
(volume and hole von Mises, hoop stress) are derived from it by the FE layer.

Every file records ``time_forward_s`` (network passes, CUDA-synchronised) and, for the FE
variant, ``time_fe_layer_s`` (operator transfer to the device + FE layer) for the
inference-cost comparison (:mod:`elasticity_abupt.benchmark`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import torch
from noether.core.callbacks.periodic import PeriodicDataIteratorCallback
from noether.core.schemas.callbacks import PeriodicDataIteratorCallbackConfig
from pydantic import Field

from elasticity_abupt.nll import combine_passes, logvar_key
from elasticity_abupt.uq_io import FIELDS, UQPrediction, family_of, write_method_output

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
    model_type: Literal["abupt", "transolver"] = "abupt"
    """``abupt``: anchor/query inference. ``transolver``: one forward over all nodes."""
    output_format: Literal["member", "method"] = "member"
    """``member``: §5 file, one pass. ``method``: §7 file from K Gaussian-head passes."""
    method_name: str = "gaussian_nll"
    """Method name stored in §7 files (``method`` mode)."""
    num_anchor_passes: int = Field(1, ge=1)
    """Number of anchor subsets K (``method`` mode)."""
    anchor_fraction: float = Field(1.0, gt=0.0, le=1.0)
    """Anchors per pass as a fraction of the training anchor count (``method`` mode)."""
    stress_source: Literal["head", "fe"] = "head"
    """``head``: the network's stress outputs. ``fe``: stresses from the FE layer."""
    data_dir: str | None = None
    """``data/{run}`` (operators and raw files; ``stress_source: fe`` only)."""
    stats_file: str | None = None
    """``norm_stats.json`` (``stress_source: fe`` only)."""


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
        self._bank: Any = None
        if callback_config.stress_source == "fe":
            from elasticity_abupt.fe_stress import OperatorBank, load_normalizers

            if callback_config.data_dir is None or callback_config.stats_file is None:
                raise ValueError("stress_source 'fe' needs data_dir and stats_file")
            self._bank = OperatorBank(callback_config.data_dir)
            self._norms = load_normalizers(callback_config.stats_file)

    def process_data(
        self, batch: dict[str, torch.Tensor], *, trainer_model: torch.nn.Module
    ) -> Any:
        """Predict one sample (batch size 1) and write its file."""
        index = self._counter
        self._counter += 1
        sample_id = self.dataset.sample_ids[index]
        generator = torch.Generator().manual_seed(self.cfg.anchor_seed + index)
        attrs = {
            "sample_id": sample_id,
            "family": family_of(sample_id),
            "seed": self.cfg.member_seed,
            "split": self.cfg.split_name,
        }
        if self.cfg.model_type == "transolver":
            start = self._clock()
            preds = self._transolver_pass(batch, trainer_model)
            attrs["time_forward_s"] = self._clock() - start
            arrays = {key: self._denorm(key, preds[key]) for key in OUTPUT_PATHS}
            write_prediction_file(Path(self.cfg.output_dir) / f"{sample_id}.h5", arrays, attrs)
        elif self.cfg.output_format == "member":
            start = self._clock()
            preds = self._predict_pass(batch, trainer_model, generator, fraction=1.0)
            attrs["time_forward_s"] = self._clock() - start
            if self.cfg.stress_source == "fe":
                arrays, attrs["time_fe_layer_s"] = self._fe_arrays(sample_id, preds)
            else:
                arrays = {key: self._denorm(key, preds[key]) for key in OUTPUT_PATHS}
            write_prediction_file(Path(self.cfg.output_dir) / f"{sample_id}.h5", arrays, attrs)
        else:
            self._write_method_file(batch, trainer_model, generator, sample_id, attrs)
        return {"num_written": torch.ones(1)}

    def _predict_pass(
        self,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        generator: torch.Generator,
        fraction: float,
    ) -> dict[str, torch.Tensor]:
        """One inference pass with a random anchor subset; normalised outputs (N, d)."""
        n_anchors = {"surface": self.cfg.num_surface_anchors, "volume": self.cfg.num_volume_anchors}
        base = {k: batch[k] for k in self.cfg.forward_properties if k in batch}
        queries: dict[str, torch.Tensor] = {}
        for domain in DOMAINS:
            positions = batch[f"{domain}_anchor_position"]  # all nodes (inference pipeline)
            count = max(1, round(fraction * n_anchors[domain]))
            idx = select_anchor_indices(positions.shape[1], count, generator)
            base[f"{domain}_anchor_position"] = positions[:, idx.to(positions.device)]
            queries[domain] = positions
        preds = chunked_query_inference(
            model, base, queries, self.cfg.query_chunk_size, self.trainer.autocast_context
        )
        return {key: value[0] for key, value in preds.items()}

    def _clock(self) -> float:
        """Wall clock after synchronising the device (CUDA kernels are asynchronous)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def _fe_arrays(
        self, sample_id: str, preds: dict[str, torch.Tensor]
    ) -> tuple[dict[str, np.ndarray], float]:
        """Physical fields from the predicted displacement through the FE layer + time."""
        from elasticity_abupt.fe_stress import fe_fields

        self._bank.load(sample_id)  # disk read is not part of the timed inference
        u = preds["volume_displacement"]
        start = self._clock()
        with torch.no_grad(), torch.autocast(device_type=u.device.type, enabled=False):
            fields = fe_fields(u, self._bank.get(sample_id, u.device), self._norms)
        elapsed = self._clock() - start
        arrays = {key: value.reshape(len(value), -1).cpu().numpy() for key, value in fields.items()}
        return arrays, elapsed

    def _transolver_pass(
        self, batch: dict[str, torch.Tensor], model: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Transolver forward on all surface and volume nodes; normalised outputs (N, d)."""
        inputs = {k: batch[k] for k in self.cfg.forward_properties if k in batch}
        with self.trainer.autocast_context:
            out = model(**inputs)
        return {key: value[0].float() for key, value in out.items()}

    def _denorm(self, key: str, value: torch.Tensor) -> np.ndarray:
        """De-normalise a normalised field to physical units."""
        return self.dataset.denormalize(key, value).cpu().numpy()

    def _denorm_std(self, key: str, std: torch.Tensor) -> np.ndarray:
        """Physical std from a normalised std (normalisers are affine: scale only)."""
        zero = torch.zeros_like(std)
        return self._denorm(key, std) - self._denorm(key, zero)

    def _write_method_file(
        self,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        generator: torch.Generator,
        sample_id: str,
        attrs: dict[str, Any],
    ) -> None:
        """K Gaussian-head passes -> §7 file (mean, total std, std components)."""
        means: dict[str, list[np.ndarray]] = {key: [] for key in OUTPUT_PATHS}
        variances: dict[str, list[np.ndarray]] = {key: [] for key in OUTPUT_PATHS}
        for _ in range(self.cfg.num_anchor_passes):
            preds = self._predict_pass(batch, model, generator, self.cfg.anchor_fraction)
            for key in OUTPUT_PATHS:
                means[key].append(self._denorm(key, preds[key]))
                std_norm = torch.exp(0.5 * preds[logvar_key(key)])
                variances[key].append(self._denorm_std(key, std_norm) ** 2)
        mean, std, extra = {}, {}, {}
        for key, path in OUTPUT_PATHS.items():
            mu, s_tot, s_ale, s_anc = combine_passes(means[key], variances[key])
            squeeze = (lambda a: a[:, 0]) if mu.shape[1] == 1 else (lambda a: a)
            mean[path], std[path] = squeeze(mu), squeeze(s_tot)
            extra[f"{path}/std_aleatoric"] = squeeze(s_ale)
            extra[f"{path}/std_anchor"] = squeeze(s_anc)
        prediction = UQPrediction(sample_id, self.cfg.split_name, self.cfg.method_name, mean, std)
        method_attrs = {
            "family": attrs["family"],
            "seed": attrs["seed"],
            "num_anchor_passes": self.cfg.num_anchor_passes,
            "anchor_fraction": self.cfg.anchor_fraction,
        }
        path = Path(self.cfg.output_dir) / f"{sample_id}.h5"
        write_method_output(path, prediction, extra_attrs=method_attrs)
        with h5py.File(path, "a") as f:
            for name, value in extra.items():
                f[name] = value.astype(np.float64)

    def process_results(self, results: Any, **_: Any) -> None:
        """Log how many files were written."""
        self.logger.info(f"wrote {self._counter} prediction files to {self.cfg.output_dir}")
        self._counter = 0
