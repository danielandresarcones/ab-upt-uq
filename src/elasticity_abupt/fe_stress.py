"""AB-UPT with FE-derived stresses: trainer and operator bank (FE-stress experiment).

The plain surrogate predicts displacement and stresses with separate output heads, so its
stresses need not be consistent with its displacement, and residual-based error
indicators of the displacement say little about the stress error. Here the network's
displacement is the only predicted field; every stress comes from it through the FE
discretisation (:mod:`elasticity_abupt.fe_layer`), in the spirit of NNDFEM (Wang et al.,
IJMS 2024): the network predicts nodal unknowns, the FE "shell" imposes the Dirichlet
conditions and turns them into stresses.

Training (:class:`FEStressTrainer`, a Noether ``WeightedLossTrainer``):

* the batch carries the usual anchors plus *every* node as a volume query and a
  ``sample_key`` that identifies the sample (batch size 1 per forward pass, gradient
  accumulation to the configured effective batch size);
* the queried displacement is de-normalised, the Dirichlet dofs are set to zero and the
  FE layer gives nodal stresses, von Mises (all nodes) and hoop stress (hole nodes);
* the loss is the same per-field MSE on normalised quantities as for the plain model
  (same ``field_weights`` keys), evaluated on all nodes with the FE-derived fields.
  The network's own stress heads receive no loss and are ignored at inference.

Operators and FE targets are read from ``data/{run}/stress_op`` and ``data/{run}/raw`` and
cached (float64 values, int32 indices; ~5 MB per sample) on the CPU and, after the first
use, on the training device, so each training step does no host-to-device copies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import torch
from noether.core.schemas.trainers import WeightedLossTrainerConfig
from noether.training.trainers import WeightedLossTrainer

from elasticity_abupt.fe_layer import FEStressLayer
from elasticity_abupt.fe_operators import operator_path, read_operator
from elasticity_abupt.uq_io import decode_sample_key, family_of

#: Batch key identifying the sample (``ElasticityDataset.getitem_sample_key``).
SAMPLE_KEY = "sample_key"
#: Query output used as the displacement prediction.
QUERY_DISPLACEMENT = "query_volume_displacement"


@dataclass
class FESample:
    """FE layer and FE targets (physical units) of one sample."""

    layer: FEStressLayer
    displacement: torch.Tensor  # (n, 2)
    von_mises: torch.Tensor  # (n,)
    hoop: torch.Tensor  # (Nh,)

    def to(self, device: torch.device | str) -> FESample:
        """Copy to ``device``."""
        layer = FEStressLayer(
            **{k: getattr(self.layer, k).to(device) for k in self.layer.__dataclass_fields__}
        )
        return FESample(
            layer,
            self.displacement.to(device),
            self.von_mises.to(device),
            self.hoop.to(device),
        )


class OperatorBank:
    """Lazy, cached access to the FE layer and FE targets of every sample."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self._cache: dict[str, FESample] = {}
        self._device_cache: dict[tuple[str, str], FESample] = {}

    def load(self, sample_id: str) -> FESample:
        """FE layer + targets of ``sample_id`` on the CPU (cached)."""
        if sample_id not in self._cache:
            op = read_operator(operator_path(self.data_dir, sample_id))
            raw = self.data_dir / "raw" / family_of(sample_id) / f"{sample_id}.h5"
            with h5py.File(raw, "r") as f:
                hole_ids, tangents = f["hole/node_ids"][()], f["hole/tangents"][()]
                u, vm = f["fields/displacement"][()], f["fields/von_mises"][()]
                hoop = f["hole_fields/hoop_stress"][()]
            self._cache[sample_id] = FESample(
                FEStressLayer.from_operator(op, hole_ids, tangents, "cpu"),
                torch.as_tensor(u, dtype=torch.float64),
                torch.as_tensor(vm, dtype=torch.float64),
                torch.as_tensor(hoop, dtype=torch.float64),
            )
        return self._cache[sample_id]

    def get(self, sample_id: str, device: torch.device | str) -> FESample:
        """FE layer + targets of ``sample_id`` on ``device`` (copied once, then cached)."""
        key = (sample_id, str(torch.device(device)))
        if key not in self._device_cache:
            self._device_cache[key] = self.load(sample_id).to(device)
        return self._device_cache[key]


@dataclass(frozen=True)
class MeanStd:
    """Affine normalisation ``(x - mean) / std`` of one field (Noether ``mean_std``)."""

    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Physical -> normalised."""
        return (x - self.mean.to(x)) / self.std.to(x)

    def denormalize(self, z: torch.Tensor) -> torch.Tensor:
        """Normalised -> physical."""
        return z * self.std.to(z) + self.mean.to(z)


def load_normalizers(stats_file: Path | str) -> dict[str, MeanStd]:
    """``mean_std`` normalisers of the output fields from ``norm_stats.json``."""
    stats = json.loads(Path(stats_file).read_text())
    fields = ("volume_displacement", "volume_von_mises", "surface_hoop_stress", "surface_von_mises")
    return {
        f: MeanStd(
            torch.as_tensor(stats[f"{f}_mean"], dtype=torch.float64).reshape(-1),
            torch.as_tensor(stats[f"{f}_std"], dtype=torch.float64).reshape(-1),
        )
        for f in fields
    }


def fe_fields(
    u_normalized: torch.Tensor, sample: FESample, norms: dict[str, MeanStd]
) -> dict[str, torch.Tensor]:
    """FE-derived fields (physical units) from a normalised nodal displacement ``(n, 2)``.

    Keys follow the model output names: ``volume_displacement`` (Dirichlet applied),
    ``volume_von_mises``, ``surface_hoop_stress``, ``surface_von_mises``.
    """
    u = norms["volume_displacement"].denormalize(u_normalized.to(torch.float64))
    out = sample.layer.fields(u)
    return {
        "volume_displacement": out["displacement"],
        "volume_von_mises": out["von_mises"],
        "surface_hoop_stress": out["hoop"],
        "surface_von_mises": out["von_mises"][sample.layer.hole_ids],
    }


def fe_targets(sample: FESample) -> dict[str, torch.Tensor]:
    """FE solution fields under the same keys as :func:`fe_fields`."""
    return {
        "volume_displacement": sample.displacement,
        "volume_von_mises": sample.von_mises,
        "surface_hoop_stress": sample.hoop,
        "surface_von_mises": sample.von_mises[sample.layer.hole_ids],
    }


class FEStressTrainerConfig(WeightedLossTrainerConfig):
    """Config of :class:`FEStressTrainer` (``loss_fn`` is unused)."""

    kind: str = "elasticity_abupt.fe_stress.FEStressTrainer"
    data_dir: str
    """``data/{run}``: ``stress_op/`` and ``raw/`` are read from here."""
    stats_file: str
    """``norm_stats.json`` (train split) used for (de-)normalisation."""


class FEStressTrainer(WeightedLossTrainer):
    """``WeightedLossTrainer`` whose per-field MSE uses FE-derived fields on all nodes."""

    def __init__(self, trainer_config: FEStressTrainerConfig, **kwargs: Any) -> None:
        # The parent maps every target property to a loss weight; the sample key is not
        # a loss target, so it is added to the forwarded targets only afterwards.
        props = [t for t in trainer_config.target_properties or [] if t != SAMPLE_KEY]
        super().__init__(trainer_config.model_copy(update={"target_properties": props}), **kwargs)
        self.target_properties = [*self.target_properties, SAMPLE_KEY]
        self.bank = OperatorBank(trainer_config.data_dir)
        self.norms = load_normalizers(trainer_config.stats_file)

    def loss_compute(
        self, forward_output: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Weighted MSE of normalised FE-derived fields vs the FE solution, all nodes."""
        u_query = forward_output[QUERY_DISPLACEMENT]
        keys = targets[SAMPLE_KEY].reshape(-1)
        totals: dict[str, torch.Tensor] = {}
        device = u_query.device
        with torch.autocast(device_type=device.type, enabled=False):
            for b, key in enumerate(keys.tolist()):
                sample = self.bank.get(decode_sample_key(key), device)
                pred = fe_fields(u_query[b], sample, self.norms)
                true = fe_targets(sample)
                for field, weight in self.loss_items:
                    if weight <= 0:
                        continue
                    norm = self.norms[field]
                    diff = norm.normalize(pred[field].reshape(len(true[field]), -1)) - (
                        norm.normalize(true[field].reshape(len(true[field]), -1))
                    )
                    loss = (diff**2).mean() * weight / len(keys)
                    name = f"{field}_loss"
                    totals[name] = totals.get(name, 0.0) + loss.float()
        if not totals:
            raise ValueError("No losses computed: check field_weights.")
        return totals
