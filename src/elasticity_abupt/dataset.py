"""Noether dataset and data pipeline for the elasticity problem.

* :class:`ElasticityDataset` reads the exported ``.pt`` samples (contract §4), one
  ``getitem_*`` per tensor, normalised with Noether's ``@with_normalizers`` using the
  train-split statistics in ``norm_stats.json`` (contract §3).
* :class:`ElasticityPipeline` is a :class:`noether.data.pipeline.MultiStagePipeline`
  composed only of Noether's own sample processors and collators, following the
  AB-UPT pipelines of the ``aero_cfd`` / ``heat_transfer`` recipes: sample geometry
  points and supernodes, sample surface/volume anchors (training) or keep every node
  (inference), rename targets to ``*_target`` and collate.

* :class:`TransolverPipeline` feeds Noether's ``AeroTransolver`` (Phase 3b baseline):
  point-in/point-out on surface (hole) and volume (all) nodes, with per-point features
  ``surface_features`` (hole normal + traction) and ``volume_features`` (boundary-type
  one-hot incl. interior + normal + traction). Transolver has no global conditioning, so
  the normalised traction is broadcast to every point (the fallback of the adaptation plan).

All are referenced from the Noether YAML config by import path (``kind:``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from noether.core.schemas.dataset import DatasetBaseConfig, ModelDataSpecs, PipelineConfig
from noether.data import Dataset, with_normalizers
from noether.data.pipeline import MultiStagePipeline, SampleProcessor
from noether.data.pipeline.collators import (
    ConcatSparseTensorCollator,
    DefaultCollator,
    SparseTensorOffsetCollator,
)
from noether.data.pipeline.sample_processors import (
    PointSamplingSampleProcessor,
    RenameKeysSampleProcessor,
    SupernodeSamplingSampleProcessor,
)

from elasticity_abupt.uq_io import encode_sample_key

GEOMETRY_ITEMS = ["geometry_position", "geometry_features"]


class ElasticityDatasetConfig(DatasetBaseConfig):
    """Configuration of :class:`ElasticityDataset`."""

    kind: str | None = "elasticity_abupt.dataset.ElasticityDataset"
    root: str
    """Directory written by :mod:`elasticity_abupt.export` (contains ``index.json``)."""
    split: str
    """Split name in the index: ``train``, ``val``, ``test``, ``ood`` (held-out geometry
    family) or, in ``index_finetune.json``, ``ft_val`` / ``ft_train_k{k}``."""
    stats_file: str
    """Path of ``norm_stats.json`` (train-split statistics)."""
    index_file: str = "index.json"
    """Index below ``root``; the fine-tuning runs use ``index_finetune.json`` (a superset)."""


class ElasticityDataset(Dataset):
    """Plate-with-holes samples for AB-UPT (geometry / surface / volume / traction)."""

    def __init__(self, dataset_config: ElasticityDatasetConfig) -> None:
        # ``self.config`` must exist before ``super().__init__`` calls fetch_statistics().
        self.config = dataset_config
        super().__init__(dataset_config=dataset_config)
        self.root = Path(dataset_config.root)
        index = json.loads((self.root / dataset_config.index_file).read_text())
        self.sample_ids: list[str] = list(index["splits"][dataset_config.split])
        self.counts: dict[str, dict[str, int]] = index["counts"]

    def fetch_statistics(self) -> dict[str, list[float] | float] | None:
        """Read the run-specific statistics file instead of a class-level ``STATS_FILE``."""
        data = json.loads(Path(self.config.stats_file).read_text())
        return {
            k: [float(x) for x in v] if isinstance(v, list) else float(v) for k, v in data.items()
        }

    def __len__(self) -> int:
        return len(self.sample_ids)

    def pre_getitem(self, idx: int) -> dict[str, Any]:
        """Load the whole sample file once; tensors are forwarded to the ``getitem_*``."""
        path = self.root / f"{self.sample_ids[idx]}.pt"
        return {"sample": torch.load(path, weights_only=True)}

    @with_normalizers
    def getitem_geometry_position(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Boundary-node coordinates ``(Nb, 2)``."""
        return sample["geometry_position"]

    def getitem_geometry_features(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """One-hot boundary type + outward normal ``(Nb, 6)`` (O(1), not normalised)."""
        return sample["geometry_features"]

    @with_normalizers
    def getitem_surface_position(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Hole-boundary node coordinates ``(Nh, 2)``."""
        return sample["surface_position"]

    @with_normalizers
    def getitem_surface_hoop_stress(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Hoop stress at hole nodes ``(Nh, 1)``."""
        return sample["surface_hoop_stress"]

    @with_normalizers
    def getitem_surface_von_mises(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Von Mises stress at hole nodes ``(Nh, 1)``."""
        return sample["surface_von_mises"]

    @with_normalizers
    def getitem_volume_position(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """All node coordinates ``(N, 2)``."""
        return sample["volume_position"]

    @with_normalizers
    def getitem_volume_displacement(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Displacement ``(N, 2)``."""
        return sample["volume_displacement"]

    @with_normalizers
    def getitem_volume_von_mises(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Von Mises stress ``(N, 1)``."""
        return sample["volume_von_mises"]

    @with_normalizers
    def getitem_traction(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Applied traction ``(2,)`` (global conditioning)."""
        return sample["traction"]

    @with_normalizers("volume_position")
    def getitem_query_volume_position(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """FE-stress variant: every node as a volume query ``(N, 2)``."""
        return sample["volume_position"]

    def getitem_sample_key(self, idx: int, **_: Any) -> torch.Tensor:
        """FE-stress variant: integer key of the sample (:func:`uq_io.encode_sample_key`)."""
        return torch.tensor(encode_sample_key(self.sample_ids[idx]), dtype=torch.int64)

    def _broadcast_traction(self, idx: int, sample: dict, n_points: int) -> torch.Tensor:
        """Normalised traction repeated for ``n_points`` points ``(n, 2)``."""
        traction = self.getitem_traction(idx, sample=sample)
        return traction.reshape(1, -1).expand(n_points, -1)

    def getitem_surface_features(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Transolver: hole normal + normalised traction ``(Nh, 4)``."""
        normals = sample["surface_normals"]
        return torch.cat([normals, self._broadcast_traction(idx, sample, len(normals))], dim=1)

    def getitem_volume_features(self, idx: int, *, sample: dict, **_: Any) -> torch.Tensor:
        """Transolver: boundary one-hot (incl. interior) + normal + traction ``(N, 9)``."""
        nodes = sample["volume_node_features"]
        return torch.cat([nodes, self._broadcast_traction(idx, sample, len(nodes))], dim=1)


class ElasticityPipelineConfig(PipelineConfig):
    """Configuration of :class:`ElasticityPipeline`."""

    kind: str = "elasticity_abupt.dataset.ElasticityPipeline"
    data_specs: ModelDataSpecs
    num_geometry_points: int
    """Boundary points fed to the geometry encoder (all, if fewer are available)."""
    num_geometry_supernodes: int
    """Supernodes for supernode pooling; must not exceed the smallest boundary count."""
    num_surface_anchor_points: int | None = None
    """Surface anchors per sample. ``None`` keeps every hole node (inference)."""
    num_volume_anchor_points: int | None = None
    """Volume anchors per sample. ``None`` keeps every node (inference)."""
    seed: int | None = None
    """Seed for deterministic sampling (evaluation); ``None`` = fresh samples each epoch."""


class ElasticityPipeline(MultiStagePipeline):
    """Sampling + collation for AB-UPT with a geometry, a surface and a volume branch."""

    def __init__(self, pipeline_config: ElasticityPipelineConfig, **kwargs: Any) -> None:
        self.cfg = pipeline_config
        specs = pipeline_config.data_specs
        self.targets = {
            domain: [f"{domain}_{field}" for field in spec.output_dims.root]
            for domain, spec in specs.domains.items()
        }
        self.conditioning_keys = (
            list(specs.conditioning_dims.keys()) if specs.conditioning_dims else []
        )
        super().__init__(
            sample_processors=self._sample_processors(),
            collators=self._collators(),
            **kwargs,
        )

    def _seed(self, offset: int) -> int | None:
        return None if self.cfg.seed is None else self.cfg.seed + offset

    def _sample_processors(self) -> list[SampleProcessor]:
        num_anchors = {
            "surface": self.cfg.num_surface_anchor_points,
            "volume": self.cfg.num_volume_anchor_points,
        }
        processors: list[SampleProcessor] = [
            PointSamplingSampleProcessor(
                items=set(GEOMETRY_ITEMS),
                num_points=self.cfg.num_geometry_points,
                seed=self._seed(1),
            ),
            SupernodeSamplingSampleProcessor(
                item="geometry_position",
                num_supernodes=self.cfg.num_geometry_supernodes,
                supernode_idx_key="geometry_supernode_idx",
                seed=self._seed(2),
            ),
        ]
        for offset, (domain, targets) in enumerate(self.targets.items(), start=3):
            if num_anchors.get(domain):
                processors.append(
                    PointSamplingSampleProcessor(
                        items={f"{domain}_position", *targets},
                        num_points=int(num_anchors[domain]),  # type: ignore[arg-type]
                        seed=self._seed(offset),
                    )
                )
            key_map = {f"{domain}_position": f"{domain}_anchor_position"}
            key_map |= {t: f"{t}_target" for t in targets}
            processors.append(RenameKeysSampleProcessor(key_map=key_map))
        return processors

    def _collators(self) -> list[Any]:
        items = [f"{domain}_anchor_position" for domain in self.targets]
        items += [f"{t}_target" for targets in self.targets.values() for t in targets]
        items += self.conditioning_keys
        return [
            DefaultCollator(items=items),
            ConcatSparseTensorCollator(
                items=GEOMETRY_ITEMS, create_batch_idx=True, batch_idx_key="geometry_batch_idx"
            ),
            SparseTensorOffsetCollator(
                item="geometry_supernode_idx", offset_key="geometry_position"
            ),
        ]


class FEStressPipelineConfig(ElasticityPipelineConfig):
    """Configuration of :class:`FEStressPipeline`."""

    kind: str = "elasticity_abupt.dataset.FEStressPipeline"


class FEStressPipeline(ElasticityPipeline):
    """:class:`ElasticityPipeline` plus all-node volume queries and the sample key.

    The FE stress layer needs the displacement at every node, so every node is also a
    volume query; ``DefaultCollator`` stacks them, hence batch size 1 per forward pass
    (gradient accumulation gives the effective batch size).
    """

    FE_ITEMS = ("query_volume_position", "sample_key")

    def _collators(self) -> list[Any]:
        collators = super()._collators()
        default = collators[0]
        return [DefaultCollator(items=[*default.items, *self.FE_ITEMS]), *collators[1:]]


class TransolverPipelineConfig(PipelineConfig):
    """Configuration of :class:`TransolverPipeline`."""

    kind: str = "elasticity_abupt.dataset.TransolverPipeline"
    data_specs: ModelDataSpecs
    num_surface_points: int | None = None
    """Surface points per training sample. ``None`` keeps every hole node (inference)."""
    num_volume_points: int | None = None
    """Volume points per training sample. ``None`` keeps every node (inference)."""
    seed: int | None = None
    """Seed for deterministic sampling (evaluation); ``None`` = fresh samples each epoch."""


class TransolverPipeline(MultiStagePipeline):
    """Point subsampling + collation for Transolver (positions, features, targets)."""

    def __init__(self, pipeline_config: TransolverPipelineConfig, **kwargs: Any) -> None:
        self.cfg = pipeline_config
        self.targets = {
            domain: [f"{domain}_{field}" for field in spec.output_dims.root]
            for domain, spec in pipeline_config.data_specs.domains.items()
        }
        super().__init__(
            sample_processors=self._sample_processors(),
            collators=[DefaultCollator(items=self._items())],
            **kwargs,
        )

    def _sample_processors(self) -> list[SampleProcessor]:
        num_points = {"surface": self.cfg.num_surface_points, "volume": self.cfg.num_volume_points}
        processors: list[SampleProcessor] = []
        for offset, (domain, targets) in enumerate(self.targets.items()):
            if num_points.get(domain):
                processors.append(
                    PointSamplingSampleProcessor(
                        items={f"{domain}_position", f"{domain}_features", *targets},
                        num_points=int(num_points[domain]),  # type: ignore[arg-type]
                        seed=None if self.cfg.seed is None else self.cfg.seed + offset,
                    )
                )
            processors.append(
                RenameKeysSampleProcessor(key_map={t: f"{t}_target" for t in targets})
            )
        return processors

    def _items(self) -> list[str]:
        items = [f"{d}_{kind}" for d in self.targets for kind in ("position", "features")]
        return items + [f"{t}_target" for targets in self.targets.values() for t in targets]
