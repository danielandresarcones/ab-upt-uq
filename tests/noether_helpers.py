"""Shared helpers for the Noether-based tests (resolved smoke config, dataset, batches)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from noether.core.schemas.models import AnchorBranchedUPTConfig

from elasticity_abupt.dataset import (
    ElasticityDataset,
    ElasticityDatasetConfig,
    ElasticityPipeline,
    ElasticityPipelineConfig,
)
from elasticity_abupt.model import ElasticityABUPT
from elasticity_abupt.train import build_params, load_project_config, resolve_experiment

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = REPO / "configs" / "noether" / "abupt_elasticity.yaml"


def smoke_config(data_dir: Path, models_dir: Path, seed: int = 0) -> tuple[dict, dict]:
    """Resolved Noether experiment + params for the smoke project config."""
    project = load_project_config([REPO / "config" / "config.yaml", REPO / "config" / "smoke.yaml"])
    params = build_params(project, data_dir, models_dir, seed)
    return resolve_experiment(EXPERIMENT, params), params


def make_dataset(config: dict, split: str, pipeline_key: str = "pipeline") -> ElasticityDataset:
    """Dataset of ``split`` with the pipeline ``pipeline_key`` of the resolved config."""
    ds_cfg: dict[str, Any] = dict(config["datasets"]["train"])
    ds_cfg.update(split=split, pipeline=None)
    dataset = ElasticityDataset(ElasticityDatasetConfig(**ds_cfg))
    dataset.pipeline = ElasticityPipeline(ElasticityPipelineConfig(**config[pipeline_key]))
    return dataset


def make_model(config: dict) -> ElasticityABUPT:
    """Untrained model from the resolved config (no optimizer)."""
    model_cfg = {k: v for k, v in config["model"].items() if k != "optimizer_config"}
    return ElasticityABUPT(model_config=AnchorBranchedUPTConfig(**model_cfg))
