"""Transolver baseline (Phase 3b): features, pipeline, forward/backward, parameter count."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from noether.modeling.models.aerodynamics import AeroTransolver, AeroTransolverConfig

from elasticity_abupt.dataset import (
    ElasticityDataset,
    ElasticityDatasetConfig,
    TransolverPipeline,
    TransolverPipelineConfig,
)
from elasticity_abupt.export import NODE_FEATURE_DIM, node_features
from elasticity_abupt.train import (
    build_params,
    build_transolver_params,
    count_parameters,
    load_project_config,
    resolve_experiment,
)
from synthetic_samples import write_exported_dataset

pytestmark = pytest.mark.noether

REPO = Path(__file__).resolve().parents[1]


def _project(smoke: bool) -> dict[str, Any]:
    files = [REPO / "config" / "config.yaml"]
    if smoke:
        files.append(REPO / "config" / "smoke.yaml")
    return load_project_config(files)


def _transolver_config(data_dir: Path, smoke: bool = True) -> dict[str, Any]:
    project = _project(smoke)
    params = build_transolver_params(project, data_dir, data_dir / "models", seed=0)
    return resolve_experiment(REPO / project["transolver"]["experiment"], params)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    data = write_exported_dataset(tmp_path_factory.mktemp("data"), {"A": 4, "B": 3, "C": 2})
    return data, _transolver_config(data)


def _dataset(config: dict[str, Any], split: str) -> ElasticityDataset:
    ds_cfg = dict(config["datasets"]["train"]) | {"split": split, "pipeline": None}
    dataset = ElasticityDataset(ElasticityDatasetConfig(**ds_cfg))
    dataset.pipeline = TransolverPipeline(TransolverPipelineConfig(**config["pipeline"]))
    return dataset


def test_node_features_one_hot_and_normals() -> None:
    ids, types = np.array([0, 2]), np.array([1, 3])
    normals = np.array([[1.0, 0.0], [0.0, -1.0]])
    feats = node_features(4, ids, types, normals)
    assert feats.shape == (4, NODE_FEATURE_DIM)
    np.testing.assert_array_equal(feats[:, :5].sum(axis=1), 1.0)  # exactly one category
    np.testing.assert_array_equal(feats[[1, 3], 0], 1.0)  # interior
    assert feats[0, 1 + 1] == 1.0 and feats[2, 1 + 3] == 1.0
    np.testing.assert_array_equal(feats[2, 5:], [0.0, -1.0])
    np.testing.assert_array_equal(feats[1, 5:], 0.0)


def test_point_features_carry_normalised_traction(setup: tuple[Path, dict]) -> None:
    _, config = setup
    item = _dataset(config, "train")[0]
    n, nh = item["volume_position"].shape[0], item["surface_position"].shape[0]
    assert item["volume_features"].shape == (n, NODE_FEATURE_DIM + 2)
    assert item["surface_features"].shape == (nh, 4)
    for feats in (item["volume_features"], item["surface_features"]):
        torch.testing.assert_close(feats[:, -2:], item["traction"].expand(len(feats), -1))


def test_pipeline_forward_backward(setup: tuple[Path, dict]) -> None:
    _, config = setup
    dataset = _dataset(config, "train")
    batch = dataset.pipeline([dataset[0], dataset[1]])
    n_surface, n_volume = (
        config["pipeline"]["num_surface_points"],
        config["pipeline"]["num_volume_points"],
    )
    assert batch["surface_position"].shape == (2, n_surface, 2)
    assert batch["volume_features"].shape == (2, n_volume, NODE_FEATURE_DIM + 2)
    fields = {k: v for k, v in config["model"].items() if k != "optimizer_config"}
    model = AeroTransolver(model_config=AeroTransolverConfig(**fields))
    out = model(**{k: batch[k] for k in config["model"]["forward_properties"]})
    assert out["surface_hoop_stress"].shape == (2, n_surface, 1)
    assert out["volume_displacement"].shape == (2, n_volume, 2)
    loss = sum(((out[k] - batch[f"{k}_target"]) ** 2).mean() for k in out)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_inference_pipeline_keeps_all_nodes(setup: tuple[Path, dict]) -> None:
    _, config = setup
    dataset = _dataset(config, "test")
    pipe_cfg = dict(config["eval_pipeline"]) | {
        "num_surface_points": None,
        "num_volume_points": None,
    }
    dataset.pipeline = TransolverPipeline(TransolverPipelineConfig(**pipe_cfg))
    item = dataset[0]
    batch = dataset.pipeline([item])
    assert batch["volume_position"].shape[1] == item["volume_position"].shape[0]
    assert batch["surface_position"].shape[1] == item["surface_position"].shape[0]


def test_full_config_parameter_count_matches_abupt(tmp_path: Path) -> None:
    """Spec: Transolver with a parameter count comparable to AB-UPT (within 5 %)."""
    project = _project(smoke=False)
    t_cfg = _transolver_config(tmp_path, smoke=False)
    a_params = build_params(project, tmp_path, tmp_path / "models", seed=0)
    a_cfg = resolve_experiment(REPO / project["model"]["experiment"], a_params)
    n_t, n_a = count_parameters(t_cfg["model"]), count_parameters(a_cfg["model"])
    assert abs(n_t - n_a) / n_a < 0.05
