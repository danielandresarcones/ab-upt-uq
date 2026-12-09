"""Noether dataset + pipeline for the elasticity problem."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from elasticity_abupt.export import GEOMETRY_FEATURE_DIM
from noether_helpers import make_dataset, smoke_config
from synthetic_samples import write_exported_dataset

pytestmark = pytest.mark.noether


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, dict]:
    data = write_exported_dataset(tmp_path_factory.mktemp("data"), {"A": 4, "B": 3, "C": 2})
    config, params = smoke_config(data, data / "models")
    return data, config, params


def test_item_shapes_and_normalisation(setup: tuple[Path, dict, dict]) -> None:
    data, config, _ = setup
    dataset = make_dataset(config, "train")
    index = json.loads((data / "noether" / "index.json").read_text())
    assert len(dataset) == len(index["splits"]["train"])
    item = dataset[0]
    counts = index["counts"][dataset.sample_ids[0]]
    n, nh, nb = counts["n_nodes"], counts["n_hole"], counts["n_boundary"]
    assert item["volume_position"].shape == (n, 2)
    assert item["volume_displacement"].shape == (n, 2)
    assert item["volume_von_mises"].shape == (n, 1)
    assert item["surface_position"].shape == (nh, 2)
    assert item["surface_hoop_stress"].shape == (nh, 1)
    assert item["geometry_position"].shape == (nb, 2)
    assert item["geometry_features"].shape == (nb, GEOMETRY_FEATURE_DIM)
    assert item["traction"].shape == (2,)
    # positions scaled to [0, 1000] (x) / [0, 500] (y); fields standardised
    assert (
        float(item["volume_position"].min()) >= 0.0
        and float(item["volume_position"].max()) <= 1000.0
    )
    assert float(item["volume_position"][:, 1].max()) <= 500.0 + 1e-3
    vm = torch.cat([dataset[i]["volume_von_mises"] for i in range(len(dataset))])
    assert abs(float(vm.mean())) < 1e-3 and abs(float(vm.std()) - 1.0) < 1e-2
    # de-normalisation inverts the normaliser
    raw = torch.load(data / "noether" / f"{dataset.sample_ids[0]}.pt", weights_only=True)
    back = dataset.denormalize("volume_von_mises", item["volume_von_mises"])
    torch.testing.assert_close(back, raw["volume_von_mises"], rtol=1e-4, atol=1e-5)


def test_training_batch_shapes(setup: tuple[Path, dict, dict]) -> None:
    _, config, params = setup
    dataset = make_dataset(config, "train")
    batch = dataset.pipeline([dataset[0], dataset[1]])
    s, v, g = (
        params["num_surface_anchor_points"],
        params["num_volume_anchor_points"],
        params["num_geometry_supernodes"],
    )
    assert batch["surface_anchor_position"].shape == (2, s, 2)
    assert batch["surface_hoop_stress_target"].shape == (2, s, 1)
    assert batch["surface_von_mises_target"].shape == (2, s, 1)
    assert batch["volume_anchor_position"].shape == (2, v, 2)
    assert batch["volume_displacement_target"].shape == (2, v, 2)
    assert batch["traction"].shape == (2, 2)
    n_geo = batch["geometry_position"].shape[0]
    assert batch["geometry_features"].shape == (n_geo, GEOMETRY_FEATURE_DIM)
    assert batch["geometry_batch_idx"].shape == (n_geo,)
    assert batch["geometry_supernode_idx"].shape == (2 * g,)
    # supernode indices of the second sample are offset into the concatenated tensor
    assert int(batch["geometry_supernode_idx"][g:].min()) >= int(
        (batch["geometry_batch_idx"] == 0).sum()
    )


def test_inference_pipeline_keeps_every_node_in_order(setup: tuple[Path, dict, dict]) -> None:
    _, config, _ = setup
    infer = dict(
        config["eval_pipeline"], num_surface_anchor_points=None, num_volume_anchor_points=None
    )
    config = dict(config, infer_pipeline=infer)
    dataset = make_dataset(config, "ood", pipeline_key="infer_pipeline")
    item = dataset[0]
    batch = dataset.pipeline([item])
    torch.testing.assert_close(batch["volume_anchor_position"][0], item["volume_position"])
    torch.testing.assert_close(batch["surface_anchor_position"][0], item["surface_position"])
