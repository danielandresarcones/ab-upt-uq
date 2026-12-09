"""AB-UPT model: forward/backward on CPU, all-node inference, end-to-end train + predict."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import h5py
import pytest
import torch

from elasticity_abupt.callbacks import chunked_query_inference, select_anchor_indices
from elasticity_abupt.train import check_anchor_counts, load_project_config
from noether_helpers import EXPERIMENT, REPO, make_dataset, make_model, smoke_config
from synthetic_samples import write_exported_dataset

pytestmark = pytest.mark.noether

GEOMETRY_KEYS = (
    "geometry_position",
    "geometry_features",
    "geometry_supernode_idx",
    "geometry_batch_idx",
)


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict, dict]:
    data = write_exported_dataset(tmp_path_factory.mktemp("data"), {"A": 4, "B": 3, "C": 2})
    config, params = smoke_config(data, data / "models")
    return data, config, params


def test_forward_backward_cpu(setup: tuple[Path, dict, dict]) -> None:
    _, config, params = setup
    torch.manual_seed(0)
    model = make_model(config)
    dataset = make_dataset(config, "train")
    batch = dataset.pipeline([dataset[0], dataset[1]])
    inputs = {k: batch[k] for k in config["model"]["forward_properties"]}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    # The traction conditioning uses zero-initialised (adaLN-zero) gates, so the geometry
    # branch only receives gradient after the gates moved: take two steps first.
    for _ in range(3):
        optimizer.zero_grad()
        out = model(**inputs)
        loss = sum(
            torch.nn.functional.mse_loss(out[k], batch[f"{k}_target"])
            for k in params["loss_weights"]
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        optimizer.step()
    assert out["surface_hoop_stress"].shape == (2, params["num_surface_anchor_points"], 1)
    assert out["volume_displacement"].shape == (2, params["num_volume_anchor_points"], 2)
    assert torch.isfinite(loss)
    # geometry features reach the encoder
    assert model.backbone.encoder.feature_projection.project.weight.grad.abs().sum() > 0


def test_inference_on_all_nodes_larger_than_anchor_count(setup: tuple[Path, dict, dict]) -> None:
    _, config, params = setup
    torch.manual_seed(0)
    model = make_model(config).eval()
    infer = dict(
        config["eval_pipeline"], num_surface_anchor_points=None, num_volume_anchor_points=None
    )
    dataset = make_dataset(dict(config, infer_pipeline=infer), "ood", pipeline_key="infer_pipeline")
    batch = dataset.pipeline([dataset[0]])
    n_nodes = batch["volume_anchor_position"].shape[1]
    n_anchor = params["num_volume_anchor_points"]
    assert n_nodes > 4 * n_anchor  # the mesh is much larger than the anchor set

    generator = torch.Generator().manual_seed(0)
    base = {k: batch[k] for k in (*GEOMETRY_KEYS, "traction")}
    queries = {}
    for domain, n in (("surface", params["num_surface_anchor_points"]), ("volume", n_anchor)):
        pos = batch[f"{domain}_anchor_position"]
        base[f"{domain}_anchor_position"] = pos[
            :, select_anchor_indices(pos.shape[1], n, generator)
        ]
        queries[domain] = pos
    with torch.no_grad():
        small = chunked_query_inference(model, base, queries, 100, contextlib.nullcontext())
        large = chunked_query_inference(model, base, queries, 10_000, contextlib.nullcontext())
    assert small["volume_von_mises"].shape == (1, n_nodes, 1)
    assert small["volume_displacement"].shape == (1, n_nodes, 2)
    assert small["surface_hoop_stress"].shape == (1, queries["surface"].shape[1], 1)
    # queries attend only to anchors: chunking must not change any prediction
    for key in small:
        torch.testing.assert_close(small[key], large[key], rtol=1e-4, atol=1e-5)


def test_train_and_predict_end_to_end(tmp_path: Path) -> None:
    """Smoke config, CPU: Noether training run + all-node predictions (contract §5)."""
    from elasticity_abupt.predict import predict_member
    from elasticity_abupt.train import train_member

    data = write_exported_dataset(tmp_path / "data", {"A": 4, "B": 3, "C": 2})
    project = load_project_config([REPO / "config" / "config.yaml", REPO / "config" / "smoke.yaml"])
    project["training"]["max_epochs"] = 1
    models, results = tmp_path / "results" / "models", tmp_path / "results"
    summary = train_member(project, EXPERIMENT, data, models, seed=0)
    assert summary["num_parameters"] > 0
    assert (models / "seed0" / "train" / "checkpoints").is_dir()
    sentinel = predict_member(project, EXPERIMENT, data, models, results, 0, ["test", "ood"])
    assert sentinel == results / "predictions" / "seed0" / "done.txt"
    splits = json.loads((data / "splits.json").read_text())
    for split in ("test", "ood"):
        for sid in splits[split]:
            with (
                h5py.File(results / "predictions" / "seed0" / split / f"{sid}.h5") as pred,
                h5py.File(data / "raw" / sid[0] / f"{sid}.h5") as raw,
            ):
                n, nh = len(raw["mesh/nodes"]), len(raw["hole/node_ids"])
                assert pred["volume/displacement"].shape == (n, 2)
                assert pred["volume/von_mises"].shape == (n,)
                assert pred["surface/hoop_stress"].shape == (nh,)
                assert pred["surface/von_mises"].shape == (nh,)
                assert pred.attrs["split"] == split and pred.attrs["sample_id"] == sid


def test_anchor_counts_are_checked_against_smallest_sample(setup: tuple[Path, dict, dict]) -> None:
    data, _, params = setup
    index = json.loads((data / "noether" / "index.json").read_text())
    check_anchor_counts(index, params)  # smoke config fits the synthetic meshes
    too_many = dict(params, num_surface_anchor_points=10_000)
    with pytest.raises(ValueError, match="num_surface_anchor_points"):
        check_anchor_counts(index, too_many)
