"""Export of raw FE samples to the Noether dataset format + train-only statistics."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from elasticity_abupt.export import (
    GEOMETRY_FEATURE_DIM,
    SAMPLE_KEYS,
    export_dataset,
    raw_sample_path,
    read_raw_sample,
)
from synthetic_samples import write_synthetic_dataset

pytestmark = pytest.mark.noether


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = tmp_path_factory.mktemp("data")
    write_synthetic_dataset(data, {"A": 4, "B": 3, "C": 2})
    export_dataset(data / "raw", data / "splits.json", data / "noether", data / "norm_stats.json")
    return data


def test_round_trip_matches_raw(exported: Path) -> None:
    splits = json.loads((exported / "splits.json").read_text())
    for sid in splits["train"] + splits["ood"]:
        sample = torch.load(exported / "noether" / f"{sid}.pt", weights_only=True)
        assert set(sample) == set(SAMPLE_KEYS)
        assert all(t.dtype == torch.float32 for t in sample.values())
        with h5py.File(raw_sample_path(exported / "raw", sid)) as f:
            nodes = f["mesh/nodes"][:]
            np.testing.assert_allclose(sample["volume_position"], nodes, rtol=1e-6)
            np.testing.assert_allclose(
                sample["surface_position"], nodes[f["hole/node_ids"][:]], rtol=1e-6
            )
            np.testing.assert_allclose(
                sample["geometry_position"], nodes[f["boundary/node_ids"][:]], rtol=1e-6
            )
            np.testing.assert_allclose(
                sample["volume_von_mises"][:, 0], f["fields/von_mises"][:], rtol=1e-6
            )
            np.testing.assert_allclose(
                sample["surface_hoop_stress"][:, 0], f["hole_fields/hoop_stress"][:], rtol=1e-6
            )
            np.testing.assert_allclose(sample["traction"], f["load/traction"][:], rtol=1e-6)
            btype = f["boundary/type"][:]
        feats = sample["geometry_features"].numpy()
        assert feats.shape[1] == GEOMETRY_FEATURE_DIM
        np.testing.assert_array_equal(feats[:, :4].argmax(1), btype)
        np.testing.assert_allclose(np.linalg.norm(feats[:, 4:], axis=1), 1.0, rtol=1e-5)


def test_index_lists_splits_and_counts(exported: Path) -> None:
    index = json.loads((exported / "noether" / "index.json").read_text())
    splits = json.loads((exported / "splits.json").read_text())
    for split in ("train", "val", "test", "ood"):
        assert index["splits"][split] == splits[split]
    sid = splits["test"][0]
    sample = read_raw_sample(raw_sample_path(exported / "raw", sid))
    assert index["counts"][sid]["n_nodes"] == len(sample["volume_position"])
    assert index["counts"][sid]["n_hole"] == len(sample["surface_position"])


def test_norm_stats_use_train_split_only(exported: Path) -> None:
    stats = json.loads((exported / "norm_stats.json").read_text())
    splits = json.loads((exported / "splits.json").read_text())
    train = [read_raw_sample(raw_sample_path(exported / "raw", s)) for s in splits["train"]]
    assert stats["num_train_samples"] == len(train)
    for key in ("volume_displacement", "volume_von_mises", "surface_hoop_stress", "traction"):
        pooled = np.concatenate([np.atleast_2d(s[key]) for s in train])
        np.testing.assert_allclose(stats[f"{key}_mean"], pooled.mean(0), rtol=1e-8)
        np.testing.assert_allclose(stats[f"{key}_std"], pooled.std(0), rtol=1e-6)
    everything = [
        read_raw_sample(raw_sample_path(exported / "raw", s))
        for s in splits["train"] + splits["val"] + splits["test"] + splits["ood"]
    ]
    all_vm = np.concatenate([s["volume_von_mises"] for s in everything])
    assert not np.isclose(stats["volume_von_mises_mean"][0], all_vm.mean())
    assert stats["raw_pos_min"] == [pytest.approx(-0.02)]  # 1 % margin of the 2.0 range
    assert stats["raw_pos_max"] == [pytest.approx(2.02)]
