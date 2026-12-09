"""Tests for ensemble aggregation (contract §5 -> §7)."""

from pathlib import Path

import numpy as np
import pytest

from elasticity_abupt import ensemble
from elasticity_abupt.uq_io import (
    FIELDS,
    member_prediction_path,
    method_output_path,
    raw_sample_path,
    read_member_prediction,
    read_method_output,
)
from synthetic_eval_data import make_synthetic_run, read_truth


def _members(values: list[float]) -> list[dict[str, np.ndarray]]:
    return [
        {
            "volume/displacement": np.full((3, 2), v),
            "volume/von_mises": np.full(3, v),
            "surface/hoop_stress": np.full(2, -v),
            "surface/von_mises": np.full(2, v),
        }
        for v in values
    ]


def test_aggregate_members_population_std() -> None:
    mean, std = ensemble.aggregate_members(_members([1.0, 3.0]))
    assert set(mean) == set(FIELDS)
    np.testing.assert_allclose(mean["volume/von_mises"], 2.0)
    np.testing.assert_allclose(std["volume/von_mises"], 1.0)  # population std of {1, 3}
    np.testing.assert_allclose(mean["surface/hoop_stress"], -2.0)
    assert std["volume/displacement"].shape == (3, 2)


def test_aggregate_members_unbiased_std() -> None:
    _, std = ensemble.aggregate_members(_members([1.0, 3.0]), ddof=1)
    np.testing.assert_allclose(std["volume/von_mises"], np.sqrt(2.0))
    with pytest.raises(ValueError):
        ensemble.aggregate_members(_members([1.0]), ddof=1)


def test_aggregate_ensemble_writes_contract_files(tmp_path: Path) -> None:
    synth = make_synthetic_run(tmp_path, seeds=(0, 1, 2))
    ensemble.main(
        [
            "--results-dir",
            str(synth.results_dir),
            "--splits-file",
            str(synth.data_dir / "splits.json"),
            "--seeds",
            "0",
            "1",
            "2",
        ]
    )
    method_dir = synth.results_dir / "methods" / "ensemble"
    assert (method_dir / "done.txt").exists()
    for split in ("test", "ood"):
        for sample_id in synth.splits[split]:
            out = read_method_output(method_output_path(method_dir, split, sample_id))
            assert (out.method, out.split, out.sample_id) == ("ensemble", split, sample_id)
            members = [
                read_member_prediction(
                    member_prediction_path(synth.results_dir, s, split, sample_id)
                )
                for s in (0, 1, 2)
            ]
            truth = read_truth(raw_sample_path(synth.data_dir, sample_id))
            for name in FIELDS:
                stack = np.stack([m[name] for m in members])
                np.testing.assert_allclose(out.mean[name], stack.mean(0))
                np.testing.assert_allclose(out.std[name], stack.std(0))
                assert out.mean[name].shape == truth[name].shape
