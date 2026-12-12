"""Few-shot fine-tuning experiment: pool splits, training variant and evaluation."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from elasticity_abupt import finetune, finetune_eval, report
from elasticity_abupt.splits import make_splits
from elasticity_abupt.train import (
    apply_variant,
    load_project_config,
    params_for,
    resolve_experiment,
    run_id_for,
    run_shots,
    with_shots,
)
from synthetic_eval_data import SplitSpec, make_synthetic_run, write_direct_method

REPO = Path(__file__).resolve().parents[1]
EXPERIMENT = REPO / "configs" / "noether" / "abupt_elasticity.yaml"


@pytest.fixture(scope="module")
def project() -> dict:
    return load_project_config([REPO / "config" / "config.yaml"])


@pytest.fixture(scope="module")
def ft_splits(project: dict) -> dict:
    return make_finetune_splits_for(project)


def make_finetune_splits_for(project: dict, seed: int | None = None) -> dict:
    seed = project["seed"] if seed is None else seed
    splits = make_splits({**project, "seed": seed})
    return finetune.make_finetune_splits(seed, project["finetune"], splits)


def test_pool_is_new_and_disjoint_from_every_split(project: dict, ft_splits: dict) -> None:
    ft = project["finetune"]
    used = {s for ids in make_splits(project).values() for s in ids}
    assert ft_splits["pool"] == [f"C{i:04d}" for i in range(100, 150)]
    assert not used & set(ft_splits["pool"])  # in particular not the OOD test set
    assert len(ft_splits["ft_val"]) == ft["n_val"]
    assert len(ft_splits["ft_train"]) == ft["pool_size"] - ft["n_val"]
    assert not set(ft_splits["ft_val"]) & set(ft_splits["ft_train"])
    assert set(ft_splits["ft_val"]) | set(ft_splits["ft_train"]) == set(ft_splits["pool"])


def test_shots_are_nested_and_epochs_about_half_c(project: dict, ft_splits: dict) -> None:
    shots = [int(k) for k in project["finetune"]["shots"]]
    replay = make_splits(project)["train"]
    for small, large in itertools.pairwise(shots):
        assert set(ft_splits["shots"][str(small)]) < set(ft_splits["shots"][str(large)])
    for k in shots:
        train = ft_splits["train"][str(k)]
        c_ids = [s for s in train if s.startswith("C")]
        assert train[: len(replay)] == replay  # full A+B replay
        assert set(c_ids) == set(ft_splits["shots"][str(k)])
        assert len(c_ids) == k * ft_splits["repeats"][str(k)]
        assert len(c_ids) / len(train) == pytest.approx(project["finetune"]["c_fraction"], abs=0.02)


def test_finetune_splits_deterministic_and_seed_dependent(project: dict) -> None:
    assert make_finetune_splits_for(project) == make_finetune_splits_for(project)
    assert (
        make_finetune_splits_for(project, 1)["ft_val"]
        != make_finetune_splits_for(project, 2)["ft_val"]
    )


def test_pool_overlapping_the_test_set_is_rejected(project: dict) -> None:
    ft = {**project["finetune"], "pool_start": 90}
    with pytest.raises(ValueError, match="overlaps"):
        finetune.make_finetune_splits(project["seed"], ft, make_splits(project))
    with pytest.raises(ValueError, match="exceeds"):
        finetune.make_finetune_splits(
            project["seed"], {**project["finetune"], "shots": [45]}, make_splits(project)
        )


def test_c_repeats() -> None:
    assert finetune.c_repeats(5, 400, 0.5) == 80
    assert finetune.c_repeats(40, 400, 0.5) == 10
    assert finetune.c_repeats(400, 10, 0.5) == 1  # never zero
    with pytest.raises(ValueError):
        finetune.c_repeats(5, 400, 1.0)


def test_export_finetune_extends_the_index(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    written = []

    def fake_export(raw_dir, sid, out_dir):
        written.append(sid)
        return {"n_nodes": 10, "n_hole": 5, "n_boundary": 7}

    monkeypatch.setattr(finetune, "export_sample", fake_export)
    index = {"splits": {"train": ["A0000"], "ood": ["C0000"]}, "counts": {"A0000": {}}}
    ft_splits = {
        "pool": ["C0005", "C0006"],
        "ft_val": ["C0006"],
        "train": {"1": ["A0000", "C0005"]},
    }
    out = finetune.export_finetune(tmp_path, ft_splits, index, tmp_path)
    assert written == ["C0005", "C0006"]
    assert out["splits"]["train"] == ["A0000"] and out["splits"]["ood"] == ["C0000"]
    assert out["splits"]["ft_val"] == ["C0006"]
    assert out["splits"]["ft_train_k1"] == ["A0000", "C0005"]
    assert set(out["counts"]) == {"A0000", "C0005", "C0006"}


def test_finetune_variant_config(project: dict, tmp_path: Path) -> None:
    """Initialised from the plain member, own schedule, ft splits, unchanged model/loss."""
    run = with_shots(project, 10)
    ft = project["finetune"]
    params = params_for("finetune", run, tmp_path, tmp_path / "models", seed=3)
    assert params["run_id"] == run_id_for("finetune", 3, 10) == "finetune_k10_seed3"
    assert (params["max_epochs"], params["lr"]) == (ft["max_epochs"], ft["lr"])
    plain = resolve_experiment(EXPERIMENT, params)
    config = apply_variant(plain, "finetune", run)
    (init,) = config["model"]["initializers"]
    assert init["run_id"] == "seed3"
    assert init["checkpoint_tag"] == project["training"]["checkpoint"]
    assert config["datasets"]["train"]["split"] == "ft_train_k10"
    assert config["datasets"]["val"]["split"] == "ft_val"
    assert {ds["index_file"] for ds in config["datasets"].values()} == {"index_finetune.json"}
    assert config["trainer"] == plain["trainer"]  # same loss, weights, precision, callbacks
    assert {k: v for k, v in config["model"].items() if k != "initializers"} == plain["model"]
    with pytest.raises(ValueError):
        run_shots(project)  # the config lists every shot; a run needs exactly one


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """k = 0 (ensemble) and k = 2 as direct methods with known spread-to-error ratios."""
    root = tmp_path_factory.mktemp("ft")
    specs = {
        "val": SplitSpec("A", 3, 0.02, 0.02),
        "test": SplitSpec("A", 4, 0.02, 0.02),
        "ood": SplitSpec("C", 4, 0.2, 0.1),
    }
    synth = make_synthetic_run(root, specs=specs)
    write_direct_method(synth, "ensemble", std_factor=0.5)
    write_direct_method(synth, "finetune_k2", std_factor=0.25, bias=0.02)
    ft = {"ft_train": ["C0010", "C0011"], "ft_val": ["C0012"], "repeats": {"2": 3}}
    (synth.data_dir / "splits_finetune.json").write_text(json.dumps(ft))
    out = synth.results_dir / "finetune" / "finetune.json"
    finetune_eval.main(
        [
            "--data-dir", str(synth.data_dir), "--results-dir", str(synth.results_dir),
            "--shots", "0", "2", "--out", str(out), "--calibration-split", "val",
            "--bootstrap", "50",
        ]
    )  # fmt: skip
    assert (synth.results_dir / "figures" / "finetune_vs_k.png").exists()
    assert (synth.results_dir / "per_sample" / "finetune_k2.csv").exists()
    return json.loads(out.read_text())


def test_spread_to_error_ratio_known_values(evaluated: dict) -> None:
    """Direct methods: std = f * |error| (+1e-6), so the pooled ratio is ~f."""
    for k, factor in (("0", 0.5), ("2", 0.25)):
        for group in ("id", "ood"):
            for field in finetune_eval.SPREAD_FIELDS:
                entry = evaluated["results"][k]["spread_to_error"][group][field]
                assert entry["ratio"] == pytest.approx(factor, rel=1e-3)
                assert entry["ci"][0] <= entry["ratio"] <= entry["ci"][1]


def test_finetune_json_reuses_the_method_evaluation(evaluated: dict) -> None:
    assert evaluated["shots"] == [0, 2]
    assert evaluated["methods"] == {"0": "ensemble", "2": "finetune_k2"}
    ood = evaluated["results"]["2"]["splits"]["ood"]
    expected = 3 * 0.02 * np.linspace(0.5, 1.5, 4)  # write_direct_method: x3 bias on OOD
    assert ood["rel_l2"]["volume/von_mises"]["mean"] == pytest.approx(expected.mean())
    assert "coverage_calibrated" in ood
    assert evaluated["results"]["2"]["calibration"]["split"] == "val"


def test_finetune_tables_render(evaluated: dict) -> None:
    metrics = {"finetune": evaluated}
    for table in (report.finetune_accuracy_table, report.finetune_uncertainty_table):
        lines = table(metrics)
        assert len(lines) == 2 + len(evaluated["shots"])
        assert lines[2].startswith("| 0 |") and lines[3].startswith("| 2 |")
    assert report.finetune_accuracy_table({}) == []
