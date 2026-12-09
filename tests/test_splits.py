"""Split manifest correctness (contract §2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from elasticity_abupt.splits import main, make_splits, split_counts

ROOT = Path(__file__).parents[1]


def _cfg(seed: int = 1234, a: int = 250, b: int = 250, c: int = 100) -> dict:
    return {
        "seed": seed,
        "samples": {"A": a, "B": b, "C": c},
        "splits": {"id_families": ["A", "B"], "ood_families": ["C"], "fractions": [0.8, 0.1, 0.1]},
    }


def test_full_sizes_and_per_family_fractions() -> None:
    s = make_splits(_cfg())
    assert {k: len(v) for k, v in s.items()} == {"train": 400, "val": 50, "test": 50, "ood": 100}
    for fam in "AB":
        assert sum(i.startswith(fam) for i in s["train"]) == 200
        assert sum(i.startswith(fam) for i in s["val"]) == 25
        assert sum(i.startswith(fam) for i in s["test"]) == 25


def test_disjoint_complete_and_ood_only_c() -> None:
    s = make_splits(_cfg())
    id_sets = [set(s[k]) for k in ("train", "val", "test")]
    assert not (id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2])
    assert set().union(*id_sets) == {f"{f}{i:04d}" for f in "AB" for i in range(250)}
    assert all(i.startswith("C") for i in s["ood"]) and len(set(s["ood"])) == 100
    assert not any(i.startswith("C") for k in ("train", "val", "test") for i in s[k])


def test_deterministic_and_seed_dependent() -> None:
    assert make_splits(_cfg()) == make_splits(_cfg())
    assert make_splits(_cfg(seed=1))["test"] != make_splits(_cfg(seed=2))["test"]


def test_smoke_sizes_keep_val_and_test_nonempty() -> None:
    assert split_counts(5, [0.8, 0.1, 0.1]) == (3, 1, 1)
    s = make_splits(_cfg(a=5, b=5, c=5))
    assert {k: len(v) for k, v in s.items()} == {"train": 6, "val": 2, "test": 2, "ood": 5}
    with pytest.raises(ValueError):
        split_counts(2, [0.8, 0.1, 0.1])


def test_cli_writes_manifest(tmp_path) -> None:
    out = tmp_path / "splits.json"
    main(["--config", str(ROOT / "config/config.yaml"), "--out", str(out)])
    assert json.loads(out.read_text()) == make_splits(_cfg())
