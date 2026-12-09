"""Train/val/test/OOD split manifest (contract §2).

ID families (``splits.id_families``) are split *per family* by a seeded permutation of
their sample indices into train/val/test with ``splits.fractions``. Validation and test
sizes are ``max(1, round(fraction * n))`` (so the smoke run still has non-empty val and
test sets); the remainder is training data. OOD families (``splits.ood_families``)
appear only under ``"ood"``. IDs are sorted within each split.

Command line::

    python -m elasticity_abupt.splits --config config/config.yaml --out data/full/splits.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import FAMILIES

#: Spawn-key offset that separates split permutations from per-sample seeds.
_SPLIT_KEY = 1_000


def split_counts(n: int, fractions: list[float]) -> tuple[int, int, int]:
    """Number of (train, val, test) samples for a family with ``n`` samples."""
    if n < 3:
        raise ValueError(f"Need at least 3 samples per ID family, got {n}")
    _, f_val, f_test = fractions
    n_val = max(1, round(f_val * n))
    n_test = max(1, round(f_test * n))
    return n - n_val - n_test, n_val, n_test


def _family_permutation(seed: int, family: str, n: int) -> np.ndarray:
    """Deterministic permutation of ``range(n)`` for ``family``."""
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(_SPLIT_KEY, FAMILIES.index(family)))
    return np.random.default_rng(ss).permutation(n)


def make_splits(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Build the split manifest from the config (``seed``, ``samples``, ``splits``)."""
    scfg, counts = cfg["splits"], cfg["samples"]
    out: dict[str, list[str]] = {"train": [], "val": [], "test": [], "ood": []}
    for family in scfg["id_families"]:
        n = int(counts[family])
        n_train, n_val, _ = split_counts(n, scfg["fractions"])
        perm = _family_permutation(int(cfg["seed"]), family, n)
        parts = {
            "train": perm[:n_train],
            "val": perm[n_train : n_train + n_val],
            "test": perm[n_train + n_val :],
        }
        for name, idx in parts.items():
            out[name].extend(f"{family}{i:04d}" for i in sorted(idx))
    for family in scfg["ood_families"]:
        out["ood"].extend(f"{family}{i:04d}" for i in range(int(counts[family])))
    return out


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    from .generate import load_config

    ap = argparse.ArgumentParser(description="Write the split manifest (contract §2).")
    ap.add_argument("--config", action="append", required=True, help="YAML config (repeatable)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    splits = make_splits(load_config(args.config))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(splits, indent=1) + "\n")
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
