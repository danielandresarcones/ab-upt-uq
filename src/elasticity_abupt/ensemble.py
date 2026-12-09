"""Deep-ensemble aggregation: member predictions (§5) -> UQ method output (§7).

The ensemble is treated as a uniform mixture of its M point predictors. Per node and
field component the predictive mean is the member average and the predictive standard
deviation is the *population* standard deviation of the member predictions
(``ddof = 0``, the spread of the uniform mixture). ``ddof = 1`` (unbiased variance) is
available via ``config.ensemble.std_ddof``; with 5 members it widens the std by
``sqrt(5/4) ~ 1.12``.

Command line (used by Snakemake rule ``aggregate_ensemble``)::

    python -m elasticity_abupt.ensemble --results-dir results/full \
        --splits-file data/full/splits.json --splits test ood --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from elasticity_abupt.uq_io import (
    FIELDS,
    UQPrediction,
    member_prediction_path,
    method_output_path,
    read_member_prediction,
    write_method_output,
)

METHOD_NAME = "ensemble"


def aggregate_members(
    members: Sequence[dict[str, np.ndarray]], ddof: int = 0
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Predictive mean and std per field over ensemble members.

    Args:
        members: One ``{field: array}`` dict per member, identical shapes per field.
        ddof: Delta degrees of freedom of the std (0 = population, 1 = unbiased).

    Returns:
        ``(mean, std)`` dicts keyed by field, each with the member arrays' shape.
    """
    if len(members) <= ddof:
        raise ValueError(f"need more than ddof={ddof} members, got {len(members)}")
    mean, std = {}, {}
    for name in FIELDS:
        stack = np.stack([np.asarray(m[name], dtype=float) for m in members])
        mean[name] = stack.mean(axis=0)
        std[name] = stack.std(axis=0, ddof=ddof)
    return mean, std


def aggregate_sample(
    results_dir: Path,
    seeds: Sequence[int],
    split: str,
    sample_id: str,
    ddof: int = 0,
    predictions: str = "predictions",
    method: str = METHOD_NAME,
) -> UQPrediction:
    """Aggregate all members' predictions of one sample."""
    members = [
        read_member_prediction(
            member_prediction_path(results_dir, s, split, sample_id, predictions)
        )
        for s in seeds
    ]
    mean, std = aggregate_members(members, ddof=ddof)
    return UQPrediction(sample_id, split, method, mean, std)


def aggregate_ensemble(
    results_dir: Path,
    splits: dict[str, list[str]],
    split_names: Sequence[str],
    seeds: Sequence[int],
    ddof: int = 0,
    predictions: str = "predictions",
    method: str = METHOD_NAME,
) -> Path:
    """Write §7 ensemble outputs for every sample of the requested splits.

    Args:
        results_dir: ``results/{run}`` (members are read from ``predictions/``).
        splits: Split manifest (contract §2).
        split_names: Splits to aggregate, e.g. ``("test", "ood")``.
        seeds: Member seeds; every member must have predicted every sample.
        ddof: Std degrees of freedom, see module docstring.
        predictions: Members' prediction directory below ``results_dir``.
        method: Method name (output directory and file attribute).

    Returns:
        The method directory ``results/{run}/methods/{method}`` (sentinel written last).
    """
    method_dir = Path(results_dir) / "methods" / method
    attrs = {"seeds": np.asarray(seeds, dtype=np.int64), "n_members": len(seeds), "ddof": ddof}
    for split in split_names:
        for sample_id in splits[split]:
            prediction = aggregate_sample(
                results_dir, seeds, split, sample_id, ddof, predictions, method
            )
            write_method_output(method_output_path(method_dir, split, sample_id), prediction, attrs)
    (method_dir / "done.txt").write_text(
        f"method={method} seeds={list(seeds)} splits={list(split_names)} ddof={ddof}\n"
    )
    return method_dir


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--splits-file", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "ood"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--ddof", type=int, default=0)
    parser.add_argument("--predictions", default="predictions", help="members' directory")
    parser.add_argument("--method", default=METHOD_NAME, help="output method name")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    args = _parse_args(argv)
    splits = json.loads(args.splits_file.read_text())
    out = aggregate_ensemble(
        args.results_dir, splits, args.splits, args.seeds, args.ddof, args.predictions, args.method
    )
    print(f"wrote ensemble outputs to {out}")


if __name__ == "__main__":
    main()
