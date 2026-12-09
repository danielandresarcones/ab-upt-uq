"""Predict with one trained ensemble member at all nodes (contract §5).

Rebuilds the member's Noether experiment, swaps in inference datasets (no anchor
subsampling, deterministic geometry sampling) and our
:class:`~elasticity_abupt.callbacks.PredictionWriterCallback`, and runs Noether's
``InferenceRunner`` (checkpoint loaded via ``PreviousRunInitializer``), i.e. the same
mechanism as ``noether-eval``. Writes
``{results}/predictions/seed{seed}/{split}/{sample_id}.h5`` and, once every split is
done, the sentinel ``{results}/predictions/seed{seed}/done.txt``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from elasticity_abupt.train import (
    add_project_args,
    build_params,
    project_from_args,
    resolve_experiment,
)

STAGE_PREDICT = "predict"


def build_predict_config(
    train_config: Mapping[str, Any],
    params: Mapping[str, Any],
    splits: Sequence[str],
    predictions_dir: Path,
    checkpoint: str,
    query_chunk_size: int,
) -> dict[str, Any]:
    """Turn a resolved training config into an inference config for ``splits``."""
    config = dict(train_config)
    pipeline = dict(config["eval_pipeline"])
    pipeline.update(num_surface_anchor_points=None, num_volume_anchor_points=None)
    base_ds = config["datasets"]["val"]
    config["datasets"] = {
        split: {**base_ds, "split": split, "pipeline": pipeline} for split in splits
    }
    model_inputs = config["model"]["forward_properties"]
    callbacks = [
        {
            "kind": "elasticity_abupt.callbacks.PredictionWriterCallback",
            "dataset_key": split,
            "every_n_epochs": 1,
            "batch_size": 1,
            "output_dir": str(Path(predictions_dir) / split),
            "split_name": split,
            "member_seed": params["seed"],
            "num_surface_anchors": params["num_surface_anchor_points"],
            "num_volume_anchors": params["num_volume_anchor_points"],
            "query_chunk_size": query_chunk_size,
            "anchor_seed": 0,
            "forward_properties": [k for k in model_inputs if not k.endswith("_anchor_position")],
        }
        for split in splits
    ]
    # batch size 1: meshes differ in size, and Noether checks it against the first dataset
    config["trainer"] = {**config["trainer"], "callbacks": callbacks, "effective_batch_size": 1}
    config.update(
        stage_name=STAGE_PREDICT,
        resume_run_id=params["run_id"],
        resume_stage_name="train",
        resume_checkpoint=checkpoint,
    )
    return config


def predict_member(
    project: Mapping[str, Any],
    experiment: Path,
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    seed: int,
    splits: Sequence[str],
) -> Path:
    """Run inference for one member on ``splits``; returns the sentinel path."""
    from noether.core.distributed.utils import accelerator_to_device
    from noether.core.schemas.schema import ConfigSchema
    from noether.inference.runners.inference_runner import InferenceRunner

    training = project["training"]
    params = build_params(project, data_dir, models_dir, seed)
    predictions_dir = Path(results_dir) / "predictions" / f"seed{seed}"
    if predictions_dir.exists():
        shutil.rmtree(predictions_dir)
    stage_dir = Path(models_dir) / params["run_id"] / STAGE_PREDICT
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    config = build_predict_config(
        resolve_experiment(experiment, params),
        params,
        splits,
        predictions_dir,
        checkpoint=str(training["checkpoint"]),
        query_chunk_size=int(training["query_chunk_size"]),
    )
    device = accelerator_to_device(params["accelerator"])
    InferenceRunner.main(device=device, config=ConfigSchema(**config))
    index = json.loads((Path(data_dir) / "noether" / "index.json").read_text())
    expected = {s: len(index["splits"][s]) for s in splits}
    written = {s: len(list((predictions_dir / s).glob("*.h5"))) for s in splits}
    if written != expected:
        raise RuntimeError(f"incomplete predictions for seed {seed}: {written} != {expected}")
    sentinel = predictions_dir / "done.txt"
    sentinel.write_text(json.dumps({"seed": seed, "files": written}) + "\n")
    return sentinel


def main(argv: list[str] | None = None) -> None:
    """CLI entry point used by the Snakemake ``predict_member`` rule."""
    parser = argparse.ArgumentParser(description="Predict with one AB-UPT ensemble member.")
    add_project_args(parser)
    parser.add_argument(
        "--experiment", type=Path, default=Path("configs/noether/abupt_elasticity.yaml")
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "ood"])
    args = parser.parse_args(argv)
    sentinel = predict_member(
        project_from_args(args),
        args.experiment,
        args.data_dir,
        args.models_dir,
        args.results_dir,
        args.seed,
        args.splits,
    )
    print(f"predictions done: {sentinel}")


if __name__ == "__main__":
    main()
