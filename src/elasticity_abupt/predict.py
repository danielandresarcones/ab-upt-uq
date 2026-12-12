"""Predict with one trained ensemble member at all nodes (contract §5).

Rebuilds the member's Noether experiment, swaps in inference datasets (no anchor
subsampling, deterministic geometry sampling) and our
:class:`~elasticity_abupt.callbacks.PredictionWriterCallback`, and runs Noether's
``InferenceRunner`` (checkpoint loaded via ``PreviousRunInitializer``), i.e. the same
mechanism as ``noether-eval``. Writes
``{results}/predictions/seed{seed}/{split}/{sample_id}.h5`` and, once every split is
done, the sentinel ``{results}/predictions/seed{seed}/done.txt``.

``--variant transolver`` predicts with a Transolver member (all nodes as input points in
one pass) into ``{results}/predictions_transolver/seed{seed}/`` (same §5 layout).

``--variant finetune --shots k`` predicts with a member fine-tuned to the OOD family
into ``{results}/predictions_finetune_k{k}/seed{seed}/`` (same §5 layout).

``--variant nll`` predicts with the Gaussian-NLL baseline instead and writes contract §7
method files ``{results}/methods/gaussian_nll/{split}/{sample_id}.h5`` (K anchor-subset
passes, see :mod:`elasticity_abupt.callbacks`) and the sentinel
``{results}/methods/gaussian_nll/done.txt``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from elasticity_abupt.train import (
    VARIANTS,
    add_project_args,
    apply_variant,
    params_for,
    project_from_args,
    resolve_experiment,
    run_shots,
    with_shots,
)

NLL_METHOD = "gaussian_nll"

STAGE_PREDICT = "predict"


def build_predict_config(
    train_config: Mapping[str, Any],
    params: Mapping[str, Any],
    splits: Sequence[str],
    predictions_dir: Path,
    checkpoint: str,
    query_chunk_size: int,
    method_options: Mapping[str, Any] | None = None,
    inference_precision: str | None = None,
) -> dict[str, Any]:
    """Turn a resolved training config into an inference config for ``splits``.

    ``inference_precision`` overrides the training precision for the forward passes
    (e.g. ``float32`` after ``bfloat16`` training: bf16 outputs are quantised to a
    relative 2^-8, which is invisible in nodal errors but dominates derivatives).
    """
    config = dict(train_config)
    pipeline = dict(config["eval_pipeline"])
    # inference: every node (AB-UPT: as queries; Transolver: as input points)
    for key in ("num_surface_anchor_points", "num_volume_anchor_points"):
        if key in pipeline:
            pipeline[key] = None
    for key in ("num_surface_points", "num_volume_points"):
        if key in pipeline:
            pipeline[key] = None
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
            "num_surface_anchors": params.get("num_surface_anchor_points", 0),
            "num_volume_anchors": params.get("num_volume_anchor_points", 0),
            "query_chunk_size": query_chunk_size,
            "anchor_seed": 0,
            "forward_properties": [k for k in model_inputs if not k.endswith("_anchor_position")],
            **(method_options or {}),
        }
        for split in splits
    ]
    # batch size 1: meshes differ in size, and Noether checks it against the first dataset
    config["trainer"] = {**config["trainer"], "callbacks": callbacks, "effective_batch_size": 1}
    if inference_precision is not None:
        config["trainer"]["precision"] = inference_precision
    config.update(
        stage_name=STAGE_PREDICT,
        resume_run_id=params["run_id"],
        resume_stage_name="train",
        resume_checkpoint=checkpoint,
    )
    return config


def finetune_predictions_dir(results_dir: Path, shots: int, seed: int) -> Path:
    """Member predictions of the ensemble fine-tuned on ``shots`` C samples (§5 layout)."""
    return Path(results_dir) / f"predictions_finetune_k{shots}" / f"seed{seed}"


def predict_member(
    project: Mapping[str, Any],
    experiment: Path,
    data_dir: Path,
    models_dir: Path,
    results_dir: Path,
    seed: int,
    splits: Sequence[str],
    variant: str = "member",
) -> Path:
    """Run inference for one run on ``splits``; returns the sentinel path."""
    from noether.core.distributed.utils import accelerator_to_device
    from noether.core.schemas.schema import ConfigSchema
    from noether.inference.runners.inference_runner import InferenceRunner

    training = project["training"]
    params = params_for(variant, project, data_dir, models_dir, seed)
    method_options = None
    if variant == "nll":
        nll = project["gaussian_nll"]
        predictions_dir = Path(results_dir) / "methods" / NLL_METHOD
        method_options = {
            "output_format": "method",
            "method_name": NLL_METHOD,
            "num_anchor_passes": int(nll["num_anchor_passes"]),
            "anchor_fraction": float(nll["anchor_fraction"]),
        }
    elif variant == "transolver":
        predictions_dir = Path(results_dir) / "predictions_transolver" / f"seed{seed}"
        method_options = {"model_type": "transolver"}
    elif variant == "fe_stress":
        predictions_dir = Path(results_dir) / "predictions_fe_stress" / f"seed{seed}"
        method_options = {
            "stress_source": "fe",
            "data_dir": str(data_dir),
            "stats_file": str(Path(data_dir) / "norm_stats.json"),
        }
    elif variant == "finetune":
        predictions_dir = finetune_predictions_dir(results_dir, run_shots(project), seed)
    else:
        predictions_dir = Path(results_dir) / "predictions" / f"seed{seed}"
    if predictions_dir.exists():
        shutil.rmtree(predictions_dir)
    stage_dir = Path(models_dir) / params["run_id"] / STAGE_PREDICT
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    config = build_predict_config(
        apply_variant(resolve_experiment(experiment, params), variant, project),
        params,
        splits,
        predictions_dir,
        checkpoint=str(training["checkpoint"]),
        query_chunk_size=int(training["query_chunk_size"]),
        method_options=method_options,
        inference_precision=training.get("inference_precision"),
    )
    device = accelerator_to_device(params["accelerator"])
    InferenceRunner.main(device=device, config=ConfigSchema(**config))
    index = json.loads((Path(data_dir) / "noether" / "index.json").read_text())
    expected = {s: len(index["splits"][s]) for s in splits}
    written = {s: len(list((predictions_dir / s).glob("*.h5"))) for s in splits}
    if written != expected:
        raise RuntimeError(f"incomplete predictions for seed {seed}: {written} != {expected}")
    sentinel = predictions_dir / "done.txt"
    sentinel.write_text(json.dumps({"seed": seed, "variant": variant, "files": written}) + "\n")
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
    parser.add_argument("--variant", choices=VARIANTS, default="member")
    parser.add_argument("--shots", type=int, default=None, help="finetune variant: shot k")
    args = parser.parse_args(argv)
    project = project_from_args(args)
    if args.variant == "finetune":
        project = with_shots(project, args.shots)
    sentinel = predict_member(
        project,
        args.experiment,
        args.data_dir,
        args.models_dir,
        args.results_dir,
        args.seed,
        args.splits,
        args.variant,
    )
    print(f"predictions done: {sentinel}")


if __name__ == "__main__":
    main()
