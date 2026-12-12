"""Train one AB-UPT ensemble member with Noether.

The Noether experiment YAML (``configs/noether/abupt_elasticity.yaml``) holds the model,
data pipeline, trainer and callbacks; this module only fills its ``params`` node from
the project config (``config/config.yaml`` sections ``model`` and ``training``), checks
the anchor counts against the exported data, and hands the resolved config to Noether's
``HydraRunner`` (the same entry point ``noether-train`` uses). Members differ only in
``seed``.

``--variant transolver`` trains one member of the Transolver baseline ensemble
(Phase 3b): ``configs/noether/transolver_elasticity.yaml`` with the ``transolver`` config
section; same data, loss, optimiser and selection; run id ``transolver_seed{seed}``.

``--variant fe_stress`` trains one member of the FE-stress ensemble
(:mod:`elasticity_abupt.fe_stress`): same experiment and model; stresses are derived
from the predicted displacement by the FE layer; run id ``fe_stress_seed{seed}``. By
default (``fe_stress.init_from_member``) it fine-tunes the plain member of the same
seed for ``fe_stress.max_epochs`` epochs at ``fe_stress.lr``: the all-node float32
forward makes an epoch ~15x as expensive as a plain one, so training from scratch for
the full schedule would exceed the per-member time budget. ``fe_stress.tf32`` enables
TF32 matmuls for this training run only (outputs stay float32; predictions are float32).

``--variant finetune --shots k`` fine-tunes the plain member of the same seed to the OOD
family (:mod:`elasticity_abupt.finetune`): same model, loss and precision; training list
``ft_train_k{k}`` (k family-C samples, oversampled, plus replay of the A+B training split)
and selection on ``ft_val`` from ``index_finetune.json``; schedule from the ``finetune``
config section; run id ``finetune_k{k}_seed{seed}``.

``--variant nll`` trains the single-model Gaussian-NLL baseline instead
(:mod:`elasticity_abupt.nll`): same experiment, data and model size, plus log-variance
outputs and the beta-NLL trainer (config section ``gaussian_nll``); run id ``nll``.

Usage (Snakemake rule ``train_member``)::

    python -m elasticity_abupt.train --config config/config.yaml [--config config/smoke.yaml] \\
        --data-dir data/full --models-dir results/full/models --seed 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from omegaconf import OmegaConf

from elasticity_abupt import finetune
from elasticity_abupt.export import GEOMETRY_FEATURE_DIM
from elasticity_abupt.nll import add_logvar_outputs

STAGE_TRAIN = "train"
VARIANTS = ("member", "nll", "transolver", "fe_stress", "finetune")
NLL_RUN_ID = "nll"
NLL_TRAINER_KEYS = (
    "beta_nll",
    "mse_loss_weight",
    "variance_regularization",
    "warmup_epochs_mse_only",
)


def load_project_config(paths: list[Path]) -> dict[str, Any]:
    """Load ``config/config.yaml`` and deep-merge overlays (as Snakemake does)."""
    merged = OmegaConf.create({})
    for path in paths:
        merged = OmegaConf.merge(merged, OmegaConf.create(yaml.safe_load(Path(path).read_text())))
    return OmegaConf.to_container(merged, resolve=True)  # type: ignore[return-value]


def add_project_args(parser: argparse.ArgumentParser) -> None:
    """Project config either as YAML files (merged in order) or as a JSON string."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path, action="append", help="config YAML (+ overlays)")
    group.add_argument("--project-json", help="JSON with the `model` and `training` sections")


def project_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Project config from :func:`add_project_args` arguments."""
    if args.project_json is not None:
        return json.loads(args.project_json)  # type: ignore[no-any-return]
    return load_project_config(args.config)


def run_id_for(variant: str, seed: int, shots: int | None = None) -> str:
    """Noether run id (directory under ``models_dir``) of a training run.

    ``shots`` is required for the ``finetune`` variant (one run per shot and seed).
    """
    if variant == "nll":
        return NLL_RUN_ID
    if variant == "finetune":
        if shots is None:
            raise ValueError("the finetune variant needs the number of shots")
        return f"finetune_k{shots}_seed{seed}"
    if variant in ("transolver", "fe_stress"):
        return f"{variant}_seed{seed}"
    return f"seed{seed}"


def apply_variant(
    config: dict[str, Any], variant: str, project: Mapping[str, Any]
) -> dict[str, Any]:
    """Turn the resolved ensemble-member experiment into the requested variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if variant in ("member", "transolver"):
        return config
    if variant == "fe_stress":
        return fe_stress_variant(config, project)
    if variant == "finetune":
        return finetune_variant(config, project)
    nll = project["gaussian_nll"]
    config = dict(config)
    config["model"] = {**config["model"], "data_specs": add_logvar_outputs(config["data_specs"])}
    config["trainer"] = {
        **config["trainer"],
        "kind": "elasticity_abupt.nll.GaussianNLLTrainer",
        **{key: nll[key] for key in NLL_TRAINER_KEYS},
    }
    config["name"] = f"abupt-elasticity-{NLL_RUN_ID}"
    return config


def fe_stress_variant(config: dict[str, Any], project: Mapping[str, Any]) -> dict[str, Any]:
    """AB-UPT member whose stresses are derived from its displacement by the FE layer.

    Same model, data, optimiser, loss weights and selection as a member; changes:
    the model is initialised from the plain member of the same seed (Noether
    ``PreviousRunInitializer``, inference checkpoint ``training.checkpoint``) unless
    ``fe_stress.init_from_member`` is false;
    pipelines add all-node volume queries and the sample key (:class:`FEStressPipeline`),
    the trainer is :class:`elasticity_abupt.fe_stress.FEStressTrainer` (batch size 1 per
    forward pass with gradient accumulation), and the precision is ``fe_stress.precision``
    (the loss differentiates the predicted displacement, so bf16 outputs are too coarse).
    """
    fe = project["fe_stress"]
    config = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
    data_dir = str(Path(config["datasets"]["train"]["root"]).parent)
    kind = "elasticity_abupt.dataset.FEStressPipeline"
    for key in ("pipeline", "eval_pipeline"):
        config[key] = {**config[key], "kind": kind}
    config["datasets"] = {
        name: {**ds, "pipeline": {**ds["pipeline"], "kind": kind}}
        for name, ds in config["datasets"].items()
    }
    forward = [*config["model"]["forward_properties"], "query_volume_position"]
    config["model"]["forward_properties"] = forward
    callbacks = [
        {**cb, "batch_size": 1} if cb["kind"].endswith("OfflineLossCallback") else cb
        for cb in config["trainer"]["callbacks"]
    ]
    precision = config["trainer"]["precision"]
    config["trainer"] = {
        **config["trainer"],
        "kind": "elasticity_abupt.fe_stress.FEStressTrainer",
        "data_dir": data_dir,
        "stats_file": config["datasets"]["train"]["stats_file"],
        "forward_properties": forward,
        "target_properties": [*config["trainer"]["target_properties"], "sample_key"],
        "max_batch_size": 1,
        "disable_gradient_accumulation": False,
        "precision": fe["precision"] if precision != "float32" else precision,
        "callbacks": callbacks,
    }
    if fe.get("init_from_member", True):
        config["model"] = {
            **config["model"],
            "initializers": [member_initializer(config, project["training"]["checkpoint"])],
        }
    config["name"] = config["name"].replace("abupt-elasticity", "abupt-fe-stress")
    return config


def with_shots(project: Mapping[str, Any], shots: int) -> dict[str, Any]:
    """Copy of the project config with ``finetune.shots`` set to the single run's ``shots``.

    The config lists every shot; one training run fine-tunes for exactly one of them.
    """
    return {**project, "finetune": {**project["finetune"], "shots": int(shots)}}


def run_shots(project: Mapping[str, Any]) -> int:
    """The single shot count of a fine-tuning run (set by :func:`with_shots`)."""
    shots = project["finetune"]["shots"]
    if not isinstance(shots, int):
        raise ValueError("finetune.shots must be one integer here: use with_shots(project, k)")
    return shots


def finetune_variant(config: dict[str, Any], project: Mapping[str, Any]) -> dict[str, Any]:
    """Member fine-tuned to the OOD family on ``k`` C samples plus A+B replay.

    Only the data and the initial weights change (Noether ``PreviousRunInitializer``
    loading the plain member of the same seed, checkpoint ``training.checkpoint``); model,
    loss, loss weights, precision and callbacks are those of a member. The datasets read
    ``index_finetune.json``: training on ``ft_train_k{k}``, the validation loss (and with it
    the best checkpoint) on ``ft_val``, so no OOD test sample is used for selection. The
    dataset key stays ``val``, so the checkpoint name and prediction code are unchanged.
    The schedule (epochs, peak lr) is set in :func:`params_for`.
    """
    shots = run_shots(project)
    split = {"train": finetune.train_split_name(shots), "val": finetune.VAL_SPLIT}
    config = dict(config)
    config["datasets"] = {
        name: {**ds, "index_file": finetune.INDEX_NAME, "split": split.get(name, ds["split"])}
        for name, ds in config["datasets"].items()
    }
    config["model"] = {
        **config["model"],
        "initializers": [member_initializer(config, project["training"]["checkpoint"])],
    }
    config["name"] = config["name"].replace("abupt-elasticity", f"abupt-finetune-k{shots}")
    return config


def member_initializer(config: Mapping[str, Any], checkpoint: str) -> dict[str, Any]:
    """Noether ``PreviousRunInitializer`` loading the plain member of ``config["seed"]``."""
    return {
        "kind": "noether.core.initializers.PreviousRunInitializer",
        "run_id": run_id_for("member", int(config["seed"])),
        "stage_name": STAGE_TRAIN,
        "model_name": config["model"]["name"],
        "checkpoint_tag": checkpoint,
    }


def fe_stress_schedule(fe: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` overrides of a fine-tuning variant (``fe_stress`` or ``finetune`` section)."""
    keys = {"max_epochs": int, "lr": float, "eval_every_n_epochs": int}
    return {k: cast(fe[k]) for k, cast in keys.items() if fe.get(k) is not None}


def set_tf32(enabled: bool) -> None:
    """Allow TF32 tensor-core matmuls/convolutions for float32 tensors (CUDA only).

    Inputs of each matmul are rounded to a 10-bit mantissa, accumulation and outputs stay
    float32, unlike bf16 autocast, whose bf16 outputs are quantised to 2^-8.
    """
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def resolve_accelerator(requested: str) -> str:
    """``auto`` -> ``gpu`` if CUDA is available, else ``cpu``."""
    if requested == "auto":
        return "gpu" if torch.cuda.is_available() else "cpu"
    return requested


def _common_params(
    training: Mapping[str, Any], data_dir: Path, models_dir: Path, seed: int
) -> dict[str, Any]:
    """``params`` shared by every model: run, data paths and the training recipe."""
    accelerator = resolve_accelerator(training.get("accelerator", "auto"))
    return {
        "seed": int(seed),
        "accelerator": accelerator,
        "num_workers": int(training["num_workers"]),
        "output_path": str(models_dir),
        "run_id": f"seed{seed}",
        "dataset_root": str(Path(data_dir) / "noether"),
        "stats_file": str(Path(data_dir) / "norm_stats.json"),
        "precision": training["precision_gpu"] if accelerator == "gpu" else "float32",
        "max_epochs": int(training["max_epochs"]),
        "batch_size": int(training["batch_size"]),
        "lr": float(training["lr"]),
        "weight_decay": float(training["weight_decay"]),
        "eval_every_n_epochs": int(training["eval_every_n_epochs"]),
        "loss_weights": {k: float(v) for k, v in training["loss_weights"].items()},
    }


def build_transolver_params(
    project: Mapping[str, Any], data_dir: Path, models_dir: Path, seed: int
) -> dict[str, Any]:
    """``params`` of the Transolver experiment YAML (section ``transolver``)."""
    model = project["transolver"]
    return _common_params(project["training"], data_dir, models_dir, seed) | {
        "run_id": run_id_for("transolver", seed),
        "hidden_dim": int(model["hidden_dim"]),
        "depth": int(model["depth"]),
        "num_heads": int(model["num_heads"]),
        "num_slices": int(model["num_slices"]),
        "num_surface_points": int(model["num_surface_points"]),
        "num_volume_points": int(model["num_volume_points"]),
    }


def build_params(
    project: Mapping[str, Any], data_dir: Path, models_dir: Path, seed: int
) -> dict[str, Any]:
    """Values for the ``params`` node of the AB-UPT experiment YAML."""
    model = project["model"]
    return _common_params(project["training"], data_dir, models_dir, seed) | {
        "hidden_dim": int(model["hidden_dim"]),
        "num_heads": int(model["num_heads"]),
        "geometry_depth": int(model["geometry_depth"]),
        "physics_blocks": list(model["physics_blocks"]),
        "decoder_blocks": int(model["decoder_blocks"]),
        "supernode_radius": float(model["supernode_radius"]),
        "geometry_features_dim": GEOMETRY_FEATURE_DIM if model["geometry_features"] else None,
        "num_geometry_points": int(model["num_geometry_points"]),
        "num_geometry_supernodes": int(model["num_geometry_supernodes"]),
        "num_surface_anchor_points": int(model["num_surface_anchor_points"]),
        "num_volume_anchor_points": int(model["num_volume_anchor_points"]),
    }


def params_for(
    variant: str, project: Mapping[str, Any], data_dir: Path, models_dir: Path, seed: int
) -> dict[str, Any]:
    """``params`` node for ``variant`` (run id included)."""
    if variant == "transolver":
        return build_transolver_params(project, data_dir, models_dir, seed)
    params = build_params(project, data_dir, models_dir, seed)
    shots = run_shots(project) if variant == "finetune" else None
    params["run_id"] = run_id_for(variant, seed, shots)
    if variant in ("fe_stress", "finetune"):
        params |= fe_stress_schedule(project[variant])
    return params


def resolve_experiment(experiment: Path, params: Mapping[str, Any]) -> dict[str, Any]:
    """Fill ``params`` into the experiment YAML and resolve all interpolations.

    Helper nodes (``params`` and keys starting with ``_``) are dropped from the result.
    """
    cfg = OmegaConf.load(experiment)
    cfg.params = OmegaConf.create(dict(params))
    resolved: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    return {k: v for k, v in resolved.items() if k != "params" and not k.startswith("_")}


def check_anchor_counts(
    index: Mapping[str, Any], params: Mapping[str, Any], splits: Sequence[str] = ("train", "val")
) -> None:
    """Fail early if anchors/supernodes exceed the smallest sample of the training splits.

    ``DefaultCollator`` stacks anchors and the geometry encoder reshapes supernodes per
    sample, so every training sample must provide at least that many points. The number
    of geometry points must also be reached by every sample: Noether's Triton radius
    kernel is autotuned per distinct point count, so variable counts cost ~1 s per batch.
    """
    ids = [sid for split in splits for sid in index["splits"][split]]
    counts = [index["counts"][s] for s in ids]
    smallest_boundary = min(c["n_boundary"] for c in counts)
    smallest_hole = min(c["n_hole"] for c in counts)
    smallest_nodes = min(c["n_nodes"] for c in counts)
    limits = {
        "num_surface_anchor_points": ("n_hole", smallest_hole),
        "num_volume_anchor_points": ("n_nodes", smallest_nodes),
        "num_geometry_supernodes": ("n_boundary", smallest_boundary),
        "num_geometry_points": ("n_boundary", smallest_boundary),
        "num_surface_points": ("n_hole", smallest_hole),  # Transolver
        "num_volume_points": ("n_nodes", smallest_nodes),  # Transolver
    }
    for key, (count_name, smallest) in limits.items():
        if key in params and params[key] > smallest:
            raise ValueError(
                f"{key}={params[key]} exceeds the smallest {count_name}={smallest} in the "
                "train/val splits; lower it in config.model (or refine the mesh)."
            )


def count_parameters(model_config: Mapping[str, Any]) -> int:
    """Number of trainable parameters of the configured model (built on CPU)."""
    fields = {k: v for k, v in model_config.items() if k != "optimizer_config"}
    if model_config["kind"].endswith("AeroTransolver"):
        from noether.modeling.models.aerodynamics import AeroTransolver, AeroTransolverConfig

        model: torch.nn.Module = AeroTransolver(model_config=AeroTransolverConfig(**fields))
    else:
        from noether.core.schemas.models import AnchorBranchedUPTConfig

        from elasticity_abupt.model import GeometryFeatureABUPT

        model = GeometryFeatureABUPT(config=AnchorBranchedUPTConfig(**fields))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_member(
    project: Mapping[str, Any],
    experiment: Path,
    data_dir: Path,
    models_dir: Path,
    seed: int,
    variant: str = "member",
) -> dict[str, Any]:
    """Train one run; returns a summary (also written to ``{run_id}/train_summary.json``)."""
    from noether.training.runners import HydraRunner

    params = params_for(variant, project, data_dir, models_dir, seed)
    config = apply_variant(resolve_experiment(experiment, params), variant, project)
    train_ds = config["datasets"]["train"]
    index_path = Path(train_ds["root"]) / train_ds.get("index_file", "index.json")
    index = json.loads(index_path.read_text())
    check_anchor_counts(index, params, [ds["split"] for ds in config["datasets"].values()])
    run_dir = Path(models_dir) / params["run_id"]
    if (run_dir / STAGE_TRAIN).exists():  # fresh, reproducible run on re-execution
        shutil.rmtree(run_dir / STAGE_TRAIN)
    n_params = count_parameters(config["model"])
    tf32 = variant == "fe_stress" and bool(project["fe_stress"].get("tf32", False))
    set_tf32(tf32)
    start = time.perf_counter()
    HydraRunner().run(config)
    summary = {
        "seed": seed,
        "variant": variant,
        "num_parameters": n_params,
        "train_wall_time_s": time.perf_counter() - start,
        "accelerator": params["accelerator"],
        "precision": params["precision"],
        "max_epochs": params["max_epochs"],
        "tf32_matmul": tf32,
        "initialised_from": [i["run_id"] for i in config["model"].get("initializers") or []],
        "num_train_samples": len(index["splits"][train_ds["split"]]),
    }
    if variant == "finetune":
        shots = run_shots(project)
        summary["finetune"] = {
            "shots": shots,
            "train_split": train_ds["split"],
            "distinct_train_samples": len(set(index["splits"][train_ds["split"]])),
            "lr": params["lr"],
        }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entry point used by the Snakemake ``train_member`` rule."""
    parser = argparse.ArgumentParser(description="Train one AB-UPT ensemble member.")
    add_project_args(parser)
    parser.add_argument(
        "--experiment", type=Path, default=Path("configs/noether/abupt_elasticity.yaml")
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="member")
    parser.add_argument("--shots", type=int, default=None, help="finetune variant: shot k")
    args = parser.parse_args(argv)
    project = project_from_args(args)
    if args.variant == "finetune":
        project = with_shots(project, args.shots)
    summary = train_member(
        project, args.experiment, args.data_dir, args.models_dir, args.seed, args.variant
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
