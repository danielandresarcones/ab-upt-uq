# Noether export, AB-UPT training and inference per ensemble seed (Phase 2/3).
#
# raw FE samples + splits.json -> export -> data/{run}/noether + norm_stats.json
#   -> train_member (one Noether run per seed) -> predict_member (contract §5)
#   -> results/{run}/predictions/seed{seed}/done.txt (consumed by evaluate.smk)
#
# Members only differ in their seed and write to separate directories, so they can run
# in parallel. GPU jobs request the resource `gpu`; cap concurrency with e.g.
# `snakemake --cores 8 --resources gpu=1`.

import json

TRAINING = config["training"]
MEMBER_SEEDS = config["ensemble"]["seeds"]
NOETHER_EXPERIMENT = config["model"]["experiment"]
# Merged project config (incl. --configfile overlays) handed to the Python entry points.
PROJECT_JSON = json.dumps(
    {
        "model": config["model"],
        "training": TRAINING,
        "gaussian_nll": config["gaussian_nll"],
        "transolver": config["transolver"],
        "fe_stress": config["fe_stress"],
    }
)
RAW_SAMPLES = [
    f"{DATA}/raw/{family}/{family}{i:04d}.h5"
    for family, n in config["samples"].items()
    for i in range(n)
]
USES_GPU = int(TRAINING.get("accelerator", "auto") != "cpu")


wildcard_constraints:
    seed=r"\d+",


rule export:
    """Raw HDF5 samples -> Noether dataset + train-split normalisation statistics."""
    input:
        raw=RAW_SAMPLES,
        splits=f"{DATA}/splits.json",
    output:
        index=f"{DATA}/noether/index.json",
        stats=f"{DATA}/norm_stats.json",
    log:
        f"{DATA}/logs/export.log",
    shell:
        "python -m elasticity_abupt.export --raw-dir {DATA}/raw --splits {input.splits}"
        " --out-dir {DATA}/noether --stats {output.stats} > {log} 2>&1"


rule train_member:
    """One ensemble member (Noether HydraRunner); checkpoints in models/seed{seed}/train."""
    input:
        index=rules.export.output.index,
        stats=rules.export.output.stats,
        experiment=NOETHER_EXPERIMENT,
    output:
        f"{RESULTS}/models/seed{{seed}}/train_summary.json",
    params:
        project=PROJECT_JSON,
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/train_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.train --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --seed {wildcards.seed} > {log} 2>&1"


rule predict_member:
    """All-node predictions of one member for every split (contract §5) + sentinel."""
    input:
        summary=rules.train_member.output[0],
        index=rules.export.output.index,
        experiment=NOETHER_EXPERIMENT,
    output:
        f"{RESULTS}/predictions/seed{{seed}}/done.txt",
    params:
        project=PROJECT_JSON,
        splits=" ".join(TRAINING["predict_splits"]),
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/predict_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.predict --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --results-dir {RESULTS}"
        " --seed {wildcards.seed} --splits {params.splits} > {log} 2>&1"


rule train_nll:
    """Gaussian-NLL baseline: one AB-UPT with log-variance outputs (models/nll/train)."""
    input:
        index=rules.export.output.index,
        stats=rules.export.output.stats,
        experiment=NOETHER_EXPERIMENT,
    output:
        f"{RESULTS}/models/nll/train_summary.json",
    params:
        project=PROJECT_JSON,
        seed=config["gaussian_nll"]["seed"],
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/train_nll.log",
    shell:
        "python -m elasticity_abupt.train --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --seed {params.seed} --variant nll > {log} 2>&1"


rule predict_nll:
    """Gaussian-NLL baseline -> contract §7 files in methods/gaussian_nll."""
    input:
        summary=rules.train_nll.output,
        experiment=NOETHER_EXPERIMENT,
    output:
        f"{RESULTS}/methods/gaussian_nll/done.txt",
    params:
        project=PROJECT_JSON,
        seed=config["gaussian_nll"]["seed"],
        splits=" ".join(TRAINING["predict_splits"]),
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/predict_nll.log",
    shell:
        "python -m elasticity_abupt.predict --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --results-dir {RESULTS}"
        " --seed {params.seed} --splits {params.splits} --variant nll > {log} 2>&1"


rule train_transolver:
    """Transolver baseline member (Phase 3b): models/transolver_seed{seed}/train."""
    input:
        index=rules.export.output.index,
        stats=rules.export.output.stats,
        experiment=config["transolver"]["experiment"],
    output:
        f"{RESULTS}/models/transolver_seed{{seed}}/train_summary.json",
    params:
        project=PROJECT_JSON,
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/train_transolver_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.train --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --seed {wildcards.seed} --variant transolver"
        " > {log} 2>&1"


rule predict_transolver:
    """Transolver member predictions at all nodes (contract §5 layout)."""
    input:
        summary=rules.train_transolver.output,
        experiment=config["transolver"]["experiment"],
    output:
        f"{RESULTS}/predictions_transolver/seed{{seed}}/done.txt",
    params:
        project=PROJECT_JSON,
        splits=" ".join(TRAINING["predict_splits"]),
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/predict_transolver_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.predict --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --results-dir {RESULTS}"
        " --seed {wildcards.seed} --splits {params.splits} --variant transolver > {log} 2>&1"


rule train_fe_stress:
    """AB-UPT with FE-derived stresses (FE-stress experiment): models/fe_stress_seed{seed}."""
    input:
        index=rules.export.output.index,
        stats=rules.export.output.stats,
        experiment=NOETHER_EXPERIMENT,
        operators=STRESS_OP_FILES,
        # fine-tuned from the plain member of the same seed (fe_stress.init_from_member)
        member=(
            rules.train_member.output
            if config["fe_stress"].get("init_from_member", True)
            else []
        ),
    output:
        f"{RESULTS}/models/fe_stress_seed{{seed}}/train_summary.json",
    params:
        project=PROJECT_JSON,
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/train_fe_stress_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.train --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --seed {wildcards.seed} --variant fe_stress"
        " > {log} 2>&1"


rule predict_fe_stress:
    """FE-stress member predictions: network displacement, FE-derived stresses (§5)."""
    input:
        summary=rules.train_fe_stress.output,
        experiment=NOETHER_EXPERIMENT,
        operators=STRESS_OP_FILES,
    output:
        f"{RESULTS}/predictions_fe_stress/seed{{seed}}/done.txt",
    params:
        project=PROJECT_JSON,
        splits=" ".join(TRAINING["predict_splits"]),
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/predict_fe_stress_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.predict --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --results-dir {RESULTS}"
        " --seed {wildcards.seed} --splits {params.splits} --variant fe_stress > {log} 2>&1"


rule training_curves:
    """Train/validation loss of every member, from Noether's tracker files."""
    input:
        expand(f"{RESULTS}/models/seed{{seed}}/train_summary.json", seed=MEMBER_SEEDS),
    output:
        multiext(f"{RESULTS}/figures/training_curves", ".png", ".pdf"),
    params:
        seeds=" ".join(str(s) for s in MEMBER_SEEDS),
    log:
        f"{RESULTS}/logs/training_curves.log",
    shell:
        "python -m elasticity_abupt.training_curves --models-dir {RESULTS}/models"
        " --seeds {params.seeds} --out {RESULTS}/figures/training_curves > {log} 2>&1"


rule train_all:
    input:
        expand(f"{RESULTS}/predictions/seed{{seed}}/done.txt", seed=MEMBER_SEEDS),
        rules.training_curves.output,
