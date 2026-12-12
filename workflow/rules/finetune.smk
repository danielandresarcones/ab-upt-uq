# Few-shot fine-tuning of the ensemble to the OOD family (elasticity_abupt.finetune).
#
# new family-C pool (generate_sample) -> finetune_splits -> export_finetune
#   -> train_finetune (k shots x member seeds, from models/seed{seed})
#   -> predict_finetune -> aggregate_finetune (methods/finetune_k{k}, contract §7)
#   -> evaluate_finetune (finetune.json + figure, embedded in metrics.json by `evaluate`)
#
# Nothing here changes splits.json, norm_stats.json or noether/index.json, so the
# existing models and results stay valid. k = 0 is the plain ensemble (methods/ensemble).

FT = config["finetune"]
FT_SHOTS = [int(k) for k in FT["shots"]]
FT_POOL = [
    f"{FT['family']}{i:04d}"
    for i in range(int(FT["pool_start"]), int(FT["pool_start"]) + int(FT["pool_size"]))
]
# Keys that define the fine-tuning data (the schedule keys only affect training).
FT_DATA_KEYS = ["family", "pool_start", "pool_size", "n_val", "shots", "c_fraction"]
FT_PROJECT_JSON = json.dumps({**json.loads(PROJECT_JSON), "finetune": FT})
FT_INDEX = f"{DATA}/noether/index_finetune.json"


wildcard_constraints:
    shots=r"\d+",


rule finetune_config:
    """Seed + fine-tuning data keys (re-split when they change)."""
    output:
        f"{DATA}/finetune_config.yaml",
    params:
        cfg={"seed": config["seed"], "finetune": {k: FT[k] for k in FT_DATA_KEYS}},
    run:
        with open(output[0], "w") as fh:
            yaml.safe_dump(params.cfg, fh, sort_keys=True)


rule finetune_splits:
    """Pool -> ft_val / nested ft_train shots + oversampled training lists."""
    input:
        cfg=f"{DATA}/finetune_config.yaml",
        splits=f"{DATA}/splits.json",
    output:
        f"{DATA}/splits_finetune.json",
    log:
        f"{DATA}/logs/finetune_splits.log",
    shell:
        "python -m elasticity_abupt.finetune splits --config {input.cfg}"
        " --splits {input.splits} --out {output} > {log} 2>&1"


rule export_finetune:
    """Pool samples -> noether/*.pt + index_finetune.json (A+B train statistics kept)."""
    input:
        raw=[f"{DATA}/raw/{FT['family']}/{s}.h5" for s in FT_POOL],
        splits=rules.finetune_splits.output,
        index=rules.export.output.index,
    output:
        FT_INDEX,
    log:
        f"{DATA}/logs/export_finetune.log",
    shell:
        "python -m elasticity_abupt.finetune export --raw-dir {DATA}/raw"
        " --splits-finetune {input.splits} --index {input.index} --out {output} > {log} 2>&1"


rule train_finetune:
    """Member seed{seed} fine-tuned on k = {shots} C samples + A+B replay."""
    input:
        index=FT_INDEX,
        stats=rules.export.output.stats,
        experiment=NOETHER_EXPERIMENT,
        member=f"{RESULTS}/models/seed{{seed}}/train_summary.json",
    output:
        f"{RESULTS}/models/finetune_k{{shots}}_seed{{seed}}/train_summary.json",
    params:
        project=FT_PROJECT_JSON,
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/train_finetune_k{{shots}}_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.train --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --seed {wildcards.seed}"
        " --variant finetune --shots {wildcards.shots} > {log} 2>&1"


rule predict_finetune:
    """Fine-tuned member predictions at all nodes (contract §5 layout)."""
    input:
        summary=rules.train_finetune.output,
        index=FT_INDEX,
        experiment=NOETHER_EXPERIMENT,
    output:
        f"{RESULTS}/predictions_finetune_k{{shots}}/seed{{seed}}/done.txt",
    params:
        project=FT_PROJECT_JSON,
        splits=" ".join(TRAINING["predict_splits"]),
    threads: max(1, int(TRAINING["num_workers"]))
    resources:
        gpu=USES_GPU,
    log:
        f"{RESULTS}/logs/predict_finetune_k{{shots}}_seed{{seed}}.log",
    shell:
        "python -m elasticity_abupt.predict --project-json '{params.project}'"
        " --experiment {input.experiment} --data-dir {DATA}"
        " --models-dir {RESULTS}/models --results-dir {RESULTS} --seed {wildcards.seed}"
        " --splits {params.splits} --variant finetune --shots {wildcards.shots} > {log} 2>&1"


rule aggregate_finetune:
    """Fine-tuned members (same seeds as the ensemble) -> methods/finetune_k{shots}."""
    input:
        splits=f"{DATA}/splits.json",
        members=expand(
            f"{RESULTS}/predictions_finetune_k{{{{shots}}}}/seed{{seed}}/done.txt",
            seed=ENSEMBLE_SEEDS,
        ),
    output:
        f"{RESULTS}/methods/finetune_k{{shots}}/done.txt",
    params:
        seeds=" ".join(str(s) for s in ENSEMBLE_SEEDS),
        splits=" ".join(AGG_SPLITS),
        ddof=config["ensemble"].get("std_ddof", 0),
    log:
        f"{RESULTS}/logs/aggregate_finetune_k{{shots}}.log",
    shell:
        "python -m elasticity_abupt.ensemble --results-dir {RESULTS}"
        " --splits-file {input.splits} --splits {params.splits}"
        " --seeds {params.seeds} --ddof {params.ddof}"
        " --predictions predictions_finetune_k{wildcards.shots}"
        " --method finetune_k{wildcards.shots} > {log} 2>&1"


rule evaluate_finetune:
    """Metrics of every k (same evaluation as the main methods) + finetune_vs_k figure."""
    input:
        splits=f"{DATA}/splits.json",
        ft_splits=rules.finetune_splits.output,
        methods=[f"{RESULTS}/methods/ensemble/done.txt"]
        + expand(f"{RESULTS}/methods/finetune_k{{shots}}/done.txt", shots=FT_SHOTS),
    output:
        json=f"{RESULTS}/finetune/finetune.json",
        figures=multiext(f"{RESULTS}/figures/finetune_vs_k", ".png", ".pdf"),
    params:
        shots=" ".join(str(k) for k in [0, *FT_SHOTS]),
        calibration=(
            f" --calibration-split {CALIBRATION_SPLIT}" if CALIBRATION_SPLIT else ""
        ),
        bootstrap=(
            f" --bootstrap {BOOT.get('n_resamples',0)}"
            f" --bootstrap-confidence {BOOT.get('confidence',0.95)}"
            f" --bootstrap-seed {BOOT.get('seed',0)}"
        ),
    log:
        f"{RESULTS}/logs/evaluate_finetune.log",
    shell:
        "python -m elasticity_abupt.finetune_eval --data-dir {DATA} --results-dir {RESULTS}"
        " --shots {params.shots} --out {output.json} --coverage-k {EVAL[coverage_k]}"
        " --id-split {EVAL[id_split]} --ood-split {EVAL[ood_split]}"
        "{params.calibration}{params.bootstrap} > {log} 2>&1"
