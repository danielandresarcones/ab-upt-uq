# Ensemble aggregation, UQ metrics and figures (Phase 3).
#
# Members (train.smk `predict_member`) -> methods/ensemble (contract §7) -> metrics.json
# + figures. Every method listed in config.evaluation.methods is evaluated identically;
# methods other than `ensemble` must provide their own rule producing
# `{RESULTS}/methods/{method}/done.txt` (e.g. `gaussian_nll`, train.smk).

EVAL = config["evaluation"]
ENSEMBLE_SEEDS = config["ensemble"]["seeds"]
EVAL_METHODS = EVAL["methods"]
EVAL_SPLITS = [EVAL["id_split"], EVAL["ood_split"]]
CALIBRATION_SPLIT = EVAL.get("calibration_split")
# Ensembles are also aggregated on the calibration split (std recalibration input).
AGG_SPLITS = EVAL_SPLITS + ([CALIBRATION_SPLIT] if CALIBRATION_SPLIT else [])
BOOT = EVAL.get("bootstrap", {})
RESIDUAL = bool(EVAL.get("physics_residual", False))
BENCHMARK = config["benchmark"]
KEY_FIGURES = [
    "key_uncertainty_vs_error",
    "key_uncertainty_vs_error_normalised",
    "examples_id_ood",
] + (["residual_vs_std", "energy_norm_check"] if RESIDUAL else [])
PROMOTED_FIGURES = (
    KEY_FIGURES + [f"examples_id_ood_{m}" for m in EVAL_METHODS[1:]] + ["finetune_vs_k"]
)
# Promoted (git-tracked) results always come from the full run, never from smoke.
PROMOTE_FROM = "results/full"


rule aggregate_ensemble:
    """Member predictions -> predictive mean/std per node (population std by default)."""
    input:
        splits=f"{DATA}/splits.json",
        members=expand(
            f"{RESULTS}/predictions/seed{{seed}}/done.txt", seed=ENSEMBLE_SEEDS
        ),
    output:
        f"{RESULTS}/methods/ensemble/done.txt",
    params:
        seeds=" ".join(str(s) for s in ENSEMBLE_SEEDS),
        splits=" ".join(AGG_SPLITS),
        ddof=config["ensemble"].get("std_ddof", 0),
    log:
        f"{RESULTS}/logs/aggregate_ensemble.log",
    shell:
        "python -m elasticity_abupt.ensemble --results-dir {RESULTS}"
        " --splits-file {input.splits} --splits {params.splits}"
        " --seeds {params.seeds} --ddof {params.ddof} > {log} 2>&1"


rule aggregate_transolver_ensemble:
    """Transolver members (same seeds as the AB-UPT ensemble) -> methods/transolver_ensemble."""
    input:
        splits=f"{DATA}/splits.json",
        members=expand(
            f"{RESULTS}/predictions_transolver/seed{{seed}}/done.txt",
            seed=ENSEMBLE_SEEDS,
        ),
    output:
        f"{RESULTS}/methods/transolver_ensemble/done.txt",
    params:
        seeds=" ".join(str(s) for s in ENSEMBLE_SEEDS),
        splits=" ".join(AGG_SPLITS),
        ddof=config["ensemble"].get("std_ddof", 0),
    log:
        f"{RESULTS}/logs/aggregate_transolver_ensemble.log",
    shell:
        "python -m elasticity_abupt.ensemble --results-dir {RESULTS}"
        " --splits-file {input.splits} --splits {params.splits}"
        " --seeds {params.seeds} --ddof {params.ddof}"
        " --predictions predictions_transolver --method transolver_ensemble > {log} 2>&1"


rule aggregate_fe_stress_ensemble:
    """FE-stress members (same seeds) -> methods/fe_stress_ensemble."""
    input:
        splits=f"{DATA}/splits.json",
        members=expand(
            f"{RESULTS}/predictions_fe_stress/seed{{seed}}/done.txt",
            seed=ENSEMBLE_SEEDS,
        ),
    output:
        f"{RESULTS}/methods/fe_stress_ensemble/done.txt",
    params:
        seeds=" ".join(str(s) for s in ENSEMBLE_SEEDS),
        splits=" ".join(AGG_SPLITS),
        ddof=config["ensemble"].get("std_ddof", 0),
    log:
        f"{RESULTS}/logs/aggregate_fe_stress_ensemble.log",
    shell:
        "python -m elasticity_abupt.ensemble --results-dir {RESULTS}"
        " --splits-file {input.splits} --splits {params.splits}"
        " --seeds {params.seeds} --ddof {params.ddof}"
        " --predictions predictions_fe_stress --method fe_stress_ensemble > {log} 2>&1"


rule benchmark:
    """Inference cost per sample: FE solve vs surrogates (all cores: runs alone)."""
    input:
        cfg=f"{DATA}/sample_config.yaml",
        splits=f"{DATA}/splits.json",
        methods=expand(f"{RESULTS}/methods/{{method}}/done.txt", method=EVAL_METHODS),
    output:
        f"{RESULTS}/benchmark.json",
    params:
        methods=" ".join(EVAL_METHODS),
        splits=" ".join(BENCHMARK["splits"]),
        n=BENCHMARK["n_samples"],
    threads: workflow.cores
    log:
        f"{RESULTS}/logs/benchmark.log",
    shell:
        "{SINGLE_THREAD} python -m elasticity_abupt.benchmark --config {input.cfg}"
        " --data-dir {DATA} --results-dir {RESULTS} --methods {params.methods}"
        " --splits {params.splits} --n-samples {params.n} --out {output} > {log} 2>&1"


rule physics_residual:
    """ℓ2 and energy-norm residuals of every method's mean displacement (label-free)."""
    input:
        methods=expand(f"{RESULTS}/methods/{{method}}/done.txt", method=EVAL_METHODS),
        systems=SYSTEM_FILES,  # data.smk: every sample's assembled K, f
        raw=RAW_FILES,  # node coordinates for the AMG near-null space
    output:
        expand(f"{RESULTS}/residual/{{method}}.csv", method=EVAL_METHODS),
    params:
        methods=" ".join(EVAL_METHODS),
        splits=" ".join(EVAL_SPLITS),
        cycles=EVAL.get("amg_cycles", 1),
    log:
        f"{RESULTS}/logs/physics_residual.log",
    shell:
        "python -m elasticity_abupt.system residual --data-dir {DATA} --results-dir {RESULTS}"
        " --methods {params.methods} --splits {params.splits}"
        " --amg-cycles {params.cycles} > {log} 2>&1"


rule evaluate:
    """All UQ methods -> metrics.json, per-sample CSVs and figures."""
    input:
        splits=f"{DATA}/splits.json",
        methods=expand(f"{RESULTS}/methods/{{method}}/done.txt", method=EVAL_METHODS),
        residual=(
            expand(f"{RESULTS}/residual/{{method}}.csv", method=EVAL_METHODS)
            if RESIDUAL
            else []
        ),
        benchmark=f"{RESULTS}/benchmark.json",
        finetune=f"{RESULTS}/finetune/finetune.json",  # finetune.smk
    output:
        metrics=f"{RESULTS}/metrics.json",
        figures=expand(
            f"{RESULTS}/figures/{{name}}.{{ext}}",
            name=KEY_FIGURES + [f"examples_id_ood_{m}" for m in EVAL_METHODS[1:]],
            ext=["png", "pdf"],
        ),
        per_sample=expand(f"{RESULTS}/per_sample/{{method}}.csv", method=EVAL_METHODS),
    params:
        methods=" ".join(EVAL_METHODS),
        seeds=" ".join(str(s) for s in ENSEMBLE_SEEDS),
    log:
        f"{RESULTS}/logs/evaluate.log",
    shell:
        "python -m elasticity_abupt.evaluate --data-dir {DATA} --results-dir {RESULTS}"
        " --methods {params.methods} --seeds {params.seeds}"
        " --coverage-k {EVAL[coverage_k]} --id-split {EVAL[id_split]}"
        " --ood-split {EVAL[ood_split]} --run-name {RUN} --benchmark {input.benchmark}"
        " --finetune {input.finetune}"
        +(" --residual" if RESIDUAL else "")
        +(f" --calibration-split {CALIBRATION_SPLIT}" if CALIBRATION_SPLIT else "")
        +(
            f" --bootstrap {BOOT.get('n_resamples',0)}"
            f" --bootstrap-confidence {BOOT.get('confidence',0.95)}"
            f" --bootstrap-seed {BOOT.get('seed',0)}"
        )
        +" > {log} 2>&1"


rule results_table:
    """Markdown results table rendered from metrics.json (source for the README)."""
    input:
        f"{RESULTS}/metrics.json",
    output:
        f"{RESULTS}/results_table.md",
    shell:
        "python -m elasticity_abupt.report {input} --output {output}"


rule evaluate_all:
    input:
        rules.evaluate.output,
        rules.results_table.output,


# Not part of `all`: the promoted files are tracked in git, so they are only updated
# deliberately (`snakemake --cores 1 promote_results`) after a full run.
rule promote_results:
    """Copy the full run's metrics, results table and key figures to results/."""
    input:
        metrics=f"{PROMOTE_FROM}/metrics.json",
        table=f"{PROMOTE_FROM}/results_table.md",
        figures=expand(f"{PROMOTE_FROM}/figures/{{name}}.png", name=PROMOTED_FIGURES),
    output:
        metrics="results/metrics.json",
        table="results/results_table.md",
        figures=expand("results/figures/{name}.png", name=PROMOTED_FIGURES),
    shell:
        "cp {input.metrics} {output.metrics} && cp {input.table} {output.table}"
        " && for f in {input.figures}; do cp $f results/figures/; done"


# Not part of `all`: rewrites the generated results block of the git-tracked README from
# the promoted results table (run after `promote_results`). CI runs it with --check.
rule update_readme:
    """Insert results/results_table.md into README.md between the results markers."""
    input:
        table="results/results_table.md",
    shell:
        "python -m elasticity_abupt.readme --readme README.md --table {input.table}"
