# FE data generation, validation tests and splits (Phase 1).
#
# validate_fe      -> pytest FE validation (Kirsch, mesh convergence, sanity); must pass
# stage_config     -> config sections a stage depends on ({DATA}/{sample,split}_config.yaml)
# generate_sample  -> one serial FE solve per sample: {DATA}/raw/{family}/{sample_id}.h5
# make_splits      -> {DATA}/splits.json
# data_summary     -> per-family mesh sizes / timings of the generated samples
#
# One job per sample: process start-up (imports + cached FFCx forms) is < 1 s, and
# per-sample outputs keep Snakemake's bookkeeping exact. Parallelism comes from
# Snakemake jobs; every job is single-threaded (no MPI, BLAS/OpenMP threads = 1).

import yaml

SINGLE_THREAD = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
FAMILIES = ["A", "B", "C"]
SAMPLE_IDS = {f: [f"{f}{i:04d}" for i in range(config["samples"][f])] for f in FAMILIES}
RAW_FILES = [f"{DATA}/raw/{f}/{s}.h5" for f in FAMILIES for s in SAMPLE_IDS[f]]
FE_SOURCES = [
    "src/elasticity_abupt/geometry.py",
    "src/elasticity_abupt/solver.py",
    "src/elasticity_abupt/generate.py",
]


wildcard_constraints:
    family="[ABC]",
    sample_id=r"[ABC]\d{4}",


rule validate_fe:
    input:
        FE_SOURCES,
        "tests/test_validation.py",
    output:
        ok=f"{DATA}/validation.ok",
        report=f"{DATA}/validation.json",
    log:
        f"{DATA}/logs/validate_fe.log",
    shell:
        "{SINGLE_THREAD} FE_VALIDATION_REPORT={output.report} "
        "python -m pytest -m fem tests/test_validation.py -q -p no:cacheprovider "
        "> {log} 2>&1 && touch {output.ok}"


CONFIG_SECTIONS = {
    "sample": ["seed", "physics", "geometry", "mesh"],  # determines sample content
    "split": ["seed", "samples", "splits"],
}


rule stage_config:
    """Dump the config sections a stage depends on; re-run when they change."""
    output:
        f"{DATA}/{{stage}}_config.yaml",
    wildcard_constraints:
        stage="|".join(CONFIG_SECTIONS),
    params:
        cfg=lambda wc: {k: config[k] for k in CONFIG_SECTIONS[wc.stage]},
    run:
        with open(output[0], "w") as fh:
            yaml.safe_dump(params.cfg, fh, sort_keys=True)


rule generate_sample:
    input:
        cfg=f"{DATA}/sample_config.yaml",
        sources=FE_SOURCES,
        validated=(
            f"{DATA}/validation.ok"
            if config["validation"]["run_before_generation"]
            else []
        ),
    output:
        f"{DATA}/raw/{{family}}/{{sample_id}}.h5",
    log:
        f"{DATA}/logs/generate/{{family}}/{{sample_id}}.log",
    threads: 1
    params:
        index=lambda wc: int(wc.sample_id[1:]),
    shell:
        "{SINGLE_THREAD} python -m elasticity_abupt.generate --config {input.cfg} "
        "--family {wildcards.family} --index {params.index} --out {output} > {log} 2>&1"


rule assemble_system:
    """Stiffness matrix K (Dirichlet applied), load f, nodal->P2 interpolation (Phase 3b)."""
    input:
        cfg=f"{DATA}/sample_config.yaml",
        raw=f"{DATA}/raw/{{family}}/{{sample_id}}.h5",
        sources=[*FE_SOURCES, "src/elasticity_abupt/system.py"],
    output:
        f"{DATA}/system/{{family}}/{{sample_id}}.h5",
    log:
        f"{DATA}/logs/system/{{family}}/{{sample_id}}.log",
    threads: 1
    params:
        index=lambda wc: int(wc.sample_id[1:]),
    shell:
        "{SINGLE_THREAD} python -m elasticity_abupt.system assemble --config {input.cfg}"
        " --family {wildcards.family} --index {params.index} --raw {input.raw}"
        " --out {output} > {log} 2>&1"


rule assemble_stress_operator:
    """FE stress operators M, C and Dirichlet dofs (FE-stress experiment)."""
    input:
        cfg=f"{DATA}/sample_config.yaml",
        raw=f"{DATA}/raw/{{family}}/{{sample_id}}.h5",
        sources=[*FE_SOURCES, "src/elasticity_abupt/fe_operators.py"],
    output:
        f"{DATA}/stress_op/{{family}}/{{sample_id}}.h5",
    log:
        f"{DATA}/logs/stress_op/{{family}}/{{sample_id}}.log",
    threads: 1
    params:
        index=lambda wc: int(wc.sample_id[1:]),
    shell:
        "{SINGLE_THREAD} python -m elasticity_abupt.fe_operators --config {input.cfg}"
        " --family {wildcards.family} --index {params.index} --raw {input.raw}"
        " --out {output} > {log} 2>&1"


rule make_splits:
    input:
        f"{DATA}/split_config.yaml",
    output:
        f"{DATA}/splits.json",
    shell:
        "python -m elasticity_abupt.splits --config {input} --out {output}"


rule data_summary:
    input:
        RAW_FILES,
    output:
        f"{DATA}/data_summary.json",
    shell:
        "python -m elasticity_abupt.data_summary --out {output} {input}"


SYSTEM_FILES = [f"{DATA}/system/{f}/{s}.h5" for f in FAMILIES for s in SAMPLE_IDS[f]]
STRESS_OP_FILES = [
    f"{DATA}/stress_op/{f}/{s}.h5" for f in FAMILIES for s in SAMPLE_IDS[f]
]


rule data_all:
    input:
        RAW_FILES,
        SYSTEM_FILES,
        STRESS_OP_FILES,
        f"{DATA}/splits.json",
        f"{DATA}/data_summary.json",
