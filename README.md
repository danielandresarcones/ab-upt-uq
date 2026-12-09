# Does an AB-UPT surrogate know when it is wrong?

**Uncertainty-aware physics transformer for 2D linear elasticity across geometries.**

[![CI](https://github.com/danielandresarcones/ab-upt-uq/actions/workflows/ci.yml/badge.svg)](https://github.com/danielandresarcones/ab-upt-uq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

AB-UPT (Anchored-Branched Universal Physics Transformer) was developed for automotive CFD.
This project asks two questions: does it transfer to structural mechanics on *new*
geometries, and does a deep ensemble of AB-UPTs flag its own failures when the geometry
is out of distribution?

![Per-sample predicted uncertainty vs. actual error, ID vs. OOD](results/figures/key_uncertainty_vs_error.png)

*Key figure: per-sample predicted uncertainty (mean nodal std of von Mises) vs. actual
relative L2 error of von Mises, for the in-distribution test set (circular holes) and the
held-out elliptical-hole family (OOD). Left: 5-member AB-UPT deep ensemble; middle: single
AB-UPT with a Gaussian-NLL head (baseline); right: 5-member Transolver ensemble (baseline).*

## What is in this repository

| Stage | What | Where |
|---|---|---|
| FE data | gmsh geometries + FEniCSx (dolfinx 0.10) plane-stress P2 solver, validated before any data is generated | [`geometry.py`](src/elasticity_abupt/geometry.py), [`solver.py`](src/elasticity_abupt/solver.py), [`test_validation.py`](tests/test_validation.py) |
| Surrogate | AB-UPT from [Noether](https://github.com/Emmi-AI/noether), configured for 2D elasticity (geometry, surface and volume branches; traction as global conditioning) | [`docs/adaptation_plan.md`](docs/adaptation_plan.md), [`configs/noether/`](configs/noether/), [`model.py`](src/elasticity_abupt/model.py) |
| UQ | 5-seed deep ensemble (main method) vs. a single AB-UPT with a heteroscedastic Gaussian-NLL head (baseline, after Noether's UQ recipe) | [`ensemble.py`](src/elasticity_abupt/ensemble.py), [`nll.py`](src/elasticity_abupt/nll.py) |
| Baseline surrogate | Transolver from Noether (`AeroTransolver`, comparable parameter count, same data and splits), also as a 5-seed ensemble | [`configs/noether/transolver_elasticity.yaml`](configs/noether/transolver_elasticity.yaml), [`train.py`](src/elasticity_abupt/train.py) |
| Physics residual | label-free error indicator ‖K û − f‖ / ‖f‖ from each sample's stored FE system, prediction mapped into the P2 space by dolfinx interpolation | [`system.py`](src/elasticity_abupt/system.py) |
| Evaluation | method-agnostic accuracy, QoI and uncertainty-quality metrics; figures; tables | [`evaluate.py`](src/elasticity_abupt/evaluate.py), [`metrics.py`](src/elasticity_abupt/metrics.py) |
| Orchestration | everything is a Snakemake rule; all parameters in [`config/config.yaml`](config/config.yaml) | [`workflow/`](workflow/) |

Interfaces between stages (HDF5 layouts, splits, prediction files) are specified in
[`docs/contracts.md`](docs/contracts.md).

### Problem

* 2D linear elastic **plane stress**, plate 2 x 1 (nondimensional), E = 1, ν = 0.3,
  quadratic (P2) elements on curved 6-node triangles; nodal stresses by global L2
  projection onto the P2 space (see the docstring of [`solver.py`](src/elasticity_abupt/solver.py)).
* Right edge: traction t = (t_x, t_y), t_x ~ U(0.5, 1.5), t_y ~ U(-0.3, 0.3).
  Left edge: u_x = 0, one pinned node (u_y = 0) at the bottom-left corner, plus a
  parabolic shear traction τ(y) = -6 t_y (y/H)(1 - y/H) that balances t_y exactly.
  Without it the pinned node reacts the whole vertical load as a point force, a
  non-convergent stress singularity that dominated the global von Mises maximum; the
  parabolic profile (the classical shear distribution at a cantilever support) vanishes
  at the corners and keeps the domain-wide maximum mesh-converged.
* Geometry families with random parameters and minimum ligament/clearance constraints:
  **A** one circular hole, **B** two circular holes (in distribution, 80/10/10
  train/val/test), **C** one elliptical hole with random aspect ratio and orientation
  (**OOD**: never used for training or model selection).
* Validation gate (pytest, a Snakemake dependency of every sample): Kirsch stress
  concentration factor ≈ 3 for a small hole (5 % tolerance), mesh convergence of the
  domain-wide max von Mises (< 2 % between the two finest of three levels), and exact
  uniform stress for a plate without a hole. The measured values are written to
  `data/{run}/validation.json`.

### Surrogate and uncertainty

* **Branches**: geometry branch = boundary points with boundary-type one-hot and outward
  normal; *surface* branch = hole-boundary nodes → hoop stress and von Mises; *volume*
  branch = all nodes → displacement and von Mises. Applied traction enters through
  Noether's global conditioning. Random anchor subsets during training; at inference every
  node is queried against a fixed anchor set, so meshes of any size are handled.
* **Deep ensemble** (main): 5 members that differ only in their seed; predictive mean and
  std per node.
* **Gaussian-NLL head** (baseline): one AB-UPT of the same size with a log-variance output
  per field, trained with β-NLL; std from the aleatoric variance plus the spread over
  K anchor subsets (law of total variance). Noether's `recipes/uncertainty_quantification`
  is only on Noether's development branch and does not accept our conditioning input, so
  this is our own implementation of the same approach on top of the released Noether.
* **Transolver ensemble** (baseline surrogate): Noether's `AeroTransolver` with a
  parameter count comparable to the AB-UPT, trained on the same data and splits with the
  same seeds. Transolver has no global-conditioning input, so the normalised traction is
  broadcast to every point as an extra feature (along with boundary type and normal).
* **Per-sample uncertainty scores**: mean nodal std of von Mises (primary), max nodal std,
  and a load-normalised score (mean std / mean predicted von Mises). All are label-free.
* **Physics residual** (label-free, no ensemble needed): for every sample the assembled
  P2 stiffness matrix K (Dirichlet rows applied) and load vector f are stored; the
  predicted mean displacement is mapped into the FE space with dolfinx interpolation and
  scored by ‖K û − f‖ / ‖f‖. The FE solution itself gives a residual at round-off level.

## Pipeline

```mermaid
flowchart LR
    cfg[config/config.yaml] --> val
    subgraph data [FE data: FEniCSx + gmsh]
        val[validate_fe<br/>Kirsch, convergence, uniform stress] --> gen[generate_sample<br/>A, B, C families]
        gen --> splits[make_splits<br/>ID 80/10/10, OOD = C]
        gen --> sys[assemble_system<br/>K, f per sample]
    end
    subgraph surrogate [AB-UPT with Noether]
        export[export<br/>Noether dataset + train-only norm stats]
        export --> train[train_member x 5 seeds]
        train --> pred[predict_member<br/>all nodes]
        export --> tnll[train_nll]
        tnll --> pnll[predict_nll<br/>K anchor passes]
        export --> ttr[train_transolver x 5 seeds]
        ttr --> ptr[predict_transolver]
    end
    subgraph uq [Evaluation]
        agg[aggregate_ensemble<br/>mean, std]
        res[physics_residual<br/>K û - f]
        ev[evaluate<br/>metrics.json, figures]
    end
    gen --> export
    splits --> export
    pred --> agg --> ev
    ptr --> agg
    pnll --> ev
    sys --> res
    agg --> res --> ev
    pnll --> res
    ev --> promote[promote_results] --> readme[update_readme]
```

## Reproduce

```bash
mamba env create -f environment.yml   # FEniCSx/gmsh/MPI (conda-forge) + Noether/PyTorch (pip)
conda activate abupt-uq

snakemake --cores 8 --resources gpu=1                         # full pipeline
snakemake promote_results update_readme --cores 1             # copy results/full -> results/, refresh README

snakemake --cores 4 --configfile config/smoke.yaml            # CPU smoke run (what CI runs)
pytest                                                        # unit + FE validation tests
```

Notes: put Snakemake targets *before* `--configfile` (it takes several values). All seeds
are fixed; FE data are bit-reproducible (BLAS pinned to one thread), GPU training is
reproducible up to floating-point non-determinism of the CUDA kernels.

## Results

All numbers below are generated from [`results/metrics.json`](results/metrics.json) by
`snakemake update_readme`; CI fails if they drift apart. Definitions of every metric are
stored in `metrics.json` (`definitions`).

<!-- results:start (generated by `snakemake update_readme`; do not edit) -->
<!-- Generated by `python -m elasticity_abupt.report` from metrics.json. Do not edit. -->
Run `full`, ensemble seeds [0, 1, 2, 3, 4], ID split `test`, OOD split `ood`. Nominal Gaussian coverage of ±2σ: 0.954.

**Accuracy** (mean over samples)

| Method | Split | n | rel. L2 u | rel. L2 σ_vM | rel. L2 σ_tt (hole) | rel. err. max σ_vM | dist. argmax σ_vM | rel. err. peak abs(σ_tt) |
|---|---|---|---|---|---|---|---|---|
| Deep ensemble | ID | 50 | 0.0252 | 0.052 | 0.068 | 0.0311 | 0.0447 | 0.0253 |
| Deep ensemble | OOD | 100 | 0.0576 | 0.175 | 0.492 | 0.327 | 0.361 | 0.35 |
| Gaussian-NLL head (baseline) | ID | 50 | 0.101 | 0.152 | 0.152 | 0.119 | 0.191 | 0.0611 |
| Gaussian-NLL head (baseline) | OOD | 100 | 0.136 | 0.218 | 0.507 | 0.328 | 0.348 | 0.342 |
| Transolver ensemble (baseline) | ID | 50 | 0.0693 | 0.182 | 0.12 | 0.075 | 0.0943 | 0.0595 |
| Transolver ensemble (baseline) | OOD | 100 | 0.086 | 0.203 | 0.458 | 0.272 | 0.176 | 0.333 |

**Uncertainty quality** (ρ against the per-sample relative L2 error of σ_vM; coverage pooled over nodes)

| Method | Split | n | Spearman ρ (mean std) | Spearman ρ (max std) | Spearman ρ (load-norm. std) | Spearman ρ (physics residual) | coverage ±2σ u | coverage ±2σ σ_vM | coverage ±2σ σ_tt (hole) |
|---|---|---|---|---|---|---|---|---|---|
| Deep ensemble | ID | 50 | 0.69 | 0.63 | 0.89 | 0.59 | 0.898 | 0.895 | 0.829 |
| Deep ensemble | OOD | 100 | 0.45 | 0.32 | 0.68 | -0.09 | 0.768 | 0.732 | 0.483 |
| Deep ensemble | ID + OOD | 150 | 0.56 | 0.60 | 0.81 | -0.07 | – | – | – |
| Gaussian-NLL head (baseline) | ID | 50 | 0.54 | 0.38 | 0.65 | 0.47 | 0.992 | 0.982 | 0.986 |
| Gaussian-NLL head (baseline) | OOD | 100 | 0.13 | 0.11 | 0.37 | 0.05 | 0.991 | 0.947 | 0.763 |
| Gaussian-NLL head (baseline) | ID + OOD | 150 | 0.06 | -0.01 | 0.39 | 0.11 | – | – | – |
| Transolver ensemble (baseline) | ID | 50 | 0.46 | 0.53 | 0.59 | 0.49 | 0.790 | 0.655 | 0.546 |
| Transolver ensemble (baseline) | OOD | 100 | 0.38 | 0.22 | 0.59 | 0.19 | 0.790 | 0.685 | 0.202 |
| Transolver ensemble (baseline) | ID + OOD | 150 | 0.37 | 0.28 | 0.58 | 0.27 | – | – | – |

**ID-vs-OOD detection**

| Method | AUROC (mean std) | AUROC (max std) | AUROC (load-norm. std) | AUROC (physics residual) |
|---|---|---|---|---|
| Deep ensemble | 0.70 | 0.79 | 0.84 | 0.41 |
| Gaussian-NLL head (baseline) | 0.33 | 0.31 | 0.49 | 0.43 |
| Transolver ensemble (baseline) | 0.39 | 0.35 | 0.50 | 0.42 |
<!-- results:end -->

![Load-normalised uncertainty vs. error](results/figures/key_uncertainty_vs_error_normalised.png)

![ID and OOD example: true field, ensemble mean, absolute error, ensemble std](results/figures/examples_id_ood.png)

![Ensemble std vs. physics residual as predictors of the error](results/figures/residual_vs_std.png)

*Label-free error predictors for the AB-UPT ensemble: ensemble std, load-normalised
std, and the FE residual ‖K û − f‖ / ‖f‖ of the ensemble-mean displacement.*

### Reading the results

Qualitative reading of the tables and figures above; every number is in the tables.

* **Transfer to structural mechanics works in distribution.** On the ID test set the
  ensemble mean reproduces displacement, von Mises and the hole hoop stress closely,
  including the peak hoop stress and the location of the von Mises maximum.
* **The elliptical holes are a hard shift.** OOD errors are several times the ID errors,
  most strongly for the hoop stress on the hole boundary: the sharp stress concentration
  at the ellipse tips is under-predicted (example figure, bottom row).
* **The ensemble knows partly when it is wrong.** Its uncertainty ranks per-sample errors
  in distribution and separates OOD from ID samples better than chance; normalising the
  std by the predicted stress level (the load-normalised score) improves both the
  ranking and the ID/OOD separation clearly.
* **…but it is overconfident exactly where it matters.** Node-level ±2σ coverage is
  somewhat below nominal in distribution and drops sharply on OOD samples, most for the
  hoop stress at the hole: the members agree on a wrong answer at the ellipse tips.
* **The Gaussian-NLL baseline does not flag the shift.** It is less accurate than the
  ensemble mean, its intervals are wide in distribution (coverage above nominal), and
  none of its uncertainty scores separates OOD from ID better than chance (for the raw
  std the OOD samples even get *less* uncertainty). A plausible reason is that the
  aleatoric head learns the error levels of the training geometries, which carries no
  information about novel ones.
* **AB-UPT beats a matched Transolver in distribution.** With a comparable parameter
  count and the same data, the Transolver ensemble is clearly less accurate on the ID test
  set for every field. Its OOD errors are similar to its ID errors for von Mises, and on
  some OOD QoIs (location and value of the von Mises maximum) it is better than the
  AB-UPT ensemble; its ID/OOD gap is small mainly because its ID error is large. Its
  ensemble spread ranks errors less well, under-covers already in distribution, and does
  not separate OOD from ID.
* **The physics residual is not a useful error indicator here.** ‖K û − f‖ / ‖f‖ is
  far above one for every method although the displacement errors are 15 % or less:
  K amplifies small-scale roughness of the predicted field, so the residual measures
  roughness rather than the smooth, geometry-driven error that dominates OOD. It ranks
  errors moderately within the ID test set but hardly at all on OOD samples; its AUROC is
  below 0.5 for all methods (OOD predictions are, if anything, smoother). The ensemble
  std, in particular its load-normalised version, is the better label-free signal in this
  setting.

## Limitations

* **Small, 2D, linear problem.** 400 training samples, one material, one load case type;
  conclusions about OOD detection are specific to this geometry shift (ellipses) and may
  not carry over to other shifts.
* **Single evaluation run.** Metrics come from one realisation of the data and of the
  ensemble seeds; no confidence intervals over repeated runs.
* **Baseline not tuned.** The Gaussian-NLL head uses recipe defaults and β = 0.5 without a
  sweep; a tuned baseline could do better. The baseline is also a single model, so its
  accuracy is compared with a 5-model ensemble mean. The Transolver baseline is likewise
  untuned (matched parameter count, AB-UPT training settings).
* **Residual in the algebraic ℓ2 norm.** The physics residual uses the plain
  ‖K û − f‖ of the assembled system, which weights high-frequency error components most;
  a dual-norm (energy) residual would estimate the error properly but needs a solve
  with K, i.e. costs as much as the FE solution.
* **Uncertainty scores are summaries.** Per-sample scores average nodal std over the whole
  plate; the most important failures (stress concentrations at the hole) are local.
* **Boundary conditions deviate from a single pinned support** (parabolic left-edge shear,
  see *Problem*); the domain-wide max von Mises therefore sits at the bending root corner
  in some samples rather than at the hole.
* **Noether is research-only** (non-production license), which restricts downstream use
  of the trained models.

## Roadmap

* **Multi-fidelity training**: coarse and fine meshes of the same geometry in one dataset.
* **Scaling study**: model size x data size, to separate under-fitting from genuine OOD error.
* **Multi-GPU runs** with Noether's distributed/SLURM launchers for larger ensembles.
* **3D problems**: solid parts with holes and fillets; AB-UPT's native setting.
* **Physics-informed training**: use the FE residual (here only an a-posteriori
  indicator) as a training loss or PINO-style model-discrepancy term.

## Development

* Branches `feat/*`, `fix/*`, `docs/*`, `results/*` merged into `main` with `--no-ff`.
* `pre-commit` (ruff lint + format, snakefmt, file hygiene) and GitHub Actions
  ([`ci.yml`](.github/workflows/ci.yml)): pre-commit, pytest, README/results consistency,
  smoke pipeline on CPU.

## Credits, citation and license

* **AB-UPT**: B. Alkin, M. Bleeker, R. Kurle, T. Kronlachner, R. Sonnleitner, M. Dorfer,
  J. Brandstetter, *AB-UPT: Scaling Neural CFD Surrogates for High-Fidelity Automotive
  Aerodynamics Simulations via Anchored-Branched Universal Physics Transformers*,
  [arXiv:2502.09692](https://arxiv.org/abs/2502.09692) (2025).
* **Noether** by Emmi AI ([github.com/Emmi-AI/noether](https://github.com/Emmi-AI/noether)),
  used as a pip dependency (`emmiai-noether==2026.4.0`), **not vendored**. Noether is
  released under the Emmi AI **Non-Production License** (research use only); see its
  [LICENSE](https://github.com/Emmi-AI/noether/blob/main/LICENSE.txt). Our code extends
  its classes by subclassing and configuration only.
* **FEniCSx** (dolfinx) and **gmsh** for the finite-element data.
* Our own code is MIT-licensed ([LICENSE](LICENSE)); cite it via [CITATION.cff](CITATION.cff).

Developed with AI-assisted coding; problem design, physics validation and evaluation by
Daniel Andrés Arcones.
