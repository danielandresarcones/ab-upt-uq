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
* **Energy-norm residual**: for any û in the FE space, rᵀK⁻¹r with r = f − K û is exactly
  the squared energy-norm error w.r.t. the FE solution. We estimate it label-free as
  rᵀBr with B = one algebraic-multigrid V-cycle (PETSc GAMG, rigid-body near-null space),
  and compute the exact value with a sparse LU only as a reference (it uses the FE
  solution, so it is the ceiling of any energy-norm indicator, not a deployable score).
* **AB-UPT + FE stresses** (experiment, in the spirit of NNDFEM, Wang et al. 2024): the
  network's displacement is the only predicted field; stresses come from it through the
  FE discretisation in a differentiable PyTorch layer (Dirichlet dofs set to zero,
  `σ = M⁻¹ C û` with the solver's own L2-projection operators M, C assembled per geometry
  by dolfinx, a Jacobi-CG solve whose backward pass is the same solve). Training uses the
  same per-field loss on all nodes, so stresses and displacement are consistent by
  construction. Each of the 5 members is fine-tuned from the plain member of the same
  seed: an all-node float32 epoch costs ~15x a plain one, so training from scratch did
  not fit the time budget (see *Limitations*).
* **Inference cost**: median time per sample of the FE solve (meshing, assembly, solve,
  stress projection; single-threaded CPU) vs every surrogate pipeline (GPU forward passes
  of all members, plus meshing, operator assembly and the FE layer for the FE-stress
  variant).

## Pipeline

```mermaid
flowchart LR
    cfg[config/config.yaml] --> val
    subgraph data [FE data: FEniCSx + gmsh]
        val[validate_fe<br/>Kirsch, convergence, uniform stress] --> gen[generate_sample<br/>A, B, C families]
        gen --> splits[make_splits<br/>ID 80/10/10, OOD = C]
        gen --> sys[assemble_system<br/>K, f per sample]
        gen --> sop[assemble_stress_operator<br/>M, C per sample]
    end
    subgraph surrogate [AB-UPT with Noether]
        export[export<br/>Noether dataset + train-only norm stats]
        export --> train[train_member x 5 seeds]
        train --> pred[predict_member<br/>all nodes]
        export --> tnll[train_nll]
        tnll --> pnll[predict_nll<br/>K anchor passes]
        export --> ttr[train_transolver x 5 seeds]
        ttr --> ptr[predict_transolver]
        train --> tfe[train_fe_stress x 5 seeds<br/>fine-tune, FE stress layer]
        tfe --> pfe[predict_fe_stress]
    end
    subgraph uq [Evaluation]
        agg[aggregate_ensemble<br/>mean, std]
        res[physics_residual<br/>K û - f]
        bench[benchmark<br/>inference cost vs FE]
        ev[evaluate<br/>metrics.json, figures]
    end
    gen --> export
    splits --> export
    pred --> agg --> ev
    ptr --> agg
    pfe --> agg
    sop --> tfe
    sop --> pfe
    agg --> bench --> ev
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

Notes: put Snakemake targets *before* `--configfile` (it takes several values). Training
uses bf16 mixed precision on GPU, except the FE-stress fine-tuning (float32 with TF32
matmuls: its loss differentiates the predicted displacement); inference runs in float32.
The full pipeline takes several hours on a laptop GPU, most of it the FE-stress
fine-tuning (~40 min per member). Keep the machine awake (e.g. `systemd-inhibit`). All seeds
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
| Deep ensemble | ID | 50 | 0.0251 | 0.052 | 0.0681 | 0.0311 | 0.0449 | 0.0251 |
| Deep ensemble | OOD | 100 | 0.0574 | 0.175 | 0.492 | 0.327 | 0.361 | 0.35 |
| Gaussian-NLL head (baseline) | ID | 50 | 0.101 | 0.152 | 0.152 | 0.119 | 0.191 | 0.0611 |
| Gaussian-NLL head (baseline) | OOD | 100 | 0.136 | 0.218 | 0.507 | 0.328 | 0.349 | 0.342 |
| Transolver ensemble (baseline) | ID | 50 | 0.0693 | 0.182 | 0.12 | 0.0751 | 0.0939 | 0.0597 |
| Transolver ensemble (baseline) | OOD | 100 | 0.0861 | 0.203 | 0.458 | 0.272 | 0.176 | 0.333 |
| AB-UPT + FE stresses (ensemble) | ID | 50 | 0.083 | 0.0812 | 0.0899 | 0.0372 | 0.08 | 0.0384 |
| AB-UPT + FE stresses (ensemble) | OOD | 100 | 0.0951 | 0.198 | 0.464 | 0.314 | 0.427 | 0.379 |

**Uncertainty quality** (ρ against the per-sample relative L2 error of σ_vM; coverage pooled over nodes)

| Method | Split | n | Spearman ρ (mean std) | Spearman ρ (max std) | Spearman ρ (load-norm. std) | Spearman ρ (residual ℓ2) | Spearman ρ (residual energy, AMG) | coverage ±2σ u | coverage ±2σ σ_vM | coverage ±2σ σ_tt (hole) |
|---|---|---|---|---|---|---|---|---|---|---|
| Deep ensemble | ID | 50 | 0.70 | 0.64 | 0.89 | 0.59 | 0.64 | 0.897 | 0.895 | 0.828 |
| Deep ensemble | OOD | 100 | 0.45 | 0.32 | 0.68 | -0.08 | 0.03 | 0.768 | 0.732 | 0.484 |
| Deep ensemble | ID + OOD | 150 | 0.56 | 0.60 | 0.81 | -0.07 | -0.02 | – | – | – |
| Gaussian-NLL head (baseline) | ID | 50 | 0.54 | 0.38 | 0.65 | 0.47 | 0.54 | 0.992 | 0.982 | 0.986 |
| Gaussian-NLL head (baseline) | OOD | 100 | 0.13 | 0.11 | 0.36 | 0.06 | 0.13 | 0.991 | 0.947 | 0.764 |
| Gaussian-NLL head (baseline) | ID + OOD | 150 | 0.06 | -0.01 | 0.39 | 0.11 | 0.16 | – | – | – |
| Transolver ensemble (baseline) | ID | 50 | 0.46 | 0.54 | 0.58 | 0.50 | 0.62 | 0.789 | 0.655 | 0.545 |
| Transolver ensemble (baseline) | OOD | 100 | 0.38 | 0.22 | 0.59 | 0.19 | 0.36 | 0.790 | 0.685 | 0.202 |
| Transolver ensemble (baseline) | ID + OOD | 150 | 0.37 | 0.28 | 0.57 | 0.27 | 0.42 | – | – | – |
| AB-UPT + FE stresses (ensemble) | ID | 50 | 0.63 | 0.44 | 0.84 | 0.57 | 0.35 | 0.393 | 0.873 | 0.880 |
| AB-UPT + FE stresses (ensemble) | OOD | 100 | 0.44 | 0.37 | 0.71 | 0.01 | 0.35 | 0.476 | 0.795 | 0.584 |
| AB-UPT + FE stresses (ensemble) | ID + OOD | 150 | 0.49 | 0.52 | 0.78 | -0.09 | 0.07 | – | – | – |

**ID-vs-OOD detection**

| Method | AUROC (mean std) | AUROC (max std) | AUROC (load-norm. std) | AUROC (residual ℓ2) | AUROC (residual energy, AMG) |
|---|---|---|---|---|---|
| Deep ensemble | 0.70 | 0.79 | 0.84 | 0.41 | 0.39 |
| Gaussian-NLL head (baseline) | 0.33 | 0.31 | 0.49 | 0.43 | 0.41 |
| Transolver ensemble (baseline) | 0.39 | 0.35 | 0.49 | 0.42 | 0.42 |
| AB-UPT + FE stresses (ensemble) | 0.63 | 0.73 | 0.80 | 0.35 | 0.39 |

**Inference cost** (median over 20 samples of test, ood; CPU `13th Gen Intel(R) Core(TM) i7-13620H` single-threaded for FE work, GPU `NVIDIA GeForce RTX 5050 Laptop GPU`)

| Pipeline | median time per sample [s] | speed-up vs FE | components |
|---|---|---|---|
| FE solve (reference) | 0.209 | 1x | meshing + FE assembly + solve + stress projection |
| Deep ensemble | 0.168 | 1.24x | network forward passes (all members) |
| Transolver ensemble (baseline) | 0.106 | 1.96x | network forward passes (all members) |
| AB-UPT + FE stresses (ensemble) | 0.25 | 0.835x | meshing + assembly of M, C + network forward passes (all members) + FE stress layer (all members) |

**Energy-norm check** (AMG estimate vs exact energy-norm error; the exact error uses the FE solution and is the ceiling of any energy-norm indicator)

| Method | Split | effectivity AMG / exact, median [min, max] | Spearman ρ (exact energy err., reference) | median exact energy err. | median bf16 floor | median time AMG [s] | median time LU [s] |
|---|---|---|---|---|---|---|---|
| Deep ensemble | ID | 1.62 [1.46, 1.90] | 0.65 | 0.715 | 0.399 | 0.037 | 0.075 |
| Deep ensemble | OOD | 1.58 [1.43, 1.80] | 0.07 | 0.659 | 0.373 | 0.034 | 0.068 |
| Gaussian-NLL head (baseline) | ID | 1.61 [1.45, 1.98] | 0.54 | 2.4 | 0.399 | 0.037 | 0.074 |
| Gaussian-NLL head (baseline) | OOD | 1.62 [1.47, 1.84] | 0.09 | 2.13 | 0.373 | 0.034 | 0.067 |
| Transolver ensemble (baseline) | ID | 1.69 [1.56, 2.09] | 0.60 | 3.35 | 0.399 | 0.037 | 0.073 |
| Transolver ensemble (baseline) | OOD | 1.69 [1.53, 1.92] | 0.33 | 3.13 | 0.373 | 0.033 | 0.067 |
| AB-UPT + FE stresses (ensemble) | ID | 1.23 [1.14, 1.61] | 0.29 | 0.457 | 0.399 | 0.036 | 0.073 |
| AB-UPT + FE stresses (ensemble) | OOD | 1.20 [1.11, 1.41] | 0.41 | 0.431 | 0.373 | 0.033 | 0.067 |
<!-- results:end -->

![Load-normalised uncertainty vs. error](results/figures/key_uncertainty_vs_error_normalised.png)

![ID and OOD example: true field, ensemble mean, absolute error, ensemble std](results/figures/examples_id_ood.png)

![FE-stress ensemble: ID and OOD example](results/figures/examples_id_ood_fe_stress_ensemble.png)

*AB-UPT + FE stresses (ensemble), same samples: stresses derived from the predicted
displacement through the FE operators.*

![Ensemble std vs. physics residual as predictors of the error](results/figures/residual_vs_std.png)

*Label-free error predictors for the AB-UPT ensemble: ensemble std, load-normalised
std, and the FE residual of the ensemble-mean displacement in the ℓ2 and in the
(AMG-estimated) energy norm.*

![Energy-norm estimator check and ceiling](results/figures/energy_norm_check.png)

*Left: AMG estimate vs exact energy-norm error (dashed: y = x). Right: the exact
energy-norm error itself vs the von Mises error, i.e. the best any energy-norm indicator
could do.*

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
* **The physics residual is not a useful error indicator here, in either norm.**
  ‖K û − f‖ / ‖f‖ is far above one for every method although the displacement errors are
  15 % or less: K amplifies small-scale roughness of the predicted field. The energy norm
  is the principled fix, and the AMG estimate reproduces the exact energy-norm error
  closely (stable effectivity, near-perfect rank correlation) at a fraction of a solve.
  But the exact energy-norm error *itself* does not predict the von Mises error on OOD
  samples and does not separate OOD from ID. The reason is architectural: the surrogate
  is trained on nodal displacement values, and von Mises comes from a separate output
  head, not from ∇û. The energy norm measures the element-scale roughness of the
  displacement head, which is unrelated to the error of the stress head under a geometry
  shift. Output precision is not the cause: the members are trained in bf16 but predict
  in float32, and the energy-norm table shows that rounding even the *exact* FE solution
  to bf16 (the "bf16 floor") stays well below the models' energy-norm errors. Making the
  residual meaningful requires stresses derived from û through the FE operators (next
  bullet). The ensemble std, in particular its load-normalised version, is the better
  label-free signal in this setting.
* **Deriving the stresses through the FE operators does not pay off here.** The
  fine-tuned FE-stress ensemble is less accurate than the plain ensemble on every ID
  metric, including displacement, and OOD it is mixed: slightly better on hoop stress and
  on the value of the von Mises maximum, worse on the rest. The first fine-tuning epochs
  show why: the stresses obtained from the plain members' displacement are far off, so
  the nodally accurate displacement has inaccurate gradients, and the network has to
  trade nodal displacement accuracy for consistent gradients. Its exact energy-norm error is
  lower than that of the plain ensemble, and that error (and its AMG estimate) now ranks
  the von Mises error somewhat on OOD samples. But it still does not separate OOD from
  ID, and its displacement intervals under-cover badly. Error is largest, and the ensemble
  std concentrates, along the clamped edge, where the masked Dirichlet dofs meet the
  network's displacement. The load-normalised ensemble std remains the best label-free
  signal.
* **The speed-up is small and the FE-stress pipeline gives it away.** On ~5k-node 2D
  meshes a single-threaded FE solve is already fast, so the plain AB-UPT ensemble (five
  forward passes over all nodes) is only modestly faster than the solver, and the
  Transolver ensemble somewhat more. The FE-stress variant additionally needs the mesh
  and the assembled operators of every new geometry plus the FE layer of every member;
  on top of the forward passes this makes the pipeline slower than solving the FE problem
  directly. Surrogates pay off
  where FE solves are expensive (3D, fine meshes, nonlinear problems), not here.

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
* **Residual indicators need an assembled system.** Both residuals need the mesh and
  the assembled K, f of every new geometry, i.e. most of the cost of an FE solve except
  the solve itself. The same holds for the FE-stress variant (mesh, M and C).
* **FE-stress members are fine-tuned, not trained from scratch, and break the time
  budget.** Each member starts from the plain member of the same seed and is fine-tuned
  for 60 epochs (~40 min each, over the 15-min-per-member budget of the other models;
  a 15-epoch fine-tune within budget left the validation loss far from converged). Its
  validation loss levels off as the learning rate decays, but stays above that of the plain
  members, so a longer or from-scratch schedule might do better. It also trains in float32
  with TF32 matmuls, the others in bf16. Its unused stress heads still count in the
  parameter count.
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
