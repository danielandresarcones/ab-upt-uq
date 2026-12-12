# Development history

How the project was built, in the order it happened, including the problems found along the
way and how they were fixed. Every step is a branch merged into `main` with `--no-ff`; the
commit messages hold the details (`git log --first-parent main`). The reasons behind the
choices are in `docs/design_decisions.md`.

## How the work was done

- **Specification and review by the author.** The project was specified up front: question,
  physics setup, boundary conditions, geometry families, data splits, evaluation metrics,
  phases, budgets, and working rules (no hand-written result numbers, no patching or
  vendoring of Noether, fixed seeds, phase-by-phase reporting). Changes to physics, splits
  or metrics needed explicit approval. The deviations that were approved are marked in
  `docs/design_decisions.md`.
- **AI-assisted implementation.** The code was written with AI coding agents (Claude Code),
  phase by phase. Each phase ended with a report of test and run output. Problem design,
  physics validation and the evaluation design are the author's.
- **Branch discipline.** `feat/*`, `fix/*`, `docs/*` and `results/*` branches. Results are
  promoted to `results/` only through a Snakemake rule, on their own branch, so every
  results commit says which run produced it. pre-commit (ruff, snakefmt, file hygiene) and
  GitHub Actions (lint, tests, CPU smoke pipeline, README/results consistency) enforce this.

## Phase 0: understanding Noether and AB-UPT (9 Dec 2026)

- Installed Noether 2026.4.0 next to FEniCSx 0.10 in a single conda environment. A split
  into two environments wasn't needed.
- Ran the AB-UPT showcase recipe on a synthetic dataset in the DrivAerML layout to confirm
  the forward and backward pass, checkpointing and callbacks on the local GPU.
- Read Noether's source for inputs, branches, conditioning, 2D support, dataset and
  collator registration, and launching. Recorded in `docs/adaptation_plan.md` together
  with the mapping of the elasticity problem and the planned UQ baseline.

## Phase 1: FE data pipeline and validation (9 Dec)

- Geometry families with constrained rejection sampling, and gmsh meshing with curved
  second-order triangles and a refinement field at the holes.
- dolfinx P2 plane-stress solver, nodal stresses by L2 projection, and boundary and
  hole-node extraction (types, normals, tangents).
- Validation gate (Kirsch, mesh convergence, uniform stress) as a dependency of every
  sample; stage contracts in `docs/contracts.md`.
- **Problem found: the pin singularity.** With a single pinned node, von Mises at the pin
  diverged under refinement and was the global maximum in most samples. Fixed with an
  equilibrating parabolic shear on the left edge, after a uniform profile also failed the
  convergence check (approved deviation; design decision D3).
- **Problem found: non-reproducible data.** Multithreaded BLAS changed summation order in
  the stress projection. Fixed by pinning threads in the FE jobs and in the tests.

## Phase 2: AB-UPT surrogate (9 Dec)

- Export of raw samples to a Noether-ready format, with train-only normalisation
  statistics; a Noether dataset and pipeline built from Noether's own processors and
  collators; the AB-UPT subclass that feeds boundary features into the geometry encoder;
  training and all-node inference through Noether's runners.
- **Problem found: slow epochs.** Varying point counts per sample made Noether's Triton
  radius kernel re-autotune constantly. Fixed with fixed point budgets per sample.
- **Problem found: normalisation range.** Validation and OOD coordinates exceeded the
  train range by round-off, which Noether's position normaliser rejects. Fixed by padding
  the range by 1 %.

## Phase 3: deep ensemble and uncertainty evaluation (9 Dec)

- Method-agnostic evaluation: any UQ method that writes the contract layout gets the same
  metrics and figures. Metrics are unit-tested against hand-computed values on synthetic
  fixtures before any real data existed.
- 5-member ensemble trained and evaluated; first results promoted.
- Gaussian-NLL baseline (own implementation, because Noether's UQ recipe didn't fit; D12)
  and the load-normalised uncertainty score (D13). Clean full rerun and promotion.

## Phase 4: packaging (9 Dec)

- README with the generated results block, CITATION.cff, CI check that README and
  `metrics.json` agree.

## Phase 3b: extensions (9–10 Dec)

- **Transolver ensemble baseline** with a matched parameter count (D15).
- **Physics residual** ‖K û − f‖/‖f‖ from per-sample assembled systems (D16). It turned out
  not to predict the error.
- **Energy-norm residual** (proposed by the author) with an AMG estimate and an exact
  reference, to check whether the failure came from the norm or from the model (D16). The exact energy-norm error itself
  didn't predict the stress error OOD, which pointed at the architecture: the stress head is
  decoupled from ∇û.
- **Problem found: bf16 outputs.** Predictions were quantised by bf16 inference, which put a
  floor under the energy-norm error. Fixed with float32 inference (accuracy unchanged), and
  the floor is now reported.
- **FE-stress experiment** (D17, proposed by the author as the test of that diagnosis):
  stresses derived from the predicted displacement through the FE operators. Profiling showed the all-node float32 network pass dominates (~85 % of GPU
  time), so members are fine-tuned from the plain members instead of trained from scratch,
  with a documented budget exception. Result: no accuracy gain, a negative result reported
  as such.
- **Inference-cost benchmark**: FE solve vs. each surrogate pipeline. On these small 2D
  meshes the speed-up is small, and the FE-stress pipeline is slower than the solver.

## Statistical rigor (12 Dec)

- Bootstrap confidence intervals, val-split std recalibration and local hole-boundary
  uncertainty scores (D18).
- **Problem found: accidental retraining.** A Snakemake call without
  `--rerun-triggers mtime` started retraining existing members, because training
  parameters had been edited after they were trained: one plain AB-UPT member was replaced
  and a Transolver member was partly overwritten. GPU training isn't bit-reproducible, so
  the old checkpoints couldn't be restored. A repair run retrained the Transolver member,
  re-fine-tuned the FE-stress member that depends on the replaced plain member, and
  recomputed everything downstream. The effect on the results is quantified in the README's
  limitations: none of the conclusions changed. Every Snakemake call on an existing run
  now uses `--rerun-triggers mtime`.

## Presentation (12 Dec)

- README restructured around the main question: findings first, then the main method and
  its baselines. The physics-based experiments moved to `docs/further_experiments.md`.
  Added this history and `docs/design_decisions.md`.

## Few-shot fine-tuning to the OOD family (12 Dec)

- Question: how many new elliptical-hole simulations does the A+B ensemble need, and does
  its spread shrink in step with its error or do the members collapse (D19)?
- Design agreed with the author before implementation: new pool of 50 C samples
  (C0100–C0149, 40 fine-tune / 10 selection), nested shots k ∈ {5, 10, 20, 40}, replay of
  the A+B training split, OOD test set and all existing data files untouched.
- **Schedule sweep** (seed 0, k = 5 and k = 40, 30 epochs, best `ft_val` loss; the OOD
  test set was not looked at). For reference, the plain member scores about 0.81 on `ft_val`
  (2 epochs at lr 1e-6).

  | peak lr | C fraction | best `ft_val` loss, k = 5 | k = 40 |
  |---|---|---|---|
  | 3e-5 | 0.5 | 0.638 | 0.389 |
  | 1e-4 | 0.5 | 0.620 | 0.349 |
  | 1e-4 | 0.25 | 0.641 | 0.377 |
  | 3e-4 | 0.5 | 0.595 | 0.322 |
  | 5e-4 | 0.5 | 0.540 | 0.325 |

  Half of every epoch from family C beat a quarter. lr 3e-4 and 5e-4 are tied within the
  noise of a 10-sample validation set (k = 40 favours 3e-4; the k = 5 minimum at 5e-4 sits
  at one early epoch of a curve that swings by about ±0.04); 3e-4 was taken as the smaller
  step, since 5e-4 is the from-scratch peak and the edge of the range. With k = 5 the
  validation loss bottoms out within the first few epochs, with k = 40 after about 20, so
  30 epochs with best-checkpoint selection cover both. One fine-tune takes about 3 min on
  the laptop GPU.
- **Snakemake pitfall:** with `--rerun-triggers mtime`, adding a *new* input to an
  existing up-to-date job (`evaluate` now reads `finetune.json`) does not make it rerun.
  The fine-tuning targets are built explicitly and `evaluate` is then forced with
  `--forcerun evaluate` (which reruns only it and the results table).
- **Full run:** 20 fine-tunes plus predictions in about 1 h 20 min, with no existing
  member retrained. The expected failure mode (members collapsing onto one answer as
  they see the same few C samples) did not show up: the OOD spread-to-error ratio rises
  with k. The results and their reading are in the README.

## What's next

The roadmap in the README: multi-fidelity training, a scaling study, 3D.
