# Design decisions

The decisions that shape this project, each with the alternatives and the reason for the
choice. Implementation details live in the code and `docs/contracts.md`. The mapping onto
AB-UPT is worked out in `docs/adaptation_plan.md`. The order in which things happened is in
`docs/development_history.md`.

Decisions marked **(deviation)** change the original project specification. Each was
approved explicitly before it was implemented.

## Problem and data

### D1. Physics validation gates data generation
**Choice.** Three pytest checks run before any sample is generated and are a Snakemake
dependency of every sample: Kirsch stress-concentration factor ≈ 3 for a small hole (5 %),
mesh convergence of the domain-wide max von Mises (< 2 % between the two finest of three
levels), and exact uniform stress for a plate without a hole.
**Why.** A surrogate can't be better than its data. In V&V terms, the checks cover code
verification (an analytical solution and a patch test) and solution verification (mesh
convergence). If the solver or the BCs regress, nothing downstream runs.

### D2. P2 elements, curved hole edges, stresses by global L2 projection
**Choice.** Quadratic (P2) displacement on 6-node triangles with curved edges at the holes.
Nodal stresses by a global L2 projection onto continuous P2.
**Alternatives.** P1 (stress constant per element, poor at the hole); nodal averaging of
element stresses (cheaper, not a projection, noisier at boundaries).
**Why.** The quantities of interest are stress peaks on curved hole boundaries. They need
both a higher-order displacement field and an exact boundary.

### D3. Parabolic left-edge shear instead of a single pin reaction **(deviation)**
**Choice.** Left edge u_x = 0, one pinned node, plus a shear traction
τ(y) = −6 t_y (y/H)(1 − y/H) whose resultant balances t_y exactly. The pin carries no load.
**Context.** With the pin alone, the vertical load t_y·H was reacted by a point force. Von
Mises at the pin grew like 1/h under refinement (11.6 → 25 → 45) and was the domain-wide
maximum in about 85 % of samples, so the "max von Mises" QoI measured a singularity. A
uniform shear profile left a weaker corner peak that failed the 2 % convergence check
(3.6 %).
**Why parabolic.** It's the classical shear distribution at a cantilever support. It
vanishes at the corners (compatible with traction-free top and bottom edges) and makes the
global maximum mesh-converged (0.39 % between the two finest levels). Recorded in commit
`95844c9`.

### D4. Geometry families and the OOD shift
**Choice.** A: one circular hole; B: two circular holes (in distribution, 80/10/10 split per
family); C: one elliptical hole with random aspect ratio and orientation (out of
distribution, never used for training or model selection). Holes are drawn by rejection
sampling with exact ligament and clearance checks.
**Why.** C changes only the hole shape, and with it the stress concentration (sharper at
the ellipse tips). That's a controlled geometry shift: the load range and the plate stay
the same, so any loss of accuracy or calibration is attributable to geometry.

### D5. Reproducibility: one seed per sample, single-threaded BLAS, generated results
**Choice.**
- Each sample is a pure function of `(master seed, family, index)`.
- FE jobs pin BLAS/OpenMP to one thread.
- Config sections that determine sample content or splits are dumped to files, so Snakemake
  reruns exactly what a parameter change affects.
- No result number is typed by hand: the README block is generated from `metrics.json`, and
  CI fails if they drift.

**Why.** Multithreaded BLAS changed summation order in the stress projection (~1e-16), which
broke bit-reproducibility of the data. Hand-typed numbers go stale. GPU training stays
non-deterministic (CUDA kernels), which the README states.

## Surrogate

### D6. Mapping onto AB-UPT's branches
**Choice.**
- Geometry branch: all boundary nodes, with boundary-type one-hot and outward normal.
- "Surface" branch: hole-boundary nodes → hoop stress and von Mises.
- "Volume" branch: *all* mesh nodes → displacement and von Mises.

**Alternatives.** A single volume branch with hole quantities derived afterwards (simpler,
kept as a fallback). A volume branch with strictly interior nodes only.
**Why.**
- The stress maximum sits on the hole boundary, so it gets its own branch and targets.
- Excluding boundary nodes from the volume branch would drop exactly the most important
  points.
- Noether's domains and fields are data-driven, so the faithful two-branch setup costs
  nothing extra.

### D7. Extend Noether by subclassing, never patch or vendor it
**Choice.** `GeometryFeatureABUPT` subclasses `AnchoredBranchedUPT` and overrides only
`geometry_branch_forward`, so that the per-point features reach the supernode pooling. The
core model passes positions only. Everything else is configuration.
**Why.**
- Hole normals carry the orientation of an ellipse, which is precisely what changes OOD.
- Subclassing keeps the dependency pinned and unmodified, as its research-only license
  requires.

### D8. Applied traction through Noether's global conditioning
**Choice.** `conditioning_dims: {traction: 2}`: DiT-style scale/shift/gate modulation in
every block (the mechanism of Noether's heat-transfer recipe).
**Alternative.** Broadcasting the load as a per-point feature (used for Transolver, which has
no conditioning input).
**Why.** It's the native, intended path and keeps the load out of the point features.

### D9. Model size, precision, fixed point budgets
**Choice.**
- Hidden dim 192, 3 heads, the showcase block pattern
  `perceiver, self, cross, self, cross, self`, 2 decoder blocks per domain.
- bf16 mixed precision for training, float32 for inference.
- Fixed numbers of geometry points, supernodes and anchors per sample.

**Why.**
- The size is small enough for ~400 training samples and a 15-minute member budget on a
  laptop GPU.
- bf16 *outputs* quantise predictions (~0.4 %) and set a floor under the energy-norm error,
  so inference runs in float32 (`a546853`).
- Varying point counts made Noether's Triton radius kernel re-autotune every step: an epoch
  took ~130 s instead of ~3.5 s (`fead399`).

### D10. Anchors in training, all nodes at inference
**Choice.** Random anchor subsets per sample and step during training. At inference, a fixed
seeded anchor set plus every node as a query, in chunks.
**Why.** Queries attend only to anchors, so a query's prediction doesn't depend on the other
queries. That gives predictions at every node of meshes larger than the anchor count,
without changing the model.

## Uncertainty and evaluation

### D11. Deep ensemble as the main UQ method
**Choice.** 5 members that differ only in their seed (initialisation, anchor sampling, data
order). Predictive mean and population std per node.
**Why.** Ensembles are the strongest simple baseline for epistemic uncertainty under shift.
Seed-only diversity keeps the comparison clean. Their known weakness, members agreeing on
a wrong answer, is part of what the evaluation looks for.

### D12. Own Gaussian-NLL baseline instead of Noether's UQ recipe **(deviation from plan)**
**Choice.** One AB-UPT with a log-variance head per field, trained with β-NLL (β = 0.5),
following the recipe's approach. Std combines the aleatoric variance and the spread over 10
anchor subsets (law of total variance).
**Why.** The recipe exists only on Noether's development branch. Its forward pass accepts
only the aero conditioning keys, so our traction input is rejected, and its epistemic
anchor-resampling option isn't wired up. Reimplementing the idea on the released Noether
avoids an unreleased dependency. β wasn't swept; this is stated as a limitation.

### D13. Load-normalised uncertainty score **(addition)**
**Choice.** Besides the specified mean nodal std of von Mises (still the primary score), a
label-free score: mean std / mean predicted von Mises.
**Why.** The std scales with the load magnitude, while the error metric is relative. Without
normalising, a rank correlation between them is confounded by the load.

### D14. Metrics
**Choice.**
- Relative L2 per field.
- Engineering QoIs: error of the max von Mises, distance between the true and predicted
  argmax, error of the peak hoop stress.
- Spearman ρ between per-sample uncertainty and error.
- Node-level ±2σ coverage (nominal 0.954).
- AUROC of the uncertainty score for ID vs. OOD (Mann-Whitney).

All are computed method-agnostically from one output layout.
**Why.** Engineers judge peaks and their locations, not only field norms. Rank correlation
asks "does the score order samples by error?" without assuming a scale. Any new method is
evaluated identically just by writing the same files.

### D15. Transolver baseline with a matched parameter count
**Choice.** Noether's `AeroTransolver` (5.24 M vs. 5.33 M parameters), same data, splits,
loss, optimiser, epochs, checkpoint selection and seeds, also as a 5-member ensemble. The
traction is broadcast as a per-point feature.
**Why.** It separates "AB-UPT vs. another strong point-based transformer" from "ensemble vs.
single model". It's untuned, which is stated as a limitation.

### D16. Label-free physics residuals, with an exact ceiling
**Choice.**
- The ℓ2 residual ‖K û − f‖/‖f‖ uses each sample's assembled system, with the prediction
  mapped into the P2 space by dolfinx interpolation.
- Then the energy norm rᵀK⁻¹r: the exact energy-norm error with respect to the FE solution.
  It's estimated label-free with one AMG V-cycle, with the exact value as a reference.

**Why.** The ℓ2 residual amplifies element-scale roughness, which the energy norm removes.
Computing the exact energy-norm error shows the *best* any such indicator could do. That's
how the failure was traced to the architecture rather than to the estimator: the stress
head doesn't use ∇û.

### D17. FE-consistent stresses as an experiment, fine-tuned from the plain members
**Choice.** A variant where only the displacement is predicted. The stresses come from it
through the solver's own L2-projection operators (σ = M⁻¹Cû) in a differentiable PyTorch
layer: Jacobi-CG, with the same solve as the adjoint. Each member is fine-tuned from the
plain member of the same seed for 60 epochs **(budget exception: ~40 min per member)**.
**Why.** It tests the explanation in D16 directly. Training from scratch was too expensive:
an all-node float32 epoch costs ~45 s vs. ~3 s. A 15-epoch fine-tune left the validation
loss far from converged (0.22 vs. 0.077 for the plain member).

### D18. Sampling uncertainty, recalibration and local scores
**Choice.**
- Stratified percentile bootstrap over evaluation samples for every summary statistic.
- One std scale per field, fitted on the ID validation split (split conformal).
- Local uncertainty scores on the hole boundary.

**Why.**
- 50 ID test samples make rank correlations noisy, so the reader needs to see which
  differences are real.
- Recalibration tests whether ID-fitted calibration transfers OOD; conformal guarantees
  assume exchangeability.
- The failures of this shift are local to the hole.

### D19. Few-shot fine-tuning to the OOD family: new pool, replay, collapse diagnostic
**Choice.**
- A *new* pool of 50 family-C samples (indices 100–149): 10 for model selection
  (`ft_val`), 40 for fine-tuning, used in nested shots k ∈ {5, 10, 20, 40}. The OOD test
  set C0000–C0099 stays the test set; splits, normalisation statistics and the Noether
  index of the main experiment are untouched (the pool has its own index, a superset).
- Every member is fine-tuned from its own plain checkpoint on the k C samples **plus
  replay of the A+B training split**, the C samples repeated so that about half of every
  epoch is family C (`finetune.c_fraction`).
- Each k is an ordinary UQ method (`finetune_k{k}`), evaluated with the unchanged method
  evaluation; one diagnostic is added: the spread-to-error ratio (mean nodal std / mean
  nodal absolute error) on OOD and ID.
- The schedule (lr, C fraction, epochs) was chosen by a small sweep on seed 0 with k = 5
  and k = 40, on the `ft_val` loss only (see the development history).

**Why.**
- A new pool keeps every existing result valid and gives a clean test: the OOD numbers
  at k = 0 and at k > 0 come from the same 100 test samples.
- Replay separates adaptation from forgetting: without it, the ID error after
  fine-tuning would mix both. Oversampling keeps the share of C gradient steps (and the
  epoch length) the same for every k, so the shots differ only in how many *distinct*
  C geometries the model sees.
- Fine-tuning all members from different checkpoints on the same few samples can pull
  them onto one answer; the ratio shows whether the spread shrinks faster than the error
  (members collapse, confidently wrong) or in step with it.
