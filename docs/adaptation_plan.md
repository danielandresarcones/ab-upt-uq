# Adaptation plan: AB-UPT for 2D plane-stress elasticity

This document maps the project (2D linear elasticity on plates with holes, see `AGENTS.md`
and `docs/contracts.md`) onto the Anchored-Branched Universal Physics Transformer
(AB-UPT, Alkin, Bleeker et al., [arXiv:2502.09692](https://arxiv.org/abs/2502.09692)) as
implemented in Emmi AI's Noether framework. Everything below was checked against the
installed `emmiai-noether==2026.4.0` (source checkout at tag `v2026.4.0`), not from memory.

## 1. Phase 0 findings

### 1.1 Showcase run (forward + backward confirmed)

The AB-UPT showcase (`recipes/aero_cfd/showcase/`) trains on DrivAerML. The real dataset
is several GB, so we generated a synthetic dataset in the exact DrivAerML file layout
(500 runs x 2048 random surface/volume points, random fields; script kept outside the
repo) and ran one epoch of the `small` configuration on the RTX 5050:

```bash
cd ~/src/noether/recipes/aero_cfd
PYTHONPATH=~/src/noether/recipes python -m showcase.cli train \
  --dataset-root <synthetic_drivaerml> --output-path <out> \
  --accelerator gpu --max-epochs 1 --eval-every-n-epochs 1
```

Result (from the run log): `Parameter count of aero_abupt: trainable=5.2M`,
400/400 updates completed (forward total 8.7 s, backward 5.4 s, peak GPU memory
0.30 GB), offline test loss and the recipe's `AeroMetricsCallback` ran, checkpoints were
written. On random targets the losses are meaningless; the point is that the full
Noether stack (dataset -> multistage pipeline -> `AeroABUPT` -> `WeightedLossTrainer` ->
callbacks -> checkpointing) runs on this machine.

### 1.2 How AB-UPT is fed in Noether 2026.4.0

| Question | Answer (source) |
|---|---|
| Model classes | Core: `noether.modeling.models.ab_upt.AnchoredBranchedUPT`. Factory wrapper: `noether.modeling.models.aerodynamics.AeroABUPT` (maps flat batch keys to the core model). Config: `noether.core.schemas.models.AnchorBranchedUPTConfig`. **All in the pip package**, not only in the recipe. |
| Geometry points | `geometry_position` (sparse, `(B*N_geo, D)`), `geometry_batch_idx`, `geometry_supernode_idx`. Encoded by `SupernodePooling` (radius or kNN message passing onto sampled supernodes) + `geometry_depth` transformer blocks. `SupernodePooling` supports per-point `input_features` (`input_features_dim`), **but `AnchoredBranchedUPT.geometry_branch_forward` does not pass them** - see §2.1. |
| Anchor / query points | Per domain `"{domain}_anchor_position"` `(B, M, D)` and optional `"query_{domain}_position"`. Anchors self-attend (and cross-attend to the other branch); queries attend only to anchors (`TokenSpec`-based anchor attention), so predictions at queries do not depend on other queries. Outputs are `"{domain}_{field}"` (anchors) and `"query_{domain}_{field}"`. |
| Branches | Domains are whatever `data_specs.domains` declares (names are free; output keys follow them). `physics_blocks` is a list of `perceiver` (cross-attention to geometry), `self` (within branch), `cross` (to the other branches), `joint`, with optional `_untied` weights. Each domain then has `num_domain_decoder_blocks[domain]` private blocks and a linear head. |
| Global conditioning | `data_specs.conditioning_dims: {name: dim}`; `AeroABUPT` takes those keys from the batch, concatenates them and every transformer/perceiver block applies DiT-style scale/shift/gate modulation (`condition_dim` is set automatically from `data_specs`). The paper itself feeds no conditioning; the `heat_transfer` recipe uses this mechanism for `simulation_parameters`. |
| 2D coordinates | Supported natively: `data_specs.position_dim` drives the sin-cos embedding, RoPE (`RopeFrequency(input_dim=2)`) and supernode pooling. No padding to 3D needed (verified by a forward pass with `position_dim=2`). |
| Custom dataset | Subclass `noether.data.Dataset`, one `getitem_<key>` per tensor, `@with_normalizers` for normalisation, `pre_getitem` to open a file once per sample; statistics are read by `fetch_statistics()` (default: class attribute `STATS_FILE`). Referenced from config by import path (`kind:`); no registry. |
| Pipeline / collator | `noether.data.pipeline.MultiStagePipeline` subclass composed of sample processors (`PointSampling`, `SupernodeSampling`, `RenameKeys`, `DuplicateKeys`, ...) and collators (`DefaultCollator`, `ConcatSparseTensorCollator`, `SparseTensorOffsetCollator`), referenced by `kind:` in the dataset config. |
| Trainer / loss | `noether.training.trainers.WeightedLossTrainer` (in package): `loss_fn` (`mse`, ...) per output key, weights in `field_weights`, targets `"<key>_target"`. Precision `float32/float16/bfloat16` via `trainer.precision`. |
| Launching | Local: `noether-train --hp cfg.yaml` (Hydra) or `HydraRunner().run(dict)` from Python. Multi-GPU on one node: `devices: "0,1,..."` (spawned DDP). SLURM: `noether-train-submit-job` (submitit) with a `slurm:` config section; `--multirun +seed=0,1,2,3,4` creates an array job - a natural fit for the ensemble on a cluster. |
| Inference | `noether-eval` / `InferenceRunner` rebuild the run from `hp_resolved.yaml`, load a checkpoint via `PreviousRunInitializer` and run eval callbacks. The aero recipe's `QueryInferenceCallback` shows the dense-inference pattern: fixed anchors + chunked queries. |

### 1.3 Can we reuse the aero_cfd recipe without vendoring it?

* `recipes/aero_cfd` has a `pyproject.toml` (`aero-cfd-recipe`), so it *could* be installed
  via `pip install "git+https://github.com/Emmi-AI/noether@v2026.4.0#subdirectory=recipes/aero_cfd"`.
  Note its `[tool.uv.sources]` points at `../../` (only relevant for uv) and it pulls in
  `wandb`.
* **We do not need it.** Everything AB-UPT-specific we use is in the pip package:
  `AeroABUPT`/`AnchoredBranchedUPT`, `AnchorBranchedUPTConfig`, `WeightedLossTrainer`
  (the generic successor of the recipe's `AerodynamicsCFDTrainer`), `FieldNormalizer`,
  all sample processors and collators, callbacks (`CheckpointCallback`,
  `BestCheckpointCallback`, `OfflineLossCallback`), `HydraRunner`, `InferenceRunner`.
  What the recipe adds is car-specific: `AeroMultistagePipeline` (assumes geometry ==
  surface points and two-token field names), drag/lift callbacks, DrivAerML presets.
* So the recipe is used as **the template** (same model kind, same block pattern
  `perceiver, self, cross, self, cross, self` as the showcase default, same trainer
  class, same anchor/query inference scheme, same YAML structure as
  `recipes/heat_transfer`, which also conditions AB-UPT on global parameters) while our
  own small classes cover the problem-specific parts. **No extra dependency in
  `environment.yml` is required for the main method.**

## 2. Mapping the elasticity problem onto AB-UPT

Notation: N = all P2 nodes, Nb = boundary nodes, Nh = hole-boundary nodes (contract §1).

| AB-UPT concept | Our choice | Data keys |
|---|---|---|
| Geometry branch | All boundary nodes (outer edges + hole boundaries) | `geometry_position (Nb,2)`, `geometry_features (Nb,6)` = one-hot boundary type (clamped / loaded / free outer / free hole) + outward normal |
| "Surface" domain | Hole-boundary nodes; targets hoop stress and von Mises (where the stress maximum lives) | `surface_position (Nh,2)`, `surface_hoop_stress (Nh,1)`, `surface_von_mises (Nh,1)` |
| "Volume" domain | Mesh nodes; targets displacement and von Mises | `volume_position (N,2)`, `volume_displacement (N,2)`, `volume_von_mises (N,1)` |
| Conditioning | Applied traction (t_x, t_y) via `data_specs.conditioning_dims: {traction: 2}` (native DiT modulation, no fallback needed) | `traction (2,)` |
| Anchors (training) | Random subset per sample and step: `num_surface_anchor_points`, `num_volume_anchor_points` (config) | `surface_anchor_position`, `volume_anchor_position` + matching targets |
| Inference | Same anchor count as training (seeded subset), **all** nodes passed as queries in chunks; predictions are the query outputs, in raw node order | `query_surface_position`, `query_volume_position` |

Decisions and justifications:

1. **Volume domain = all N mesh nodes, not only strictly interior ones.** Contract §5
   requires predictions at every node, and the von Mises maximum sits on the hole
   boundary, so excluding boundary nodes from the volume branch would remove exactly the
   most important points. Boundary nodes are still a small fraction of N.
2. **Geometry features.** `SupernodePooling` can embed per-point features, but the core
   `AnchoredBranchedUPT.geometry_branch_forward` only passes positions. We extend (do not
   patch) it: `elasticity_abupt.model.GeometryFeatureABUPT` subclasses
   `AnchoredBranchedUPT` and overrides only `geometry_branch_forward` to forward
   `geometry_features` to the encoder; `ElasticityABUPT` is the factory wrapper (same role
   as `AeroABUPT`). Setting `supernode_pooling_config.input_features_dim: null` falls back
   to the stock behaviour (positions only); for this fixed 2x1 plate the boundary type is
   largely inferable from position, but the hole normals carry the orientation of an
   ellipse, which is exactly what changes OOD.
3. **Normalisation.** Positions: Noether's `position` strategy with scalar min/max from
   the train split (x in [0, 1000], y in [0, 500]; isotropic, aspect ratio preserved).
   Fields and traction: per-component mean/std from the train split
   (`FieldNormalizer`, `mean_std`). Statistics live in `data/{run}/norm_stats.json`
   using Noether's key convention (`{key}_mean`, `{key}_std`, `raw_pos_min`,
   `raw_pos_max`); our dataset class reads that file instead of a class-level
   `STATS_FILE`. Geometry features are already O(1) and are not normalised.
4. **Loss.** `WeightedLossTrainer` with `loss_fn: mse` on the normalised targets of both
   branches; per-field weights in `config/config.yaml` (`training.loss_weights`).
5. **Batching.** `DefaultCollator` stacks anchors, so anchor counts must not exceed the
   smallest Nh / N in the training split (checked in `train.py` with a clear error);
   geometry points are concatenated sparsely, so variable Nb is fine, but the number of
   supernodes must be equal per sample (also checked).
6. **Two branches are not awkward in Noether**: domain names, field names and
   conditioning are all data-driven, so the faithful two-branch setup is used. (The
   simplest alternative would have been a single volume domain with the hole quantities
   computed from it; we keep it as a fallback only.)

### 2.1 On-disk Noether format (`data/{run}/noether/`)

Generated by `elasticity_abupt.export` (Snakemake rule `export`, never by hand):

* `data/{run}/noether/{sample_id}.pt` - `dict[str, Tensor]` (float32) with the keys in the
  table above (`torch.load(weights_only=True)`), positions/fields in physical units.
* `data/{run}/noether/index.json` - `{"splits": {...}, "counts": {...}}`: the split
  manifest restricted to exported samples, plus per-sample `n_nodes`, `n_hole`,
  `n_boundary` (used for anchor-count checks).
* `data/{run}/norm_stats.json` - train-split statistics (contract §3).

## 3. Model, training and inference plan

* Experiment YAML: `configs/noether/abupt_elasticity.yaml` (structure follows
  `recipes/heat_transfer/configs/train_simshift_heatsink.yaml` + `aero_cfd/configs/model/ab_upt.yaml`).
  `elasticity_abupt.train` merges the project parameters from `config/config.yaml`
  (`model`, `training`) into it and calls Noether's `HydraRunner`. Members differ only in
  `seed`; output goes to `results/{run}/models/seed{seed}/` (fixed `run_id`).
* Default size: hidden dim 192, 3 heads, `geometry_depth` 1, physics blocks
  `perceiver, self, cross, self, cross, self` (showcase default), 2 decoder blocks per
  domain. Parameter count is logged by Noether and reported in Phase 2.
* Precision: `bfloat16` autocast on GPU, `float32` on CPU (smoke).
* Inference: `elasticity_abupt.predict` rebuilds the run with Noether's
  `InferenceRunner` (checkpoint via `PreviousRunInitializer`) and our
  `PredictionWriterCallback` writes contract-§5 HDF5 files (de-normalised with the
  dataset's own normalisers) for `val`, `test`, `ood`.

## 4. Planned baseline: Noether's uncertainty-quantification recipe vs. the deep ensemble

> **Implementation status (decided 2026-12-09).** Implemented as our own Gaussian-NLL
> head instead of a dependency on the recipe (no environment change, no unreleased code):
> method `gaussian_nll`, module `elasticity_abupt.nll`, rules `train_nll` / `predict_nll`,
> config section `gaussian_nll`. Differences from the plan below: beta is fixed to 0.5
> (no sweep over {0, 0.1, 1.0}); everything else follows §4.5-4.8 (recipe defaults for the
> MSE weight, variance regulariser and MSE-only warm-up; K = 10 anchor subsets at 0.8 x
> the training anchor count; std = sqrt(aleatoric + anchor-resampling variance); identical
> evaluation). The MSE-only warm-up applies to gradient steps only, so validation losses,
> and hence best-checkpoint selection, always use the full NLL objective.

The main UQ method is the **5-seed deep ensemble** (spec, Phase 3). As a baseline we plan
to compare it with Emmi AI's own UQ approach for AB-UPT,
`recipes/uncertainty_quantification` (only on Noether `main`, added in commit
`a68ff00`, 2026-05-29; **not** in the `v2026.4.0` tag we depend on).

### 4.1 What the recipe's uncertainty is

* `UQAnchoredBranchedUPT` (subclass of `AeroABUPT`) doubles every output head and splits
  it into `{field}_mean` and `{field}_log_var` (clamped to [-10, 10]): **aleatoric,
  heteroscedastic** noise. `UQTrainer` trains it with a Gaussian NLL (optionally β-NLL,
  Seitzer et al. 2022), an auxiliary MSE term (`mse_loss_weight`, optional MSE-only
  warm-up epochs) and a one-sided log-variance regulariser against over-confidence.
* The config also exposes `num_anchor_subsamples` / `anchor_subsample_ratio` for an
  **epistemic estimate by anchor re-subsampling** (several forward passes with random
  anchor subsets, spread of the means). On `main` (checked at `81efde0`) these fields are
  stored but **not used by any code path**: there is no `forward_with_epistemic`
  (the post-processing script probes for it with `hasattr`, which is `False`), and the
  README describes the recipe as aleatoric-only. We would therefore implement the
  anchor re-subsampling loop ourselves at inference time (it needs no model change: it
  is the same query inference with K different seeded anchor subsets).

### 4.2 Will it flag OOD geometry?

Our FE data are deterministic: given geometry and load the target is a function, so the
true aleatoric noise is ~0 apart from discretisation/projection error. A
heteroscedastic head learns where the *training* residual is large (e.g. stress
concentrations at hole edges); it has no mechanism that grows away from the training
distribution, so on an unseen elliptical hole it will report roughly the variance it
learned for similar-looking circular-hole regions. Anchor re-subsampling measures the
sensitivity of a *single* trained function to which anchors it sees; this is closer to
an epistemic signal but it does not explore different solutions of the training
problem the way independently initialised ensemble members do. Our hypothesis is
therefore that the ensemble separates ID from OOD better (higher AUROC) while the UQ
recipe may be better calibrated ID. This is exactly what the comparison should test,
not something we assume.

### 4.3 Compatibility with noether 2026.4.0 (checked concretely)

With `recipes/uncertainty_quantification` from `main` on `PYTHONPATH` against the
installed 2026.4.0:

* `from models.uq_abupt import UQABUPTConfig, UQAnchoredBranchedUPT` and
  `from trainer.uq_trainer import UQTrainer, UQTrainerConfig` import fine.
* A 2D model with our two domains builds and runs forward, returning e.g.
  `surface_hoop_mean`, `surface_hoop_log_var`, `volume_displacement_mean`, ... .
* Incompatibilities with *our* problem (not with the Noether version):
  `UQAnchoredBranchedUPT.forward` has a fixed signature with conditioning keys
  `geometry_design_parameters` / `inflow_design_parameters`, so a `traction` key is
  rejected (`TypeError`); it does not forward geometry features or query positions under
  other names. The recipe's callbacks import `aero_cfd.callbacks`, i.e. the recipe
  depends on `aero-cfd-recipe` too.
* The trainer was not yet run end-to-end against 2026.4.0 (only imported).

### 4.4 How to use it without vendoring

Preferred: reuse the recipe's **loss** and the **output-splitting idea**, not its classes
wholesale:

1. Add a pinned dependency for the baseline only, e.g. in `environment.yml`
   `pip: - "uncertainty-quantification-recipe @ git+https://github.com/Emmi-AI/noether@81efde0a61b0a64e2c7ca1e10342812fa52c3d36#subdirectory=recipes/uncertainty_quantification"`
   **plus** `aero-cfd-recipe @ git+...#subdirectory=recipes/aero_cfd` at the same ref.
   Caveat to verify before adopting: both recipe `pyproject.toml`s declare
   `[tool.uv.sources]` with relative editable paths (ignored by pip, used by uv), and
   their packages are laid out as flat modules (`models`, `trainer`, `callbacks`), which
   would be installed as top-level packages with generic names. This needs a check in a
   throw-away env (the shared env must not be modified) and the human's sign-off.
2. Then use `trainer.UQTrainer` (kind path from the recipe) as the trainer and a thin
   subclass of our `ElasticityABUPT` that doubles the heads exactly like
   `UQABUPTConfig.effective_data_specs` and splits `mean`/`log_var` (so the geometry
   features, the `traction` conditioning and the query path stay identical to the
   ensemble members). Alternative without any new dependency: `WeightedLossTrainer`
   accepts a dotted `loss_fn`, but it is applied per key with signature
   `(input, target)` and cannot see a second log-variance output, so the NLL needs a
   trainer subclass in our code - a re-implementation (~40 lines) of the recipe's loss,
   with attribution, which we would only do if the dependency route is rejected.

### 4.5 Config / loss changes for our two-branch setup

* `field_weights` for `surface_hoop_stress`, `surface_von_mises`,
  `volume_displacement`, `volume_von_mises` (same weights as the ensemble).
* Targets unchanged (normalised); NLL is computed in normalised space, the predicted
  variance is de-normalised with `std_field^2`.
* Recipe defaults to start from: `variance_regularization 0.01`, `mse_loss_weight 0.1`,
  `warmup_epochs_mse_only` ~10 % of epochs, `beta_nll` chosen from the recipe's own
  sweep {0, 0.1, 1.0} on the validation split only (never on OOD).
* Inference: K = 10 anchor subsets with ratio 0.8 (recipe defaults) of the training
  anchor count, all nodes as queries in each pass.

### 4.6 Which per-node std to report

For each node and field, with K anchor-subset passes giving means mu_k and aleatoric
variances s2_k:

* `std_aleatoric = sqrt(mean_k s2_k)`
* `std_anchor = std_k(mu_k)` (epistemic-by-anchor-resampling)
* **reported `std = sqrt(mean_k s2_k + var_k(mu_k))`** (law of total variance; the same
  decomposition used for ensembles with heteroscedastic members), with the two
  components also stored so the figure can show which part carries the OOD signal.
  Mean prediction: `mean_k mu_k`.

### 4.7 Compute budget and fairness

* Ensemble: 5 members x 1 training run, 1 inference pass each.
* UQ recipe: 1 training run (same model size, same epochs, same data/splits, same
  normalisation) + K = 10 inference passes. Its training cost is ~1/5 of the ensemble's.
  We do not retune either method to equalise cost; instead we report measured
  wall-clock training and inference times next to the metrics. If time permits, a
  budget-matched ensemble of 1 member is not meaningful (no spread), so the fair cheap
  comparison point is a 2-member ensemble (~2/5 of the cost).
* Same model selection rule for both (best validation loss checkpoint, ID val split).

### 4.8 Evaluation: identical metrics and figures

Both methods write `results/{run}/methods/{method}/{split}/{sample_id}.h5` (contract §7,
`method in {ensemble, uq_recipe}`), so the Phase 3 evaluation code computes for each
method, unchanged: relative L2 per field and QoI errors (max von Mises, its location,
peak hoop stress); Spearman rho between per-sample uncertainty (mean nodal std of von
Mises; also max nodal std) and per-sample error; node-level coverage of mean +/- 2 std;
AUROC of the per-sample uncertainty for ID-test vs. OOD; and the key figure
(uncertainty vs. error, ID vs. OOD) per method. In Snakemake this is a `method`
wildcard; the baseline stays disabled (`evaluation.methods: [ensemble]`) until the
dependency question in §4.4 is decided.

## 4b. Implementation notes from Phase 2 (synthetic data only)

These were found while building the pipeline on synthetic samples (tests write fake
contract-§1 files; no FE data existed yet). None of the numbers below are model-quality
results.

* **Parameter count** (from `train_summary.json`, computed by building the model):
  5,333,573 trainable parameters for the full config (hidden 192, 3 heads, physics
  blocks `perceiver, self, cross, self, cross, self`, 2 decoder blocks per domain);
  104,165 for the smoke config.
* **Fixed geometry point count.** Noether's `radius` uses a Triton kernel whose
  autotuner is keyed on the point counts, so a batch with a new total number of
  geometry points triggers re-tuning (measured ~1.3 s per batch, versus ~10 ms for the
  forward pass itself). We therefore sample a fixed `num_geometry_points` boundary
  points per sample (<= the smallest boundary-node count, checked in `train.py`),
  exactly as the aero recipe does with its fixed point budgets. This was the difference
  between ~130 s and ~3.5 s per epoch.
* **adaLN-zero.** With `conditioning_dims` set, Noether's blocks use zero-initialised
  modulation gates; at initialisation the geometry branch therefore gets no gradient
  until the gates move (one optimiser step). Expected DiT behaviour, documented in the
  model test.
* **Timing estimate (RTX 5050, bf16, synthetic data).** 416 synthetic training
  samples with ~8.6k P2 nodes each (Delaunay mesh with h = 0.03, a proxy for the real
  meshes), batch size 4: 20 epochs took 69 s including setup and per-epoch validation
  (peak GPU memory 0.47 GB). Extrapolated: about 6 min per member for 100 epochs, well
  under the 15 min budget. Inference for 26 samples on all nodes: ~2 s.
* **Timing on real FE data (RTX 5050, bf16).** Re-measured on the 494 full-size
  samples that had been generated at that point (official split membership,
  restricted to finished samples: 326 train / 43 val / 40 test / 85 OOD; 5,184-7,971
  nodes, 66-292 hole nodes, 310-546 boundary nodes per sample): 20 epochs took 61 s
  including setup and per-epoch validation (peak GPU memory 0.47 GB), i.e. ~3 s per
  epoch. Extrapolated to 400 training samples and 100 epochs: roughly 6-7 min per
  member. All-node inference for 168 samples: 5.4 s. These are timing estimates only,
  not results.
* **Inference with more nodes than anchors** is covered by a test: a mesh with > 4x
  the anchor count is predicted on all nodes, and predictions are identical for query
  chunk sizes 100 and 10,000 (queries attend only to anchors).

## 4c. FE-derived stresses (extension)

* **Operators.** Per geometry, dolfinx assembles the scalar P2 mass matrix M and the
  matrix C of the form `(σ_voigt(u), q)` (rule `assemble_stress_operator`, contract §10);
  `M⁻¹ C u_FE` reproduces the solver's nodal stresses. The FE solution is only the
  training target, never an input of the layer.
* **Layer.** `elasticity_abupt.fe_layer`: Dirichlet dofs masked to zero, `C û` as a
  torch sparse CSR product, `M⁻¹` as a Jacobi-CG solve in a custom autograd function
  (backward = same solve, M symmetric), then von Mises and hoop stress.
* **Training.** A Noether `WeightedLossTrainer` subclass replaces the loss: every node is
  an extra volume query, the FE layer turns the queried displacement into stresses, and
  the per-field MSE on normalised values is taken on all nodes. Micro-batch 1 (node
  counts differ); padding the queries per batch is exact under anchor attention but gave
  no speed-up (the GPU is compute-bound in the float32 all-node pass) and ran out of
  memory. Members are fine-tuned from the plain member of the same seed with Noether's
  `PreviousRunInitializer`, for 60 epochs (an exception to the per-member time budget).

## 5. Risks and open points

* Mesh sizes: anchor counts must stay below the smallest hole node count of the training
  split (checked at train time). If coarse meshes make this too small, raise
  `num_surface_anchor_points` only together with finer `h_hole`.
* The UQ recipe is on Noether `main` only; depending on an unreleased ref is a
  reproducibility risk. Pinning to a commit hash mitigates it.
* Noether is under a non-production license; we depend on it, never copy it.
