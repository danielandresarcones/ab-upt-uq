# Interface contracts between pipeline stages

These contracts let the FE pipeline, the surrogate and the evaluation be developed
independently. Changing a contract requires updating this file in the same commit.

All paths are relative to the repository root; `{run}` is `config["run_name"]`
(`full` or `smoke`).

## 1. Raw FE sample — `data/{run}/raw/{family}/{sample_id}.h5`

`sample_id` is `"{family}{index:04d}"`, e.g. `A0007`. One file per sample, written by
`elasticity_abupt.generate` using `elasticity_abupt.solver` (Phase 1). Floats are `float64`, integers `int64`.

"Nodes" are the degrees-of-freedom points of the P2 displacement space (mesh vertices +
edge midpoints), so every nodal field lives on the same point set.

| Path | Shape | Meaning |
|---|---|---|
| `attrs`: `family`, `sample_id`, `seed`, `n_nodes`, `n_cells`, `element_degree`, `youngs_modulus`, `poisson_ratio`, `h_global`, `h_hole`, `mesh_size` (mean edge length), `solve_time_s` | scalar | metadata |
| `attrs` (extra): `mesh_time_s` (scalar), `pin_point` (2,) | | meshing wall time; location of the node with u_y = 0 |
| `mesh/nodes` | (N, 2) | node coordinates |
| `mesh/cells` | (M, 6) | P2 triangle connectivity into `mesh/nodes` (3 vertices first, then edge midpoints) |
| `mesh/cells_linear` | (M, 3) | vertex-only connectivity (for plotting / triangulations) |
| `boundary/node_ids` | (Nb,) | indices of all boundary nodes |
| `boundary/type` | (Nb,) | 0 = clamped (left edge; roller u_x = 0, corners included), 1 = loaded (right edge), 2 = traction-free outer (top/bottom), 3 = traction-free hole |
| `boundary/normals` | (Nb, 2) | outward unit normal at each boundary node |
| `hole/node_ids` | (Nh,) | indices of hole-boundary nodes, ordered counter-clockwise per hole |
| `hole/hole_index` | (Nh,) | which hole each node belongs to (0, 1, ...) |
| `hole/normals` | (Nh, 2) | outward (out of the solid, i.e. into the hole) unit normals |
| `hole/tangents` | (Nh, 2) | unit tangents used for the hoop stress |
| `load/traction` | (2,) | applied traction (t_x, t_y) on the right edge |
| `geometry/params` | attrs | family-specific parameters (`centers`, `radii`, or `center`, `semi_major`, `semi_minor`, `angle_deg`) |
| `fields/displacement` | (N, 2) | u_x, u_y |
| `fields/stress` | (N, 3) | sigma_xx, sigma_yy, sigma_xy (nodal, see projection note in `solver.py`) |
| `fields/von_mises` | (N,) | plane-stress von Mises |
| `hole_fields/hoop_stress` | (Nh,) | sigma_tt = t . sigma . t at hole nodes |
| `hole_fields/von_mises` | (Nh,) | von Mises at hole nodes |

Supports: left edge u_x = 0 with an equilibrating parabolic shear traction
(0, -6 t_y (y/H)(1 - y/H)) (resultant -t_y H), and
one node at `pin_point` with u_y = 0. The applied vertical load is balanced by the left-edge
shear, so the pin reaction is zero and there is no point-load singularity (see `solver.py`).

## 2. Split manifest — `data/{run}/splits.json`

```json
{"train": ["A0000", ...], "val": [...], "test": [...], "ood": ["C0000", ...]}
```
ID families are split per family with `config.splits.fractions` and the master seed.
Family C appears only under `ood`.

## 3. Normalisation statistics — `data/{run}/norm_stats.json`

Computed from the **train split only** (Phase 2 export rule). Mean/std per field
(and coordinate scaling), keyed by field name.

## 4. Noether-ready dataset — `data/{run}/noether/`

Written by `elasticity_abupt.export` (Snakemake rule `export`), never by hand. Consumed
only by `elasticity_abupt.dataset.ElasticityDataset`.

* `{sample_id}.pt`: `dict[str, Tensor]`, float32, physical units,
  `torch.load(..., weights_only=True)`:
  `geometry_position (Nb, 2)`, `geometry_features (Nb, 6)` (one-hot boundary type +
  outward normal), `surface_position (Nh, 2)`, `surface_hoop_stress (Nh, 1)`,
  `surface_von_mises (Nh, 1)`, `volume_position (N, 2)`, `volume_displacement (N, 2)`,
  `volume_von_mises (N, 1)`, `traction (2,)`, and for the Transolver baseline
  `volume_node_features (N, 7)` (one-hot interior / clamped / loaded / free outer / hole +
  outward normal, zero inside) and `surface_normals (Nh, 2)`. Row order = raw
  `boundary/node_ids`, `hole/node_ids` and `mesh/nodes` respectively.
* `index.json`: `{"splits": {split: [ids]}, "counts": {id: {n_nodes, n_hole, n_boundary}}}`.
  The fine-tuning experiment adds `index_finetune.json`, a superset (§11).

`norm_stats.json` (§3) uses Noether's `FieldNormalizer` keys: `raw_pos_min`/`raw_pos_max`
(scalar, all coordinates) and `{key}_mean`/`{key}_std` per component for the field keys
above and `traction`, plus `num_train_samples`.

## 5. Model predictions — `results/{run}/predictions/seed{seed}/{split}/{sample_id}.h5`

Written by the inference step of each ensemble member, for `split` in
`{test, ood}` (and `val` if useful). Values are in **physical (de-normalised)** units.

| Path | Shape | Meaning |
|---|---|---|
| `attrs`: `sample_id`, `family`, `seed`, `split` | | |
| `volume/displacement` | (N, 2) | predicted u at all nodes (same order as raw file `mesh/nodes`) |
| `volume/von_mises` | (N,) | predicted von Mises at all nodes |
| `surface/hoop_stress` | (Nh,) | predicted sigma_tt at hole nodes (same order as raw `hole/node_ids`) |
| `surface/von_mises` | (Nh,) | predicted von Mises at hole nodes |

A sentinel `results/{run}/predictions/seed{seed}/done.txt` is written once member
`seed` has predicted every sample of every split above; downstream rules
(`aggregate_ensemble`) depend on these sentinels only.

Ground truth is always read from the raw sample file, never duplicated.

## 6. Evaluation outputs

* `results/{run}/metrics.json`, `results/{run}/per_sample/{method}.csv` and `results/{run}/figures/*.png`
  (final copies promoted to `results/metrics.json`, `results/figures/`).
* `metrics.json` per method (`results.{method}`), besides the per-split summaries:
  `splits.*.spearman_by_error` (every score against the von Mises, hoop and peak-hoop
  errors), `splits.*.coverage_calibrated` and `calibration` (per-field std scale fitted on
  `evaluation.calibration_split`; the ensembles are therefore also aggregated on that split),
  and `ci` (bootstrap intervals `[low, high]` mirroring the summaries' structure:
  `ci.splits.*.{rel_l2, qoi, spearman_by_error, coverage, coverage_calibrated}`,
  `ci.pooled.spearman`, `ci.auroc_id_vs_ood`).

## 7. UQ method outputs — `results/{run}/methods/{method}/{split}/{sample_id}.h5`

Every uncertainty method is evaluated identically from this layout: same paths as §5
with `.../mean` and `.../std` datasets per field (e.g. `volume/von_mises/mean`,
`volume/von_mises/std`), physical units, plus attrs `method`, `split`, `sample_id`.

* `method = ensemble` (main method): deep ensemble over `config.ensemble.seeds`,
  aggregated from §5 member predictions.
* `method = gaussian_nll` (baseline): single AB-UPT with a Gaussian mean + log-variance
  head, trained with beta-NLL following Noether's `recipes/uncertainty_quantification`
  (our implementation, `elasticity_abupt.nll`); std combines aleatoric variance and the
  spread over K anchor subsets. Extra datasets `{field}/std_aleatoric` and
  `{field}/std_anchor` hold the two components.

* `method = transolver_ensemble` (Phase 3b baseline): deep ensemble of Noether
  Transolvers over the same seeds, aggregated like `ensemble` from §5 member predictions
  in `results/{run}/predictions_transolver/seed{seed}/{split}/{sample_id}.h5`.

A sentinel `results/{run}/methods/{method}/done.txt` marks a complete method output.

## 8. Assembled FE systems — `data/{run}/system/{family}/{sample_id}.h5`

Written by `python -m elasticity_abupt.system assemble` (rule `assemble_system`) for
every sample. The sample's mesh and variational problem are regenerated from its seed
(`solver.variational_problem`, identical to the solve) and checked node-by-node against
§1 (tolerance `1e-10`).

| Dataset | Shape / dtype | Meaning |
|---|---|---|
| `K/data`, `K/indices`, `K/indptr` | CSR arrays, float64 / int32 / int64 | stiffness matrix of the vector P2 space `V`; Dirichlet rows and columns replaced by identity (`assemble_matrix(..., bcs, diag=1)`) |
| `K` attr `shape` | `(2, )` int64 | `(n_dofs, n_dofs)` |
| `f` | `(n_dofs,)` float64 | load vector with lifting and `set_bc` applied, so `K u_FE = f` |
| `interp/node`, `interp/component` | `(n_dofs,)` int64 / int8 | node index (§1 order) and displacement component of every `V` dof, obtained by dolfinx interpolation of a node-index field into each subspace |

Attrs: `sample_id`, `n_dofs`, `nnz`, `residual_fe` (`||K u_FE − f|| / ||f||` of the
stored FE solution; a round-off-level self-check).

## 9. Physics residual — `results/{run}/residual/{method}.csv`

One row per sample of the evaluated splits, for the method's predicted mean displacement
`û` (§7) mapped into `V` by the §8 operator, with `r = f − K û`:

| Column | Meaning | Label-free |
|---|---|---|
| `residual` | `‖r‖₂ / ‖f‖₂` | yes |
| `residual_energy_amg` | `sqrt(rᵀBr / fᵀBf)`, `B` = `evaluation.amg_cycles` GAMG V-cycles (rigid-body near-null space; `elasticity_abupt.dual_norm`) | yes |
| `energy_error_exact` | `sqrt(rᵀK⁻¹r / fᵀK⁻¹f) = ‖u_h − û‖_K / ‖u_h‖_K` (sparse LU) | **no** (reference) |
| `energy_floor_bf16` | `energy_error_exact` of the FE solution after a bfloat16 round trip of its normalised values (method-independent) | **no** (diagnostic) |
| `time_amg_s`, `time_lu_s` | wall time of the AMG estimate / of the LU reference | – |

`evaluate --residual` attaches the first three as per-sample scores `physics_residual`,
`energy_residual_amg` and `energy_error_exact` (the last one only as a ceiling for
energy-norm indicators) and the effectivity `energy_residual_amg / energy_error_exact`
and timings as per-sample diagnostics (`metrics.json`: `splits.*.diagnostics`).

## 10. FE-stress experiment

* `data/{run}/stress_op/{family}/{sample_id}.h5` (rule `assemble_stress_operator`,
  `elasticity_abupt.fe_operators`): CSR arrays `M/{data,indices,indptr}` (scalar P2 mass
  matrix, `n x n`) and `C/...` (`3n x 2n`, form `(sigma_voigt(u), q)`, trial = displacement
  dofs `2i+c`, test = stress dofs `3i+c`), each with attr `shape`; `dirichlet_dofs`
  (int64 indices into the `2n` displacement dofs). `M⁻¹ C u_FE` reproduces the §1 nodal
  stresses (checked at assembly, relative tolerance 1e-8).
* `results/{run}/models/fe_stress_seed{seed}/`: fine-tuned from `models/seed{seed}`
  (best val checkpoint) unless `fe_stress.init_from_member` is false; its
  `train_summary.json` adds `initialised_from` and `tf32_matmul`.
* `results/{run}/predictions_fe_stress/seed{seed}/{split}/{sample_id}.h5`: §5 layout;
  displacement = network output with Dirichlet dofs set to zero, all stresses derived
  from it by `elasticity_abupt.fe_layer`. Aggregated like §7 into
  `methods/fe_stress_ensemble`.
* Every §5 member file carries `time_forward_s` (network passes over all nodes,
  CUDA-synchronised); FE-stress files also `time_fe_layer_s`.
* `results/{run}/benchmark.json` (`elasticity_abupt.benchmark`): `hardware`,
  `median_components_s`, `pipelines.{name}.{median_s, components, speedup_vs_fe}` and
  per-sample `samples`; embedded (without `samples`) in `metrics.json` as `benchmark`.

## 11. Few-shot fine-tuning experiment

* `data/{run}/raw/C/C{pool_start..}.h5`: a new pool of family-C samples (§1 layout, rule
  `generate_sample`), indices `finetune.pool_start .. pool_start + pool_size - 1`,
  disjoint from the OOD split.
* `data/{run}/splits_finetune.json` (`elasticity_abupt.finetune splits`): `pool`,
  `ft_val` (model selection), `ft_train` (permutation order; shot `k` = its first `k`),
  and per shot (string keys) `shots`, `repeats` and `train` (A+B training split, then
  the `k` C samples repeated `repeats` times). `splits.json` is not modified.
* `data/{run}/noether/index_finetune.json` (`elasticity_abupt.finetune export`): §4
  `index.json` plus the splits `ft_val` and `ft_train_k{k}` and the pool's counts; the
  pool's `.pt` files are written next to the others. `norm_stats.json` (A+B train) is
  reused unchanged. `ElasticityDataset` reads it via `index_file`.
* `results/{run}/models/finetune_k{k}_seed{seed}/`: fine-tuned from `models/seed{seed}`
  (best val checkpoint), selected on `ft_val`; `train_summary.json` adds `finetune`
  (`shots`, `train_split`, `distinct_train_samples`, `lr`).
* `results/{run}/predictions_finetune_k{k}/seed{seed}/{split}/{sample_id}.h5`: §5 layout,
  aggregated like §7 into `methods/finetune_k{k}` (`k = 0` is `methods/ensemble`).
* `results/{run}/finetune/finetune.json` (`elasticity_abupt.finetune_eval`): `shots`,
  `methods`, `pool`, `repeats` and per shot `results.{k}` = the §6 per-method summary
  (incl. `ci`, `calibration`) plus `spread_to_error.{id,ood}.{field}` = `{ratio, ci}`.
  Embedded in `metrics.json` as `finetune`.
