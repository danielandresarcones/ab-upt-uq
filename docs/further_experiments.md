# Further experiments: physics-based error indicators and FE-derived stresses

The main question of this project is whether a deep ensemble of AB-UPTs flags its own
failures under a geometry shift (see the [README](../README.md)). This page covers the
experiments around it that test **physics-based** alternatives to the ensemble std:

1. label-free residuals of the FE system, in the ℓ2 norm and in the energy norm;
2. an AB-UPT whose stresses are derived from its displacement through the FE operators;
3. the inference cost of every pipeline against the FE solver.

All their numbers are in the generated tables of the README's
[Results](../README.md#results) section (uncertainty-quality and ID-vs-OOD columns
"residual ℓ2" and "residual energy, AMG", the rows "AB-UPT + FE stresses (ensemble)",
and the *Inference cost* and *Energy-norm check* tables). The reasons for each design
choice are in [`design_decisions.md`](design_decisions.md) (D16, D17).

## Methods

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

Code: [`system.py`](../src/elasticity_abupt/system.py) (assembly, residual),
[`dual_norm.py`](../src/elasticity_abupt/dual_norm.py) (AMG energy norm),
[`fe_operators.py`](../src/elasticity_abupt/fe_operators.py),
[`fe_layer.py`](../src/elasticity_abupt/fe_layer.py) and
[`fe_stress.py`](../src/elasticity_abupt/fe_stress.py) (FE-derived stresses),
[`benchmark.py`](../src/elasticity_abupt/benchmark.py) (inference cost). Interfaces:
[`contracts.md`](contracts.md) §8–§10.

## Figures

![Ensemble std vs. physics residual as predictors of the error](../results/figures/residual_vs_std.png)

*Label-free error predictors for the AB-UPT ensemble: ensemble std, load-normalised
std, and the FE residual of the ensemble-mean displacement in the ℓ2 and in the
(AMG-estimated) energy norm.*

![Energy-norm estimator check and ceiling](../results/figures/energy_norm_check.png)

*Left: AMG estimate vs exact energy-norm error (dashed: y = x). Right: the exact
energy-norm error itself vs the von Mises error, i.e. the best any energy-norm indicator
could do.*

![FE-stress ensemble: ID and OOD example](../results/figures/examples_id_ood_fe_stress_ensemble.png)

*AB-UPT + FE stresses (ensemble), same samples as the README example: stresses derived from
the predicted displacement through the FE operators.*

## Reading

Qualitative reading; every number is in the README's generated tables.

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

## Limitations specific to these experiments

See the README's [Limitations](../README.md#limitations): residual indicators need an
assembled system for every new geometry, and the FE-stress members are fine-tuned (not
trained from scratch) with an exception to the per-member time budget.
