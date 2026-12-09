"""Single AB-UPT with a heteroscedastic Gaussian head: the UQ baseline (``gaussian_nll``).

Our own, dependency-free implementation of the approach of Noether's
``recipes/uncertainty_quantification`` (see ``docs/adaptation_plan.md`` §4): the recipe
is only on Noether's development branch and its model hard-codes the conditioning keys,
so we extend the installed Noether instead of depending on it.

* **Head.** Every output field ``f`` gets a log-variance twin ``f_logvar`` with the same
  dimension, simply by adding it to the *model's* ``data_specs.output_dims``. The data
  pipeline keeps the original specs, so targets are unchanged (normalised).
* **Loss** (per field, in normalised space, averaged over points and components)::

      nll   = 0.5 * (logvar + (y - mu)^2 * exp(-logvar))       # Gaussian NLL (+ const)
      loss  = stopgrad(var^beta) * nll                          # beta-NLL (Seitzer 2022)
            + mse_weight * (y - mu)^2
            + variance_regularization * min(logvar, 0)^2        # discourage overconfidence

  During the first ``warmup_epochs_mse_only`` epochs only the MSE is optimised. The
  warm-up is applied only when gradients are enabled, so validation losses (computed by
  Noether under ``no_grad``) always use the full objective and best-checkpoint selection
  compares like with like.
* **Inference** (:func:`combine_passes`): ``K`` passes with different random anchor subsets;
  predictive mean ``mean_k mu_k`` and variance ``mean_k s2_k + var_k mu_k`` (law of total
  variance: aleatoric + anchor-resampling spread).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from noether.core.schemas.trainers import WeightedLossTrainerConfig
from noether.training.trainers import WeightedLossTrainer
from pydantic import Field

LOGVAR_SUFFIX = "_logvar"
#: Clamp for the predicted log-variance (normalised units) for numerical stability.
LOGVAR_MIN, LOGVAR_MAX = -12.0, 6.0


def logvar_key(field: str) -> str:
    """Output key of the log-variance belonging to ``field``."""
    return f"{field}{LOGVAR_SUFFIX}"


def add_logvar_outputs(data_specs: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``data_specs`` with a ``{field}_logvar`` output next to every field."""
    specs = copy.deepcopy(dict(data_specs))
    for domain in specs["domains"].values():
        dims = dict(domain["output_dims"])
        domain["output_dims"] = dims | {logvar_key(f): d for f, d in dims.items()}
    return specs


def beta_nll_loss(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    beta: float,
    mse_weight: float,
    variance_regularization: float,
) -> torch.Tensor:
    """Scalar beta-NLL + MSE + log-variance regulariser (see module docstring)."""
    mean, target = mean.float(), target.float()
    logvar = logvar.float().clamp(LOGVAR_MIN, LOGVAR_MAX)
    sq_err = (target - mean) ** 2
    nll = 0.5 * (logvar + sq_err * torch.exp(-logvar))
    if beta > 0:
        nll = nll * torch.exp(beta * logvar).detach()
    reg = torch.clamp(logvar, max=0.0) ** 2
    return (nll + mse_weight * sq_err + variance_regularization * reg).mean()


class GaussianNLLTrainerConfig(WeightedLossTrainerConfig):
    """Config of :class:`GaussianNLLTrainer` (``loss_fn`` is unused)."""

    kind: str = "elasticity_abupt.nll.GaussianNLLTrainer"
    beta_nll: float = Field(0.5, ge=0.0, le=1.0)
    """beta of the beta-NLL (0 = plain NLL, 1 = MSE-like gradients for the mean)."""
    mse_loss_weight: float = Field(0.1, ge=0.0)
    """Weight of the additional MSE term on the mean."""
    variance_regularization: float = Field(0.01, ge=0.0)
    """Weight of the ``min(logvar, 0)^2`` penalty."""
    warmup_epochs_mse_only: int = Field(10, ge=0)
    """Epochs at the start of training that optimise the MSE of the mean only."""


class GaussianNLLTrainer(WeightedLossTrainer):
    """``WeightedLossTrainer`` whose per-field loss is the heteroscedastic Gaussian NLL."""

    def __init__(self, trainer_config: GaussianNLLTrainerConfig, **kwargs: Any) -> None:
        super().__init__(trainer_config, **kwargs)
        self.nll_config = trainer_config

    def _in_warmup(self) -> bool:
        """MSE-only phase: early epochs, and only for gradient (training) steps."""
        epoch = self.update_counter.epoch or 0
        return torch.is_grad_enabled() and epoch < self.nll_config.warmup_epochs_mse_only

    def loss_compute(
        self, forward_output: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Weighted beta-NLL per field (MSE during warm-up)."""
        cfg = self.nll_config
        warmup = self._in_warmup()
        losses: dict[str, torch.Tensor] = {}
        for field, weight in self.loss_items:
            if weight <= 0 or field not in forward_output:
                continue
            mean, target = forward_output[field], targets[f"{field}_target"]
            if warmup:
                loss = ((target.float() - mean.float()) ** 2).mean()
            else:
                loss = beta_nll_loss(
                    mean,
                    forward_output[logvar_key(field)],
                    target,
                    cfg.beta_nll,
                    cfg.mse_loss_weight,
                    cfg.variance_regularization,
                )
            losses[f"{field}_loss"] = loss * weight
        if not losses:
            raise ValueError("No losses computed: check field_weights and model outputs.")
        return losses


def combine_passes(
    means: Sequence[np.ndarray], variances: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine K anchor-subset passes by the law of total variance.

    Args:
        means: K arrays of predicted means (physical units), identical shapes.
        variances: K arrays of predicted aleatoric variances (physical units).

    Returns:
        ``(mean, std_total, std_aleatoric, std_anchor)``.
    """
    mu = np.stack(means)
    s2 = np.stack(variances)
    aleatoric = s2.mean(axis=0)
    anchor = mu.var(axis=0)  # population variance over passes
    return mu.mean(axis=0), np.sqrt(aleatoric + anchor), np.sqrt(aleatoric), np.sqrt(anchor)
