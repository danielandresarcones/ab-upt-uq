"""Tests for the Gaussian-NLL baseline (loss, output specs, pass combination, config)."""

import math

import numpy as np
import pytest
import torch

from elasticity_abupt.nll import (
    LOGVAR_MAX,
    LOGVAR_MIN,
    GaussianNLLTrainerConfig,
    add_logvar_outputs,
    beta_nll_loss,
    combine_passes,
    logvar_key,
)
from elasticity_abupt.train import apply_variant

pytestmark = pytest.mark.noether


def test_add_logvar_outputs_doubles_fields_without_touching_input() -> None:
    specs = {"domains": {"surface": {"output_dims": {"hoop_stress": 1}}}, "position_dim": 2}
    out = add_logvar_outputs(specs)
    assert out["domains"]["surface"]["output_dims"] == {"hoop_stress": 1, "hoop_stress_logvar": 1}
    assert specs["domains"]["surface"]["output_dims"] == {"hoop_stress": 1}
    assert logvar_key("volume_displacement") == "volume_displacement_logvar"


def test_plain_nll_matches_closed_form() -> None:
    mean, target = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0])
    logvar = torch.tensor([math.log(4.0), 0.0])
    loss = beta_nll_loss(
        mean, logvar, target, beta=0.0, mse_weight=0.0, variance_regularization=0.0
    )
    expected = 0.5 * ((math.log(4.0) + 1.0 / 4.0) + (0.0 + 0.0)) / 2
    assert loss.item() == pytest.approx(expected)


def test_nll_minimised_at_true_variance() -> None:
    """For a fixed residual r, the plain NLL is minimal at var = r^2."""
    r = 0.7
    grid = torch.linspace(-4, 2, 601)
    losses = [
        beta_nll_loss(torch.zeros(1), lv.reshape(1), torch.full((1,), r), 0.0, 0.0, 0.0).item()
        for lv in grid
    ]
    best = grid[int(np.argmin(losses))].item()
    assert math.exp(best) == pytest.approx(r**2, rel=0.03)


def test_mse_and_regulariser_terms() -> None:
    mean, target, logvar = torch.zeros(1), torch.full((1,), 2.0), torch.full((1,), -1.0)
    base = beta_nll_loss(mean, logvar, target, 0.0, 0.0, 0.0).item()
    with_mse = beta_nll_loss(mean, logvar, target, 0.0, 0.5, 0.0).item()
    with_reg = beta_nll_loss(mean, logvar, target, 0.0, 0.0, 0.1).item()
    assert with_mse - base == pytest.approx(0.5 * 4.0)
    assert with_reg - base == pytest.approx(0.1 * 1.0)


def test_beta_weighting_stops_gradient_through_weight() -> None:
    logvar = torch.tensor([0.5], requires_grad=True)
    loss = beta_nll_loss(torch.zeros(1), logvar, torch.ones(1), 1.0, 0.0, 0.0)
    loss.backward()
    # d/dlv [stopgrad(e^lv) * 0.5 (lv + e^-lv)] = e^lv * 0.5 * (1 - e^-lv)
    expected = math.exp(0.5) * 0.5 * (1 - math.exp(-0.5))
    assert logvar.grad.item() == pytest.approx(expected)


def test_logvar_is_clamped() -> None:
    big = beta_nll_loss(torch.zeros(1), torch.full((1,), 100.0), torch.zeros(1), 0.0, 0.0, 0.0)
    assert big.item() == pytest.approx(0.5 * LOGVAR_MAX)
    small = beta_nll_loss(torch.zeros(1), torch.full((1,), -100.0), torch.zeros(1), 0.0, 0.0, 0.0)
    assert small.item() == pytest.approx(0.5 * LOGVAR_MIN)


def test_combine_passes_law_of_total_variance() -> None:
    means = [np.array([[1.0], [0.0]]), np.array([[3.0], [0.0]])]
    variances = [np.array([[1.0], [4.0]]), np.array([[3.0], [4.0]])]
    mean, std, ale, anc = combine_passes(means, variances)
    np.testing.assert_allclose(mean, [[2.0], [0.0]])
    np.testing.assert_allclose(ale, [[math.sqrt(2.0)], [2.0]])
    np.testing.assert_allclose(anc, [[1.0], [0.0]])
    np.testing.assert_allclose(std, [[math.sqrt(3.0)], [2.0]])


def test_trainer_config_defaults_and_kind() -> None:
    cfg = GaussianNLLTrainerConfig(
        effective_batch_size=2,
        max_epochs=1,
        callbacks=None,
        field_weights={"volume_von_mises": 1.0},
    )
    assert cfg.kind == "elasticity_abupt.nll.GaussianNLLTrainer"
    assert 0.0 <= cfg.beta_nll <= 1.0


def test_apply_variant_only_changes_model_specs_and_trainer() -> None:
    specs = {"position_dim": 2, "domains": {"volume": {"output_dims": {"von_mises": 1}}}}
    config = {
        "name": "x",
        "data_specs": specs,
        "model": {"data_specs": specs},
        "trainer": {"kind": "noether.training.trainers.WeightedLossTrainer"},
        "pipeline": {"data_specs": specs},
    }
    project = {
        "gaussian_nll": {
            "beta_nll": 0.5,
            "mse_loss_weight": 0.1,
            "variance_regularization": 0.01,
            "warmup_epochs_mse_only": 3,
        }
    }
    assert apply_variant(config, "member", project) is config
    out = apply_variant(config, "nll", project)
    assert "von_mises_logvar" in out["model"]["data_specs"]["domains"]["volume"]["output_dims"]
    assert out["pipeline"]["data_specs"] is specs  # targets unchanged
    assert out["trainer"]["kind"].endswith("GaussianNLLTrainer")
    assert out["trainer"]["warmup_epochs_mse_only"] == 3
    with pytest.raises(ValueError):
        apply_variant(config, "nope", project)
