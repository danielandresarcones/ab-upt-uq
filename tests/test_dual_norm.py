"""AMG energy-norm (dual-norm) residual estimate (elasticity_abupt.dual_norm)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from elasticity_abupt.dual_norm import AMGDualNorm, dual_norms, rigid_body_modes
from elasticity_abupt.generate import generate, load_config
from elasticity_abupt.system import assemble_sample

ROOT = Path(__file__).parents[1]
CFG = load_config([ROOT / "config" / "config.yaml", ROOT / "config" / "smoke.yaml"])


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw") / "A0002.h5"
    generate(CFG, "A", 2, raw)
    system = assemble_sample(CFG, "A", 2, raw)
    with h5py.File(raw, "r") as f:
        nodes, u_fe = f["mesh/nodes"][()], f["fields/displacement"][()]
    coords = nodes[system.interp_node]
    return system, coords, system.to_dofs(u_fe)


def test_rigid_body_modes_orthonormal() -> None:
    rng = np.random.default_rng(0)
    coords = np.repeat(rng.random((20, 2)), 2, axis=0)
    modes = rigid_body_modes(coords, np.tile([0, 1], 20))
    np.testing.assert_allclose(modes.T @ modes, np.eye(3), atol=1e-12)


@pytest.mark.fem
def test_fe_solution_has_zero_energy_error(problem) -> None:
    system, coords, u_fe = problem
    res = dual_norms(system.K, system.f, u_fe, coords, system.interp_component)
    assert res.exact < 1e-8 and res.estimate < 1e-8


@pytest.mark.fem
def test_zero_prediction_has_unit_energy_error(problem) -> None:
    system, coords, u_fe = problem
    res = dual_norms(system.K, system.f, np.zeros_like(u_fe), coords, system.interp_component)
    assert res.exact == pytest.approx(1.0)
    assert res.estimate == pytest.approx(1.0)  # r = f: estimate is a ratio of equal norms


@pytest.mark.fem
def test_estimator_tracks_exact_error(problem) -> None:
    """Effectivity is O(1) for smooth and rough perturbations and improves with cycles."""
    system, coords, u_fe = problem
    rng = np.random.default_rng(1)
    smooth = u_fe * 1.05
    rough = u_fe + 1e-3 * rng.standard_normal(u_fe.shape)
    for u_hat in (smooth, rough):
        one = dual_norms(system.K, system.f, u_hat, coords, system.interp_component, cycles=1)
        four = dual_norms(system.K, system.f, u_hat, coords, system.interp_component, cycles=4)
        assert 0.3 < one.effectivity < 3.0
        assert abs(np.log(four.effectivity)) <= abs(np.log(one.effectivity)) + 1e-12
    assert dual_norms(
        system.K, system.f, smooth, coords, system.interp_component
    ).exact == pytest.approx(0.05, rel=1e-6)


@pytest.mark.fem
def test_amg_operator_symmetric_positive(problem) -> None:
    system, coords, _ = problem
    amg = AMGDualNorm(system.K, coords, system.interp_component, cycles=2)
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal((2, system.K.shape[0]))
    assert x @ amg.apply(y) == pytest.approx(y @ amg.apply(x), rel=1e-8)
    assert amg.norm2(x) > 0.0
    again = AMGDualNorm(system.K, coords, system.interp_component, cycles=2)
    assert again.norm2(x) == amg.norm2(x)  # deterministic setup
    amg.destroy()
    again.destroy()


def test_bf16_roundtrip_quantises_normalised_values() -> None:
    from elasticity_abupt.dual_norm import bf16_roundtrip

    rng = np.random.default_rng(3)
    u = rng.normal(size=(50, 2))
    mean, std = np.array([0.5, -0.1]), np.array([2.0, 0.3])
    z, zq = (u - mean) / std, (bf16_roundtrip(u, mean, std) - mean) / std
    assert np.all(np.abs(zq - z) <= 2.0**-8 * np.abs(z) + 1e-12)
    assert np.any(zq != z)
