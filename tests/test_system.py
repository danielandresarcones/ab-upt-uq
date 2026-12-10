"""Stored FE systems (contract §8) and the physics-residual score (Phase 3b b)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from elasticity_abupt.evaluate import RESIDUAL_SCORE, attach_residuals
from elasticity_abupt.generate import generate, load_config
from elasticity_abupt.system import assemble_sample, read_system, write_system

ROOT = Path(__file__).parents[1]
CFG = load_config([ROOT / "config" / "config.yaml", ROOT / "config" / "smoke.yaml"])


@pytest.fixture(scope="module", params=["A", "C"])
def sample(request, tmp_path_factory):
    family = request.param
    raw = tmp_path_factory.mktemp("raw") / f"{family}0001.h5"
    generate(CFG, family, 1, raw)
    with h5py.File(raw, "r") as f:
        u_fe = f["fields/displacement"][()]
    return assemble_sample(CFG, family, 1, raw), u_fe


@pytest.mark.fem
def test_interpolation_operator_is_blocked_identity(sample) -> None:
    system, u_fe = sample
    n = u_fe.shape[0]
    assert system.K.shape == (2 * n, 2 * n)
    np.testing.assert_array_equal(system.interp_node, np.repeat(np.arange(n), 2))
    np.testing.assert_array_equal(system.interp_component, np.tile([0, 1], n))


@pytest.mark.fem
def test_fe_solution_has_zero_residual(sample) -> None:
    system, u_fe = sample
    assert system.residual(u_fe) < 1e-9


@pytest.mark.fem
def test_perturbed_solution_has_positive_residual(sample) -> None:
    system, u_fe = sample
    rng = np.random.default_rng(0)
    r_small = system.residual(u_fe + 1e-4 * rng.standard_normal(u_fe.shape))
    r_large = system.residual(u_fe + 1e-2 * rng.standard_normal(u_fe.shape))
    assert 0.0 < r_small < r_large
    assert system.residual(np.zeros_like(u_fe)) == pytest.approx(1.0)


@pytest.mark.fem
def test_write_read_roundtrip(sample, tmp_path) -> None:
    system, u_fe = sample
    path = tmp_path / "sys.h5"
    write_system(path, system, {"sample_id": "X"})
    back = read_system(path)
    assert (back.K != system.K).nnz == 0
    np.testing.assert_array_equal(back.f, system.f)
    np.testing.assert_array_equal(back.interp_node, system.interp_node)
    np.testing.assert_array_equal(back.interp_component, system.interp_component)
    assert back.residual(u_fe) == system.residual(u_fe)


def _result(sample_id: str) -> SimpleNamespace:
    return SimpleNamespace(sample_id=sample_id, uncertainty={}, diagnostics={})


def test_attach_residuals(tmp_path) -> None:
    csv_path = tmp_path / "res.csv"
    csv_path.write_text("sample_id,split,residual\nA0001,test,0.5\nC0002,ood,2.0\n")
    results = [_result(s) for s in ("A0001", "C0002")]
    attach_residuals(results, csv_path)
    assert [r.uncertainty[RESIDUAL_SCORE] for r in results] == [0.5, 2.0]
    with pytest.raises(KeyError):
        attach_residuals([_result("B0003")], csv_path)


def test_attach_energy_columns(tmp_path) -> None:
    csv_path = tmp_path / "res.csv"
    csv_path.write_text(
        "sample_id,split,residual,residual_energy_amg,energy_error_exact,time_amg_s,time_lu_s\n"
        "A0001,test,0.5,0.3,0.2,0.01,0.02\n"
    )
    r = _result("A0001")
    attach_residuals([r], csv_path)
    assert r.uncertainty == {
        "physics_residual": 0.5, "energy_residual_amg": 0.3, "energy_error_exact": 0.2
    }  # fmt: skip
    assert r.diagnostics["energy_effectivity"] == pytest.approx(1.5)
    assert r.diagnostics["time_lu_s"] == 0.02
