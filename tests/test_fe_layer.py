"""FE stress operators and the differentiable FE stress layer (FE-stress experiment)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from elasticity_abupt.fe_layer import FEStressLayer, SPDSolve, csr_tensor, pcg
from elasticity_abupt.uq_io import decode_sample_key, encode_sample_key

ROOT = Path(__file__).parents[1]


def _spd(n: int = 30, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.2, random_state=rng)
    return (A @ A.T + sp.eye(n) * n).tocsr()


def test_sample_key_roundtrip() -> None:
    for sid in ("A0000", "B0123", "C0099"):
        assert decode_sample_key(encode_sample_key(sid)) == sid
    assert len({encode_sample_key(s) for s in ("A0001", "B0001", "C0001")}) == 3


def test_pcg_matches_direct_solve() -> None:
    A = _spd()
    b = np.random.default_rng(1).normal(size=(A.shape[0], 3))
    M = csr_tensor(A, "cpu", torch.float64)
    diag_inv = torch.as_tensor(1.0 / A.diagonal())[:, None]
    x = pcg(M, torch.as_tensor(b), diag_inv).numpy()
    np.testing.assert_allclose(x, np.linalg.solve(A.toarray(), b), rtol=1e-8, atol=1e-10)


def test_spd_solve_gradient() -> None:
    A = _spd(12)
    M = csr_tensor(A, "cpu", torch.float64)
    diag_inv = torch.as_tensor(1.0 / A.diagonal())[:, None]
    b = torch.randn(12, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: SPDSolve.apply(v, M, diag_inv), (b,))


@pytest.fixture(scope="module")
def smoke_sample(tmp_path_factory):
    from elasticity_abupt.fe_operators import assemble_sample_operator
    from elasticity_abupt.generate import generate, load_config

    cfg = load_config([ROOT / "config" / "config.yaml", ROOT / "config" / "smoke.yaml"])
    raw = tmp_path_factory.mktemp("raw") / "B0001.h5"
    generate(cfg, "B", 1, raw)
    op = assemble_sample_operator(cfg, "B", 1, raw)  # raises if stresses are not reproduced
    with h5py.File(raw, "r") as f:
        data = {k: f[k][()] for k in (
            "fields/displacement", "fields/von_mises", "hole/node_ids", "hole/tangents",
            "hole_fields/hoop_stress",
        )}  # fmt: skip
    return op, data


@pytest.mark.fem
def test_layer_reproduces_fe_stresses(smoke_sample) -> None:
    op, d = smoke_sample
    layer = FEStressLayer.from_operator(op, d["hole/node_ids"], d["hole/tangents"])
    out = layer.fields(torch.as_tensor(d["fields/displacement"]))
    vm, hoop = d["fields/von_mises"], d["hole_fields/hoop_stress"]
    np.testing.assert_allclose(out["von_mises"].numpy(), vm, atol=1e-8 * vm.max())
    np.testing.assert_allclose(out["hoop"].numpy(), hoop, atol=1e-8 * np.abs(hoop).max())


@pytest.mark.fem
def test_layer_imposes_dirichlet_and_backpropagates(smoke_sample) -> None:
    op, d = smoke_sample
    layer = FEStressLayer.from_operator(op, d["hole/node_ids"], d["hole/tangents"])
    u = torch.ones_like(torch.as_tensor(d["fields/displacement"])).requires_grad_(True)
    out = layer.fields(u)
    assert torch.all(out["displacement"].reshape(-1)[op.dirichlet_dofs] == 0)
    out["von_mises"].sum().backward()
    assert torch.isfinite(u.grad).all()
    assert torch.all(u.grad.reshape(-1)[op.dirichlet_dofs] == 0)  # masked dofs: no effect


@pytest.mark.fem
def test_fe_fields_of_exact_solution_match_targets(smoke_sample) -> None:
    from elasticity_abupt.fe_stress import FESample, MeanStd, fe_fields, fe_targets

    op, d = smoke_sample
    layer = FEStressLayer.from_operator(op, d["hole/node_ids"], d["hole/tangents"])
    t = lambda k: torch.as_tensor(d[k])  # noqa: E731
    sample = FESample(
        layer, t("fields/displacement"), t("fields/von_mises"), t("hole_fields/hoop_stress")
    )
    norm = MeanStd(
        torch.tensor([0.1, -0.2], dtype=torch.float64),
        torch.tensor([2.0, 0.5], dtype=torch.float64),
    )
    norms = {"volume_displacement": norm}
    pred = fe_fields(norm.normalize(sample.displacement), sample, norms)
    for key, value in fe_targets(sample).items():
        np.testing.assert_allclose(
            pred[key].numpy(), value.numpy(), atol=1e-7 * value.abs().max().item()
        )


def test_fe_stress_variant_fine_tunes_the_member(tmp_path: Path) -> None:
    """Default FE-stress config: plain member of the same seed as init, own schedule."""
    from elasticity_abupt.train import (
        apply_variant,
        load_project_config,
        params_for,
        resolve_experiment,
    )

    repo = Path(__file__).resolve().parents[1]
    experiment = repo / "configs" / "noether" / "abupt_elasticity.yaml"
    project = load_project_config([repo / "config" / "config.yaml"])
    fe = project["fe_stress"]
    params = params_for("fe_stress", project, tmp_path, tmp_path / "models", seed=3)
    assert (params["max_epochs"], params["lr"]) == (fe["max_epochs"], fe["lr"])
    assert params["run_id"] == "fe_stress_seed3"
    config = apply_variant(resolve_experiment(experiment, params), "fe_stress", project)
    (init,) = config["model"]["initializers"]
    assert init["run_id"] == "seed3"
    assert init["checkpoint_tag"] == project["training"]["checkpoint"]
    assert config["trainer"]["max_epochs"] == fe["max_epochs"]

    project["fe_stress"]["init_from_member"] = False
    config = apply_variant(resolve_experiment(experiment, params), "fe_stress", project)
    assert not config["model"].get("initializers")
