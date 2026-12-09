"""FE validation tests (a Snakemake prerequisite of data generation).

1. Kirsch: small circular hole in a wide plate under uniaxial tension; the peak
   ``sigma_xx`` at the hole edge over the far-field stress must be 3 within 5 %.
2. Mesh convergence: the maximum von Mises stress of one production sample changes by
   less than 2 % between the two finest of three refinement levels (see the test
   docstring for why the hole-boundary maximum is used when ``t_y != 0``).
3. Sanity: a plate without hole under uniaxial tension has the uniform stress
   ``(t_x, 0, 0)`` and the exact linear displacement field.

Measured values are written to the JSON file named by the environment variable
``FE_VALIDATION_REPORT`` (if set), so that reported numbers come from an actual run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from elasticity_abupt.generate import draw_sample, load_config
from elasticity_abupt.geometry import Ellipse, PlateGeometry
from elasticity_abupt.solver import Material, hoop_stress, make_mesh, solve

pytestmark = pytest.mark.fem

ROOT = Path(__file__).parents[1]
CFG = load_config([ROOT / "config" / "config.yaml"])  # production resolution
PHYS = CFG["physics"]
MAT = Material(PHYS["youngs_modulus"], PHYS["poisson_ratio"])
W, H = PHYS["plate_width"], PHYS["plate_height"]
PIN = tuple(PHYS["pin_point"])

REPORT: dict[str, dict] = {}


@pytest.fixture(scope="module", autouse=True)
def _write_report():
    """Dump the measured validation quantities after the module has run."""
    yield
    target = os.environ.get("FE_VALIDATION_REPORT")
    if target:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(json.dumps(REPORT, indent=2))


def test_sanity_uniform_uniaxial_stress() -> None:
    t_x = 1.0
    fm = make_mesh(PlateGeometry(W, H, ()), CFG["mesh"]["h_global"], CFG["mesh"]["h_global"])
    sol = solve(fm, (t_x, 0.0), MAT, pin_point=PIN)
    err_stress = np.abs(sol.stress - np.array([t_x, 0.0, 0.0])).max()
    exact_u = np.stack(
        [t_x / MAT.youngs_modulus * sol.nodes[:, 0],
         -MAT.poisson_ratio * t_x / MAT.youngs_modulus * sol.nodes[:, 1]],
        axis=1,
    )  # fmt: skip
    err_u = np.abs(sol.displacement - exact_u).max()
    REPORT["sanity"] = {"max_abs_stress_error": err_stress, "max_abs_disp_error": err_u}
    assert err_stress < 1e-8 * t_x
    assert err_u < 1e-8


def test_kirsch_stress_concentration() -> None:
    radius, t_x = 0.025, 1.0  # d / W = 0.05 / 1.0 (W = plate height, normal to the load)
    centre = (W / 2, H / 2)
    geom = PlateGeometry(W, H, (Ellipse(*centre, radius, radius),))
    fm = make_mesh(geom, h_global=CFG["mesh"]["h_global"], h_hole=radius / 20)
    sol = solve(fm, (t_x, 0.0), MAT, pin_point=PIN)
    rel = sol.nodes - np.array(centre)
    on_hole = np.isclose(np.linalg.norm(rel, axis=1), radius, rtol=1e-6)
    sxx = sol.stress[on_hole, 0]
    kt = sxx.max() / t_x
    peak = rel[on_hole][np.argmax(sxx)]
    tangents = np.stack([-rel[on_hole, 1], rel[on_hole, 0]], axis=1) / radius
    hoop = hoop_stress(sol.stress[on_hole], tangents)
    REPORT["kirsch"] = {
        "d_over_W": 2 * radius / H,
        "kt": kt,
        "rel_error": abs(kt - 3.0) / 3.0,
        "peak_angle_deg": float(np.degrees(np.arctan2(peak[1], peak[0]))),
        "min_hoop_on_hole": float(hoop.min() / t_x),
        "n_hole_nodes": int(on_hole.sum()),
        "n_nodes": int(sol.nodes.shape[0]),
    }
    assert abs(kt - 3.0) / 3.0 < 0.05
    assert abs(abs(peak[1]) - radius) < 0.05 * radius  # peak at the top/bottom of the hole
    assert abs(hoop.min() / t_x + 1.0) < 0.05  # Kirsch: sigma_tt = -t_x at theta = 0, pi


def _max_von_mises(
    geom: PlateGeometry, traction: tuple[float, float], factor: float
) -> tuple[float, float, int]:
    """Max von Mises (whole domain, hole boundaries) at element-size ``factor``."""
    m = CFG["mesh"]
    fm = make_mesh(geom, factor * m["h_global"], factor * m["h_hole"], m["size_transition"])
    sol = solve(fm, traction, MAT, pin_point=PIN)
    on_hole = np.zeros(sol.nodes.shape[0], dtype=bool)
    for h in geom.holes:
        loc = h.to_local(sol.nodes)
        on_hole |= np.isclose((loc[:, 0] / h.a) ** 2 + (loc[:, 1] / h.b) ** 2, 1.0, atol=1e-6)
    return float(sol.von_mises.max()), float(sol.von_mises[on_hole].max()), sol.nodes.shape[0]


@pytest.mark.slow
def test_mesh_convergence_max_von_mises() -> None:
    """Three levels (element sizes x2, x1, x0.5 of production) on sample A0000.

    The domain-wide max von Mises must change by < 2 % between the two finest levels
    (project spec). The hole-boundary maximum is checked with the same tolerance, and the
    pin reaction is verified to vanish (no point-load singularity, see ``solver.py``).
    """
    spec = draw_sample(CFG, "A", 0)
    levels = [2.0, 1.0, 0.5]
    own = [_max_von_mises(spec.geometry, spec.traction, f) for f in levels]

    def change(values: list[float]) -> float:
        return abs(values[2] - values[1]) / abs(values[2])

    global_max = [v[0] for v in own]
    hole_max = [v[1] for v in own]
    REPORT["mesh_convergence"] = {
        "sample": spec.sample_id,
        "traction": list(spec.traction),
        "size_factors": levels,
        "n_nodes": [v[2] for v in own],
        "global_max_von_mises": global_max,
        "global_max_rel_change_two_finest": change(global_max),
        "hole_max_von_mises": hole_max,
        "hole_max_rel_change_two_finest": change(hole_max),
    }
    assert change(global_max) < 0.02
    assert change(hole_max) < 0.02


def test_left_edge_shear_balances_vertical_load() -> None:
    """The left-edge shear resultant equals ``-t_y * H``, so the pin reaction is zero."""
    import ufl
    from dolfinx import fem

    from elasticity_abupt.geometry import LEFT
    from elasticity_abupt.solver import _left_edge_shear

    spec = draw_sample(CFG, "B", 3)
    m = CFG["mesh"]
    fm = make_mesh(spec.geometry, m["h_global"], m["h_hole"], m["size_transition"])
    ds = ufl.Measure("ds", domain=fm.domain, subdomain_data=fm.facet_tags)
    t_y = spec.traction[1]
    resultant = fem.assemble_scalar(fem.form(_left_edge_shear(fm, t_y)[1] * ds(LEFT)))
    np.testing.assert_allclose(resultant, -t_y * spec.geometry.height, rtol=1e-10)
