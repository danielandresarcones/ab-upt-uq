"""Std recalibration, bootstrap intervals and hole-boundary scores (evaluation extras)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from elasticity_abupt import bootstrap, calibration, ensemble, evaluate, metrics, report
from elasticity_abupt.uq_io import FIELDS
from synthetic_eval_data import SplitSpec, make_synthetic_run, write_direct_method

N_VAL, N_ID, N_OOD = 3, 5, 4
STD_FACTOR = 0.1  # baseline std = 0.1 |error|: far too narrow before calibration


def test_normalised_residuals_zero_std() -> None:
    z = calibration.normalised_residuals(
        np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 4.0])
    )
    assert z.tolist() == [0.0, math.inf, 0.5]
    with pytest.raises(ValueError):
        calibration.normalised_residuals(np.ones(2), np.ones(2), -np.ones(2))


def test_conformal_quantile_rank() -> None:
    z = np.arange(1.0, 11.0)  # 1..10
    assert calibration.conformal_quantile(z, 0.5) == 6.0  # ceil(11 * 0.5) = 6th value
    assert calibration.conformal_quantile(z, 0.9) == 10.0  # ceil(9.9) = 10
    assert calibration.conformal_quantile(z, 0.95) == math.inf  # rank 11 > n
    assert math.isnan(calibration.conformal_quantile(np.empty(0), 0.5))


def test_std_scale_reaches_target_on_gaussian_residuals() -> None:
    """True std = 3 x predicted std: the fitted scale recovers ~3 and the coverage target."""
    rng = np.random.default_rng(0)
    std = np.full(20_000, 0.5)
    err = rng.normal(0.0, 1.5, size=std.size)
    k = 2.0
    target = metrics.gaussian_coverage(k)
    s = calibration.std_scale([calibration.normalised_residuals(err, 0 * err, std)], target, k)
    assert s == pytest.approx(3.0, rel=0.05)
    fresh = rng.normal(0.0, 1.5, size=std.size)
    cov = metrics.coverage_count(fresh, 0 * fresh, s * std, k).fraction
    assert cov == pytest.approx(target, abs=0.01)


def test_percentile_ci_mean_and_reproducibility() -> None:
    x = np.random.default_rng(1).normal(2.0, 1.0, size=200)
    resamples = bootstrap.resample_indices([x.size], 1000, seed=3)
    ci = bootstrap.percentile_ci(lambda idx: float(np.mean(x[idx[0]])), resamples, 0.95)
    assert ci[0] < x.mean() < ci[1]
    assert ci[1] - ci[0] == pytest.approx(2 * 1.96 / math.sqrt(x.size), rel=0.15)
    again = bootstrap.percentile_ci(
        lambda idx: float(np.mean(x[idx[0]])), bootstrap.resample_indices([x.size], 1000, 3), 0.95
    )
    assert again == ci
    assert all(math.isnan(v) for v in bootstrap.percentile_ci(lambda idx: math.nan, resamples, 0.9))


def test_hole_scores() -> None:
    scores = evaluate.hole_scores(np.array([1.0, 3.0]), np.array([-4.0, 4.0]))
    assert scores == {"mean_std_hoop": 2.0, "rel_mean_std_hoop": 0.5}
    assert math.isnan(evaluate.hole_scores(np.ones(2), np.zeros(2))["rel_mean_std_hoop"])


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Ensemble + over-confident baseline, calibrated on val, with bootstrap intervals."""
    root = tmp_path_factory.mktemp("calib")
    specs = {
        "val": SplitSpec("A", N_VAL, 0.02, 0.02),
        "test": SplitSpec("A", N_ID, 0.02, 0.02),
        "ood": SplitSpec("C", N_OOD, 0.2, 0.1),
    }
    synth = make_synthetic_run(root, run="synthetic", seeds=(0, 1), specs=specs)
    write_direct_method(synth, "baseline", std_factor=STD_FACTOR, bias=0.05)
    ensemble.aggregate_ensemble(synth.results_dir, synth.splits, ["val", "test", "ood"], [0, 1])
    evaluate.main(
        [
            "--data-dir", str(synth.data_dir),
            "--results-dir", str(synth.results_dir),
            "--methods", "ensemble", "baseline",
            "--seeds", "0", "1",
            "--calibration-split", "val",
            "--bootstrap", "200",
            "--bootstrap-seed", "7",
        ]
    )  # fmt: skip
    text = (synth.results_dir / "metrics.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    return synth.results_dir, json.loads(text)


def test_calibration_widens_overconfident_baseline(calibrated: tuple[Path, dict]) -> None:
    _, m = calibrated
    res = m["results"]["baseline"]
    assert res["calibration"]["split"] == "val"
    assert res["calibration"]["n_samples"] == N_VAL
    for name in FIELDS:
        # |error| / std = 1 / STD_FACTOR (up to the 1e-6 std floor) -> scale ~ 10 / k
        assert res["calibration"]["scale"][name] == pytest.approx(1 / STD_FACTOR / 2, rel=0.05)
        assert res["splits"]["id"]["coverage"][name] < 0.1  # only nodes with zero truth
        assert res["splits"]["id"]["coverage_calibrated"][name] >= 0.99


def test_calibration_on_its_own_split_reaches_target(calibrated: tuple[Path, dict]) -> None:
    """Fitted and evaluated on the same values, the conformal rank guarantees the target."""
    results_dir, m = calibrated
    data_dir = results_dir.parent.parent / "data" / "synthetic"
    ids = json.loads((data_dir / "splits.json").read_text())["test"]
    method_dir = results_dir / "methods" / "ensemble"
    scales = evaluate.fit_std_scales(method_dir, data_dir, "test", ids, 2.0)
    res = evaluate.evaluate_split(method_dir, data_dir, "test", ids, 2.0, scales)
    for name in FIELDS:
        assert (
            evaluate.pooled_coverage(res, name, calibrated=True) >= m["nominal_gaussian_coverage"]
        )


def test_bootstrap_intervals_structure(calibrated: tuple[Path, dict]) -> None:
    _, m = calibrated
    for method in m["methods"]:
        res = m["results"][method]
        ci = res["ci"]
        assert (ci["n_resamples"], ci["seed"], ci["confidence"]) == (200, 7, 0.95)
        for split in ("id", "ood"):
            point, interval = res["splits"][split], ci["splits"][split]
            for name in FIELDS:
                low, high = interval["rel_l2"][name]
                assert low <= point["rel_l2"][name]["mean"] <= high
                assert set(interval["coverage_calibrated"]) == set(FIELDS)
            assert set(interval["qoi"]) == set(evaluate.QOIS)
            assert set(interval["spearman_by_error"]) == set(evaluate.ERROR_TARGETS)
            for target, by_score in point["spearman_by_error"].items():
                assert set(interval["spearman_by_error"][target]) == set(by_score)
        for score in evaluate.UNCERTAINTY_SCORES:
            low, high = ci["auroc_id_vs_ood"][score]
            assert 0.0 <= low <= high <= 1.0
            assert score in ci["pooled"]["spearman"]


def test_spearman_by_error_matches_primary(calibrated: tuple[Path, dict]) -> None:
    _, m = calibrated
    s = m["results"]["ensemble"]["splits"]["ood"]
    assert s["spearman_by_error"]["rel_l2_von_mises"] == s["spearman"]


def test_report_renders_extras(calibrated: tuple[Path, dict]) -> None:
    _, m = calibrated
    text = report.render_results_table(m)
    assert "**Calibration**" in text
    assert "**Local (hole) uncertainty**" in text
    lo, hi = m["results"]["ensemble"]["ci"]["auroc_id_vs_ood"]["rel_mean_std_von_mises"]
    assert f"[{lo:.2f}, {hi:.2f}]" in text
