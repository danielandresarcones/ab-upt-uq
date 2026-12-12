"""End-to-end tests of the method-agnostic evaluation on synthetic fixtures."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from elasticity_abupt import ensemble, evaluate, report
from elasticity_abupt.uq_io import FIELDS
from synthetic_eval_data import SplitSpec, make_synthetic_run, write_direct_method

BIAS = 0.05  # direct-method relative bias on ID; x3 on OOD (see write_direct_method)
N_ID, N_OOD = 5, 4


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Two methods (ensemble from 2 seeds + a direct baseline) evaluated via the CLI."""
    root = tmp_path_factory.mktemp("eval")
    specs = {"test": SplitSpec("A", N_ID, 0.02, 0.02), "ood": SplitSpec("C", N_OOD, 0.2, 0.1)}
    synth = make_synthetic_run(root, run="synthetic", seeds=(0, 1), specs=specs)
    write_direct_method(synth, "baseline", std_factor=0.5, bias=BIAS)
    ensemble.aggregate_ensemble(synth.results_dir, synth.splits, ["test", "ood"], [0, 1])
    evaluate.main(
        [
            "--data-dir", str(synth.data_dir),
            "--results-dir", str(synth.results_dir),
            "--methods", "ensemble", "baseline",
            "--seeds", "0", "1",
            "--coverage-k", "2",
            "--run-name", "synthetic",
        ]
    )  # fmt: skip
    text = (synth.results_dir / "metrics.json").read_text()
    assert "NaN" not in text and "Infinity" not in text  # strict JSON
    return synth.results_dir, json.loads(text)


def test_metrics_json_structure(evaluated: tuple[Path, dict]) -> None:
    _, m = evaluated
    assert m["run"] == "synthetic"
    assert m["seeds"] == [0, 1]
    assert m["methods"] == ["ensemble", "baseline"]
    assert m["primary_method"] == "ensemble"
    assert m["nominal_gaussian_coverage"] == pytest.approx(0.9545, abs=1e-4)
    for method in m["methods"]:
        res = m["results"][method]
        assert res["splits"]["id"]["n_samples"] == N_ID
        assert res["splits"]["ood"]["n_samples"] == N_OOD
        assert res["pooled"]["n_samples"] == N_ID + N_OOD
        for split in ("id", "ood"):
            s = res["splits"][split]
            assert set(s["rel_l2"]) == set(FIELDS)
            assert set(s["coverage"]) == set(FIELDS)
            assert set(s["qoi"]) == set(evaluate.QOIS)
            for score in evaluate.UNCERTAINTY_SCORES:
                assert -1.0 <= s["spearman"][score] <= 1.0
        for score in evaluate.UNCERTAINTY_SCORES:
            assert 0.0 <= res["auroc_id_vs_ood"][score] <= 1.0


def test_direct_method_known_values(evaluated: tuple[Path, dict]) -> None:
    """Baseline mean = truth * (1 + b_j): every relative error equals b_j exactly."""
    _, m = evaluated
    res = m["results"]["baseline"]["splits"]
    for split, factor in (("id", 1.0), ("ood", 3.0)):
        expected = BIAS * factor * np.linspace(0.5, 1.5, N_ID if split == "id" else N_OOD)
        s = res[split]
        for name in FIELDS:
            assert s["rel_l2"][name]["mean"] == pytest.approx(expected.mean())
            assert s["rel_l2"][name]["max"] == pytest.approx(expected.max())
            # std = 0.5 |b truth| + 1e-6 -> 2 std >= |error| everywhere
            assert s["coverage"][name] == 1.0
        assert s["qoi"]["max_von_mises_rel_error"]["median"] == pytest.approx(np.median(expected))
        assert s["qoi"]["peak_hoop_rel_error"]["mean"] == pytest.approx(expected.mean())
        assert s["qoi"]["argmax_distance"]["max"] == 0.0  # positive scaling keeps argmax


def test_ensemble_separates_ood(evaluated: tuple[Path, dict]) -> None:
    """Synthetic OOD members have 5x the spread and 10x the bias of ID members."""
    _, m = evaluated
    res = m["results"]["ensemble"]
    id_err = res["splits"]["id"]["rel_l2"]["volume/von_mises"]["max"]
    ood_err = res["splits"]["ood"]["rel_l2"]["volume/von_mises"]["min"]
    assert ood_err > id_err
    unc_id = res["splits"]["id"]["uncertainty"]["mean_std_von_mises"]["mean"]
    unc_ood = res["splits"]["ood"]["uncertainty"]["mean_std_von_mises"]["mean"]
    assert unc_ood > unc_id
    assert res["auroc_id_vs_ood"]["mean_std_von_mises"] > 0.5


def test_figures_and_per_sample_outputs(evaluated: tuple[Path, dict]) -> None:
    results_dir, m = evaluated
    fig_dir = results_dir / "figures"
    for stem in ("key_uncertainty_vs_error", "examples_id_ood", "examples_id_ood_baseline"):
        for suffix in (".png", ".pdf"):
            assert (fig_dir / f"{stem}{suffix}").stat().st_size > 1000
    assert m["examples"]["id"].startswith("A") and m["examples"]["ood"].startswith("C")
    for method in ("ensemble", "baseline"):
        with (results_dir / "per_sample" / f"{method}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == N_ID + N_OOD
        assert {r["split"] for r in rows} == {"test", "ood"}


def test_median_error_sample_lower_median() -> None:
    def rec(sid: str, err: float) -> evaluate.SampleResult:
        return evaluate.SampleResult(sid, "test", {evaluate.ERROR_FIELD: err}, {}, {}, {})

    results = [rec("A3", 0.4), rec("A1", 0.1), rec("A2", 0.3), rec("A0", 0.2)]
    assert evaluate.median_error_sample(results) == "A0"  # sorted errors .1 .2 .3 .4
    assert evaluate.median_error_sample(results[:3]) == "A2"


def test_uncertainty_scores() -> None:
    scores = evaluate.uncertainty_scores(np.array([0.0, 1.0, 5.0]), np.array([4.0, -4.0, 4.0]))
    assert scores == {
        "mean_std_von_mises": 2.0,
        "max_std_von_mises": 5.0,
        "rel_mean_std_von_mises": 0.5,
    }
    assert np.isnan(evaluate.uncertainty_scores(np.ones(2), np.zeros(2))["rel_mean_std_von_mises"])


def test_to_jsonable_replaces_non_finite() -> None:
    out = evaluate.to_jsonable({"a": math.nan, "b": [np.float64(1.5), math.inf], "c": (1,)})
    assert out == {"a": None, "b": [1.5, None], "c": [1]}


def test_report_renders_numbers_from_metrics(evaluated: tuple[Path, dict], tmp_path: Path) -> None:
    results_dir, m = evaluated
    out = tmp_path / "table.md"
    report.main([str(results_dir / "metrics.json"), "--output", str(out)])
    text = out.read_text()
    assert text.startswith("<!-- Generated by")
    for method in ("Deep ensemble", "baseline"):
        # 2 accuracy + 3 uncertainty + 1 AUROC + 2 local (hole) rows per method; no CI or
        # calibration rows (neither was requested)
        assert text.count(f"| {method} |") == 8
    auroc = m["results"]["ensemble"]["auroc_id_vs_ood"]["mean_std_von_mises"]
    assert f"| Deep ensemble | {auroc:.2f} |" in text
    rel = m["results"]["baseline"]["splits"]["id"]["rel_l2"]["volume/von_mises"]["mean"]
    assert f"| {rel:.3g} |" in text
    assert report.fmt(None) == "n/a"
