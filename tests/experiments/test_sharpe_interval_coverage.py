"""Smoke, consistency and closed-form tests of the Sharpe interval coverage experiment.

The experiment script lives outside the package (``experiments/``), so it is loaded from its
path. Configurations are small; the published numbers are in ``experiments/results/``.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import stats

from quantskeptic import sharpe_ratio, sharpe_ratio_confidence_interval, sharpe_std_error

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "sharpe_interval_coverage.py"


@pytest.fixture(scope="module")
def cov() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sharpe_interval_coverage_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _config(cov: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {"n_obs_values": (60,), "n_reps": 8, "n_bootstrap": 50, "seed": 3}
    params.update(kwargs)
    return cov.CoverageConfig(**params)


def test_population_moments_match_simulation(cov: ModuleType) -> None:
    # Independent check of the closed-form mean, skewness and kurtosis used for the ideal
    # width. 2 000 000 draws: sampling errors of ~0.001 on the Sharpe ratio, ~0.005 on the
    # skewness and ~0.02 on the kurtosis (mixture); tolerances of ~4 SE. The kurtosis of a
    # t(5) has infinite sampling variance, so only its closed form 3 + 6 / (5 - 4) is checked.
    rng = np.random.default_rng(1)
    for scenario in cov.DEFAULT_SCENARIOS[:4]:
        r = cov.simulate(scenario, 2_000_000, 0.1, 0.01, rng)
        assert sharpe_ratio(r) == pytest.approx(0.1, abs=0.004)
        skew, kurt = cov._skewness_kurtosis(scenario)
        if scenario.kind == "student_t":
            assert (skew, kurt) == (0.0, 9.0)
        else:
            assert stats.skew(r) == pytest.approx(skew, abs=0.02)
            assert stats.kurtosis(r, fisher=False) == pytest.approx(kurt, abs=0.08)
    with pytest.raises(ValueError, match="unknown scenario kind"):
        cov.simulate(cov.Scenario("x", "garch"), 10, 0.1, 0.01, rng)


@pytest.mark.parametrize("index", range(5))
def test_asymptotic_variance_matches_simulation(cov: ModuleType, index: int) -> None:
    # T * Var(SR^) over 6 000 samples of T = 400: relative SE sqrt(2 / 6000) = 1.8 %, plus an
    # O(1/T) bias; 8 % tolerance.
    scenario = cov.DEFAULT_SCENARIOS[index]
    n_obs, n_reps = 400, 6_000
    path = cov.simulate(scenario, n_obs * n_reps, 0.1, 0.01, np.random.default_rng(index))
    x = path.reshape(n_reps, n_obs)
    sharpes = x.mean(axis=1) / x.std(axis=1, ddof=1)
    iid, true = cov.asymptotic_variances(scenario, 0.1)
    assert n_obs * sharpes.var(ddof=1) == pytest.approx(true, rel=0.08)
    assert (iid == true) == (scenario.kind != "ar1")


def test_intervals_use_the_library_estimators(cov: ModuleType) -> None:
    config = _config(cov)
    r = cov.simulate(cov.DEFAULT_SCENARIOS[3], 200, 0.1, 0.01, np.random.default_rng(5))
    got = cov.intervals(r, config, np.random.default_rng(6))
    assert tuple(got) == cov.METHODS
    for name, se in (
        (cov.MERTENS, sharpe_std_error(r)),
        (cov.HAC, sharpe_std_error(r, method="hac")),
    ):
        lower, upper, block = got[name]
        assert (lower + upper) / 2.0 == pytest.approx(sharpe_ratio(r), rel=1e-12)
        assert upper - lower == pytest.approx(2.0 * 1.959964 * se, rel=1e-6)
        assert block is None
    ci = sharpe_ratio_confidence_interval(r, n_bootstrap=50, seed=np.random.default_rng(6))
    assert got[cov.BOOTSTRAP_DEFAULT] == (ci.lower, ci.upper, ci.mean_block_length)


def test_run_structure_and_reproducibility(cov: ModuleType) -> None:
    config = _config(cov)
    rows = cov.run(config)
    assert len(rows) == len(config.scenarios) * len(cov.METHODS)
    assert tuple(r.method for r in rows[:4]) == cov.METHODS
    for row in rows:
        assert 0.0 <= row.coverage <= 1.0
        assert row.mean_width > 0.0
        assert (row.mean_block_length is None) == (row.method in (cov.MERTENS, cov.HAC))
    assert cov.run(config) == rows


def test_iid_interval_undercovers_as_predicted_under_autocorrelation(cov: ModuleType) -> None:
    # AR(1), rho = 0.5, SR = 0.1: V = 3.0083 and V_iid = 1.005, so the limit is
    # 2 Phi(1.96 sqrt(1.005 / 3.0083)) - 1 = 74.3 %. 500 replications: SE 2.0 % for the IID
    # interval and 1.0 % for the HAC one; tolerances of ~3 SE or more.
    config = _config(
        cov,
        scenarios=cov.DEFAULT_SCENARIOS[4:],
        n_obs_values=(400,),
        n_reps=500,
        n_bootstrap=2,
    )
    rows = {row.method: row for row in cov.run(config)}
    assert rows[cov.MERTENS].expected_coverage == pytest.approx(0.743, abs=1e-3)
    assert rows[cov.MERTENS].coverage == pytest.approx(0.743, abs=0.07)
    assert rows[cov.HAC].coverage == pytest.approx(0.95, abs=0.035)
    ideal = 2.0 * 1.959964 * math.sqrt(3.0083 / 400)
    assert rows[cov.HAC].ideal_width == pytest.approx(ideal, rel=1e-4)
    assert rows[cov.HAC].mean_width == pytest.approx(ideal, rel=0.05)


def test_summarize_table(cov: ModuleType) -> None:
    config = _config(cov, scenarios=cov.DEFAULT_SCENARIOS[:1])
    text = cov.summarize(cov.run(config), config, elapsed=2.0)
    table = [line.split("|") for line in text.splitlines() if line.startswith("| Gaussian")]
    assert [row[3].strip() for row in table] == list(cov.METHODS)
    assert [row[5].strip() for row in table] == ["95.0%"] * 4
    assert [row[8].strip() for row in table[:2]] == ["—", "—"]
    assert "Runtime: 2 s." in text


def test_wilson_interval_published_value(cov: ModuleType) -> None:
    # Newcombe (1998), Table I, method 3: 81/263 -> [0.2553, 0.3662].
    assert cov.wilson_interval(81 / 263, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)


def test_main_output_directories(
    cov: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --quick writes to --out-dir, or to a new temporary directory, never to RESULTS_DIR.
    tiny = functools.partial(
        cov.CoverageConfig, n_obs_values=(40,), scenarios=cov.DEFAULT_SCENARIOS[:1]
    )
    monkeypatch.setattr(cov, "CoverageConfig", tiny)
    cov.main(["--quick", "--out-dir", str(tmp_path / "out")])
    report = tmp_path / "out" / "sharpe_interval_coverage.md"
    assert report.read_text(encoding="utf-8").startswith("# Coverage of Sharpe ratio intervals")
    published = tmp_path / "results"
    published.mkdir()
    monkeypatch.setattr(cov, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    cov.main(["--quick"])
    assert list(published.iterdir()) == []
    assert list((tmp_path / "tmp").glob("sharpe_interval_coverage-*/*.md"))
    assert cov._output_dir(None, False) == published
