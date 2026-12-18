"""Smoke, consistency and calibration tests of the DSR calibration experiment.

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

from quantskeptic import sharpe_ratio

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "dsr_calibration.py"


@pytest.fixture(scope="module")
def cal() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dsr_calibration_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _config(cal: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {
        "n_obs_values": (60,),
        "n_trials_values": (2, 5),
        "n_reps_psr": 30,
        "n_reps_dsr": 10,
        "seed": 3,
    }
    params.update(kwargs)
    return cal.CalibrationConfig(**params)


# Wilson (1927) score interval, reference values from Newcombe (1998), Table I
# (method 3): 0/10 -> [0, 0.2775], 81/263 -> [0.2553, 0.3662].
@pytest.mark.parametrize(
    ("successes", "n", "lo", "hi"), [(0, 10, 0.0, 0.2775), (81, 263, 0.2553, 0.3662)]
)
def test_wilson_interval_published_values(
    cal: ModuleType, successes: int, n: int, lo: float, hi: float
) -> None:
    got = cal.wilson_interval(successes / n, n)
    assert got == pytest.approx((lo, hi), abs=5e-5)


def test_wilson_interval_contains_estimate(cal: ModuleType) -> None:
    for p in (0.0, 0.01, 0.3, 0.5, 1.0):
        lo, hi = cal.wilson_interval(p, 200)
        assert 0.0 <= lo <= p <= hi <= 1.0


def test_expected_psr_rate(cal: ModuleType) -> None:
    gaussian = cal.Scenario("g", "gaussian")
    assert cal.expected_psr_rate(gaussian, 0.05) == 0.05
    assert cal.expected_psr_rate(cal.Scenario("t", "student_t", 5.0), 0.1) == 0.1
    assert cal.expected_psr_rate(cal.Scenario("a", "ar1", 0.0), 0.05) == pytest.approx(0.05)
    # rho = 0.2: z * sqrt(0.8 / 1.2) = 1.6449 * 0.8165 = 1.3430 -> 1 - Phi(1.3430) = 0.0896.
    assert cal.expected_psr_rate(cal.Scenario("a", "ar1", 0.2), 0.05) == pytest.approx(
        0.0896, abs=1e-4
    )
    # The HAC standard error is consistent under autocorrelation, and GARCH returns are
    # serially uncorrelated: nominal size in both cases.
    assert cal.expected_psr_rate(cal.Scenario("a", "ar1", 0.2), 0.05, "hac") == 0.05
    garch = cal.Scenario("v", "garch", 0.08)
    assert cal.expected_psr_rate(garch, 0.05) == 0.05
    assert cal.expected_psr_rate(garch, 0.05, "hac") == 0.05


def test_ar1_sharpe_variance_inflation_by_monte_carlo(cal: ModuleType) -> None:
    # Independent check of the factor behind expected_psr_rate: the variance of the
    # Sharpe ratio of a zero-mean AR(1) is about (1 + rho) / (1 - rho) / T. With
    # 2 000 replications the sample variance has a relative standard error of
    # sqrt(2 / 2000) ~ 3 %, so a 12 % tolerance is 4 standard errors.
    rng = np.random.default_rng(11)
    scenario = cal.Scenario("a", "ar1", 0.5)
    n_obs = 1000
    srs = [sharpe_ratio(cal.simulate(scenario, n_obs, 0.01, rng)) for _ in range(2000)]
    assert np.var(srs) * n_obs == pytest.approx(3.0, rel=0.12)


def test_simulate_models(cal: ModuleType) -> None:
    rng = np.random.default_rng(0)
    for scenario in cal.DEFAULT_SCENARIOS:
        r = cal.simulate(scenario, 20_000, 0.02, rng)
        assert r.shape == (20_000,)
        assert np.std(r) == pytest.approx(0.02, rel=0.05)
        assert abs(np.mean(r)) < 4 * 0.02 * 3 / math.sqrt(20_000)  # AR(1) inflates the SE
    skewed = cal.simulate(cal.Scenario("s", "skewed", -1.0), 200_000, 0.01, rng)
    assert stats.skew(skewed) == pytest.approx(-1.0, abs=0.1)
    # GARCH(1,1) with alpha = 0.08, beta = 0.90: non-excess kurtosis
    # 3 (1 - 0.98^2) / (1 - 0.98^2 - 2 * 0.08^2) = 4.43 (Bollerslev 1986). The sample
    # kurtosis of persistent GARCH data converges slowly (its variance involves the eighth
    # moment and the squares are autocorrelated), hence the wide tolerance on 200 000 draws.
    garch = cal.simulate(cal.Scenario("v", "garch", 0.08), 200_000, 0.01, rng)
    assert stats.kurtosis(garch, fisher=False) == pytest.approx(4.43, rel=0.15)
    # Serially uncorrelated returns: the lag-1 autocorrelation has a standard error of
    # 1 / sqrt(n) for IID data, inflated by the heteroskedasticity of GARCH (by about
    # sqrt(E[e^2 e_lag^2]) / vol^2, below 2 here); 8 / sqrt(n) is 4 inflated standard errors.
    assert abs(np.corrcoef(garch[1:], garch[:-1])[0, 1]) < 8 / math.sqrt(200_000)
    with pytest.raises(ValueError, match="unknown scenario kind"):
        cal.simulate(cal.Scenario("x", "regime"), 10, 0.01, rng)


def test_run_structure_and_reproducibility(cal: ModuleType) -> None:
    config = _config(cal)
    rows = cal.run(config)
    assert len(rows) == len(config.scenarios) * 1 * 3 * 2
    assert [r.n_trials for r in rows[:6]] == [1, 1, 2, 2, 5, 5]
    assert [r.method for r in rows[:6]] == ["mertens", "hac"] * 3
    assert {r.scenario.kind for r in rows} == {"gaussian", "student_t", "skewed", "ar1", "garch"}
    for row in rows:
        assert row.n_reps == (30 if row.n_trials == 1 else 10)
        assert 0.0 <= row.false_positive_rate <= 1.0
        assert 0.0 <= row.median <= 1.0
        assert 0.0 <= row.share_above_half <= 1.0
        assert (row.expected_rate is None) == (row.n_trials > 1)
    assert cal.run(config) == rows
    # A single method reproduces the corresponding rows of the paired run: the samples
    # depend on the seed only, not on the methods evaluated.
    mertens_only = cal.run(_config(cal, methods=("mertens",)))
    assert mertens_only == [r for r in rows if r.method == "mertens"]


def test_psr_size_matches_theory(cal: ModuleType) -> None:
    # Statistical calibration: Gaussian (size 5 %) and AR(1) rho = 0.5 (theory
    # 1 - Phi(1.6449 / sqrt(3)) = 17.1 %), 2 000 replications of T = 500 each: binomial
    # standard errors 0.5 % and 0.8 %, tolerances of about 4 standard errors (the AR(1)
    # tolerance also covers the finite-T correction of the variance factor).
    scenarios = (cal.Scenario("g", "gaussian"), cal.Scenario("a", "ar1", 0.5))
    config = _config(
        cal,
        scenarios=scenarios,
        n_obs_values=(500,),
        n_trials_values=(),
        n_reps_psr=2000,
        methods=("mertens",),
    )
    gaussian, ar1 = cal.run(config)
    assert gaussian.false_positive_rate == pytest.approx(0.05, abs=0.02)
    assert ar1.expected_rate == pytest.approx(0.171, abs=1e-3)
    assert ar1.false_positive_rate == pytest.approx(ar1.expected_rate, abs=0.035)


def test_hac_psr_size_near_nominal_under_ar1(cal: ModuleType) -> None:
    # AR(1) rho = 0.5, T = 500, 2 000 paired replications: the IID PSR rejects about 17 %
    # of the time (theory above), the HAC PSR close to 5 % (METHODS §4 table: 5.2-5.5 %
    # for T = 120-250 at 20 000 replications). Binomial standard error at 5 % is 0.5 %; the
    # 2.5 % tolerance is 5 standard errors and also covers the small-sample liberality of
    # the HAC version documented in METHODS §4.
    config = _config(
        cal,
        scenarios=(cal.Scenario("a", "ar1", 0.5),),
        n_obs_values=(500,),
        n_trials_values=(),
        n_reps_psr=2000,
    )
    mertens, hac = cal.run(config)
    assert (mertens.method, hac.method) == ("mertens", "hac")
    assert hac.expected_rate == 0.05
    assert hac.false_positive_rate == pytest.approx(0.05, abs=0.025)
    assert mertens.false_positive_rate > hac.false_positive_rate + 0.08


def test_summarize_table(cal: ModuleType) -> None:
    config = _config(cal, scenarios=(cal.Scenario("Gaussian", "gaussian"),))
    text = cal.summarize(cal.run(config), config, elapsed=2.0)
    rows = [line for line in text.splitlines() if line.startswith("| Gaussian")]
    assert [row.split("|")[3].strip() for row in rows] == ["1", "1", "2", "2", "5", "5"]
    assert [row.split("|")[4].strip() for row in rows] == ["mertens", "hac"] * 3
    assert [row.split("|")[6].strip() for row in rows[:2]] == ["5.0%", "5.0%"]
    assert [row.split("|")[6].strip() for row in rows[2:]] == ["—"] * 4
    assert "Runtime: 2 s." in text


def test_main_writes_report(
    cal: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = functools.partial(
        cal.CalibrationConfig, n_obs_values=(40,), n_trials_values=(3,), seed=1
    )
    monkeypatch.setattr(cal, "CalibrationConfig", tiny)
    cal.main(["--quick", "--out-dir", str(tmp_path)])
    text = (tmp_path / "dsr_calibration.md").read_text(encoding="utf-8")
    assert text.startswith("# DSR calibration")


def test_quick_run_without_out_dir_leaves_results_untouched(
    cal: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A smoke run must not overwrite the committed results. RESULTS_DIR is
    # redirected to a stand-in holding a "published" report, and temporary directories
    # are created under tmp_path, so the test never writes outside it.
    tiny = functools.partial(
        cal.CalibrationConfig, n_obs_values=(40,), n_trials_values=(3,), seed=1
    )
    monkeypatch.setattr(cal, "CalibrationConfig", tiny)
    published = tmp_path / "results"
    published.mkdir()
    (published / "dsr_calibration.md").write_text("published", encoding="utf-8")
    monkeypatch.setattr(cal, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    cal.main(["--quick"])
    assert [p.name for p in published.iterdir()] == ["dsr_calibration.md"]
    assert (published / "dsr_calibration.md").read_text(encoding="utf-8") == "published"
    (written,) = (tmp_path / "tmp").glob("dsr_calibration-*/dsr_calibration.md")
    assert written.read_text(encoding="utf-8").startswith("# DSR calibration")
    # A full run still defaults to RESULTS_DIR; an explicit --out-dir always wins.
    assert cal._output_dir(None, False) == published
    assert cal._output_dir(tmp_path, True) == tmp_path
