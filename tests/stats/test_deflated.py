from __future__ import annotations

import dataclasses
import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import quantskeptic
from quantskeptic import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)
from quantskeptic.data import gaussian_returns, noise_strategies, skewed_returns
from quantskeptic.stats.deflated import _deflated_sharpe_from_moments


def _exact_expected_max_of_normals(n: int) -> float:
    """E[max of n IID N(0, 1)] = integral of x * n * phi(x) * Phi(x)^(n - 1)."""
    value, _ = integrate.quad(
        lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1), -12.0, 12.0, limit=400
    )
    return float(value)


# ---------------------------------------------------------------- exact references


def test_exact_reference_matches_known_closed_forms() -> None:
    # Guards the reference integral: E[max of 2] = 1 / sqrt(pi), E[max of 3] = 3 / (2 sqrt(pi)).
    assert _exact_expected_max_of_normals(2) == pytest.approx(1.0 / math.sqrt(math.pi), rel=1e-10)
    assert _exact_expected_max_of_normals(3) == pytest.approx(1.5 / math.sqrt(math.pi), rel=1e-10)


# Measured relative error of the Bailey & López de Prado approximation vs the exact value:
# +2.33 % (N = 10), +0.92 % (N = 100), +0.42 % (N = 1000). The backlog's 2 % target cannot
# hold at N = 10 (DECISIONS.md D7); tolerances below are the measured error plus ~0.3 %.
@pytest.mark.parametrize(("n", "rel_tol"), [(10, 0.026), (100, 0.012), (1000, 0.007)])
def test_expected_max_sharpe_vs_exact_expected_maximum(n: int, rel_tol: float) -> None:
    approx = expected_max_sharpe(n, 1.0)
    exact = _exact_expected_max_of_normals(n)
    assert approx == pytest.approx(exact, rel=rel_tol)
    assert approx > exact  # the approximation overestimates for N >= 3


def test_expected_max_sharpe_hand_computed_value() -> None:
    # N = 100 with the standard library's quantile (independent of scipy):
    # Phi^-1(0.99) = 2.326348, Phi^-1(1 - 1/(100 e)) = 2.680210,
    # (1 - 0.5772157) * 2.326348 + 0.5772157 * 2.680210 = 2.530603.
    q = NormalDist().inv_cdf
    gamma = 0.5772156649015329
    reference = (1 - gamma) * q(0.99) + gamma * q(1 - 1 / (100 * math.e))
    assert reference == pytest.approx(2.530603, abs=1e-6)
    assert expected_max_sharpe(100, 1.0) == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_expected_max_sharpe_monte_carlo(n: int) -> None:
    # Max of N standard normals over 4 000 replications: MC standard error of the mean
    # is < 0.5 % of the value for these N; tolerances add that (x3) to the known
    # approximation error above.
    rng = np.random.default_rng(12345)
    maxima = rng.standard_normal((4_000, n)).max(axis=1)
    rel_tol = {10: 0.04, 100: 0.025, 1000: 0.015}[n]
    assert expected_max_sharpe(n, 1.0) == pytest.approx(maxima.mean(), rel=rel_tol)


def test_expected_max_sharpe_on_sharpe_ratios_of_noise_strategies() -> None:
    # End-to-end use: best Sharpe ratio among 50 no-skill strategies, with V estimated as
    # the variance of the trial Sharpe ratios. 300 replications; SE of the mean max ~1 %.
    rng = np.random.default_rng(7)
    best, variances = [], []
    for _ in range(300):
        m = noise_strategies(250, 50, seed=rng)
        srs = m.mean(axis=0) / m.std(axis=0, ddof=1)
        best.append(srs.max())
        variances.append(srs.var(ddof=1))
    predicted = expected_max_sharpe(50, float(np.mean(variances)))
    assert predicted == pytest.approx(float(np.mean(best)), rel=0.05)


# ---------------------------------------------------------------- properties


def test_expected_max_sharpe_scales_with_sqrt_variance() -> None:
    assert expected_max_sharpe(100, 0.04) == pytest.approx(0.2 * expected_max_sharpe(100, 1.0))
    assert expected_max_sharpe(100, 0.0) == 0.0


def test_expected_max_sharpe_increases_with_n_trials() -> None:
    values = [expected_max_sharpe(n, 1.0) for n in [1, 2, 3, 5, 10, 100, 1000, 10**6]]
    assert all(b > a for a, b in itertools.pairwise(values))


def test_expected_max_sharpe_single_trial_is_zero() -> None:
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(np.int64(1), 0.5) == 0.0


def test_expected_max_sharpe_accepts_numpy_integers_and_is_exported() -> None:
    assert expected_max_sharpe(np.int64(10), 1.0) == expected_max_sharpe(10, 1.0)
    assert "expected_max_sharpe" in quantskeptic.__all__
    assert "expected_max_sharpe" in quantskeptic.stats.__all__


@pytest.mark.parametrize("n_trials", [0, -3, 2.5, 10.0, True, "10", None])
def test_expected_max_sharpe_rejects_invalid_n_trials(n_trials: Any) -> None:
    with pytest.raises(ValueError, match="n_trials"):
        expected_max_sharpe(n_trials, 1.0)


@pytest.mark.parametrize("variance", [-0.01, float("nan"), float("inf")])
def test_expected_max_sharpe_rejects_invalid_variance(variance: float) -> None:
    with pytest.raises(ValueError, match="sr_variance"):
        expected_max_sharpe(10, variance)


# ================================================================ deflated Sharpe ratio

# Numerical example of Bailey & López de Prado (2014): N = 100 trials, annualized variance
# of the trial Sharpe ratios V = 1/2, best annualized SR = 2.5 over T = 1 250 daily
# observations, skewness -3, non-excess kurtosis 10. Inputs are converted to daily units.


def _paper_example_dsr(days_per_year: int) -> float:
    sr = 2.5 / math.sqrt(days_per_year)
    dsr, _ = _deflated_sharpe_from_moments(sr, 1250, -3.0, 10.0, 100, 0.5 / days_per_year)
    return dsr


def test_dsr_reproduces_independent_published_implementation() -> None:
    # Independent check: G. Marti, "Deflated Sharpe Ratio" (2018,
    # gmarti.gitlab.io/qfin/2018/05/30/deflated-sharpe-ratio.html) runs the paper's
    # example with 252 days per year and prints DSR = 0.89967234849777633.
    assert _paper_example_dsr(252) == pytest.approx(0.89967234849777633, rel=1e-9)


def test_dsr_paper_numerical_example() -> None:
    # Bailey & López de Prado (2014) use 250 days per year and report DSR ~ 0.9004
    # (value as cited from the paper; the PDF itself was not reachable from the sandbox,
    # the 252-day variant above is the externally verified number).
    assert _paper_example_dsr(250) == pytest.approx(0.9004, abs=5e-5)


def test_dsr_matches_hand_formula_from_sample_moments() -> None:
    # Hand computation with NumPy moments and the stdlib normal CDF (independent of the
    # scipy calls inside the library).
    r = skewed_returns(2_000, skew=-1.0, mean=0.002, vol=0.01, seed=3)
    n, v = 20, 0.0005
    t = r.size
    sr = r.mean() / r.std(ddof=1)
    d = r - r.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    g1 = m3 / m2**1.5
    skew = g1 * math.sqrt(t * (t - 1)) / (t - 2)  # bias-corrected (adjusted Fisher-Pearson)
    excess = ((t + 1) * (m4 / m2**2 - 3.0) + 6.0) * (t - 1) / ((t - 2) * (t - 3))
    kurt = excess + 3.0
    sr0 = math.sqrt(v) * (
        (1 - np.euler_gamma) * NormalDist().inv_cdf(1 - 1 / n)
        + np.euler_gamma * NormalDist().inv_cdf(1 - 1 / (n * math.e))
    )
    z = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    assert deflated_sharpe_ratio(r, n, v) == pytest.approx(NormalDist().cdf(z), rel=1e-9)


def test_dsr_with_one_trial_equals_psr_against_zero() -> None:
    r = gaussian_returns(500, mean=0.0005, vol=0.01, seed=4)
    assert deflated_sharpe_ratio(r, 1, 0.3) == probabilistic_sharpe_ratio(r, 0.0)


def test_dsr_equals_psr_at_expected_max_sharpe() -> None:
    r = gaussian_returns(500, mean=0.0005, vol=0.01, seed=5)
    sr0 = expected_max_sharpe(30, 0.002)
    assert deflated_sharpe_ratio(r, 30, 0.002) == probabilistic_sharpe_ratio(r, sr0)


def test_dsr_decreases_with_trials_and_variance() -> None:
    r = gaussian_returns(1_000, mean=0.002, vol=0.01, seed=6)
    by_n = [deflated_sharpe_ratio(r, n, 0.001) for n in [1, 2, 10, 100, 1000]]
    assert all(b < a for a, b in itertools.pairwise(by_n))
    by_v = [deflated_sharpe_ratio(r, 50, v) for v in [0.0, 1e-4, 1e-3, 1e-2]]
    assert by_v[0] == probabilistic_sharpe_ratio(r)
    assert all(b < a for a, b in itertools.pairwise(by_v))


def test_dsr_is_scale_invariant() -> None:
    r = gaussian_returns(400, mean=0.001, vol=0.01, seed=8)
    assert deflated_sharpe_ratio(r * 7.0, 10, 0.002) == pytest.approx(
        deflated_sharpe_ratio(r, 10, 0.002), rel=1e-12
    )


@pytest.mark.parametrize(
    ("returns", "n_trials", "variance", "match"),
    [
        ([0.01, -0.01], 10, 0.001, "at least 3"),
        ([0.01, float("nan"), 0.02, 0.0], 10, 0.001, "NaN"),
        ([0.01] * 20, 10, 0.001, "volatility"),
        ([0.01, -0.02, 0.03, 0.0], 0, 0.001, "n_trials"),
        ([0.01, -0.02, 0.03, 0.0], 2.0, 0.001, "n_trials"),
        ([0.01, -0.02, 0.03, 0.0], 10, -1.0, "sr_variance"),
        ([0.01, -0.02, 0.03, 0.0], 10, float("nan"), "sr_variance"),
    ],
)
def test_dsr_rejects_invalid_input(
    returns: Any, n_trials: Any, variance: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        deflated_sharpe_ratio(returns, n_trials, variance)


# ---------------------------------------------------------------- from a trial matrix


def test_dsr_from_trials_selects_best_column_and_estimates_inputs() -> None:
    m = noise_strategies(500, 40, seed=11)
    res = deflated_sharpe_ratio_from_trials(m)
    sharpes = [sharpe_ratio(m[:, j]) for j in range(40)]
    assert isinstance(res, DeflatedSharpeResult)
    assert res.best_index == int(np.argmax(sharpes))
    assert res.sharpe_ratio == pytest.approx(max(sharpes), rel=1e-12)
    assert res.n_trials == 40
    # Sample variance with ddof = 1, computed by hand.
    mean_sr = sum(sharpes) / 40
    assert res.sr_variance == pytest.approx(
        sum((s - mean_sr) ** 2 for s in sharpes) / 39, rel=1e-10
    )
    assert res.expected_max_sharpe == expected_max_sharpe(40, res.sr_variance)
    assert res.deflated_sharpe_ratio == pytest.approx(
        deflated_sharpe_ratio(m[:, res.best_index], 40, res.sr_variance), rel=1e-12
    )


def test_dsr_from_trials_accepts_dataframe_and_is_frozen() -> None:
    m = noise_strategies(300, 5, seed=12)
    res = deflated_sharpe_ratio_from_trials(pd.DataFrame(m, columns=list("abcde")))
    assert res == deflated_sharpe_ratio_from_trials(m)
    field = "n_trials"  # attribute assignment via setattr keeps the test type-clean
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(res, field, 3)


def test_dsr_from_trials_single_column_is_psr() -> None:
    m = noise_strategies(300, 1, seed=13)
    res = deflated_sharpe_ratio_from_trials(m)
    assert (res.n_trials, res.sr_variance, res.expected_max_sharpe) == (1, 0.0, 0.0)
    assert res.deflated_sharpe_ratio == probabilistic_sharpe_ratio(m[:, 0])


def test_dsr_from_trials_ties_pick_first_column() -> None:
    col = gaussian_returns(200, mean=0.001, vol=0.01, seed=14)
    m = np.column_stack([col * 0.5, col, col, -col])
    assert deflated_sharpe_ratio_from_trials(m).best_index == 0


def test_dsr_from_trials_detects_a_true_edge_among_noise() -> None:
    # 49 noise columns + one with per-period SR 0.2 over 1 000 obs: SR_0 ~ 0.08, so
    # z ~ (0.2 - 0.08) * sqrt(999) ~ 3.8 and the DSR must be close to 1.
    m = noise_strategies(1_000, 50, seed=15)
    m[:, 17] = gaussian_returns(1_000, mean=0.002, vol=0.01, seed=16)
    res = deflated_sharpe_ratio_from_trials(m)
    assert res.best_index == 17
    assert res.deflated_sharpe_ratio > 0.99


@pytest.mark.parametrize(
    ("matrix", "match"),
    [
        (np.zeros(10), "2-D"),
        (np.ones((2, 3)), "at least 3 rows"),
        (np.empty((10, 0)), "at least 1 columns"),
        (np.array([[0.01, np.nan], [0.0, 0.01], [0.02, 0.0]]), "NaN"),
        (np.column_stack([np.full(10, 0.01), np.linspace(-0.01, 0.01, 10)]), "volatility"),
    ],
)
def test_dsr_from_trials_rejects_invalid_input(matrix: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        deflated_sharpe_ratio_from_trials(matrix)


def test_dsr_is_exported() -> None:
    for name in [
        "DeflatedSharpeResult",
        "deflated_sharpe_ratio",
        "deflated_sharpe_ratio_from_trials",
    ]:
        assert name in quantskeptic.__all__
        assert name in quantskeptic.stats.__all__


# ---------------------------------------------------------------- calibration (Monte Carlo)


def test_dsr_single_trial_is_calibrated_at_five_percent() -> None:
    # With N = 1 the DSR is the PSR against 0, an asymptotically exact test: under the
    # null P(DSR > 0.95) = 5 %. 2 000 replications: binomial SE ~0.49 %, tolerance
    # 1.5 % ~ 3 SE (plus the small finite-T bias of the moment estimators at T = 250).
    rng = np.random.default_rng(21)
    hits = [
        deflated_sharpe_ratio_from_trials(noise_strategies(250, 1, seed=rng)).deflated_sharpe_ratio
        > 0.95
        for _ in range(2_000)
    ]
    assert float(np.mean(hits)) == pytest.approx(0.05, abs=0.015)


def test_dsr_best_of_noise_trials_is_conservative_and_centred() -> None:
    # Under the null the best of N = 100 trials has a Sharpe ratio centred on SR_0 (the
    # *expected* maximum), and the spread of the maximum is much smaller than the
    # standard error used by the PSR. Hence the DSR is centred near 0.5 and exceeds
    # 0.95 far less than 5 % of the time (measured: 0 / 500), i.e. the 95 % test is
    # conservative (DECISIONS.md D8). The undeflated PSR of the same best trial
    # exceeds 0.95 in the large majority of cases: this is the selection bias.
    rng = np.random.default_rng(22)
    dsr, psr = [], []
    for _ in range(300):
        m = noise_strategies(250, 100, seed=rng)
        res = deflated_sharpe_ratio_from_trials(m)
        dsr.append(res.deflated_sharpe_ratio)
        psr.append(probabilistic_sharpe_ratio(m[:, res.best_index]))
    dsr_arr, psr_arr = np.array(dsr), np.array(psr)
    # Upper bound 2 %: the binomial 99.9 % bound for a true rate of 0.5 % with 300 draws.
    assert float(np.mean(dsr_arr > 0.95)) <= 0.02
    # Median of 300 draws of a roughly uniform-on-[0, 1] statistic: SE ~0.03, tol ~3 SE.
    assert float(np.median(dsr_arr)) == pytest.approx(0.5, abs=0.1)
    assert float(np.mean(psr_arr > 0.95)) > 0.5
