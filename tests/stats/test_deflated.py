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
    sharpe_std_error,
)
from quantskeptic.data import ar1_returns, gaussian_returns, noise_strategies, skewed_returns
from quantskeptic.stats.sharpe import _psr_from_moments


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
# +2.33 % (N = 10), +0.92 % (N = 100), +0.42 % (N = 1000). A 2 % target cannot
# hold at N = 10; tolerances below are the measured error plus ~0.3 %.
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
    sr0 = expected_max_sharpe(100, 0.5 / days_per_year)
    return _psr_from_moments(sr, sr0, 1250, -3.0, 10.0)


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


# ---------------------------------------------------------------- HAC standard error


def test_dsr_hac_standardizes_by_the_hac_standard_error() -> None:
    # Stdlib normal CDF and the public pieces: Phi((SR - SR_0) / sigma_HAC).
    r = ar1_returns(600, rho=0.3, mean=0.002, vol=0.01, seed=31)
    z = (sharpe_ratio(r) - expected_max_sharpe(20, 0.0005)) / sharpe_std_error(r, method="hac")
    got = deflated_sharpe_ratio(r, 20, 0.0005, method="hac")
    assert got == pytest.approx(NormalDist().cdf(z), rel=1e-12)
    # SR > SR_0 here, so the larger HAC standard error lowers the DSR.
    assert 0.5 < got < deflated_sharpe_ratio(r, 20, 0.0005)
    assert deflated_sharpe_ratio(r, 1, 0.3, method="hac") == probabilistic_sharpe_ratio(
        r, method="hac"
    )


def test_dsr_from_trials_method_changes_only_the_dsr() -> None:
    # 12 independent AR(1) trials: consecutive segments of one path.
    m = ar1_returns(12 * 400, rho=0.4, vol=0.01, seed=32).reshape(12, 400).T
    default = deflated_sharpe_ratio_from_trials(m)
    assert deflated_sharpe_ratio_from_trials(m, method="mertens") == default
    hac = deflated_sharpe_ratio_from_trials(m, method="hac")
    assert hac.deflated_sharpe_ratio == pytest.approx(
        deflated_sharpe_ratio(m[:, hac.best_index], 12, hac.sr_variance, method="hac"), rel=1e-12
    )
    assert hac.deflated_sharpe_ratio != default.deflated_sharpe_ratio
    assert dataclasses.replace(hac, deflated_sharpe_ratio=0.0) == dataclasses.replace(
        default, deflated_sharpe_ratio=0.0
    )


@pytest.mark.parametrize("method", ["HAC", "lo", None, 1])
def test_dsr_rejects_unknown_method(method: Any) -> None:
    r = gaussian_returns(50, seed=0)
    with pytest.raises(ValueError, match="method must be one of"):
        deflated_sharpe_ratio(r, 10, 0.001, method=method)
    with pytest.raises(ValueError, match="method must be one of"):
        deflated_sharpe_ratio_from_trials(r[:, None], method=method)


def test_dsr_hac_requires_four_observations() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        deflated_sharpe_ratio([0.01, -0.02, 0.03], 10, 0.001, method="hac")
    with pytest.raises(ValueError, match="at least 4 rows"):
        deflated_sharpe_ratio_from_trials(np.array([[0.01], [-0.02], [0.03]]), method="hac")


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
    # conservative. The undeflated PSR of the same best trial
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


# ---------------------------------------------------------------- effective number of trials
# Exact sample correlation structures are built from columns of a Hadamard matrix
# (orthogonal, zero-mean +-1 patterns), so the expected M_eff follow by hand.


def _walsh(n_rows: int, n_patterns: int) -> np.ndarray:
    """``n_patterns`` orthogonal zero-mean +-1 columns of length ``n_rows`` (a power of 2)."""
    from scipy.linalg import hadamard

    return hadamard(n_rows)[:, 1 : n_patterns + 1].astype(float)


_EFFECTIVE_METHODS = ["li_ji", "nyholt", "galwey"]


@pytest.mark.parametrize("method", _EFFECTIVE_METHODS)
def test_effective_trials_uncorrelated_and_identical(method: str) -> None:
    orthogonal = 0.001 + 0.01 * _walsh(32, 12)  # sample correlation = identity
    assert quantskeptic.effective_number_of_trials(orthogonal, method) == pytest.approx(12.0)
    base = _walsh(32, 1)[:, 0]
    # Identical up to scale and location: correlation matrix of ones.
    same = np.column_stack([0.002 + c * base for c in (0.01, 0.02, 0.5, 3.0)])
    assert quantskeptic.effective_number_of_trials(same, method) == pytest.approx(1.0)


def test_effective_trials_block_structure_closed_forms() -> None:
    # b = 4 independent groups of s = 5 identical trials (M = 20). Eigenvalues: s (b times)
    # and 0. Li & Ji: b * f(5) = b; Galwey: (b sqrt(s))^2 / (b s) = b; Nyholt: sample variance
    # of the eigenvalues is M (s - 1) / (M - 1), so M_eff = 1 + (M - 1) - (s - 1) = M - s + 1.
    trials = np.repeat(0.01 * _walsh(32, 4), 5, axis=1)
    assert quantskeptic.effective_number_of_trials(trials, "li_ji") == pytest.approx(4.0)
    assert quantskeptic.effective_number_of_trials(trials, "galwey") == pytest.approx(4.0)
    assert quantskeptic.effective_number_of_trials(trials, "nyholt") == pytest.approx(16.0)


def test_effective_trials_equicorrelation_hand_values() -> None:
    # Equicorrelation rho = 0.5, M = 10: eigenvalues 1 + 9 rho = 5.5 and 1 - rho = 0.5 (x9).
    from quantskeptic.stats.deflated import _effective_number_from_eigenvalues

    corr = np.full((10, 10), 0.5) + 0.5 * np.eye(10)
    eig = np.linalg.eigvalsh(corr)
    # Li & Ji: f(5.5) = 1 + 0.5, f(0.5) = 0.5 -> 1.5 + 4.5.
    assert _effective_number_from_eigenvalues(eig, "li_ji") == pytest.approx(6.0, rel=1e-12)
    # Nyholt: sum (lambda - 1)^2 = 4.5^2 + 9 * 0.25 = 22.5, Var = 2.5 -> 1 + 9 * 0.75.
    assert _effective_number_from_eigenvalues(eig, "nyholt") == pytest.approx(7.75, rel=1e-12)
    galwey = (math.sqrt(5.5) + 9 * math.sqrt(0.5)) ** 2 / 10.0
    assert _effective_number_from_eigenvalues(eig, "galwey") == pytest.approx(galwey, rel=1e-12)


@pytest.mark.parametrize("method", _EFFECTIVE_METHODS)
def test_effective_trials_invariances(method: str) -> None:
    rng = np.random.default_rng(12)
    factors = rng.normal(0.0, 0.01, (400, 3))
    trials = factors @ rng.normal(size=(3, 15)) + rng.normal(0.0, 0.01, (400, 15))
    base = quantskeptic.effective_number_of_trials(trials, method)
    assert 1.0 <= base <= 15.0
    # Column order, column scale (incl. 2**-900 and 1e150, whose products would underflow
    # or overflow without the per-column rescaling), column sign and pandas input.
    perm = trials[:, rng.permutation(15)]
    scales = np.where(np.arange(15) % 3 == 0, 2.0**-900, 1e150) * np.where(
        np.arange(15) % 2 == 0, 1.0, -1.0
    )
    for other in (perm, trials * scales, pd.DataFrame(trials)):
        assert quantskeptic.effective_number_of_trials(other, method) == pytest.approx(
            base, rel=1e-9
        )


def test_effective_trials_recovers_population_values_of_a_factor_model() -> None:
    # 6 independent factors, 15 copies each with noise / signal sd = 0.3: population
    # correlation within a block rho = 1 / 1.09, eigenvalues 1 + 14 rho (x6) and 1 - rho
    # (x84). The sample values (T = 4000) are compared with the rules applied to these
    # population eigenvalues. Relative error over seeds 0-19: Galwey max 0.77 %, Nyholt max
    # 0.06 %, Li & Ji mean -12 % and max 17 % (its f jumps at integers: the sample block
    # eigenvalues ~13.8 +- 0.4 cross 14). Tolerances 2 %, 1 % and 20 %.
    from quantskeptic.stats.deflated import _effective_number_from_eigenvalues

    rho = 1.0 / 1.09
    population = np.array([1.0 + 14.0 * rho] * 6 + [1.0 - rho] * 84)
    rng = np.random.default_rng(13)
    factors = rng.normal(0.0, 0.01, (4000, 6))
    trials = np.repeat(factors, 15, axis=1) + rng.normal(0.0, 0.003, (4000, 90))
    for method, rel in (("galwey", 0.02), ("nyholt", 0.01), ("li_ji", 0.20)):
        expected = _effective_number_from_eigenvalues(population, method)
        observed = quantskeptic.effective_number_of_trials(trials, method)
        assert observed == pytest.approx(expected, rel=rel), method
    # Li & Ji: 6 * f(13.84) + 84 * 0.083 ~ 18; Nyholt overstates the block structure.
    assert _effective_number_from_eigenvalues(population, "li_ji") == pytest.approx(
        6 * (1.0 + (1.0 + 14.0 * rho) % 1.0) + 84 * (1.0 - rho), rel=1e-12
    )
    assert _effective_number_from_eigenvalues(population, "nyholt") > 70.0


def test_li_ji_near_integer_eigenvalues() -> None:
    # Regression: 3.9999999999999996 (rounding of 4) counted ~2 instead of 1.
    from quantskeptic.stats.deflated import _effective_number_from_eigenvalues

    below = np.array([4.0 - 4e-16, 0.0, 0.0, 0.0])
    assert _effective_number_from_eigenvalues(below, "li_ji") == pytest.approx(1.0)
    # A genuine fractional part is kept.
    genuine = np.array([3.999, 0.001, 0.0, 0.0])
    assert _effective_number_from_eigenvalues(genuine, "li_ji") == pytest.approx(1.999 + 0.001)


def test_effective_trials_with_fewer_observations_than_trials() -> None:
    # T = 6 rows, M = 30 noise trials: rank <= T - 1 = 5, so Galwey <= 5 and Li & Ji <= 10.
    trials = np.random.default_rng(14).normal(size=(6, 30))
    assert quantskeptic.effective_number_of_trials(trials, "galwey") <= 5.0 + 1e-9
    assert quantskeptic.effective_number_of_trials(trials, "li_ji") <= 10.0 + 1e-9


def test_effective_trials_feeds_the_dsr() -> None:
    # Fewer effective trials -> lower SR_0 benchmark -> higher DSR for the same best trial.
    rng = np.random.default_rng(15)
    trials = np.repeat(rng.normal(0.0005, 0.01, (500, 4)), 25, axis=1)
    trials += rng.normal(0.0, 0.002, trials.shape)
    best = trials[:, np.argmax([sharpe_ratio(c) for c in trials.T])]
    variance = float(np.var([sharpe_ratio(c) for c in trials.T], ddof=1))
    n_eff = math.ceil(quantskeptic.effective_number_of_trials(trials))
    assert n_eff < 100
    assert deflated_sharpe_ratio(best, n_eff, variance) > deflated_sharpe_ratio(best, 100, variance)


@pytest.mark.parametrize(
    ("trials", "method", "match"),
    [
        (np.ones((10, 1)) * np.arange(10)[:, None], "li_ji", None),
        (np.column_stack([np.arange(10.0), np.full(10, 0.01)]), "li_ji", "zero volatility"),
        (np.full((10, 2), np.nan), "li_ji", "NaN"),
        (np.random.default_rng(0).normal(size=(10, 3)), "eigen", "method"),
        (np.ones(5), "li_ji", "2-D"),
    ],
)
def test_effective_trials_edge_cases(trials: np.ndarray, method: str, match: str | None) -> None:
    if match is None:  # a single trial is one independent trial
        assert quantskeptic.effective_number_of_trials(trials, method) == 1.0
        return
    with pytest.raises(ValueError, match=match):
        quantskeptic.effective_number_of_trials(trials, method)


# ---------------------------------------------------------------- ONC


def _block_trials(sizes: list[int], noise: float, seed: int, n_obs: int = 1000) -> np.ndarray:
    """Independent factors, one per block, copied ``size`` times plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(0.0, 0.01, (n_obs, len(sizes)))
    return np.repeat(factors, sizes, axis=1) + rng.normal(0.0, noise, (n_obs, sum(sizes)))


@pytest.mark.parametrize(
    ("sizes", "noise"),
    [
        ([5, 5], 0.001),
        ([4, 4, 4], 0.005),  # within-block correlation 0.8
        ([7, 7, 7, 7, 7], 0.008),  # 0.61
        ([2, 3, 6, 9], 0.005),  # unequal blocks
        ([4] * 8, 0.01),  # 8 blocks at correlation 0.5
    ],
)
def test_onc_recovers_the_number_of_blocks(sizes: list[int], noise: float) -> None:
    # Population: b independent blocks, so the number of independent trials is b. Checked
    # on 3 data/k-means seeds each; prototype runs on 35 block structures up to M = 100
    # (5 x 20, 10 x 10 at correlation 0.5) all recovered b.
    for seed in range(3):
        trials = _block_trials(sizes, noise, seed)
        n_eff = quantskeptic.effective_number_of_trials(trials, "onc", seed=seed)
        assert n_eff == float(len(sizes))


def test_onc_versus_galwey_on_the_factor_model() -> None:
    # Factor model of test_effective_trials_recovers_population_values_of_a_factor_model:
    # 6 blocks of 15 trials, within-block correlation 1 / 1.09. ONC finds the 6 blocks;
    # Galwey's eigenvalue rule also counts the 84 small noise eigenvalues (population
    # value 23.99) -- the two answer different questions.
    from quantskeptic.stats.deflated import _effective_number_from_eigenvalues

    rho = 1.0 / 1.09
    population = np.array([1.0 + 14.0 * rho] * 6 + [1.0 - rho] * 84)
    galwey_population = _effective_number_from_eigenvalues(population, "galwey")
    trials = _block_trials([15] * 6, 0.003, seed=13, n_obs=4000)
    assert quantskeptic.effective_number_of_trials(trials, "onc", seed=0) == 6.0
    galwey = quantskeptic.effective_number_of_trials(trials, "galwey")
    assert galwey == pytest.approx(galwey_population, rel=0.02)
    assert galwey > 20.0


def test_onc_is_reproducible_and_order_invariant_on_blocks() -> None:
    trials = _block_trials([3, 5, 4], 0.006, seed=21)
    first = quantskeptic.effective_number_of_trials(trials, "onc", seed=5)
    assert quantskeptic.effective_number_of_trials(trials, "onc", seed=5) == first
    gen = np.random.default_rng(5)
    assert quantskeptic.effective_number_of_trials(trials, "onc", seed=gen) == first
    perm = np.random.default_rng(1).permutation(12)
    shuffled = pd.DataFrame(trials[:, perm] * np.linspace(0.5, 3.0, 12))  # order and scale
    assert quantskeptic.effective_number_of_trials(shuffled, "onc", seed=9) == first == 3.0


def test_onc_edge_cases() -> None:
    base = _walsh(32, 1)[:, 0]
    identical = np.column_stack([0.002 + c * base for c in (0.01, 0.02, 0.5, 3.0)])
    # Perfectly correlated trials: k-means cannot split them, one cluster (like the
    # eigenvalue rules); the 1e-16 rounding of their correlations is not split either.
    assert quantskeptic.effective_number_of_trials(identical, "onc", seed=0) == 1.0
    # Uncorrelated trials: ONC cannot return M; any partition of noise is arbitrary.
    orthogonal = 0.001 + 0.01 * _walsh(32, 12)
    assert 2.0 <= quantskeptic.effective_number_of_trials(orthogonal, "onc", seed=0) <= 11.0
    assert quantskeptic.effective_number_of_trials(_walsh(32, 1), "onc") == 1.0
    with pytest.raises(ValueError, match="at least 3 trials"):
        quantskeptic.effective_number_of_trials(_walsh(32, 2), "onc")
    bad_seed: Any = "0"
    with pytest.raises(ValueError, match="seed"):
        quantskeptic.effective_number_of_trials(orthogonal, "onc", seed=bad_seed)
