from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import optimize, signal, stats

from quantskeptic import (
    annualize_sharpe,
    annualize_sharpe_lo,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)
from quantskeptic.data import ar1_returns, gaussian_returns
from quantskeptic.stats._hac import _hac_long_run_covariance
from quantskeptic.stats.sharpe import _eta, _psr_from_moments, _sharpe_moments

# ---------------------------------------------------------------- sharpe_ratio


def test_sharpe_ratio_known_value() -> None:
    # mean = 0.02, std(ddof=1) = 0.01
    assert sharpe_ratio([0.01, 0.02, 0.03]) == pytest.approx(2.0)


def test_sharpe_ratio_accepts_series_and_list() -> None:
    values = [0.01, -0.005, 0.02, 0.0]
    assert sharpe_ratio(pd.Series(values)) == pytest.approx(sharpe_ratio(values))


@pytest.mark.parametrize("scale", [0.1, 1.0, 37.0])
def test_sharpe_ratio_is_scale_invariant(scale: float) -> None:
    r = gaussian_returns(500, mean=0.001, vol=0.01, seed=3)
    assert sharpe_ratio(r * scale) == pytest.approx(sharpe_ratio(r))


def test_sharpe_ratio_sign_flips() -> None:
    r = gaussian_returns(500, mean=0.001, vol=0.01, seed=4)
    assert sharpe_ratio(-r) == pytest.approx(-sharpe_ratio(r))


@pytest.mark.parametrize(
    "bad",
    [[0.01], [], [0.01, np.nan, 0.02], [0.01, np.inf], [[0.01, 0.02], [0.0, 0.1]]],
)
def test_sharpe_ratio_rejects_invalid_input(bad: object) -> None:
    with pytest.raises(ValueError, match="returns"):
        sharpe_ratio(bad)  # type: ignore[arg-type]


def test_sharpe_ratio_rejects_zero_volatility() -> None:
    with pytest.raises(ValueError, match="zero volatility"):
        sharpe_ratio([0.01, 0.01, 0.01])


# Constants that are not exactly representable in binary floating point: np.std of the
# repeated value is a few eps * |c|, not 0. Lengths >= 3 so the PSR / MinTRL /
# standard-error paths reach the volatility check instead of the min_obs check.
NON_REPRESENTABLE_CONSTANTS = [
    [0.01] * 20,
    [0.1] * 7,
    [1.0 / 3.0] * 50,
    [-0.07] * 30,
    [1e-9 / 3.0] * 1000,
    [0.0] * 5,
]


@pytest.mark.parametrize("constant", NON_REPRESENTABLE_CONSTANTS)
def test_constant_series_have_floating_point_noise_volatility(constant: list[float]) -> None:
    # Guards the premise of the test below: without the tolerance most of these would
    # slip through an exact ``std == 0`` check.
    std = float(np.std(constant, ddof=1))
    assert std <= 1000.0 * np.finfo(np.float64).eps * abs(constant[0])


def test_premise_some_constants_have_nonzero_floating_point_std() -> None:
    assert float(np.std([0.01] * 20, ddof=1)) > 0.0


@pytest.mark.parametrize("constant", NON_REPRESENTABLE_CONSTANTS)
@pytest.mark.parametrize(
    "func",
    [
        sharpe_ratio,
        probabilistic_sharpe_ratio,
        sharpe_std_error,
        minimum_track_record_length,
        lambda r: annualize_sharpe_lo(r, 12, max_lag=1),
        lambda r: annualize_sharpe_lo(r, 252, max_lag=0),
    ],
    ids=["sharpe", "psr", "std_error", "mintrl", "lo", "lo_iid"],
)
def test_every_sharpe_function_rejects_non_representable_constants(
    func: Callable[[list[float]], float], constant: list[float]
) -> None:
    with pytest.raises(ValueError, match="zero volatility"):
        func(constant)


def test_constant_rejection_is_scale_invariant() -> None:
    for scale in [1e-12, 1e-3, 1.0, 1e6]:
        with pytest.raises(ValueError, match="zero volatility"):
            sharpe_ratio(np.full(100, 0.01) * scale)


@pytest.mark.parametrize("rel_vol", [1e-10, 1e-6, 1e-3])
def test_tiny_but_real_volatility_is_not_treated_as_zero(rel_vol: float) -> None:
    # Regular data far above the rounding-noise threshold is unaffected: SR equals the
    # direct mean / std computation exactly.
    r = 0.01 + 0.01 * rel_vol * gaussian_returns(500, mean=0.0, vol=1.0, seed=11)
    expected = float(np.mean(r)) / float(np.std(r, ddof=1))
    assert sharpe_ratio(r) == expected


# ---------------------------------------------------------------- annualize_sharpe


def test_annualize_sharpe_daily() -> None:
    assert annualize_sharpe(0.1, 252) == pytest.approx(0.1 * np.sqrt(252))


@pytest.mark.parametrize("periods", [0, -12])
def test_annualize_sharpe_rejects_non_positive_periods(periods: float) -> None:
    with pytest.raises(ValueError, match="periods_per_year"):
        annualize_sharpe(0.1, periods)


@pytest.mark.parametrize(
    ("sharpe", "periods", "match"),
    [(math.nan, 252, "sharpe_ratio"), (0.1, math.inf, "periods_per_year"), (True, 252, "bool")],
)
def test_annualize_sharpe_rejects_non_finite_inputs(
    sharpe: float, periods: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        annualize_sharpe(sharpe, periods)


@pytest.mark.parametrize("benchmark", [math.nan, math.inf, -math.inf])
def test_psr_and_mintrl_reject_non_finite_benchmark(benchmark: float) -> None:
    # A NaN benchmark used to return NaN, and -inf made MinTRL return 1 observation.
    r = np.random.default_rng(0).normal(0.001, 0.01, 500)
    with pytest.raises(ValueError, match="sr_benchmark"):
        probabilistic_sharpe_ratio(r, benchmark)
    with pytest.raises(ValueError, match="sr_benchmark"):
        minimum_track_record_length(r, benchmark)


# ---------------------------------------------------------------- annualize_sharpe_lo


def _ar1(n_obs: int, rho: float, mean: float, vol: float, seed: int) -> np.ndarray:
    """AR(1) returns with stationary mean ``mean`` and innovation std ``vol``."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, vol, n_obs)
    x = np.empty(n_obs)
    x[0] = eps[0] / np.sqrt(1 - rho**2)
    for t in range(1, n_obs):
        x[t] = rho * x[t - 1] + eps[t]
    return mean + x


@pytest.mark.parametrize("q", [1, 2, 12, 52, 252])
def test_eta_is_sqrt_q_without_autocorrelation(q: int) -> None:
    # Lo (2002): with all rho_k = 0, eta(q) = q / sqrt(q) = sqrt(q).
    assert _eta(q, np.zeros(q - 1)) == pytest.approx(np.sqrt(q), rel=1e-14)


@pytest.mark.parametrize(("q", "rho"), [(12, 0.5), (12, -0.3), (52, 0.1), (252, 0.05)])
def test_eta_matches_ar1_closed_form(q: int, rho: float) -> None:
    # For AR(1), rho_k = rho^k and the geometric sums give (Lo 2002, AR(1) case):
    # eta(q) = sqrt(q) * [1 + 2 rho / (1 - rho) * (1 - (1 - rho^q) / (q (1 - rho)))]^(-1/2).
    closed = np.sqrt(q) / np.sqrt(1 + 2 * rho / (1 - rho) * (1 - (1 - rho**q) / (q * (1 - rho))))
    assert _eta(q, rho ** np.arange(1, q)) == pytest.approx(closed, rel=1e-12)


def test_eta_rejects_too_many_lags_and_impossible_autocorrelations() -> None:
    with pytest.raises(ValueError, match="at most"):
        _eta(4, [0.1, 0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="Non-positive variance"):
        _eta(12, [-0.9])  # 12 + 2 * 11 * (-0.9) < 0: not a valid autocorrelation sequence


def test_lo_max_lag_zero_is_the_iid_rule() -> None:
    r = gaussian_returns(500, mean=0.001, vol=0.01, seed=31)
    assert annualize_sharpe_lo(r, 252, max_lag=0) == annualize_sharpe(sharpe_ratio(r), 252)
    assert annualize_sharpe_lo(r, 1) == sharpe_ratio(r)


def test_lo_on_white_noise_is_close_to_sqrt_q() -> None:
    # IID returns: sample rho_k ~ N(0, 1/T), T = 100 000 -> std of 2 * sum (q - k) rho_k / q
    # is ~0.02, i.e. ~1 % on eta(12); the 4 % tolerance is ~4 sigma.
    r = gaussian_returns(100_000, mean=0.001, vol=0.01, seed=32)
    iid = annualize_sharpe(sharpe_ratio(r), 12)
    assert annualize_sharpe_lo(r, 12) == pytest.approx(iid, rel=0.04)


def test_lo_matches_sharpe_of_aggregated_ar1_returns() -> None:
    # Independent Monte Carlo check: the Sharpe ratio of non-overlapping 12-period sums of a
    # long AR(1) series (rho = 0.4, per-period SR = 0.2) is the target eta(12) * SR ~ 0.46,
    # far from the IID value sqrt(12) * 0.2 ~ 0.69. 20 000 aggregated observations give a
    # std error ~0.008 (~1.7 %); tolerance 6 % (~3.5 sigma, includes estimation noise of rho).
    q, rho = 12, 0.4
    r = _ar1(12 * 20_000, rho, mean=0.2 * 0.01 / np.sqrt(1 - rho**2), vol=0.01, seed=33)
    aggregated = r.reshape(-1, q).sum(axis=1)
    target = sharpe_ratio(aggregated)
    lo = annualize_sharpe_lo(r, q)
    assert lo == pytest.approx(target, rel=0.06)
    assert annualize_sharpe(sharpe_ratio(r), q) > 1.3 * lo


@pytest.mark.parametrize(("rho", "smaller"), [(0.3, True), (-0.3, False)])
def test_lo_direction_of_the_adjustment(rho: float, smaller: bool) -> None:
    # Positive autocorrelation shrinks the annualized SR, negative autocorrelation inflates it.
    r = _ar1(5_000, rho, mean=0.002, vol=0.01, seed=34)
    iid = annualize_sharpe(sharpe_ratio(r), 12)
    assert (annualize_sharpe_lo(r, 12) < iid) is smaller


def test_lo_truncation_uses_only_the_first_lags() -> None:
    r = _ar1(3_000, 0.3, mean=0.002, vol=0.01, seed=35)
    centered = r - r.mean()
    rho1 = np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered)
    expected = 12 / np.sqrt(12 + 2 * 11 * rho1) * sharpe_ratio(r)
    assert annualize_sharpe_lo(r, 12, max_lag=1) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("periods", [0, -12, 12.5, 12.0, True])
def test_lo_rejects_invalid_periods(periods: object) -> None:
    with pytest.raises(ValueError, match="periods_per_year"):
        annualize_sharpe_lo([0.01, 0.02, -0.01], periods)


@pytest.mark.parametrize("max_lag", [-1, 12, 2.0])
def test_lo_rejects_invalid_max_lag(max_lag: object) -> None:
    r = gaussian_returns(100, mean=0.001, vol=0.01, seed=36)
    with pytest.raises(ValueError, match="max_lag"):
        annualize_sharpe_lo(r, 12, max_lag=max_lag)


def test_lo_rejects_too_short_samples_and_bad_returns() -> None:
    with pytest.raises(ValueError, match="max_lag"):
        annualize_sharpe_lo([0.01, 0.02, -0.01], 12)  # default max_lag = 11 >= T
    with pytest.raises(ValueError, match="zero volatility"):
        annualize_sharpe_lo([0.25] * 20, 12)  # exactly representable
    with pytest.raises(ValueError, match="returns"):
        annualize_sharpe_lo([0.01, np.nan, 0.0], 2)


# ---------------------------------------------------------------- sharpe_std_error


def test_sharpe_std_error_matches_closed_form_from_sample_moments() -> None:
    # Bailey & López de Prado (2012), denominator of Eq. (9), by hand from sample moments.
    rng = np.random.default_rng(12)
    r = rng.exponential(0.01, 400) - 0.008  # strongly skewed sample
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r, bias=False)
    g4 = stats.kurtosis(r, fisher=False, bias=False)
    expected = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (len(r) - 1))
    assert sharpe_std_error(r) == pytest.approx(expected, rel=1e-12)


def test_sharpe_std_error_gaussian_closed_form() -> None:
    # Lo (2002) IID-normal result sqrt((1 + SR^2/2) / (T - 1)): on a long Gaussian sample
    # g3 ~ 0 and g4 ~ 3 (std errors ~0.01 and ~0.02), so the two agree to well under 1 %.
    r = gaussian_returns(50_000, mean=0.002, vol=0.01, seed=13)
    sr = sharpe_ratio(r)
    assert sharpe_std_error(r) == pytest.approx(np.sqrt((1 + sr**2 / 2) / (len(r) - 1)), rel=0.01)


def test_sharpe_std_error_monte_carlo_gaussian() -> None:
    # Independent check: the empirical std of SR-hat over 2 000 Gaussian samples matches the
    # mean estimated standard error. The relative std error of a sample std from 2 000 draws
    # is ~1/sqrt(4000) ~ 1.6 %, so the 10 % tolerance is > 6 sigma.
    rng = np.random.default_rng(2027)
    samples = rng.normal(0.1, 1.0, size=(2_000, 250))
    sr = samples.mean(axis=1) / samples.std(axis=1, ddof=1)
    se = np.array([sharpe_std_error(row) for row in samples])
    assert se.mean() == pytest.approx(sr.std(ddof=1), rel=0.10)


def test_sharpe_std_error_monte_carlo_non_normal() -> None:
    # Shifted exponential returns: skewness 2, non-excess kurtosis 9, true SR = 0.1.
    # The non-normal formula (~0.0287) must track the empirical std of SR-hat (~0.0294, MC
    # error ~1.6 %) within 5 %, and do better than the Gaussian formula (~0.0317, ~8 % off).
    rng = np.random.default_rng(1)
    samples = rng.exponential(1.0, size=(2_000, 1_000)) - 0.9
    sr = samples.mean(axis=1) / samples.std(axis=1, ddof=1)
    empirical = sr.std(ddof=1)
    se = np.array([sharpe_std_error(row) for row in samples]).mean()
    gaussian_se = np.sqrt((1 + 0.1**2 / 2) / 999)
    assert se == pytest.approx(empirical, rel=0.05)
    assert abs(se - empirical) < abs(gaussian_se - empirical)


def test_sharpe_std_error_decreases_with_sample_length() -> None:
    short = gaussian_returns(100, mean=0.001, vol=0.01, seed=14)
    long = np.tile(short, 4)  # same moments up to the bias corrections, 4x the length
    assert sharpe_std_error(long) < sharpe_std_error(short)


@pytest.mark.parametrize("scale", [0.01, 1.0, 50.0])
def test_sharpe_std_error_is_scale_invariant(scale: float) -> None:
    r = gaussian_returns(300, mean=0.001, vol=0.01, seed=15)
    assert sharpe_std_error(r * scale) == pytest.approx(sharpe_std_error(r))


def test_sharpe_std_error_requires_three_observations() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        sharpe_std_error([0.01, 0.02])


@pytest.mark.parametrize("bad", [[0.01, np.nan, 0.02], [0.01, 0.01, 0.01]])
def test_sharpe_std_error_rejects_invalid_input(bad: list[float]) -> None:
    with pytest.raises(ValueError, match="returns"):
        sharpe_std_error(bad)


def test_sharpe_std_error_rejects_degenerate_variance_term() -> None:
    # Same degenerate sample as the PSR test below: the variance term is ~ -1.91.
    with pytest.raises(ValueError, match="variance term"):
        sharpe_std_error([3.985, 9.138, 4.515])


# ---------------------------------------------------------------- sharpe_std_error, HAC


def _gaussian_ar1(rng: np.random.Generator, reps: int, n_obs: int, phi: float, sr: float) -> Any:
    """``reps`` stationary Gaussian AR(1) series with unit variance and mean ``sr``."""
    burn = 200  # phi^200 < 1e-44 for |phi| <= 0.6: the start value is forgotten
    e = rng.standard_normal((reps, n_obs + burn)) * math.sqrt(1.0 - phi**2)
    return sr + signal.lfilter([1.0], [1.0, -phi], e, axis=1)[:, burn:]


def _ar1_sharpe_variance(phi: float, sr: float) -> float:
    """Asymptotic ``T * Var(SR-hat)`` for Gaussian AR(1) returns (derived independently).

    Delta method on ``(mu, sigma^2)``: ``T Var(mu-hat) -> sigma^2 (1 + phi) / (1 - phi)``,
    ``T Var(sigma^2-hat) -> 2 sigma^4 sum_k phi^(2|k|) = 2 sigma^4 (1 + phi^2) / (1 - phi^2)``
    (Isserlis), and their covariance is 0 (odd Gaussian moments), so with gradient
    ``(1 / sigma, -SR / (2 sigma^2))``: ``(1 + phi)/(1 - phi) + SR^2 (1 + phi^2) /
    (2 (1 - phi^2))``. At phi = 0 this is Lo's IID ``1 + SR^2 / 2``.
    """
    return (1.0 + phi) / (1.0 - phi) + sr**2 * (1.0 + phi**2) / (2.0 * (1.0 - phi**2))


def test_ar1_sharpe_variance_closed_form_matches_monte_carlo() -> None:
    # Validates the closed form used below without the library's estimator: the std of
    # SR-hat over 4 000 series has relative MC error ~ 1 / sqrt(8000) ~ 1.1 %; the O(1/T)
    # finite-sample terms are < 1 % at T = 1000; 4 % tolerance.
    rng = np.random.default_rng(31)
    for phi in (-0.3, 0.6):
        x = _gaussian_ar1(rng, 4_000, 1_000, phi, 0.5)
        sr = x.mean(axis=1) / x.std(axis=1, ddof=1)
        expected = math.sqrt(_ar1_sharpe_variance(phi, 0.5) / 1_000)
        assert sr.std(ddof=1) == pytest.approx(expected, rel=0.04)


@pytest.mark.parametrize("phi", [-0.3, 0.3, 0.6])
def test_sharpe_std_error_hac_matches_ar1_closed_form(phi: float) -> None:
    # Mean HAC standard error over 300 Gaussian AR(1) series (T = 1000, SR = 0.5) vs the
    # closed form. Over 10 seeds the largest relative error was 0.54 %; 1.2 % tolerance.
    # Dropping the (1 + phi^2) / (1 - phi^2) factor of the SR^2 term moves the target by
    # 1.7-1.8 % at phi = -0.3 and 0.6, and the IID formula is off by 25-40 %.
    x = _gaussian_ar1(np.random.default_rng(7), 300, 1_000, phi, 0.5)
    se = np.array([sharpe_std_error(row, method="hac") for row in x])
    expected = math.sqrt(_ar1_sharpe_variance(phi, 0.5) / 1_000)
    assert se.mean() == pytest.approx(expected, rel=0.012)


def test_sharpe_std_error_hac_agrees_with_mertens_population_value_on_iid_skewed_returns() -> None:
    # IID shifted exponential returns: skewness 2, non-excess kurtosis 9, SR = 0.3, so the
    # Mertens variance is 1 - 2 * 0.3 + 8 / 4 * 0.09 = 0.58 (population moments). Over 10
    # seeds the mean HAC standard error (300 series, T = 1000) was within 0.7 %; 1.5 %
    # tolerance. The Gaussian formula 1 + SR^2 / 2 would be 34 % off.
    rng = np.random.default_rng(8)
    x = rng.exponential(1.0, (300, 1_000)) - 1.0 + 0.3
    se = np.array([sharpe_std_error(row, method="hac") for row in x])
    assert se.mean() == pytest.approx(math.sqrt(0.58 / 1_000), rel=0.015)


def test_sharpe_std_error_hac_confidence_interval_coverage_under_autocorrelation() -> None:
    # Calibration: 95 % intervals SR-hat +- 1.96 se around the true SR = 0.1 for 400 AR(1)
    # series with phi = 0.5 (T = 500). The binomial std of a coverage near 0.95 is ~ 1.1 %;
    # HAC must be within 3.5 % of 0.95. The IID formula underestimates the std by a factor
    # sqrt(3), so its coverage is ~ P(|Z| < 1.96 / sqrt(3)) = 0.74; it must stay < 0.82.
    x = _gaussian_ar1(np.random.default_rng(9), 400, 500, 0.5, 0.1)
    sr = x.mean(axis=1) / x.std(axis=1, ddof=1)
    hac = np.array([sharpe_std_error(row, method="hac") for row in x])
    iid = np.array([sharpe_std_error(row) for row in x])
    assert np.mean(np.abs(sr - 0.1) < 1.96 * hac) == pytest.approx(0.95, abs=0.035)
    assert np.mean(np.abs(sr - 0.1) < 1.96 * iid) < 0.82


def test_sharpe_std_error_hac_conventions_on_a_short_series() -> None:
    # Pins the documented conventions that Monte Carlo cannot resolve (O(1/T) effects): 1/T
    # moments, gradient (gamma / sigma^3, -mu / (2 sigma^3)) on standardized columns, the
    # factor T / (T - 2) and the final division by T. Psi comes from the HAC helper, which
    # is validated against a VAR(1) closed form in tests/stats/test_hac.py.
    r = np.array([0.03, -0.01, 0.02, 0.05, -0.04, 0.01, 0.00, 0.06, -0.02, 0.03, 0.01, -0.01])
    n = r.size
    mu, gamma = r.mean(), np.mean(r**2)
    sigma3 = (gamma - mu**2) ** 1.5
    y = np.column_stack([r - mu, r**2 - gamma])
    d = np.sqrt(np.mean(y**2, axis=0))
    psi, _ = _hac_long_run_covariance(y / d)
    g = np.array([gamma / sigma3, -mu / (2 * sigma3)]) * d
    expected = math.sqrt(g @ psi @ g * n / (n - 2) / n)
    assert sharpe_std_error(r, method="hac") == pytest.approx(expected, rel=1e-12)


def test_sharpe_std_error_hac_is_invariant_to_scale_and_sign() -> None:
    r = _gaussian_ar1(np.random.default_rng(10), 1, 400, 0.4, 0.2)[0]
    se = sharpe_std_error(r, method="hac")
    # Powers of two are exact through the internal normalization: bit-identical.
    for scale in (2.0**-600, 2.0**-30, 2.0**200):
        assert sharpe_std_error(r * scale, method="hac") == se
    assert sharpe_std_error(r * 3.7, method="hac") == pytest.approx(se, rel=1e-10)
    # SR -> -SR flips the gradient's gamma term and the cross covariance together.
    assert sharpe_std_error(-r, method="hac") == pytest.approx(se, rel=1e-10)
    as_series = pd.Series(r, index=pd.date_range("2020-01-01", periods=r.size))
    assert sharpe_std_error(as_series, method="hac") == se


def test_sharpe_std_error_hac_edge_cases() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        sharpe_std_error([0.01, 0.02, 0.03], method="hac")
    assert math.isfinite(sharpe_std_error([0.01, 0.03, -0.02, 0.05], method="hac"))
    with pytest.raises(ValueError, match="returns"):
        sharpe_std_error([0.01, 0.01, 0.01, 0.01], method="hac")
    with pytest.raises(ValueError, match="returns"):
        sharpe_std_error([0.01, np.nan, 0.02, 0.03], method="hac")
    with pytest.raises(ValueError, match="overflow"):
        sharpe_std_error([1e308, -1e308, 1e308, -1e308], method="hac")
    with pytest.raises(ValueError, match="method must be one of"):
        sharpe_std_error([0.01, 0.02, 0.03], method="newey_west")
    # Constant |r| (random signs): the squared-return column is identically zero, so only
    # the mean column matters; it is white noise, giving ~ the IID value 1 / sqrt(T).
    signs = np.random.default_rng(11).choice([-1.0, 1.0], 2_000)
    se = sharpe_std_error(0.01 * signs, method="hac")
    assert se == pytest.approx(1.0 / math.sqrt(2_000), rel=0.15)
    # Very short series stay finite and positive (no variance-term failure as in Mertens).
    assert sharpe_std_error([3.985, 9.138, 4.515, 5.0], method="hac") > 0.0


def test_sharpe_std_error_hac_refuses_a_non_positive_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unreachable except through rounding (the QS estimate is PSD); simulate a singular
    # long-run covariance to check that no zero or NaN standard error is returned.
    monkeypatch.setattr(
        "quantskeptic.stats.sharpe._hac_long_run_covariance",
        lambda y: (np.zeros((2, 2)), 0.0),
    )
    with pytest.raises(ValueError, match="HAC variance"):
        sharpe_std_error([0.01, 0.03, -0.02, 0.05], method="hac")


def test_psr_equals_normal_cdf_of_standardized_sharpe() -> None:
    # PSR(SR*) = Phi((SR - SR*) / sigma(SR)): the refactor must keep this identity.
    r = gaussian_returns(500, mean=0.0008, vol=0.01, seed=16)
    z = (sharpe_ratio(r) - 0.02) / sharpe_std_error(r)
    assert probabilistic_sharpe_ratio(r, 0.02) == pytest.approx(stats.norm.cdf(z), rel=1e-12)


# ---------------------------------------------------------------- probabilistic_sharpe_ratio


def test_psr_matches_closed_form() -> None:
    # Bailey & López de Prado (2012), Eq. (9), computed by hand from sample moments.
    r = gaussian_returns(750, mean=0.0005, vol=0.01, seed=11)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r, bias=False)
    g4 = stats.kurtosis(r, fisher=False, bias=False)
    expected = stats.norm.cdf(
        (sr - 0.01) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    )
    assert probabilistic_sharpe_ratio(r, sr_benchmark=0.01) == pytest.approx(expected)


def test_psr_is_half_when_benchmark_equals_estimate() -> None:
    r = gaussian_returns(300, mean=0.001, vol=0.01, seed=5)
    assert probabilistic_sharpe_ratio(r, sr_benchmark=sharpe_ratio(r)) == pytest.approx(0.5)


def test_psr_decreases_with_benchmark() -> None:
    r = gaussian_returns(300, mean=0.001, vol=0.01, seed=6)
    values = [probabilistic_sharpe_ratio(r, b) for b in (-0.1, 0.0, 0.05, 0.1)]
    assert all(a > b for a, b in itertools.pairwise(values))


def test_psr_increases_with_track_record_length() -> None:
    # Same Sharpe, longer sample => more confidence that SR > 0.
    short = gaussian_returns(100, mean=0.003, vol=0.01, seed=7)
    assert sharpe_ratio(short) > 0
    long = np.tile(short, 10)
    assert probabilistic_sharpe_ratio(long) > probabilistic_sharpe_ratio(short)


def test_psr_is_calibrated_under_the_null() -> None:
    # Under H0 (true SR = 0, Gaussian), PSR(0) is ~Uniform(0, 1): P(PSR > 0.95) ~ 5 %.
    # 2 000 trials -> binomial std ~ 0.5 %, tolerance of 2 % is ~4 sigma.
    rng = np.random.default_rng(2026)
    psr = np.array([probabilistic_sharpe_ratio(rng.normal(0.0, 0.01, 250)) for _ in range(2_000)])
    assert np.mean(psr > 0.95) == pytest.approx(0.05, abs=0.02)


def test_psr_hac_matches_the_ar1_closed_form() -> None:
    # Independent of the estimator: z = SR^ / sqrt(V / T) with the population variance
    # V = (1 + phi) / (1 - phi) + SR^2 (1 + phi^2) / (2 (1 - phi^2)) of a Gaussian AR(1)
    # (METHODS §3). The sample mean is shifted so that z ~ 1. At T = 100 000 the HAC standard
    # error is within ~2 % of its limit, i.e. ~0.02 on z and ~0.005 on Phi(z); the IID PSR is
    # Phi(sqrt(3)) ~ 0.96 against 0.84.
    n, phi = 100_000, 0.5
    r = ar1_returns(n, rho=phi, vol=1.0, seed=41)
    r = r - r.mean() + math.sqrt(3.0 / n)
    sr = float(r.mean() / r.std(ddof=1))
    variance = (1 + phi) / (1 - phi) + sr**2 * (1 + phi**2) / (2 * (1 - phi**2))
    expected = float(stats.norm.cdf(sr * math.sqrt(n / variance)))
    assert probabilistic_sharpe_ratio(r, method="hac") == pytest.approx(expected, abs=0.01)
    assert probabilistic_sharpe_ratio(r) - expected > 0.05


def test_psr_hac_is_the_normal_cdf_of_the_hac_z_score() -> None:
    r = ar1_returns(300, rho=0.2, mean=0.001, vol=0.01, seed=42)
    z = (sharpe_ratio(r) - 0.02) / sharpe_std_error(r, method="hac")
    got = probabilistic_sharpe_ratio(r, 0.02, method="hac")
    assert got == pytest.approx(float(stats.norm.cdf(z)), rel=1e-12)
    assert probabilistic_sharpe_ratio(r, 0.02, method="mertens") == probabilistic_sharpe_ratio(
        r, 0.02
    )


def test_psr_hac_properties_and_edge_cases() -> None:
    r = ar1_returns(200, rho=0.2, mean=0.001, vol=0.01, seed=43)
    base = probabilistic_sharpe_ratio(r, method="hac")
    assert probabilistic_sharpe_ratio(r * 2.0**-300, method="hac") == base  # scale-invariant
    # SR and -SR against 0: the probabilities are complementary.
    assert probabilistic_sharpe_ratio(-r, method="hac") == pytest.approx(1.0 - base, rel=1e-9)
    assert probabilistic_sharpe_ratio(r, sharpe_ratio(r), method="hac") == 0.5
    assert probabilistic_sharpe_ratio(r, 1e308, method="hac") == 0.0
    assert probabilistic_sharpe_ratio(r, -1e308, method="hac") == 1.0
    with pytest.raises(ValueError, match="at least 4"):
        probabilistic_sharpe_ratio([0.01, 0.02, 0.04], method="hac")
    with pytest.raises(ValueError, match="volatility"):
        probabilistic_sharpe_ratio([0.01] * 10, method="hac")
    bad_method: Any = "newey_west"
    with pytest.raises(ValueError, match="method must be one of"):
        probabilistic_sharpe_ratio(r, method=bad_method)


@pytest.mark.parametrize(("rho", "seed"), [(0.0, 44), (0.2, 45)])
def test_psr_hac_size_under_the_null(rho: float, seed: int) -> None:
    # True SR = 0, T = 250: 20 000 replications gave a HAC size of 5.1 % both for IID and
    # rho = 0.2, and an IID-formula size of 9.0 % for rho = 0.2 (theory 9.0 %). With 2 000
    # replications the binomial SE is 0.5 % at 5 %; 1.5 % tolerance is ~3 SE.
    rng = np.random.default_rng(seed)
    paths = ar1_returns(2_000 * 250, rho=rho, vol=0.01, seed=rng).reshape(2_000, 250)
    hac = np.mean([probabilistic_sharpe_ratio(r, method="hac") > 0.95 for r in paths])
    default = np.mean([probabilistic_sharpe_ratio(r) > 0.95 for r in paths])
    assert hac == pytest.approx(0.051, abs=0.015)
    if rho > 0.0:
        assert default > 0.07
        assert abs(hac - 0.05) < abs(default - 0.05) / 2


def test_psr_requires_three_observations() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        probabilistic_sharpe_ratio([0.01, 0.02])


def test_psr_rejects_degenerate_variance_term() -> None:
    # Tiny, skewed sample with a huge Sharpe ratio: with bias-corrected moment estimators
    # the term 1 - g3*SR + (g4 - 1)/4*SR^2 can become negative (here ~ -1.91).
    r = np.array([3.985, 9.138, 4.515])
    with pytest.raises(ValueError, match="variance term"):
        probabilistic_sharpe_ratio(r)


def test_moments_are_the_bias_corrected_estimators() -> None:
    # Bias-corrected: g3 = G1 = g1 sqrt(T (T - 1)) / (T - 2) and the adjusted Pearson kurtosis
    # G2 + 3, G2 = ((T + 1) g2 + 6) (T - 1) / ((T - 2) (T - 3)), from plug-in moments
    # computed by hand (Joanes & Gill 1998, estimators G1 and G2).
    r = np.random.default_rng(41).exponential(1.0, 12) - 0.8
    t = r.size
    d = r - r.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    g1, g2 = m3 / m2**1.5, m4 / m2**2 - 3
    sr, skew, kurt = _sharpe_moments(r)
    assert sr == pytest.approx(r.mean() / r.std(ddof=1), rel=1e-12)
    assert skew == pytest.approx(g1 * math.sqrt(t * (t - 1)) / (t - 2), rel=1e-12)
    assert kurt == pytest.approx(((t + 1) * g2 + 6) * (t - 1) / ((t - 2) * (t - 3)) + 3, rel=1e-12)


def test_variance_term_fails_only_below_the_pearson_bound() -> None:
    # 1 - g3 SR + (g4 - 1)/4 SR^2 = (1 - g3 SR/2)^2 + (g4 - 1 - g3^2)/4 SR^2, so the
    # error can only fire when the corrected kurtosis is below 1 + g3^2, which plug-in
    # moments never are. At T = 4 and SR = 0.5 it happens in about 4 % of Gaussian samples.
    rng = np.random.default_rng(42)
    n_raised = 0
    for _ in range(1_000):
        r = rng.normal(0.5, 1.0, 4)
        sr, skew, kurt = _sharpe_moments(r)
        term = 1 - skew * sr + (kurt - 1) / 4 * sr**2
        assert term == pytest.approx(
            (1 - skew * sr / 2) ** 2 + (kurt - 1 - skew**2) / 4 * sr**2, abs=1e-9
        )
        plug_in_kurt = stats.kurtosis(r, fisher=False, bias=True)
        assert plug_in_kurt >= 1 + stats.skew(r, bias=True) ** 2 - 1e-12
        if term <= 0:
            assert kurt < 1 + skew**2
            with pytest.raises(ValueError, match=r"1 \+ skewness\^2"):
                sharpe_std_error(r)
            n_raised += 1
        else:
            assert sharpe_std_error(r) == pytest.approx(math.sqrt(term / 3), rel=1e-12)
    assert n_raised > 0


# ---------------------------------------------------------------- minimum_track_record_length


def test_mintrl_matches_closed_form_from_sample_moments() -> None:
    # Bailey & López de Prado (2012): 1 + (1 - g3*SR + (g4-1)/4*SR^2) * (z_a / (SR - SR*))^2.
    r = gaussian_returns(500, mean=0.001, vol=0.01, seed=21)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r, bias=False)
    g4 = stats.kurtosis(r, fisher=False, bias=False)
    z = stats.norm.ppf(0.99)
    expected = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (z / (sr - 0.01)) ** 2
    got = minimum_track_record_length(r, sr_benchmark=0.01, alpha=0.01)
    assert got == pytest.approx(expected, rel=1e-12)


def test_mintrl_gaussian_hand_computed_value() -> None:
    # Hand computation for SR = 0.1, g3 = 0, g4 = 3, SR* = 0, alpha = 5 %:
    # 1 + (1 + 0.01/2) * (1.6448536269514722 / 0.1)^2 = 272.9071...
    expected = 1 + 1.005 * (1.6448536269514722 / 0.1) ** 2
    assert expected == pytest.approx(272.9071, abs=1e-4)
    # The PSR evaluated at that length with those moments is exactly 95 %.
    assert _psr_from_moments(0.1, 0.0, expected, 0.0, 3.0) == pytest.approx(0.95, abs=1e-12)


@pytest.mark.parametrize(("sr_benchmark", "alpha"), [(0.0, 0.05), (0.02, 0.01), (-0.03, 0.2)])
def test_psr_at_mintrl_equals_one_minus_alpha(sr_benchmark: float, alpha: float) -> None:
    # PSR computed at T = MinTRL (same moments) equals 1 - alpha.
    r = np.random.default_rng(22).exponential(0.01, 400) - 0.0085  # skewed, SR ~ 0.15
    sr, skew, kurt = _sharpe_moments(r)
    mintrl = minimum_track_record_length(r, sr_benchmark=sr_benchmark, alpha=alpha)
    psr = _psr_from_moments(sr, sr_benchmark, mintrl, skew, kurt)
    assert psr == pytest.approx(1 - alpha, abs=1e-9)


def test_mintrl_agrees_with_numerical_root_of_psr() -> None:
    # Independent of the algebraic inversion: solve PSR(T) = 1 - alpha with brentq.
    r = gaussian_returns(300, mean=0.0015, vol=0.01, seed=23)
    sr, skew, kurt = _sharpe_moments(r)
    root = optimize.brentq(lambda t: _psr_from_moments(sr, 0.0, t, skew, kurt) - 0.95, 1.0, 1e7)
    assert minimum_track_record_length(r) == pytest.approx(root, rel=1e-9)


def _standardized_gamma(
    rng: np.random.Generator, size: int | tuple[int, int], shape: float, sign: float
) -> npt.NDArray[np.float64]:
    # sign * (G - k) / sqrt(k) with G ~ Gamma(k, 1): mean 0, variance 1, skewness
    # sign * 2 / sqrt(k), non-excess kurtosis 3 + 6 / k (textbook Gamma moments).
    return sign * (rng.gamma(shape, 1.0, size=size) - shape) / math.sqrt(shape)


@pytest.mark.parametrize(
    ("shape", "sign", "sr", "sr_benchmark", "alpha"),
    [
        (4.0, -1.0, 0.10, 0.00, 0.05),  # skew -1, kurt 4.5: MinTRL ~ 301
        (2.0, 1.0, 0.15, 0.05, 0.10),  # skew +sqrt(2), kurt 6: MinTRL ~ 135
    ],
)
def test_mintrl_monte_carlo_with_known_population_moments(
    shape: float, sign: float, sr: float, sr_benchmark: float, alpha: float
) -> None:
    # An independent check of MinTRL that never goes through the PSR.
    # Population MinTRL from the known moments (Bailey & López de Prado 2012):
    g3 = sign * 2.0 / math.sqrt(shape)
    g4 = 3.0 + 6.0 / shape
    variance_term = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    z_alpha = stats.norm.ppf(1.0 - alpha)
    population_mintrl = 1.0 + variance_term * (z_alpha / (sr - sr_benchmark)) ** 2
    n_obs = math.ceil(population_mintrl)
    rng = np.random.default_rng(4904)

    # (1) The library estimate on one long sample converges to the population value.
    # Relative std error of the estimate ~ 2 * SE(SR) / (SR - SR*) <= 1 % with 4e6 draws,
    # so 4 % is a 4-sigma tolerance.
    long_sample = sr + _standardized_gamma(rng, 4_000_000, shape, sign)
    estimate = minimum_track_record_length(long_sample, sr_benchmark, alpha)
    assert estimate == pytest.approx(population_mintrl, rel=0.04)

    # (2) Simulate 20 000 track records of length T = ceil(MinTRL).
    n_rep = 20_000
    samples = sr + _standardized_gamma(rng, (n_rep, n_obs), shape, sign)
    sr_hat = samples.mean(axis=1) / samples.std(axis=1, ddof=1)

    # SR* lies z_alpha standard errors below SR: the empirical std of SR-hat matches the
    # moment-based SE sqrt(variance term / (T - 1)). The std of a std from 20 000 draws has
    # ~0.5-0.7 % relative error, and the T = 136 case carries ~+1.5 % of finite-sample
    # excess (measured over 5 seeds: +0.9 to +2.1 %), so 3 %. The Gaussian SE (g3 = 0,
    # g4 = 3) is 4.8 % / 11.3 % off in these two cases and fails this check.
    expected_se = math.sqrt(variance_term / (n_obs - 1))
    assert sr_hat.std(ddof=1) == pytest.approx(expected_se, rel=0.03)

    # The share of track records with SR-hat <= SR* is ~ alpha. Target: the normal tail at
    # the integer T (differs from alpha by < 0.001). MC std error <= 0.21 pp, but the normal
    # approximation of SR-hat also has an O(1/sqrt(T)) skewness error: measured over 5 seeds
    # 4.2-4.4 % (target 5 %) and 10.8-11.4 % (target 9.9 %), shrinking with T (4.6 % at
    # T = 1 140, 4.9 % at T = 4 441 in the skew -1 case). Tolerance 0.25 * alpha covers it.
    target = stats.norm.cdf(-(sr - sr_benchmark) * math.sqrt((n_obs - 1) / variance_term))
    assert abs(target - alpha) < 1e-3
    share = float(np.mean(sr_hat <= sr_benchmark))
    assert share == pytest.approx(target, abs=0.25 * alpha)


@pytest.mark.parametrize("sr_benchmark", [-0.2, 0.0, 0.03])
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.4])
def test_mintrl_hac_agrees_with_psr_hac(sr_benchmark: float, alpha: float) -> None:
    # Definition (METHODS §5): MinTRL <= T iff PSR_HAC >= 1 - alpha, and the PSR z-score at
    # n observations is the one at T times sqrt(n / T), which equals z_alpha at n = MinTRL.
    for seed in range(8):
        n = 250
        r = ar1_returns(n, rho=0.3, mean=0.001, vol=0.01, seed=seed)
        mintrl = minimum_track_record_length(r, sr_benchmark, alpha, method="hac")
        psr = probabilistic_sharpe_ratio(r, sr_benchmark, method="hac")
        assert (mintrl <= n) == (psr >= 1.0 - alpha)
        if math.isfinite(mintrl) and mintrl > 1.0:
            z = (sharpe_ratio(r) - sr_benchmark) / sharpe_std_error(r, method="hac")
            z_at_mintrl = z * math.sqrt(mintrl / n)
            assert float(stats.norm.sf(z_at_mintrl)) == pytest.approx(alpha, rel=1e-9)


def test_mintrl_hac_monte_carlo_under_autocorrelation() -> None:
    # Independent of the PSR and of the HAC estimator in part (2). Gaussian AR(1), phi = 0.3,
    # SR = 0.1: V = (1 + phi) / (1 - phi) + SR^2 (1 + phi^2) / (2 (1 - phi^2)) = 1.863 (§3), so
    # MinTRL = V (1.645 / 0.1)^2 = 504 against 272 for the IID formula.
    phi, sr, alpha = 0.3, 0.1, 0.05
    variance = (1 + phi) / (1 - phi) + sr**2 * (1 + phi**2) / (2 * (1 - phi**2))
    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    population = variance * (z_alpha / sr) ** 2
    assert population == pytest.approx(504.1, abs=0.1)

    # (1) The estimate on one long sample converges to it. The sample mean is shifted so
    # that SR^ = SR exactly; what is left is the error of the HAC variance, ~2 % at 100 000.
    long_sample = ar1_returns(100_000, rho=phi, vol=1.0, seed=51)
    long_sample += sr * long_sample.std(ddof=1) - long_sample.mean()
    estimate = minimum_track_record_length(long_sample, alpha=alpha, method="hac")
    assert estimate == pytest.approx(population, rel=0.06)

    # (2) Track records of that length miss SR* = 0 with probability ~ alpha, and the standard
    # deviation of SR^ is SR / z_alpha: the V / n law. 8 000 replications: SE 0.8 % on the
    # standard deviation and 0.24 pp on the share; tolerances of ~4 SE.
    n_obs, n_rep = math.ceil(population), 8_000
    x = ar1_returns(n_obs * n_rep, rho=phi, mean=sr, vol=1.0, seed=52).reshape(n_rep, n_obs)
    sr_hat = x.mean(axis=1) / x.std(axis=1, ddof=1)
    assert sr_hat.std(ddof=1) == pytest.approx(sr / z_alpha, rel=0.03)
    assert float(np.mean(sr_hat <= 0.0)) == pytest.approx(alpha, abs=0.01)
    # The IID length is too short: at n = 272 the miss rate is 1 - Phi(1.645 sqrt(272 / 504))
    # = 11.3 %.
    short = x[:, :272]
    missed = float(np.mean(short.mean(axis=1) <= 0.0))
    assert missed == pytest.approx(0.113, abs=0.015)


def test_mintrl_hac_properties_and_edge_cases() -> None:
    r = ar1_returns(500, rho=0.3, mean=0.002, vol=0.01, seed=53)
    base = minimum_track_record_length(r, method="hac")
    assert base > minimum_track_record_length(r)
    assert minimum_track_record_length(r, method="mertens") == minimum_track_record_length(r)
    assert minimum_track_record_length(r * 2.0**-300, method="hac") == base
    assert minimum_track_record_length(r, alpha=0.01, method="hac") > base
    assert minimum_track_record_length(-r, method="hac") == math.inf
    # A benchmark far below the estimate: never less than one observation.
    assert minimum_track_record_length(r, sr_benchmark=-100.0, method="hac") == 1.0
    with pytest.raises(ValueError, match="at least 4"):
        minimum_track_record_length([0.01, 0.02, 0.04], method="hac")
    bad_method: Any = "bartlett"
    with pytest.raises(ValueError, match="method must be one of"):
        minimum_track_record_length(r, method=bad_method)


def test_mintrl_grows_with_confidence_and_benchmark() -> None:
    r = gaussian_returns(500, mean=0.001, vol=0.01, seed=24)
    assert sharpe_ratio(r) > 0.05
    by_alpha = [minimum_track_record_length(r, alpha=a) for a in (0.2, 0.1, 0.05, 0.01)]
    assert all(a < b for a, b in itertools.pairwise(by_alpha))
    by_bench = [minimum_track_record_length(r, sr_benchmark=b) for b in (-0.05, 0.0, 0.03)]
    assert all(a < b for a, b in itertools.pairwise(by_bench))


def test_mintrl_is_scale_invariant() -> None:
    r = gaussian_returns(400, mean=0.001, vol=0.01, seed=25)
    assert minimum_track_record_length(r * 30) == pytest.approx(minimum_track_record_length(r))


@pytest.mark.parametrize("offset", [0.0, 0.05])
def test_mintrl_is_infinite_when_sharpe_does_not_beat_benchmark(offset: float) -> None:
    # SR <= SR* returns inf (including the boundary SR == SR*).
    r = gaussian_returns(300, mean=0.0005, vol=0.01, seed=26)
    assert minimum_track_record_length(r, sr_benchmark=sharpe_ratio(r) + offset) == math.inf
    assert minimum_track_record_length(-np.abs(r) - 0.001) == math.inf


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_mintrl_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        minimum_track_record_length([0.01, 0.02, -0.005, 0.015], alpha=alpha)


def test_mintrl_rejects_invalid_returns() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        minimum_track_record_length([0.01, 0.02])
    with pytest.raises(ValueError, match="variance term"):
        minimum_track_record_length([3.985, 9.138, 4.515])
