from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantskeptic import (
    annualize_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)
from quantskeptic.data import gaussian_returns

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


# ---------------------------------------------------------------- annualize_sharpe


def test_annualize_sharpe_daily() -> None:
    assert annualize_sharpe(0.1, 252) == pytest.approx(0.1 * np.sqrt(252))


@pytest.mark.parametrize("periods", [0, -12])
def test_annualize_sharpe_rejects_non_positive_periods(periods: float) -> None:
    with pytest.raises(ValueError, match="periods_per_year"):
        annualize_sharpe(0.1, periods)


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
    # is ~1/sqrt(4000) ~ 1.6 %, so the 10 % tolerance (backlog acceptance) is > 6 sigma.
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


def test_psr_requires_three_observations() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        probabilistic_sharpe_ratio([0.01, 0.02])


def test_psr_rejects_degenerate_variance_term() -> None:
    # Tiny, skewed sample with a huge Sharpe ratio: with bias-corrected moment estimators
    # the term 1 - g3*SR + (g4 - 1)/4*SR^2 can become negative (here ~ -1.91).
    r = np.array([3.985, 9.138, 4.515])
    with pytest.raises(ValueError, match="variance term"):
        probabilistic_sharpe_ratio(r)
