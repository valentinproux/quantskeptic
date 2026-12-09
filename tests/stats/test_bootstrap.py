"""Tests for the stationary bootstrap and Sharpe ratio confidence intervals (M7.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

import quantskeptic as qs
from quantskeptic.data import ar1_returns, gaussian_returns
from quantskeptic.stats import bootstrap as bootstrap_module
from quantskeptic.stats.bootstrap import (
    SharpeConfidenceInterval,
    sharpe_ratio_confidence_interval,
    stationary_bootstrap,
)

# ---------------------------------------------------------------- stationary bootstrap


def test_indices_shape_range_and_reproducibility() -> None:
    idx = stationary_bootstrap(17, mean_block_length=3.0, n_bootstrap=50, seed=4)
    assert idx.shape == (50, 17)
    assert idx.dtype == np.intp
    assert np.all((idx >= 0) & (idx < 17))
    np.testing.assert_array_equal(idx, stationary_bootstrap(17, 3.0, 50, seed=4))
    assert stationary_bootstrap(1, 1.0, 3, seed=0).tolist() == [[0], [0], [0]]


@pytest.mark.parametrize("mean_block_length", [1.0, 4.0, 12.5])
def test_blocks_continue_with_probability_one_minus_p(mean_block_length: float) -> None:
    # Politis & Romano (1994), section 2: a position continues the current block with
    # probability 1 - p, and a new block starts at a uniform index, which happens to be the
    # next index with probability 1/T. P(I_t = I_{t-1} + 1 mod T) = (1 - p) + p / T.
    # 4 000 x 49 transitions: binomial SE < 0.0012, tolerance 0.006 (5 SE).
    n_obs = 50
    idx = stationary_bootstrap(n_obs, mean_block_length, n_bootstrap=4000, seed=1)
    p = 1.0 / mean_block_length
    continued = (idx[:, 1:] == (idx[:, :-1] + 1) % n_obs).mean()
    assert continued == pytest.approx((1 - p) + p / n_obs, abs=0.006)


def test_every_position_is_uniform_over_the_sample() -> None:
    # Stationarity (Politis & Romano 1994, Prop. 1): every resampled position, the last one
    # included, is a uniform draw from the sample. 20 000 draws over 10 values: each
    # frequency has SE 0.0021, tolerance 0.01 (~5 SE).
    idx = stationary_bootstrap(10, mean_block_length=5.0, n_bootstrap=20_000, seed=2)
    for column in (0, 9):
        freq = np.bincount(idx[:, column], minlength=10) / idx.shape[0]
        np.testing.assert_allclose(freq, np.full(10, 0.1), atol=0.01)


def _exact_bootstrap_variance_of_sum(x: np.ndarray, p: float) -> float:
    """Exact ``Var*(sum X*_t)`` under the stationary bootstrap (derived independently).

    Positions ``s < s + k`` lie in the same block with probability ``(1 - p)^k``; then
    ``X*_{s+k} = X_{(I + k) mod T}`` with ``I`` uniform, so their covariance is the circular
    autocovariance ``R(k) = mean_t (x_t - xbar)(x_{t+k mod T} - xbar)``. Otherwise the block
    start is a fresh uniform index, independent of ``X*_s``: covariance 0. Hence
    ``Var* = T R(0) + 2 sum_{k=1}^{T-1} (T - k) (1 - p)^k R(k)``
    (the form of Politis & Romano 1994, Lemma 1, with circular autocovariances).
    """
    n = x.shape[0]
    d = x - x.mean()
    autocov = np.array([np.mean(d * np.roll(d, -k)) for k in range(n)])
    k = np.arange(1, n)
    return float(n * autocov[0] + 2.0 * np.sum((n - k) * (1.0 - p) ** k * autocov[1:]))


@pytest.mark.parametrize(("rho", "mean_block_length"), [(0.0, 1.0), (0.6, 5.0), (-0.4, 2.5)])
def test_variance_of_resampled_mean_matches_exact_formula(
    rho: float, mean_block_length: float
) -> None:
    # 40 000 resamples: the Monte Carlo variance has a relative SE of ~sqrt(2 / 40 000) =
    # 0.7 % (sums of 40 terms are close to Gaussian), tolerance 4 % (~5.7 SE).
    x = ar1_returns(40, rho=rho, vol=1.0, seed=3)
    idx = stationary_bootstrap(40, mean_block_length, n_bootstrap=40_000, seed=5)
    sums = x[idx].sum(axis=1)
    exact = _exact_bootstrap_variance_of_sum(x, 1.0 / mean_block_length)
    assert np.var(sums) == pytest.approx(exact, rel=0.04)
    # The IID bootstrap (p = 1) gives T * R(0), the plug-in variance of the sum.
    if mean_block_length == 1.0:
        assert exact == pytest.approx(40 * np.var(x), rel=1e-12)


# ---------------------------------------------------------------- Sharpe ratio interval


def test_result_fields_and_defaults() -> None:
    r = gaussian_returns(1000, mean=0.001, vol=0.01, seed=0)
    ci = sharpe_ratio_confidence_interval(r, seed=1)
    assert isinstance(ci, SharpeConfidenceInterval)
    assert ci.sharpe_ratio == qs.sharpe_ratio(r)
    assert ci.confidence == 0.95
    assert ci.n_bootstrap == 2000
    assert ci.mean_block_length == pytest.approx(10.0, rel=1e-12)  # 1000 ** (1/3)
    assert ci.lower < ci.sharpe_ratio < ci.upper
    for value in (ci.lower, ci.upper, ci.std_error):
        assert isinstance(value, float)
        assert math.isfinite(value)


def test_bootstrap_std_error_matches_the_closed_form_on_iid_gaussian_returns() -> None:
    # Independent check: on IID Gaussian returns the IID bootstrap SE of the Sharpe ratio
    # estimates sqrt((1 + SR^2/2) / (T - 1)) (METHODS §3, Lo 2002). With 4 000 resamples the
    # bootstrap SE has a relative Monte Carlo error of ~1.1 %; the plug-in Sharpe and
    # sampling error of the sample moments add a few %; tolerance 8 %.
    r = gaussian_returns(2000, mean=0.002, vol=0.01, seed=11)
    ci = sharpe_ratio_confidence_interval(r, mean_block_length=1.0, n_bootstrap=4000, seed=12)
    sr = 0.2
    assert ci.std_error == pytest.approx(math.sqrt((1 + sr**2 / 2) / 1999), rel=0.08)


def _coverage(rho: float, mean_block_length: float | None, seed: int) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(300):
        r = ar1_returns(500, rho, mean=0.001, vol=0.01, seed=rng)  # true SR = 0.1
        ci = sharpe_ratio_confidence_interval(
            r, mean_block_length=mean_block_length, n_bootstrap=500, seed=rng
        )
        hits += ci.lower <= 0.1 <= ci.upper
    return hits / 300


def test_coverage_is_nominal_on_iid_returns() -> None:
    # 300 replications, T = 500, 95 % intervals: binomial SE of the coverage 0.0126; the
    # band [0.91, 0.99] is ~3.2 SE around 0.95 (percentile intervals are slightly off at
    # finite T and B = 500; measured 0.96 while developing).
    assert 0.91 <= _coverage(0.0, None, seed=21) <= 0.99


def test_block_bootstrap_keeps_coverage_under_autocorrelation() -> None:
    # AR(1) with rho = 0.5 inflates the variance of the mean by (1 + rho)/(1 - rho) = 3, so
    # an IID bootstrap interval is too narrow by sqrt(3): coverage ~P(|Z| < 1.96/1.73) =
    # 0.74. The stationary bootstrap with the default block length (500^(1/3) ~ 7.9) keeps
    # it near nominal (measured 0.93; blocks this short still miss a little of the
    # dependence). SE 0.013-0.025: both thresholds are >= 3 SE from the expected values.
    assert _coverage(0.5, None, seed=22) >= 0.88
    assert _coverage(0.5, 1.0, seed=22) <= 0.80


def test_scale_invariance_is_exact_and_tiny_returns_do_not_underflow() -> None:
    r = ar1_returns(300, 0.2, mean=0.001, vol=0.01, seed=3)
    base = sharpe_ratio_confidence_interval(r, n_bootstrap=300, seed=9)
    for factor in (4.0, 2.0**-600):  # powers of two: the scaled returns are exact
        scaled = sharpe_ratio_confidence_interval(r * factor, n_bootstrap=300, seed=9)
        assert scaled == base


def test_higher_confidence_gives_a_nested_wider_interval() -> None:
    r = gaussian_returns(400, mean=0.0005, vol=0.01, seed=6)
    ci90 = sharpe_ratio_confidence_interval(r, confidence=0.90, n_bootstrap=500, seed=1)
    ci99 = sharpe_ratio_confidence_interval(r, confidence=0.99, n_bootstrap=500, seed=1)
    assert ci99.lower < ci90.lower < ci90.upper < ci99.upper
    assert ci99.std_error == ci90.std_error  # same seed, same resamples


def test_single_resample_and_pandas_input() -> None:
    r = gaussian_returns(100, mean=0.001, vol=0.01, seed=8)
    ci = sharpe_ratio_confidence_interval(pd.Series(r), n_bootstrap=1, seed=0)
    assert ci.lower == ci.upper
    assert ci.std_error == 0.0
    assert sharpe_ratio_confidence_interval(list(r), n_bootstrap=1, seed=0) == ci


def test_chunked_resampling_gives_valid_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    # Large T x n_bootstrap is processed in chunks; force tiny chunks (1 row each).
    monkeypatch.setattr(bootstrap_module, "_CHUNK_ENTRIES", 10)
    r = gaussian_returns(50, mean=0.001, vol=0.01, seed=2)
    ci = sharpe_ratio_confidence_interval(r, n_bootstrap=37, seed=3)
    assert ci.n_bootstrap == 37
    assert ci.lower <= ci.upper
    assert math.isfinite(ci.std_error)
    assert ci.std_error > 0


def test_exported_at_top_level() -> None:
    for name in ("SharpeConfidenceInterval", "sharpe_ratio_confidence_interval"):
        assert name in qs.__all__
    assert "stationary_bootstrap" in qs.stats.__all__


# ---------------------------------------------------------------- invalid input


def test_zero_volatility_resample_raises() -> None:
    # With T = 3 an IID resample repeats one value with probability 3/27 = 1/9.
    with pytest.raises(ValueError, match="zero volatility"):
        sharpe_ratio_confidence_interval([0.01, -0.02, 0.03], n_bootstrap=200, seed=0)


def test_resample_overflow_raises() -> None:
    # The sample's moments are finite, but a resample such as (a, -a, a) has a sum of
    # squared deviations 24/9 * a^2 > float64 max.
    a = 9e153
    with pytest.raises(ValueError, match="overflow"):
        sharpe_ratio_confidence_interval(
            [a, -a, 0.0], mean_block_length=1.0, n_bootstrap=200, seed=0
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"confidence": 0.0}, "confidence"),
        ({"confidence": 1.0}, "confidence"),
        ({"confidence": math.nan}, "confidence"),
        ({"confidence": True}, "confidence"),
        ({"confidence": "0.9"}, "confidence"),
        ({"mean_block_length": 0.5}, "mean_block_length"),
        ({"mean_block_length": math.inf}, "mean_block_length"),
        ({"mean_block_length": True}, "mean_block_length"),
        ({"n_bootstrap": 0}, "n_bootstrap"),
        ({"n_bootstrap": 10.0}, "n_bootstrap"),
        ({"n_bootstrap": True}, "n_bootstrap"),
        ({"n_bootstrap": 2**63}, "n_bootstrap"),
        ({"seed": True}, "seed"),
    ],
)
def test_invalid_parameters_raise(kwargs: dict[str, Any], match: str) -> None:
    r = gaussian_returns(50, seed=0)
    with pytest.raises(ValueError, match=match):
        sharpe_ratio_confidence_interval(r, **kwargs)


@pytest.mark.parametrize(
    "returns", [[0.01], [0.01, math.nan, 0.02], [0.01] * 20, [[0.01, 0.02], [0.03, 0.04]]]
)
def test_invalid_returns_raise(returns: Any) -> None:
    with pytest.raises(ValueError, match="returns"):
        sharpe_ratio_confidence_interval(returns)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0, 2.0), "n_observations"),
        ((5.0, 2.0), "n_observations"),
        ((5, 0.99), "mean_block_length"),
        ((5, math.nan), "mean_block_length"),
        ((5, 2.0, 0), "n_bootstrap"),
        ((5, 2.0, -(2**63)), "n_bootstrap"),
    ],
)
def test_stationary_bootstrap_invalid_arguments_raise(args: tuple[Any, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        stationary_bootstrap(*args)
