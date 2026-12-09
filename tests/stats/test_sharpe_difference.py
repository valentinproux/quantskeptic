"""Tests of the Sharpe ratio difference test (M7.3, METHODS §16)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import integrate

import quantskeptic as qs
from quantskeptic.stats.sharpe_difference import (
    _andrews_bandwidth,
    _hac_long_run_covariance,
    _qs_kernel,
    _weighted_autocovariance_sum,
)

FloatArray = npt.NDArray[np.float64]


def _pair(
    rng: np.random.Generator,
    n_obs: int,
    *,
    phi: float = 0.0,
    corr: float = 0.5,
    sr: tuple[float, float] = (0.05, 0.05),
) -> tuple[FloatArray, FloatArray]:
    """Two unit-variance Gaussian AR(1) series with innovation correlation ``corr``.

    The stationary variance is normalized to 1, so the population Sharpe ratios are ``sr``.
    """
    burn = 200
    z = rng.standard_normal((n_obs + burn, 2))
    z[:, 1] = corr * z[:, 0] + math.sqrt(1.0 - corr**2) * z[:, 1]
    x = np.zeros_like(z)
    for t in range(1, n_obs + burn):
        x[t] = phi * x[t - 1] + z[t]
    x = x[burn:] * math.sqrt(1.0 - phi**2)
    return sr[0] + x[:, 0], sr[1] + x[:, 1]


# ---------------------------------------------------------------- Memmel (2003) variance


def test_memmel_standard_error_matches_monte_carlo_dispersion() -> None:
    # Independent check of the closed form: bivariate normal IID returns with SR = (0.1, 0.0)
    # and correlation 0.6, T = 250. Memmel's variance at the population values is
    # (2 - 1.2 + 0.5 * 0.01) / 250; the empirical sd of SR_a - SR_b over 4 000 samples has a
    # Monte Carlo relative SE of 1 / sqrt(2 * 4000) ~ 1.1 %, so 5 % is a > 4-SE tolerance
    # that still includes the O(1/T) finite-sample deviation of the asymptotic formula.
    rng = np.random.default_rng(20261209)
    n_obs, n_rep = 250, 4000
    diffs = np.empty(n_rep)
    ses = np.empty(n_rep)
    for i in range(n_rep):
        a, b = _pair(rng, n_obs, corr=0.6, sr=(0.1, 0.0))
        res = qs.sharpe_ratio_difference_test(a, b, method="memmel")
        diffs[i] = res.difference
        ses[i] = res.std_error
    theory = math.sqrt((2.0 - 2.0 * 0.6 + 0.5 * 0.1**2) / n_obs)
    assert np.std(diffs, ddof=1) == pytest.approx(theory, rel=0.05)
    assert np.mean(ses) == pytest.approx(theory, rel=0.02)
    assert np.mean(diffs) == pytest.approx(0.1, abs=4 * theory / math.sqrt(n_rep))


def test_memmel_hand_computed_value() -> None:
    # Two series built so that the sample moments are known in closed form:
    # a = s + d, b = s - d with s, d orthogonal, zero-mean +-1 patterns plus means.
    s = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    d = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    a = 0.5 + s + d
    b = 0.25 + s - d
    # Var(a) = Var(b) = 2 * 8/7 (ddof = 1), Cov = 0 -> rho = 0.
    sd = math.sqrt(16.0 / 7.0)
    sr_a, sr_b = 0.5 / sd, 0.25 / sd
    res = qs.sharpe_ratio_difference_test(a, b, method="memmel")
    assert res.sharpe_ratio_a == pytest.approx(sr_a, rel=1e-14)
    assert res.difference == pytest.approx(sr_a - sr_b, rel=1e-14)
    expected_var = (2.0 + 0.5 * (sr_a**2 + sr_b**2)) / 8.0
    assert res.std_error == pytest.approx(math.sqrt(expected_var), rel=1e-14)
    assert res.zstat == pytest.approx((sr_a - sr_b) / math.sqrt(expected_var), rel=1e-14)
    assert res.pvalue == pytest.approx(math.erfc(abs(res.zstat) / math.sqrt(2.0)), rel=1e-12)


def test_memmel_hand_computed_value_with_correlation() -> None:
    # Same construction with b = 0.3 + s - d / 2: in units of v = 8/7 (variance of one +-1
    # pattern, ddof = 1), Var(a) = 2v, Var(b) = 1.25v, Cov(a, b) = (1 - 0.5)v, so
    # rho = 0.5 / sqrt(2.5). Every term of Memmel's formula is non-zero here.
    s = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    d = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    a = 0.5 + s + d
    b = 0.3 + s - 0.5 * d
    v = 8.0 / 7.0
    rho = 0.5 / math.sqrt(2.5)
    sr_a, sr_b = 0.5 / math.sqrt(2.0 * v), 0.3 / math.sqrt(1.25 * v)
    expected_var = (2.0 - 2.0 * rho + 0.5 * (sr_a**2 + sr_b**2 - 2.0 * sr_a * sr_b * rho**2)) / 8
    res = qs.sharpe_ratio_difference_test(a, b, method="memmel")
    assert res.difference == pytest.approx(sr_a - sr_b, rel=1e-13)
    assert res.std_error == pytest.approx(math.sqrt(expected_var), rel=1e-13)


# ---------------------------------------------------------------- HAC building blocks


def test_qs_kernel_known_properties() -> None:
    # Andrews (1991): k(0) = 1, integral of k^2 over R equals 1, and the characteristic
    # exponent k_2 = lim (1 - k(x)) / x^2 = 18 pi^2 / 125 = 1.4212.
    assert _qs_kernel(np.array([0.0]))[0] == 1.0
    integral = (
        2.0
        * integrate.quad(
            lambda x: float(_qs_kernel(np.array([x]))[0]) ** 2, 0.0, np.inf, limit=500
        )[0]
    )
    assert integral == pytest.approx(1.0, abs=1e-6)
    x = np.array([1e-3, 1e-4])
    assert (1.0 - _qs_kernel(x)) / x**2 == pytest.approx(18 * math.pi**2 / 125, rel=1e-5)
    # Both sides of the Taylor switch (z = 1e-2) agree (formula error ~ 3 eps / z^2 ~ 7e-12).
    x_switch = 1e-2 * 5.0 / (6.0 * math.pi)
    left, right = _qs_kernel(np.array([x_switch * (1 - 1e-9), x_switch * (1 + 1e-9)]))
    assert left == pytest.approx(right, abs=1e-10)
    # The expansion agrees with the closed form where the latter is still accurate.
    x = np.array([0.02, 0.05])
    z = 6.0 * math.pi * x / 5.0
    closed = 3.0 / z**2 * (np.sin(z) / z - np.cos(z))
    np.testing.assert_allclose(_qs_kernel(x), closed, rtol=1e-12)
    # A closed-form value: k(5/6) = 3 / pi^2 * (sin(pi) / pi - cos(pi)) = 3 / pi^2.
    assert _qs_kernel(np.array([5.0 / 6.0]))[0] == pytest.approx(3.0 / math.pi**2, rel=1e-12)


def test_fft_autocovariance_sum_matches_direct_loop() -> None:
    rng = np.random.default_rng(1)
    for n in (2, 3, 17, 64, 101):
        e = rng.normal(size=(n, 3))
        weights = rng.uniform(-1.0, 1.0, n - 1)
        direct = np.zeros((3, 3))
        for j in range(1, n):
            direct += weights[j - 1] * (e[j:].T @ e[:-j]) / n
        np.testing.assert_allclose(_weighted_autocovariance_sum(e, weights), direct, atol=1e-12)


def test_andrews_bandwidth_for_an_ar1_series() -> None:
    # Single column AR(1) with rho = 0.5: alpha(2) = 4 rho^2 / (1 - rho)^4 = 16, so
    # S_T = 1.3221 (16 n)^(1/5). rho_hat has SE ~ sqrt((1 - rho^2) / n) = 0.006 at
    # n = 20 000, i.e. ~ 3 % on alpha and < 1 % on S_T; 3 % tolerance.
    rng = np.random.default_rng(2)
    n = 20_000
    e = rng.standard_normal(n + 1)
    x = np.empty(n + 1)
    x[0] = e[0]
    for t in range(1, n + 1):
        x[t] = 0.5 * x[t - 1] + e[t]
    expected = 1.3221 * (16.0 * (n + 1)) ** 0.2
    assert _andrews_bandwidth(x[:, None]) == pytest.approx(expected, rel=0.03)
    # White noise: rho_hat ~ 1 / sqrt(n), so alpha(2) ~ 4 / n and S_T ~ 1.3221 * 4^(1/5)
    # ~ 1.7, far below the AR(1) case (~ 19); zero-variance columns are skipped.
    white = np.column_stack([rng.standard_normal(n), np.zeros(n)])
    assert _andrews_bandwidth(white) < 3.0
    assert _andrews_bandwidth(np.zeros((10, 2))) == 0.0


def test_hac_long_run_covariance_of_a_var1() -> None:
    # Closed form for y_t = A y_{t-1} + e_t, Cov(e) = Sigma: Psi = (I - A)^-1 Sigma
    # (I - A)^-T. Over 20 seeds at T = 20 000 the largest elementwise error relative to
    # max |Psi| was 2.9 % on average and 4.8 % at worst; 8 % tolerance.
    a = np.array(
        [[0.5, 0.1, 0.0, 0.0], [0.0, 0.3, 0.0, 0.0], [0.0, 0.0, -0.2, 0.0], [0.1, 0.0, 0.0, 0.6]]
    )
    chol = np.linalg.cholesky(
        np.array(
            [[1.0, 0.3, 0.0, 0.0], [0.3, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.2], [0.0, 0.0, 0.2, 1.0]]
        )
    )
    inv = np.linalg.inv(np.eye(4) - a)
    expected = inv @ (chol @ chol.T) @ inv.T
    rng = np.random.default_rng(3)
    n, burn = 20_000, 100
    e = rng.standard_normal((n + burn, 4)) @ chol.T
    y = np.zeros_like(e)
    for t in range(1, n + burn):
        y[t] = a @ y[t - 1] + e[t]
    y = y[burn:] - y[burn:].mean(axis=0)
    psi, _ = _hac_long_run_covariance(y)
    assert np.max(np.abs(psi - expected)) / np.max(np.abs(expected)) < 0.08
    np.testing.assert_allclose(psi, psi.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(psi) > 0.0)


def test_prewhitening_caps_unit_root_coefficients() -> None:
    # A random walk would make (I - A) singular; the Andrews-Monahan cap keeps it invertible.
    rng = np.random.default_rng(4)
    walk = np.cumsum(rng.standard_normal((400, 2)), axis=0)
    psi, bandwidth = _hac_long_run_covariance(walk - walk.mean(axis=0))
    assert np.all(np.isfinite(psi))
    assert math.isfinite(bandwidth)
    # All-zero columns: bandwidth 0 (lag 0 only) and a zero long-run covariance.
    psi, bandwidth = _hac_long_run_covariance(np.zeros((10, 2)))
    assert bandwidth == 0.0
    np.testing.assert_array_equal(psi, np.zeros((2, 2)))


# ---------------------------------------------------------------- calibration and power


def test_size_under_the_null_iid_and_autocorrelated() -> None:
    # Equal population Sharpe ratios (0.05), innovation correlation 0.5, T = 500, 400 pairs
    # per model. Binomial SE of a 5 % rate is 1.1 points: [2.5 %, 8.5 %] is a > 2-SE band
    # around nominal. Measured (seed 1): IID hac 5.8 %, memmel 5.5 %; AR(1) phi = 0.4 hac
    # 5.5 %, memmel 23 %. Memmel ignores the autocorrelation, which inflates the variance of
    # both Sharpe ratios and of their difference.
    rng = np.random.default_rng(1)
    for phi, memmel_band in ((0.0, (0.025, 0.085)), (0.4, (0.15, 0.35))):
        rejections = {"hac": 0, "memmel": 0}
        n_rep = 400
        for _ in range(n_rep):
            a, b = _pair(rng, 500, phi=phi, corr=0.5)
            for method in rejections:
                res = qs.sharpe_ratio_difference_test(a, b, method=method)
                rejections[method] += res.pvalue < 0.05
        assert 0.025 <= rejections["hac"] / n_rep <= 0.085, (phi, rejections)
        assert memmel_band[0] <= rejections["memmel"] / n_rep <= memmel_band[1], (phi, rejections)


def test_hac_and_memmel_agree_on_iid_gaussian_returns() -> None:
    # Under the Memmel assumptions both estimate the same asymptotic variance.
    rng = np.random.default_rng(5)
    ratios = []
    for _ in range(200):
        a, b = _pair(rng, 1000, corr=0.3, sr=(0.08, 0.02))
        hac = qs.sharpe_ratio_difference_test(a, b).std_error
        memmel = qs.sharpe_ratio_difference_test(a, b, method="memmel").std_error
        ratios.append(hac / memmel)
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.03)


def test_power_against_a_clear_difference() -> None:
    rng = np.random.default_rng(6)
    a, b = _pair(rng, 2000, corr=0.8, sr=(0.15, 0.0))
    for method in ("hac", "memmel"):
        res = qs.sharpe_ratio_difference_test(a, b, method=method)
        assert res.pvalue < 1e-6
        assert res.zstat > 0


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("method", ["hac", "memmel"])
def test_swapping_the_series_flips_the_sign(method: str) -> None:
    rng = np.random.default_rng(7)
    a, b = _pair(rng, 300, phi=0.2, sr=(0.1, 0.03))
    ab = qs.sharpe_ratio_difference_test(a, b, method=method)
    ba = qs.sharpe_ratio_difference_test(b, a, method=method)
    assert ba.difference == -ab.difference
    assert ba.std_error == pytest.approx(ab.std_error, rel=1e-10)
    assert ba.zstat == pytest.approx(-ab.zstat, rel=1e-10)
    assert ba.pvalue == pytest.approx(ab.pvalue, rel=1e-10)


@pytest.mark.parametrize("method", ["hac", "memmel"])
def test_invariant_to_scaling_each_series(method: str) -> None:
    rng = np.random.default_rng(8)
    a, b = _pair(rng, 300, phi=0.2, sr=(0.1, 0.03))
    base = qs.sharpe_ratio_difference_test(a, b, method=method)
    # Each series in its own units; powers of two down to 2**-600 (whose fourth moments
    # underflow without the rescaling of D26) and arbitrary factors.
    for fa, fb in ((2.0**-20, 2.0**-3), (2.0**-600, 0.5), (3.7, 0.013), (1e-120, 1e50)):
        scaled = qs.sharpe_ratio_difference_test(a * fa, b * fb, method=method)
        assert scaled.difference == pytest.approx(base.difference, rel=1e-12)
        assert scaled.std_error == pytest.approx(base.std_error, rel=1e-9)
        assert scaled.pvalue == pytest.approx(base.pvalue, rel=1e-8)
        assert scaled.bandwidth == (None if method == "memmel" else pytest.approx(base.bandwidth))


def test_result_fields_and_pandas_inputs() -> None:
    rng = np.random.default_rng(9)
    a, b = _pair(rng, 120)
    index = pd.date_range("2020-01-01", periods=120, freq="B")
    res = qs.sharpe_ratio_difference_test(pd.Series(a, index=index), pd.Series(b, index=index))
    assert res == qs.sharpe_ratio_difference_test(a, b)
    assert res.method == "hac"
    assert res.n_observations == 120
    assert res.bandwidth is not None
    assert res.bandwidth >= 0.0
    assert res.sharpe_ratio_a == qs.sharpe_ratio(a)
    assert res.difference == res.sharpe_ratio_a - res.sharpe_ratio_b
    assert res.std_error > 0.0
    assert 0.0 <= res.pvalue <= 1.0
    assert qs.sharpe_ratio_difference_test(a, b, method="memmel").bandwidth is None
    # Minimum lengths are accepted.
    assert qs.sharpe_ratio_difference_test(a[:6], b[:6]).n_observations == 6
    assert qs.sharpe_ratio_difference_test(a[:3], b[:3], method="memmel").n_observations == 3


# ---------------------------------------------------------------- invalid input

_A, _B = _pair(np.random.default_rng(10), 50)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"returns_b": _B[:-1]}, "same periods"),
        ({"returns_a": _A[:5]}, "at least 6"),
        ({"returns_a": _A[:2], "returns_b": _B[:2], "method": "memmel"}, "at least 3"),
        ({"method": "ledoit-wolf"}, "method"),
        ({"returns_a": np.where(np.arange(50) == 3, np.nan, _A)}, "NaN"),
        ({"returns_b": np.full(50, 0.01)}, "zero volatility"),
        ({"returns_a": _A[:, None]}, "1-D"),
        ({"returns_b": _B, "returns_a": _B}, "zero variance"),
        ({"returns_b": 2.0 * _A + 0.0, "returns_a": _A}, "zero variance"),
        ({"returns_b": _B, "returns_a": _B, "method": "memmel"}, "zero variance"),
    ],
)
def test_invalid_inputs_raise(kwargs: dict[str, object], match: str) -> None:
    args: dict[str, object] = {"returns_a": _A, "returns_b": _B, "method": "hac"} | kwargs
    with pytest.raises(ValueError, match=match):
        qs.sharpe_ratio_difference_test(**args)


def test_misaligned_pandas_indexes_raise() -> None:
    a = pd.Series(_A, index=pd.RangeIndex(50))
    b = pd.Series(_B, index=pd.RangeIndex(1, 51))
    with pytest.raises(ValueError, match="different indexes"):
        qs.sharpe_ratio_difference_test(a, b)


@pytest.mark.parametrize("method", ["hac", "memmel"])
def test_huge_returns_are_handled_by_exact_rescaling(method: str) -> None:
    # |r| ~ 1e150: the Sharpe ratios are finite but r^4 overflows float64; each series is
    # rescaled by an exact power of two first (D29), so the result equals the unscaled one.
    base = qs.sharpe_ratio_difference_test(_A, _B, method=method)
    huge = qs.sharpe_ratio_difference_test(_A * 2.0**500, _B * 2.0**498, method=method)
    assert huge == base
    # Beyond, the Sharpe ratio itself overflows (D25).
    with pytest.raises(ValueError, match="overflow"):
        qs.sharpe_ratio_difference_test(_A * 1e307, _B, method=method)


def test_lagged_copy_has_a_tiny_hac_variance() -> None:
    # b_t = a_{t-1}: the two Sharpe ratios share all but the end observations, so their
    # difference is O(1/T). Only the HAC estimate sees the lag-1 cross-covariance; Memmel's
    # rho ~ 0 gives the variance of two unrelated strategies (~ 2 / T).
    rng = np.random.default_rng(11)
    a = rng.normal(0.001, 0.01, 1001)
    hac = qs.sharpe_ratio_difference_test(a[1:], a[:-1])
    memmel = qs.sharpe_ratio_difference_test(a[1:], a[:-1], method="memmel")
    assert hac.std_error < 0.1 * memmel.std_error
    assert memmel.std_error == pytest.approx(math.sqrt(2.0 / 1000), rel=0.05)
