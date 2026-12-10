"""Tests of the HAC long-run covariance helpers (METHODS §16 steps 1–4, §3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from quantskeptic.stats._hac import (
    _andrews_bandwidth,
    _hac_long_run_covariance,
    _qs_kernel,
    _weighted_autocovariance_sum,
)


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
