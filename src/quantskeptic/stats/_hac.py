"""Heteroskedasticity and autocorrelation consistent (HAC) long-run covariance estimation.

Shared by the HAC standard error of a Sharpe ratio (``sharpe_std_error(method="hac")``,
Lo 2002) and the Ledoit & Wolf (2008) test of equal Sharpe ratios: prewhitened Quadratic
Spectral kernel (Andrews & Monahan 1992) with Andrews' (1991) automatic bandwidth.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

# Andrews & Monahan (1992): singular values of the prewhitening VAR(1) matrix are capped so
# that (I - A) stays well conditioned; the same cap bounds the AR(1) coefficients of the
# bandwidth rule (Andrews 1991) away from 1.
_PREWHITEN_CAP = 0.97


def _normalize_scale(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``x * 2**-e`` with ``e`` the binary exponent of ``max|x|`` (exact; max in [0.5, 1))."""
    return np.ldexp(x, -int(np.frexp(np.max(np.abs(x)))[1]))


def _qs_kernel(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Quadratic Spectral kernel, Andrews (1991) eq. (2.6), for ``x >= 0``.

    ``k(x) = 25 / (12 pi^2 x^2) (sin(z) / z - cos(z))`` with ``z = 6 pi x / 5``, i.e.
    ``3 / z^2 (sin(z) / z - cos(z))``. Near 0 the bracket cancels (absolute error
    ``~ 3 eps / z^2``), so its Taylor expansion ``1 - z^2 / 10 + z^4 / 280`` (next term
    ``z^6 / 15120``) is used for ``z < 1e-2``; both are accurate to ~1e-11 at the switch.
    """
    z = 6.0 * math.pi * x / 5.0
    small = z < 1e-2
    safe = np.where(small, 1.0, z)
    k = 3.0 / safe**2 * (np.sin(safe) / safe - np.cos(safe))
    return np.where(small, 1.0 - z**2 / 10.0 + z**4 / 280.0, k)


def _andrews_bandwidth(e: npt.NDArray[np.float64]) -> float:
    """QS bandwidth ``S_T = 1.3221 (alpha(2) n)^(1/5)`` from AR(1) fits, Andrews (1991) (6.4).

    ``alpha(2) = sum_a 4 rho_a^2 sigma_a^4 / (1 - rho_a)^8 / sum_a sigma_a^4 / (1 - rho_a)^4``
    with equal weights over the columns; ``rho_a`` is capped to ``[-0.97, 0.97]`` and columns
    with zero variance are skipped. Returns 0 (only lag 0 is used) if no column is left.
    """
    n = e.shape[0]
    numerator = 0.0
    denominator = 0.0
    for col in e.T:
        lagged, current = col[:-1], col[1:]
        ss = float(lagged @ lagged)
        if not ss > 0.0:
            continue
        rho = float(np.clip((lagged @ current) / ss, -_PREWHITEN_CAP, _PREWHITEN_CAP))
        resid = current - rho * lagged
        sigma2 = float(resid @ resid) / resid.shape[0]
        numerator += 4.0 * rho**2 * sigma2**2 / (1.0 - rho) ** 8
        denominator += sigma2**2 / (1.0 - rho) ** 4
    if not denominator > 0.0:
        return 0.0
    return float(1.3221 * (numerator / denominator * n) ** 0.2)


def _weighted_autocovariance_sum(
    e: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``sum_{j=1}^{n-1} weights[j-1] * Gamma(j)``, ``Gamma(j) = (1/n) sum_t e_t e_{t-j}'``.

    All cross-covariances come from one zero-padded FFT per column (``O(p^2 n log n)``
    instead of ``O(p^2 n^2)``): ``irfft(F_a conj(F_b))[j] = sum_t e_{t+j,a} e_{t,b}``
    without wrap-around when the length is at least ``2n - 1``.
    """
    n, p = e.shape
    size = 1 << int(2 * n - 1).bit_length()
    spectrum = np.fft.rfft(e, n=size, axis=0)
    total = np.empty((p, p))
    for a in range(p):
        for b in range(p):
            cross = np.fft.irfft(spectrum[:, a] * np.conj(spectrum[:, b]), n=size)[1:n]
            total[a, b] = float(weights @ cross) / n
    return total


def _hac_long_run_covariance(y: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float]:
    """Prewhitened QS-kernel estimate of the long-run covariance of the columns of ``y``.

    Andrews & Monahan (1992): fit ``y_t = A y_{t-1} + e_t`` by least squares, cap the
    singular values of ``A`` at 0.97, estimate ``Psi_e = Gamma(0) + sum_j k(j / S_T)
    (Gamma(j) + Gamma(j)')`` on the residuals with the QS kernel and Andrews' (1991)
    bandwidth, and recolor: ``Psi = (I - A)^-1 Psi_e (I - A)^-T``. ``y`` must be centered.
    """
    lagged, current = y[:-1], y[1:]
    coef = np.linalg.lstsq(lagged, current, rcond=None)[0]  # current ≈ lagged @ coef
    u, s, vt = np.linalg.svd(coef.T)
    a_matrix = (u * np.minimum(s, _PREWHITEN_CAP)) @ vt
    e = current - lagged @ a_matrix.T
    n = e.shape[0]
    bandwidth = _andrews_bandwidth(e)
    psi_e = e.T @ e / n
    if bandwidth > 0.0:  # 0 when every column has zero variance: lag 0 only
        weights = _qs_kernel(np.arange(1, n) / bandwidth)
        lag_sum = _weighted_autocovariance_sum(e, weights)
        psi_e = psi_e + lag_sum + lag_sum.T
    recolor = np.linalg.inv(np.eye(y.shape[1]) - a_matrix)
    return recolor @ psi_e @ recolor.T, bandwidth
