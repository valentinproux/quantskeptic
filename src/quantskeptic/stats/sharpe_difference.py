"""Tests of the equality of two Sharpe ratios measured on the same periods.

Two strategies evaluated over the same periods have correlated Sharpe ratio estimates, so
comparing their individual standard errors is wrong. Jobson & Korkie (1981), with the
correction of Memmel (2003), give the asymptotic variance of the difference for IID normal
returns; Ledoit & Wolf (2008) replace it by a delta-method variance built on a
heteroskedasticity and autocorrelation consistent (HAC) estimate, valid for fat-tailed and
serially dependent returns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from quantskeptic._validation import ReturnsLike, as_returns_array
from quantskeptic.stats.sharpe import sharpe_ratio

__all__ = ["SharpeDifferenceResult", "sharpe_ratio_difference_test"]

SharpeDifferenceMethod = Literal["hac", "memmel"]
_METHODS: tuple[str, ...] = ("hac", "memmel")

# Andrews & Monahan (1992): singular values of the prewhitening VAR(1) matrix are capped so
# that (I - A) stays well conditioned; the same cap bounds the AR(1) coefficients of the
# bandwidth rule (Andrews 1991) away from 1.
_PREWHITEN_CAP = 0.97
# A variance of the difference below this fraction of Var(SR_a) + Var(SR_b) is rounding
# noise: the two series are (numerically) the same strategy. Rounding of the correlation
# and of the HAC matrix leaves ~1e-16 relative; 1e-12 is a 1e4 margin.
_DEGENERATE_RTOL = 1e-12
# Minimum number of observations: the HAC estimate fits a 4-variable VAR(1) on T - 1 rows
# and uses the small-sample factor T / (T - 4).
_MIN_OBS = {"hac": 6, "memmel": 3}


@dataclass(frozen=True)
class SharpeDifferenceResult:
    """Result of :func:`sharpe_ratio_difference_test`.

    Attributes
    ----------
    sharpe_ratio_a, sharpe_ratio_b : float
        Per-period Sharpe ratios of the two series (as :func:`sharpe_ratio`).
    difference : float
        ``sharpe_ratio_a - sharpe_ratio_b``.
    std_error : float
        Estimated standard error of the difference (> 0).
    zstat : float
        ``difference / std_error``, asymptotically standard normal under equal Sharpe ratios.
    pvalue : float
        Two-sided p-value ``2 * (1 - Phi(|zstat|))``.
    method : str
        ``"hac"`` (Ledoit & Wolf 2008) or ``"memmel"`` (Jobson & Korkie 1981, Memmel 2003).
    bandwidth : float or None
        Quadratic Spectral kernel bandwidth chosen by Andrews (1991) for ``"hac"``;
        ``None`` for ``"memmel"``.
    n_observations : int
        Number of periods ``T``.

    """

    sharpe_ratio_a: float
    sharpe_ratio_b: float
    difference: float
    std_error: float
    zstat: float
    pvalue: float
    method: str
    bandwidth: float | None
    n_observations: int


def sharpe_ratio_difference_test(
    returns_a: ReturnsLike,
    returns_b: ReturnsLike,
    method: SharpeDifferenceMethod = "hac",
) -> SharpeDifferenceResult:
    """Test whether two strategies have the same Sharpe ratio, from returns over the same periods.

    The null hypothesis is ``SR_a = SR_b``; the statistic ``z = (SR̂_a - SR̂_b) / se`` is
    asymptotically standard normal under it.

    - ``method="hac"`` (default, Ledoit & Wolf 2008): ``se^2 = g' Psi g / T`` where ``g`` is
      the gradient of ``SR_a - SR_b`` with respect to the first and second moments
      ``(mu_a, mu_b, gamma_a, gamma_b)`` and ``Psi`` is the long-run covariance of
      ``(r_a - mu_a, r_b - mu_b, r_a^2 - gamma_a, r_b^2 - gamma_b)``, estimated with the
      prewhitened Quadratic Spectral kernel and Andrews' (1991) automatic bandwidth, as in
      the paper (on standardized columns, so that the result does not depend on the units
      of each series; DECISIONS D29). Valid under fat tails, heteroskedasticity and serial
      correlation.
    - ``method="memmel"`` (Jobson & Korkie 1981 with Memmel's 2003 correction):
      ``se^2 = (2 - 2 rho + (SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) / 2) / T`` with ``rho`` the
      correlation of the returns. Exact asymptotically only for IID normal returns; it
      over-rejects under autocorrelation or fat tails (see Notes).

    Parameters
    ----------
    returns_a, returns_b : array-like of shape (n_observations,)
        Per-period (excess) returns of the two strategies over the same periods. pandas
        Series must have equal indexes (they are paired by position).
    method : {"hac", "memmel"}, default "hac"
        Variance estimator of the difference.

    Returns
    -------
    SharpeDifferenceResult
        Sharpe ratios, difference, standard error, z-statistic, two-sided p-value, method,
        bandwidth (``"hac"``) and ``T``.

    Raises
    ------
    ValueError
        If an input is invalid (NaN/inf, not 1-D, zero volatility), the lengths or pandas
        indexes differ, ``T`` is below 6 (``"hac"``) or 3 (``"memmel"``), ``method`` is
        unknown, the two series are the same strategy (the difference has zero variance),
        or the moments overflow float64.

    Notes
    -----
    The difference uses the library's Sharpe ratio (standard deviation with ``T - 1``,
    METHODS §1); Ledoit & Wolf write the Sharpe ratio with the ``1/T`` moments. The gradient
    is theirs; the two conventions differ by a factor ``1 + O(1/T)``. With serially
    correlated returns (AR(1), ``rho = 0.4``, ``T = 500``) the Memmel test rejects a true
    null far more often than its nominal level, the HAC test close to it (tested).

    References
    ----------
    Jobson, J. D. & Korkie, B. M. (1981). Performance Hypothesis Testing with the Sharpe
    and Treynor Measures. Journal of Finance 36(4), 889-908.
    Memmel, C. (2003). Performance Hypothesis Testing with the Sharpe Ratio. Finance
    Letters 1(1), 21-23.
    Ledoit, O. & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe
    Ratio. Journal of Empirical Finance 15(5), 850-859. Section 3.1.
    Andrews, D. W. K. (1991). Heteroskedasticity and Autocorrelation Consistent Covariance
    Matrix Estimation. Econometrica 59(3), 817-858. Eqs. (2.6), (6.4) and (6.2).
    Andrews, D. W. K. & Monahan, J. C. (1992). An Improved Heteroskedasticity and
    Autocorrelation Consistent Covariance Matrix Estimator. Econometrica 60(4), 953-966.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> common = rng.normal(0.0, 0.01, 1000)
    >>> a = 0.0010 + common + rng.normal(0.0, 0.005, 1000)
    >>> b = 0.0002 + common + rng.normal(0.0, 0.005, 1000)
    >>> res = sharpe_ratio_difference_test(a, b)
    >>> round(res.difference, 2), res.pvalue < 0.05
    (0.09, True)
    >>> sharpe_ratio_difference_test(a, b, method="memmel").bandwidth is None
    True

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
    _check_same_index(returns_a, returns_b)
    min_obs = _MIN_OBS[method]
    a = as_returns_array(returns_a, min_obs=min_obs)
    b = as_returns_array(returns_b, min_obs=min_obs)
    if a.shape != b.shape:
        raise ValueError(
            f"returns_a and returns_b must cover the same periods, got lengths {a.shape[0]} "
            f"and {b.shape[0]}."
        )
    n_obs = a.shape[0]
    sr_a = sharpe_ratio(a)  # also rejects zero volatility and overflowing moments
    sr_b = sharpe_ratio(b)
    # Every quantity below is invariant to scaling each series by a positive constant, so
    # each is brought to max|x| in [0.5, 1) by an exact power of two (D26, D29): fourth
    # moments can then neither underflow nor overflow.
    x_a = _normalize_scale(a)
    x_b = _normalize_scale(b)

    bandwidth: float | None
    if method == "memmel":
        rho = float(np.corrcoef(x_a, x_b)[0, 1])
        variance = (
            2.0 - 2.0 * rho + 0.5 * (sr_a**2 + sr_b**2 - 2.0 * sr_a * sr_b * rho**2)
        ) / n_obs
        scale = (2.0 + 0.5 * (sr_a**2 + sr_b**2)) / n_obs  # Var(SR_a) + Var(SR_b)
        bandwidth = None
    else:
        variance, scale, bandwidth = _ledoit_wolf_variance(x_a, x_b)
    if not variance > _DEGENERATE_RTOL * scale:
        raise ValueError(
            "the difference of the two Sharpe ratios has zero variance: the two series are "
            "the same strategy (or perfectly correlated with equal Sharpe ratios)."
        )
    std_error = math.sqrt(variance)
    difference = sr_a - sr_b
    zstat = difference / std_error
    return SharpeDifferenceResult(
        sharpe_ratio_a=sr_a,
        sharpe_ratio_b=sr_b,
        difference=difference,
        std_error=std_error,
        zstat=zstat,
        pvalue=float(2.0 * stats.norm.sf(abs(zstat))),
        method=method,
        bandwidth=bandwidth,
        n_observations=n_obs,
    )


def _normalize_scale(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``x * 2**-e`` with ``e`` the binary exponent of ``max|x|`` (exact; max in [0.5, 1))."""
    return np.ldexp(x, -int(np.frexp(np.max(np.abs(x)))[1]))


def _check_same_index(a: object, b: object) -> None:
    """Refuse pandas inputs whose indexes differ: they would be paired by position silently."""
    index_a = getattr(a, "index", None)
    index_b = getattr(b, "index", None)
    if (
        isinstance(index_a, pd.Index)
        and isinstance(index_b, pd.Index)
        and not index_a.equals(index_b)
    ):
        raise ValueError(
            "returns_a and returns_b have different indexes; align them first "
            "(e.g. with Series.align)."
        )


def _ledoit_wolf_variance(
    x_a: npt.NDArray[np.float64], x_b: npt.NDArray[np.float64]
) -> tuple[float, float, float]:
    """``(Var(SR_a - SR_b), Var(SR_a) + Var(SR_b), bandwidth)`` by the HAC delta method.

    Ledoit & Wolf (2008), Section 3.1: ``u = (mu_a, mu_b, gamma_a, gamma_b)`` with
    ``gamma = E[r^2]``, ``f(u) = mu_a / sqrt(gamma_a - mu_a^2) - mu_b / sqrt(gamma_b -
    mu_b^2)``, ``Var = grad f' Psi grad f / T``.
    """
    n_obs = x_a.shape[0]
    mu = np.array([x_a.mean(), x_b.mean()])
    gamma = np.array([np.mean(x_a * x_a), np.mean(x_b * x_b)])
    y = np.column_stack([x_a - mu[0], x_b - mu[1], x_a * x_a - gamma[0], x_b * x_b - gamma[1]])
    var = gamma - mu**2  # 1/T variances, as in the paper
    denom = var**1.5
    gradient = np.array(
        [gamma[0] / denom[0], -gamma[1] / denom[1], -mu[0] / (2 * denom[0]), mu[1] / (2 * denom[1])]
    )
    # Standardize the columns (returns and squared returns have different units) so that the
    # prewhitening cap and the bandwidth rule see unit-free data: the test is then invariant
    # to the scale of each series (D29). Psi transforms as D Psi D, so the gradient is
    # multiplied by the column scales. All-zero columns (|r| constant) keep scale 1.
    col_scale = np.sqrt(np.mean(y * y, axis=0))
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    gradient = gradient * col_scale
    psi, bandwidth = _hac_long_run_covariance(y / col_scale)
    psi *= n_obs / (n_obs - 4.0)  # small-sample degrees-of-freedom factor (Andrews 1991)
    variance = float(gradient @ psi @ gradient) / n_obs
    # Variances of the two Sharpe ratios alone (components (0, 2) and (1, 3)).
    g_a = gradient.copy()
    g_a[[1, 3]] = 0.0
    g_b = gradient - g_a
    scale = (float(g_a @ psi @ g_a) + float(g_b @ psi @ g_b)) / n_obs
    return variance, scale, bandwidth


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
