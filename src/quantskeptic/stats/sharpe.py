"""Sharpe ratio statistics.

All functions work on per-period, non-annualized excess returns.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy import stats

from quantskeptic._validation import ReturnsLike, as_returns_array, check_finite_float, check_int
from quantskeptic.stats._hac import _hac_long_run_covariance, _normalize_scale

SharpeStdErrorMethod = Literal["mertens", "hac"]
_STD_ERROR_METHODS: tuple[str, ...] = ("mertens", "hac")
# Minimum number of observations: the sample skewness needs 3; the HAC estimate fits a
# 2-variable VAR(1) on T - 1 rows and uses the small-sample factor T / (T - 2).
_STD_ERROR_MIN_OBS = {"mertens": 3, "hac": 4}

__all__ = [
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "minimum_track_record_length",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "sharpe_std_error",
]


def sharpe_ratio(returns: ReturnsLike) -> float:
    """Per-period Sharpe ratio of excess returns.

    ``mean(r) / std(r, ddof=1)``. No annualization, no risk-free adjustment.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns.

    Returns
    -------
    float
        The per-period Sharpe ratio.

    Raises
    ------
    ValueError
        If there are fewer than 2 observations, non-finite values, zero volatility, or
        values so large that the mean or standard deviation overflows.

    References
    ----------
    Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management 21(1).

    Examples
    --------
    >>> round(sharpe_ratio([0.01, 0.02, 0.03]), 6)
    2.0

    """
    r = _scale_up_small(as_returns_array(returns))
    with np.errstate(over="ignore", invalid="ignore"):  # overflow is checked just below
        mean = float(np.mean(r))
        std = float(np.std(r, ddof=1))
    if not (math.isfinite(mean) and math.isfinite(std)):
        # Finite inputs near the float64 limit (|r| ~ 1e308) overflow in the sum or the
        # squares; mean / inf would silently return 0.
        raise ValueError(_OVERFLOW_MESSAGE)
    if _is_zero_volatility(std, r):
        raise ValueError("returns have zero volatility; the Sharpe ratio is undefined.")
    return mean / std


def _scale_up_small(r: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Multiply ``r`` by the power of two that brings ``max|r|`` into [0.5, 1) if it is below.

    The Sharpe ratio, skewness and kurtosis are scale-invariant, but squares and fourth
    powers of tiny values underflow (silently wrong Sharpe ratios from |r| ~ 1e-157, false
    "zero volatility" below, division by zero in the kurtosis from |r| ~ 1e-81). Scaling by
    a power of two is exact in floating point, so ordinary inputs give bit-identical
    results. Large values are not scaled down: their overflow raises.
    """
    exponent = int(np.frexp(np.max(np.abs(r)))[1]) if r.size else 0
    return np.ldexp(r, -exponent) if exponent < 0 else r


_OVERFLOW_MESSAGE = (
    "the sample moments of returns overflow float64; values this large are not per-period returns."
)


# A constant series whose value is not exactly representable (e.g. ``[0.01] * 20``) has a
# floating-point ``np.std`` of a few ``eps * |value|`` instead of 0: numpy's pairwise
# summation leaves the mean off by up to ~3 eps relative (measured over
# n = 2..1e6). 1000 eps (~2.2e-13) gives a ~300x margin over that rounding noise
# while staying ~1e9 below any economically meaningful volatility-to-level ratio.
_ZERO_VOLATILITY_RTOL = 1000.0 * float(np.finfo(np.float64).eps)


def _is_zero_volatility(std: float, r: npt.NDArray[np.float64]) -> bool:
    """Return True if ``std`` is indistinguishable from rounding noise at the scale of ``r``.

    The scale is ``max |r_t|`` (exactly ``|c|`` for a constant series ``c``), so the test
    is invariant to rescaling the returns and also covers an all-zero series.
    """
    return std <= _ZERO_VOLATILITY_RTOL * float(np.max(np.abs(r)))


def annualize_sharpe(sharpe_ratio: float, periods_per_year: float) -> float:
    """Annualize a per-period Sharpe ratio under the IID assumption.

    ``SR_annual = SR * sqrt(periods_per_year)``. Ignores serial correlation; see
    Lo (2002) for the autocorrelation-adjusted version.

    Parameters
    ----------
    sharpe_ratio : float
        Per-period Sharpe ratio.
    periods_per_year : float
        Number of return periods per year (252 for daily, 52 weekly, 12 monthly).

    Returns
    -------
    float
        The annualized Sharpe ratio.

    References
    ----------
    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4).

    Examples
    --------
    >>> annualize_sharpe(0.1, 252) == 0.1 * 252 ** 0.5
    True

    """
    sr = check_finite_float(sharpe_ratio, "sharpe_ratio")
    q = check_finite_float(periods_per_year, "periods_per_year")
    if not q > 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}.")
    annual = sr * math.sqrt(q)
    if not math.isfinite(annual):
        raise ValueError(
            f"the annualized Sharpe ratio overflows float64 (sharpe_ratio={sharpe_ratio!r})."
        )
    return annual


def _eta(q: int, rho: npt.ArrayLike) -> float:
    """Lo (2002) annualization factor ``eta(q)`` from autocorrelations ``rho_1..rho_m``.

    ``eta(q) = q / sqrt(q + 2 * sum_{k=1}^{m} (q - k) * rho_k)`` with ``m <= q - 1``;
    autocorrelations beyond lag ``m`` are treated as zero. With all ``rho_k = 0`` it
    equals ``sqrt(q)``.
    """
    rho_arr = np.asarray(rho, dtype=np.float64).reshape(-1)
    lags = np.arange(1, rho_arr.shape[0] + 1, dtype=np.float64)
    if rho_arr.shape[0] > q - 1:
        raise ValueError(f"at most q - 1 = {q - 1} autocorrelations enter eta(q).")
    variance_ratio = q + 2.0 * float(np.sum((q - lags) * rho_arr))
    if not variance_ratio > 0.0:
        raise ValueError(
            "Non-positive variance of aggregated returns implied by the autocorrelations "
            f"(q + 2 * sum((q - k) * rho_k) = {variance_ratio:.6g}); use a smaller max_lag."
        )
    return float(q / np.sqrt(variance_ratio))


def _autocorrelations(r: npt.NDArray[np.float64], max_lag: int) -> npt.NDArray[np.float64]:
    """Sample autocorrelations ``rho_1..rho_max_lag`` (standard biased estimator).

    ``rho_k = sum_t (r_t - mean)(r_{t+k} - mean) / sum_t (r_t - mean)^2``; dividing by the
    full-sample sum of squares keeps the autocorrelation sequence positive semi-definite.
    """
    # Scale-invariant: exact power-of-two scaling avoids underflow of the products.
    scaled = _scale_up_small(r)
    centered = scaled - scaled.mean()
    denom = float(np.dot(centered, centered))
    n_obs = r.shape[0]
    return np.array(
        [float(np.dot(centered[: n_obs - k], centered[k:])) / denom for k in range(1, max_lag + 1)],
        dtype=np.float64,
    )


def annualize_sharpe_lo(
    returns: ReturnsLike, periods_per_year: int, max_lag: int | None = None
) -> float:
    """Annualized Sharpe ratio adjusted for serial correlation (Lo 2002).

    Computes the per-period Sharpe ratio of ``returns`` and scales it to ``q`` periods
    with Lo's factor instead of ``sqrt(q)``:

    ``SR(q) = eta(q) * SR``,  ``eta(q) = q / sqrt(q + 2 * sum_{k=1}^{q-1} (q - k) * rho_k)``

    where ``rho_k`` is the lag-``k`` sample autocorrelation of the returns. Positive
    autocorrelation (e.g. smoothed or illiquid returns) gives a smaller annualized Sharpe
    ratio than the IID rule ``sqrt(q) * SR``; negative autocorrelation a larger one.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns.
    periods_per_year : int
        Aggregation horizon ``q`` in periods (252 for daily, 52 weekly, 12 monthly).
        Must be a positive integer.
    max_lag : int or None, default None
        Number of autocorrelations ``m`` used in the sum; ``rho_k`` for ``k > m`` is set to
        zero. Defaults to ``q - 1`` (the full sum). ``0`` gives the IID rule. Must satisfy
        ``0 <= max_lag <= q - 1`` and ``max_lag < n_observations``. Long horizons with
        short samples give noisy estimates: consider a small ``max_lag``.

    Returns
    -------
    float
        Annualized (``q``-period) Sharpe ratio.

    Raises
    ------
    ValueError
        On invalid returns (fewer than 2 observations, non-finite values, zero
        volatility), an invalid ``periods_per_year`` or ``max_lag``, or when the
        estimated autocorrelations imply a non-positive variance of aggregated returns.

    References
    ----------
    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    section "Time aggregation" (non-IID returns).

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.01, 0.04, 240)
    >>> sr = sharpe_ratio(r)
    >>> annualize_sharpe_lo(r, 12, max_lag=0) == annualize_sharpe(sr, 12)
    True

    """
    q = check_int(periods_per_year, "periods_per_year", maximum=None)
    if q < 1:
        raise ValueError(f"periods_per_year must be positive, got {q}.")
    m = q - 1 if max_lag is None else max_lag
    if not 0 <= check_int(m, "max_lag", maximum=None) <= q - 1:
        raise ValueError(
            f"max_lag must be an integer in [0, periods_per_year - 1] = [0, {q - 1}], "
            f"got {max_lag!r}."
        )
    r = as_returns_array(returns)
    if m >= r.shape[0]:
        raise ValueError(
            f"max_lag = {m} needs more than {m} observations, got {r.shape[0]}; "
            "pass a smaller max_lag."
        )
    sr = sharpe_ratio(r)
    if m == 0:
        return annualize_sharpe(sr, q)
    return _eta(q, _autocorrelations(r, int(m))) * sr


def probabilistic_sharpe_ratio(
    returns: ReturnsLike, sr_benchmark: float = 0.0, method: SharpeStdErrorMethod = "mertens"
) -> float:
    """Probabilistic Sharpe Ratio (PSR).

    Probability that the true per-period Sharpe ratio exceeds ``sr_benchmark``, given
    the sample length and the skewness and kurtosis of the returns:

    ``PSR = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``

    where ``g3`` is the sample skewness and ``g4`` the sample non-excess kurtosis, both
    bias-corrected. The formula is ``Phi((SR - SR*) / sigma(SR))`` with the IID standard
    error of :func:`sharpe_std_error`; ``method="hac"`` uses its autocorrelation-robust one.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations (``"mertens"``) or 4
        (``"hac"``).
    sr_benchmark : float, default 0.0
        Benchmark Sharpe ratio ``SR*``, in the same per-period units.
    method : {"mertens", "hac"}, default "mertens"
        Standard error of the Sharpe ratio, as in :func:`sharpe_std_error`: ``"mertens"``
        is the formula of the paper, for IID returns; ``"hac"`` is valid under serial
        correlation and heteroskedasticity.

    Returns
    -------
    float
        PSR in [0, 1].

    Raises
    ------
    ValueError
        On invalid returns, an unknown ``method``, or if the estimated variance is not
        positive, which for ``"mertens"`` only happens for very short series
        (bias-corrected kurtosis below ``1 + g3^2``).

    Notes
    -----
    Read as a one-sided test of ``SR <= SR*``, the PSR is calibrated only asymptotically.
    Monte Carlo rates of ``PSR(0) > 0.95`` for returns with a true Sharpe ratio of 0
    (nominal 5 %; 20 000 replications, standard error 0.15 %):

    =======================  ==========  =======  =======  =======  =======
    returns                  method      T = 30   T = 60   T = 250  T = 1000
    =======================  ==========  =======  =======  =======  =======
    Gaussian                 mertens     4.7 %    4.8 %    5.0 %    5.0 %
    Gaussian                 hac         5.8 %    5.2 %    5.1 %    5.0 %
    AR(1), ``rho = 0.2``     mertens     8.6 %    8.9 %    9.0 %    8.8 %
    AR(1), ``rho = 0.2``     hac         6.0 %    5.3 %    5.1 %    4.7 %
    AR(1), ``rho = 0.5``     mertens     17.2 %   17.3 %   17.2 %   17.1 %
    AR(1), ``rho = 0.5``     hac         7.4 %    6.0 %    5.5 %    5.1 %
    =======================  ==========  =======  =======  =======  =======

    ``"hac"`` removes most of the size distortion due to autocorrelation, but it is itself
    liberal on short samples, the more so the stronger the autocorrelation.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2), Eq. (9).

    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    36-52. Standard error for non-IID returns (``method="hac"``).

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> 0.0 <= probabilistic_sharpe_ratio(r) <= 1.0
    True

    With positively autocorrelated returns the HAC standard error is larger, so the same
    Sharpe ratio is less significant:

    >>> from quantskeptic.data import ar1_returns
    >>> r = ar1_returns(1000, rho=0.3, mean=0.001, vol=0.01, seed=0)
    >>> probabilistic_sharpe_ratio(r, method="hac") < probabilistic_sharpe_ratio(r)
    True

    """
    benchmark = check_finite_float(sr_benchmark, "sr_benchmark")
    _check_std_error_method(method)
    r = as_returns_array(returns, min_obs=_STD_ERROR_MIN_OBS[method])
    return _psr_of_returns(r, benchmark, method)


def _check_std_error_method(method: object) -> None:
    """Raise ``ValueError`` unless ``method`` names a standard error of the Sharpe ratio."""
    if method not in _STD_ERROR_METHODS:
        raise ValueError(f"method must be one of {_STD_ERROR_METHODS}, got {method!r}.")


def _psr_of_returns(
    r: npt.NDArray[np.float64], sr_benchmark: float, method: SharpeStdErrorMethod
) -> float:
    """``Phi((SR - SR*) / sigma(SR))`` of validated returns, with the chosen standard error."""
    if method == "hac":
        with np.errstate(over="ignore"):  # as in _psr_from_moments
            z = (sharpe_ratio(r) - np.float64(sr_benchmark)) / _hac_std_error(r)
        return float(stats.norm.cdf(z))
    sr, skew, kurt = _sharpe_moments(r)
    return _psr_from_moments(sr, sr_benchmark, r.shape[0], skew, kurt)


def _psr_from_moments(
    sr: float, sr_benchmark: float, n_obs: float, skew: float, kurt: float
) -> float:
    """PSR from summary statistics: ``Phi((SR - SR*) * sqrt(T - 1) / sqrt(variance term))``.

    ``n_obs`` may be fractional (used to check the MinTRL inversion); ``kurt`` is the
    non-excess kurtosis. Bailey & López de Prado (2012), Eq. (9).
    """
    variance_term = _sharpe_variance_term(sr, skew, kurt)
    # A benchmark near the float64 limit gives z = +-inf, whose PSR of 1 or 0 is the
    # correct limit; only the overflow warning is silenced.
    with np.errstate(over="ignore"):
        z = (sr - sr_benchmark) * np.sqrt(n_obs - 1.0) / np.sqrt(variance_term)
    return float(stats.norm.cdf(z))


def _sharpe_moments(r: npt.NDArray[np.float64]) -> tuple[float, float, float]:
    """Return ``(SR, skewness, non-excess kurtosis)`` of validated returns.

    Skewness and kurtosis use the bias-corrected (``bias=False``) sample estimators: at
    small ``T`` they give a PSR whose size is closer to nominal than the plug-in moments
    (checked by Monte Carlo).
    """
    sr = sharpe_ratio(r)
    # Fourth powers underflow to 0 for |r| ~ 1e-81 (division by zero in scipy).
    scaled = _scale_up_small(r)
    with np.errstate(over="ignore", invalid="ignore"):  # overflow is checked just below
        skew = float(stats.skew(scaled, bias=False))
        kurt = float(stats.kurtosis(scaled, fisher=False, bias=False))
    if not (math.isfinite(skew) and math.isfinite(kurt)):
        # Fourth powers overflow from |r - mean| ~ 1e77 even when the mean and std do not.
        raise ValueError(_OVERFLOW_MESSAGE)
    return sr, skew, kurt


def _sharpe_variance_term(sr: float, skew: float, kurt: float) -> float:
    """``1 - g3 * SR + (g4 - 1) / 4 * SR^2`` (asymptotic variance of SR times T).

    ``kurt`` is the non-excess (Pearson) kurtosis. The term equals
    ``(1 - g3 * SR / 2)^2 + (g4 - 1 - g3^2) / 4 * SR^2``, so it can only be non-positive
    when ``g4 < 1 + g3^2``: impossible for plug-in moments (Pearson's inequality), rare
    for bias-corrected ones and only at very small ``T``. Raises ``ValueError``
    then.
    """
    variance_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if not variance_term > 0.0:
        raise ValueError(
            "Non-positive variance term 1 - g3*SR + (g4 - 1)/4*SR^2; the moment-based "
            "approximation of the Sharpe ratio variance is not valid for these returns "
            f"(bias-corrected kurtosis {kurt:.4g} < 1 + skewness^2 = {1.0 + skew**2:.4g}, "
            "which happens only for very short series). Use a longer track record."
        )
    return variance_term


def sharpe_std_error(returns: ReturnsLike, method: SharpeStdErrorMethod = "mertens") -> float:
    """Compute the standard error of the per-period Sharpe ratio.

    - ``method="mertens"`` (default): asymptotic standard error for IID returns with
      arbitrary skewness and kurtosis (Mertens 2002; Opdyke 2007), in the form used by
      Bailey & López de Prado (2012):

      ``sigma(SR) = sqrt((1 - g3 * SR + (g4 - 1) / 4 * SR^2) / (T - 1))``

      where ``SR`` is the per-period sample Sharpe ratio, ``g3`` the sample skewness and
      ``g4`` the sample **non-excess** (Pearson) kurtosis (3 for a Gaussian), both
      bias-corrected. For Gaussian returns it reduces to Lo's (2002) IID result
      ``sqrt((1 + SR^2 / 2) / (T - 1))``. Serial correlation is not accounted for.
    - ``method="hac"``: Lo's (2002) GMM standard error, valid under serial correlation,
      heteroskedasticity and fat tails. By the delta method, ``sigma(SR)^2 = g' Psi g / T``
      with ``g = (gamma / sigma^3, -mu / (2 sigma^3))`` the gradient of
      ``mu / sqrt(gamma - mu^2)`` with respect to ``(mu, gamma = E[r^2])`` and ``Psi`` the
      long-run covariance of ``(r - mu, r^2 - gamma)``, estimated with the same prewhitened
      Quadratic Spectral kernel and Andrews (1991) bandwidth as
      :func:`sharpe_ratio_difference_test` (Ledoit & Wolf 2008), times ``T / (T - 2)``.
      For IID returns it agrees with ``"mertens"`` up to ``O(1/T)``; with
      positively autocorrelated returns it is larger.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations (``"mertens"``) or 4
        (``"hac"``).
    method : {"mertens", "hac"}, default "mertens"
        Variance estimator.

    Returns
    -------
    float
        Standard error of the per-period Sharpe ratio (same units as ``sharpe_ratio``).

    Raises
    ------
    ValueError
        On invalid returns (too few observations, non-finite values, zero volatility),
        an unknown ``method``, or if the estimated variance is not positive: for
        ``"mertens"`` this only happens for very short series (bias-corrected kurtosis below
        ``1 + g3^2``), for ``"hac"`` only through rounding.

    Notes
    -----
    The ``"hac"`` variance uses the ``1/T`` moments of Lo (2002) and Ledoit & Wolf (2008);
    the Sharpe ratio itself uses ``T - 1`` (METHODS §1), a difference of order ``1/T``.
    Lo (2002) estimates ``Psi`` with the Newey & West (1987) kernel; the library uses
    the prewhitened QS kernel of its Sharpe difference test for consistency. For
    Gaussian AR(1) returns with coefficient ``rho``, the asymptotic variance is
    ``(1 + rho) / (1 - rho) + SR^2 (1 + rho^2) / (2 (1 - rho^2))`` (tested).

    References
    ----------
    Mertens, E. (2002). Comments on variance of the IID estimator in Lo (2002).
    Working paper, University of Basel.

    Opdyke, J. D. (2007). Comparing Sharpe ratios: so where are the p-values?
    Journal of Asset Management 8(5).

    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2). The variance term is the denominator of Eq. (9).

    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    36-52. GMM estimator for non-IID returns.

    Ledoit, O. & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe
    Ratio. Journal of Empirical Finance 15(5), 850-859. Section 3.1.

    Andrews, D. W. K. & Monahan, J. C. (1992). An Improved Heteroskedasticity and
    Autocorrelation Consistent Covariance Matrix Estimator. Econometrica 60(4), 953-966.

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.0005, 0.01, 2520)
    >>> se = sharpe_std_error(r)
    >>> bool(abs(se - np.sqrt(1.0 / 2519)) < 1e-3)
    True
    >>> bool(abs(sharpe_std_error(r, method="hac") / se - 1.0) < 0.1)
    True

    """
    _check_std_error_method(method)
    r = as_returns_array(returns, min_obs=_STD_ERROR_MIN_OBS[method])
    if method == "hac":
        sharpe_ratio(r)  # rejects zero volatility and overflowing moments
        return _hac_std_error(r)
    sr, skew, kurt = _sharpe_moments(r)
    variance_term = _sharpe_variance_term(sr, skew, kurt)
    return float(np.sqrt(variance_term / (r.shape[0] - 1)))


def _hac_std_error(r: npt.NDArray[np.float64]) -> float:
    """HAC standard error of the Sharpe ratio of returns that ``sharpe_ratio`` accepts."""
    variance = _hac_sharpe_variance(_normalize_scale(r))
    # The QS-kernel estimate is positive semi-definite, so only rounding of a singular
    # long-run covariance could give 0 (never observed in fuzzing); refuse it rather than
    # return a zero standard error.
    if not variance > 0.0:
        raise ValueError(
            "the HAC variance of the Sharpe ratio is not positive for these returns; "
            "use method='mertens' or a longer track record."
        )
    return math.sqrt(variance)


def _hac_sharpe_variance(x: npt.NDArray[np.float64]) -> float:
    """``Var(SR)`` by the HAC delta method, Lo (2002) GMM with the Ledoit-Wolf estimator.

    ``f(mu, gamma) = mu / sqrt(gamma - mu^2)``, ``Var = grad f' Psi grad f / T`` with ``Psi``
    the long-run covariance of ``(x - mu, x^2 - gamma)``. ``x`` is scaled to ``max|x|`` in
    ``[0.5, 1)`` (the Sharpe ratio is scale-invariant), so fourth moments stay finite.
    """
    n_obs = x.shape[0]
    mu = float(x.mean())
    gamma = float(np.mean(x * x))
    y = np.column_stack([x - mu, x * x - gamma])
    denom = (gamma - mu**2) ** 1.5  # 1/T variance, as Lo (2002) and Ledoit & Wolf (2008)
    gradient = np.array([gamma / denom, -mu / (2.0 * denom)])
    # Same column standardization as the Ledoit-Wolf test: the prewhitening cap and
    # the bandwidth rule then see unit-free columns. Psi transforms as D Psi D. A constant
    # |x| gives an all-zero second column, which keeps scale 1.
    col_scale = np.sqrt(np.mean(y * y, axis=0))
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    gradient = gradient * col_scale
    psi, _ = _hac_long_run_covariance(y / col_scale)
    psi *= n_obs / (n_obs - 2.0)  # small-sample factor, 2 estimated moments
    return float(gradient @ psi @ gradient / n_obs)


def minimum_track_record_length(
    returns: ReturnsLike,
    sr_benchmark: float = 0.0,
    alpha: float = 0.05,
    method: SharpeStdErrorMethod = "mertens",
) -> float:
    """Minimum Track Record Length (MinTRL).

    Number of observations needed for the observed Sharpe ratio to exceed
    ``sr_benchmark`` with confidence ``1 - alpha``, i.e. the track-record length ``T`` at
    which the Probabilistic Sharpe Ratio reaches ``1 - alpha`` for the same sample
    moments:

    ``MinTRL = 1 + (1 - g3 * SR + (g4 - 1) / 4 * SR^2) * (z_alpha / (SR - SR*))^2``

    with ``z_alpha = Phi^-1(1 - alpha)`` (one-sided), ``SR`` the per-period sample Sharpe
    ratio, ``g3`` the sample skewness and ``g4`` the sample **non-excess** kurtosis, both
    bias-corrected. It assumes IID returns: positive autocorrelation makes it too short.

    ``method="hac"`` uses the autocorrelation-robust variance of :func:`sharpe_std_error`.
    That variance decreases as ``V / n`` with the track-record length ``n``, where ``V`` is
    the long-run variance of the Sharpe ratio, estimated by ``T * sigma_HAC(SR)^2`` on the
    ``T`` observations of ``returns``. Hence

    ``MinTRL = max(1, T * sigma_HAC(SR)^2 * (z_alpha / (SR - SR*))^2)``,

    which is at most ``T`` exactly when ``probabilistic_sharpe_ratio(returns, SR*,
    method="hac") >= 1 - alpha``.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations (``"mertens"``) or 4
        (``"hac"``).
    sr_benchmark : float, default 0.0
        Benchmark Sharpe ratio ``SR*``, in the same per-period units.
    alpha : float, default 0.05
        One-sided significance level, in (0, 1).
    method : {"mertens", "hac"}, default "mertens"
        Variance of the Sharpe ratio, as in :func:`sharpe_std_error`.

    Returns
    -------
    float
        MinTRL in number of observations (periods of the input returns, not years),
        not rounded. Returns ``math.inf`` when ``SR <= SR*``: no track record, however
        long, makes the observed Sharpe ratio significantly larger than the benchmark.

    Raises
    ------
    ValueError
        On invalid returns, ``alpha`` outside (0, 1), an unknown ``method``, a
        non-positive variance of the Sharpe ratio, or a Sharpe ratio so close above
        ``sr_benchmark`` that the result overflows.

    Notes
    -----
    The ``"hac"`` version is an extension of the paper, which only treats IID returns. The
    ``V / n`` law holds up to a relative error of order ``1 / n``, so the result is meaningful
    only if it is long compared with the memory of the returns. ``V`` itself is estimated
    from ``T`` observations, which makes the HAC version noisier than the default one.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2), section on the minimum track record length.

    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4),
    36-52. Variance for non-IID returns (``method="hac"``).

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> mintrl = minimum_track_record_length(r)
    >>> bool(mintrl > 1.0)
    True
    >>> minimum_track_record_length(-r)
    inf

    Positively autocorrelated returns need a longer track record than the IID formula says:

    >>> from quantskeptic.data import ar1_returns
    >>> r = ar1_returns(1000, rho=0.3, mean=0.001, vol=0.01, seed=0)
    >>> minimum_track_record_length(r, method="hac") > minimum_track_record_length(r)
    True

    """
    level = check_finite_float(alpha, "alpha")
    if not 0.0 < level < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    benchmark = check_finite_float(sr_benchmark, "sr_benchmark")
    _check_std_error_method(method)
    r = as_returns_array(returns, min_obs=_STD_ERROR_MIN_OBS[method])
    if method == "hac":
        sr = sharpe_ratio(r)
        long_run_variance = r.shape[0] * _hac_std_error(r) ** 2
    else:
        sr, skew, kurt = _sharpe_moments(r)
        variance_term = _sharpe_variance_term(sr, skew, kurt)
    if sr <= benchmark:
        return math.inf
    # isf(alpha) rather than ppf(1 - alpha): 1 - alpha rounds to 1 (z = inf) for
    # alpha < 1.1e-16, while isf stays finite down to the smallest subnormal.
    z_alpha = float(stats.norm.isf(level))
    ratio = z_alpha / (sr - benchmark)
    squared = ratio * ratio  # not ratio**2, which raises OverflowError instead of giving inf
    if method == "hac":
        mintrl = max(1.0, long_run_variance * squared)
    else:
        mintrl = 1.0 + variance_term * squared
    if not math.isfinite(mintrl):
        raise ValueError(
            "the minimum track record length overflows float64: the Sharpe ratio exceeds "
            f"sr_benchmark by only {sr - benchmark:.3g}."
        )
    return mintrl
