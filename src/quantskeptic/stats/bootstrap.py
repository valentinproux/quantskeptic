"""Stationary block bootstrap and bootstrap confidence intervals for the Sharpe ratio.

The IID bootstrap destroys serial dependence, so it understates the sampling variability of
a Sharpe ratio computed on autocorrelated returns. The stationary bootstrap of Politis &
Romano (1994) resamples blocks of random (geometric) length, keeping the dependence within
blocks while producing a stationary resampled series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quantskeptic._validation import (
    ReturnsLike,
    SeedLike,
    as_returns_array,
    check_finite_float,
    check_seed,
)
from quantskeptic.stats.sharpe import (
    _OVERFLOW_MESSAGE,
    _ZERO_VOLATILITY_RTOL,
    _scale_up_small,
    sharpe_ratio,
)

__all__ = [
    "SharpeConfidenceInterval",
    "optimal_block_length",
    "sharpe_ratio_confidence_interval",
    "stationary_bootstrap",
]

IntArray = npt.NDArray[np.intp]

# Resample Sharpe ratios are computed on chunks of at most this many index entries, so
# that memory stays bounded (~16 MB of indices and gathered returns) for any T.
_CHUNK_ENTRIES = 1_000_000


def _check_count(value: int, name: str, minimum: int) -> int:
    """Return ``value`` as an ``int`` in ``[minimum, intp max]``; reject bools and floats."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    upper = int(np.iinfo(np.intp).max)
    if not minimum <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{minimum}, {upper}], got {value!r}.")
    return int(value)


def _check_block_length(mean_block_length: float) -> float:
    length = check_finite_float(mean_block_length, "mean_block_length")
    if length < 1.0:
        raise ValueError(f"mean_block_length must be >= 1, got {mean_block_length!r}.")
    return length


def _stationary_indices(
    n_observations: int, n_rows: int, p: float, rng: np.random.Generator
) -> IntArray:
    """``(n_rows, n_observations)`` stationary-bootstrap indices with block probability ``p``.

    Position ``t`` starts a new block with probability ``p`` (always at ``t = 0``) at a
    uniform index; otherwise it continues the current block: ``I_t = I_{t-1} + 1 mod T``.
    So ``I_t = (start of the current block + offset in the block) mod T``.
    """
    starts = rng.integers(0, n_observations, size=(n_rows, n_observations))
    new_block = rng.random((n_rows, n_observations)) < p
    new_block[:, 0] = True
    positions = np.arange(n_observations)
    block_start = np.maximum.accumulate(np.where(new_block, positions, 0), axis=1)
    first = np.take_along_axis(starts, block_start, axis=1)
    return ((first + (positions - block_start)) % n_observations).astype(np.intp)


def stationary_bootstrap(
    n_observations: int,
    mean_block_length: float,
    n_bootstrap: int = 1000,
    seed: SeedLike = None,
) -> IntArray:
    """Draw the indices of stationary-bootstrap resamples of a series of length ``T``.

    Each resample is a concatenation of blocks of consecutive observations, wrapped
    circularly (index ``T`` is index 0). Block starts are uniform and block lengths are
    geometric with mean ``mean_block_length`` (a new block starts at each position with
    probability ``p = 1 / mean_block_length``), which makes the resampled series stationary.
    ``mean_block_length = 1`` is the IID bootstrap.

    Parameters
    ----------
    n_observations : int
        Length ``T`` of the series (``>= 1``).
    mean_block_length : float
        Expected block length ``1 / p`` (``>= 1``). It should grow with the dependence of
        the series; ``T ** (1/3)`` is the usual order of magnitude (see
        :func:`sharpe_ratio_confidence_interval`).
    n_bootstrap : int, default 1000
        Number of resamples (``>= 1``).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Integer indices in ``0 .. T - 1``, shape ``(n_bootstrap, n_observations)``; row ``b``
        resamples a series ``x`` as ``x[indices[b]]``.

    Raises
    ------
    ValueError
        If a count is not an integer in range or ``mean_block_length`` is not a finite
        number ``>= 1``.

    References
    ----------
    Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. Journal of the
    American Statistical Association 89(428), 1303-1313, section 2.

    Examples
    --------
    >>> idx = stationary_bootstrap(5, mean_block_length=2.0, n_bootstrap=3, seed=0)
    >>> idx.shape, bool(((idx >= 0) & (idx < 5)).all())
    ((3, 5), True)

    """
    n_obs = _check_count(n_observations, "n_observations", 1)
    length = _check_block_length(mean_block_length)
    n_boot = _check_count(n_bootstrap, "n_bootstrap", 1)
    rng = check_seed(seed)
    return _stationary_indices(n_obs, n_boot, 1.0 / length, rng)


# Politis & White (2004), section 3.2: autocorrelations are "insignificant" below
# c * sqrt(log10(T) / T) with c = 2, and K_T = max(5, sqrt(log10 T)) consecutive
# insignificant lags end the search for the bandwidth.
_PW_CRITICAL_CONSTANT = 2.0
_PW_MIN_INSIGNIFICANT_LAGS = 5


def _flat_top_window(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Trapezoidal flat-top lag window: 1 on ``|t| <= 1/2``, ``2(1 - |t|)`` up to 1, else 0."""
    a = np.abs(t)
    return np.where(a <= 0.5, 1.0, np.clip(2.0 * (1.0 - a), 0.0, None))


def optimal_block_length(returns: ReturnsLike) -> float:
    """Data-driven mean block length of the stationary bootstrap (Politis & White 2004).

    Estimates the block length that minimises the mean squared error of the stationary
    bootstrap estimate of the variance of the sample mean,

    ``b_opt = (2 G^2 / D_SB)^(1/3) * T^(1/3)``, ``D_SB = 2 g(0)^2``,

    ``g(0) = sum_{|k| <= M} lambda(k/M) R(k)``, ``G = sum_{|k| <= M} lambda(k/M) |k| R(k)``,

    with ``R(k)`` the sample autocovariances, ``lambda`` the trapezoidal flat-top lag window
    (1 on ``|t| <= 1/2``, ``2(1 - |t|)`` on ``1/2 < |t| <= 1``) and the bandwidth
    ``M = 2 m``, where ``m`` is the smallest positive lag such that the next
    ``K_T = max(5, sqrt(log10 T))`` sample autocorrelations are all below
    ``2 sqrt(log10(T) / T)`` in absolute value (``M`` is capped at
    ``min(ceil(sqrt(T)) + K_T, T - 1)``, also used when no such ``m`` exists). ``D_SB``
    includes the correction of Patton, Politis & White (2009). The result is capped at
    ``b_max = ceil(min(3 sqrt(T), T / 3))`` as in the authors' code, and floored at 1 (the
    IID bootstrap), since a mean block length below 1 is not defined.

    Use the result as ``mean_block_length`` of :func:`stationary_bootstrap`,
    :func:`sharpe_ratio_confidence_interval` or the data-snooping tests. It targets the
    variance of a mean; it is a reasonable, not optimal, choice for a Sharpe ratio.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period returns (at least 3, not constant).

    Returns
    -------
    float
        Estimated mean block length, in ``[1, b_max]``.

    Raises
    ------
    ValueError
        If the returns are invalid (non-finite, not 1-D, fewer than 3) or constant.

    References
    ----------
    Politis, D. N. & White, H. (2004). Automatic Block-Length Selection for the Dependent
    Bootstrap. Econometric Reviews 23(1), 53-70.
    Patton, A., Politis, D. N. & White, H. (2009). Correction to "Automatic Block-Length
    Selection for the Dependent Bootstrap". Econometric Reviews 28(4), 372-375.
    Politis, D. N. & Romano, J. P. (1995). Bias-corrected nonparametric spectral estimation.
    Journal of Time Series Analysis 16(1), 67-103 (flat-top lag windows).

    Examples
    --------
    >>> from quantskeptic.data import ar1_returns, gaussian_returns

    AR(1) returns with ``phi = 0.5`` (population value ``(2 phi / (1 - phi^2))^(2/3)
    T^(1/3) = 20.7``) and IID returns (population value 0, floored at 1):

    >>> round(optimal_block_length(ar1_returns(5000, rho=0.5, seed=0)), 1)
    18.0
    >>> optimal_block_length(gaussian_returns(5000, seed=0)) < 3
    True

    """
    x = as_returns_array(returns, min_obs=3)
    n_obs = x.shape[0]
    # Autocorrelations and the ratio G / g(0) are scale-invariant. Rescaling to unit
    # maximum before centring avoids overflow of the mean (values near the float64 limit)
    # and of the autocovariances, and their underflow at tiny scales.
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        raise ValueError("returns are constant: the block length is undefined.")
    unit = x / scale
    centred = unit - unit.mean()
    spread = float(np.max(np.abs(centred)))
    if spread == 0.0:
        raise ValueError("returns are constant: the block length is undefined.")
    centred = centred / spread

    k_n = max(_PW_MIN_INSIGNIFICANT_LAGS, math.ceil(math.sqrt(math.log10(n_obs))))
    m_max = min(math.ceil(math.sqrt(n_obs)) + k_n, n_obs - 1)
    b_max = math.ceil(min(3.0 * math.sqrt(n_obs), n_obs / 3.0))

    # R(k) = (1/T) sum_{t=0}^{T-1-k} e_t e_{t+k}, k = 0..m_max; R(0) >= 1/T since max |e| = 1.
    acov = np.array([centred[: n_obs - k] @ centred[k:] for k in range(m_max + 1)]) / n_obs
    insignificant = np.abs(acov[1:] / acov[0]) < _PW_CRITICAL_CONSTANT * math.sqrt(
        math.log10(n_obs) / n_obs
    )  # insignificant[j] refers to lag j + 1

    bandwidth = m_max
    for m in range(1, m_max - k_n + 1):
        if insignificant[m : m + k_n].all():  # lags m + 1 .. m + K_T
            bandwidth = min(2 * m, m_max)
            break

    lags = np.arange(1, bandwidth + 1, dtype=np.float64)
    weights = _flat_top_window(lags / bandwidth)
    g0 = acov[0] + 2.0 * float(np.sum(weights * acov[1 : bandwidth + 1]))
    big_g = 2.0 * float(np.sum(weights * lags * acov[1 : bandwidth + 1]))
    # (2 G^2 / D_SB)^(1/3) with D_SB = 2 g(0)^2 (PPW 2009) is |G / g(0)|^(2/3). The
    # flat-top estimate g(0) can be ~0 (or negative) on strongly anti-persistent data: the
    # formula then diverges and the cap b_max applies (inf from the division).
    with np.errstate(divide="ignore", over="ignore"):
        ratio = np.abs(np.float64(big_g) / np.float64(g0))
    b_opt = float(ratio ** (2.0 / 3.0)) * n_obs ** (1.0 / 3.0)
    return float(min(max(b_opt, 1.0), b_max))


@dataclass(frozen=True)
class SharpeConfidenceInterval:
    """Result of :func:`sharpe_ratio_confidence_interval`.

    Attributes
    ----------
    sharpe_ratio : float
        Per-period Sharpe ratio of the original sample.
    lower : float
        Lower bound of the percentile interval (per period).
    upper : float
        Upper bound of the percentile interval (per period).
    confidence : float
        Confidence level ``1 - alpha`` of the interval.
    std_error : float
        Standard deviation (``ddof=1``) of the bootstrap Sharpe ratios, a bootstrap
        estimate of the standard error of the Sharpe ratio (``0`` if ``n_bootstrap = 1``).
    mean_block_length : float
        Mean block length used by the stationary bootstrap.
    n_bootstrap : int
        Number of resamples.

    """

    sharpe_ratio: float
    lower: float
    upper: float
    confidence: float
    std_error: float
    mean_block_length: float
    n_bootstrap: int


def sharpe_ratio_confidence_interval(
    returns: ReturnsLike,
    confidence: float = 0.95,
    mean_block_length: float | None = None,
    n_bootstrap: int = 2000,
    seed: SeedLike = None,
) -> SharpeConfidenceInterval:
    """Stationary-bootstrap percentile confidence interval for the per-period Sharpe ratio.

    The returns are resampled ``n_bootstrap`` times with :func:`stationary_bootstrap`; the
    Sharpe ratio ``mean / std(ddof=1)`` of every resample gives the bootstrap distribution,
    whose ``alpha/2`` and ``1 - alpha/2`` quantiles (``alpha = 1 - confidence``, linear
    interpolation) are the interval bounds (percentile method). Blocks keep the serial
    dependence of the returns, so the interval stays valid under autocorrelation, where the
    IID bootstrap (``mean_block_length = 1``) and the IID standard error are too narrow.
    No normality is assumed: skewness and fat tails enter through the resamples.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns (at least 2).
    confidence : float, default 0.95
        Confidence level, in ``(0, 1)``.
    mean_block_length : float, optional
        Expected block length (``>= 1``). Default ``T ** (1/3)``, the rate that minimises
        the error of block-bootstrap variance estimates (Hall, Horowitz & Jing 1995; their
        rate for two-sided intervals, ``T ** (1/5)``, is shorter and keeps less of the
        dependence). Pass a longer block for strongly persistent returns, ``1`` for the IID
        bootstrap.
    n_bootstrap : int, default 2000
        Number of resamples (``>= 1``; at least 1000 is advisable for 95 % intervals).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    SharpeConfidenceInterval
        Sample Sharpe ratio, bounds, bootstrap standard error and the settings used.

    Raises
    ------
    ValueError
        On invalid returns (as :func:`sharpe_ratio`) or parameters, or if a resample has
        zero volatility (very short or nearly constant series), so that its Sharpe ratio
        is undefined.

    References
    ----------
    Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. Journal of the
    American Statistical Association 89(428), 1303-1313.
    Hall, P., Horowitz, J. L. & Jing, B.-Y. (1995). On blocking rules for the bootstrap
    with dependent data. Biometrika 82(3), 561-574.
    Efron, B. & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall,
    ch. 13 (percentile interval).

    Examples
    --------
    >>> from quantskeptic.data import ar1_returns
    >>> r = ar1_returns(1000, rho=0.3, mean=0.001, vol=0.01, seed=1)
    >>> ci = sharpe_ratio_confidence_interval(r, seed=2)
    >>> bool(ci.lower < ci.sharpe_ratio < ci.upper), round(ci.mean_block_length, 2)
    (True, 10.0)

    """
    sr = sharpe_ratio(returns)  # validates the returns (finite, >= 2, volatility, overflow)
    level = check_finite_float(confidence, "confidence")
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}.")
    r = _scale_up_small(as_returns_array(returns))
    n_obs = r.shape[0]
    length = (
        float(n_obs) ** (1.0 / 3.0)
        if mean_block_length is None
        else _check_block_length(mean_block_length)
    )
    n_boot = _check_count(n_bootstrap, "n_bootstrap", 1)
    rng = check_seed(seed)

    chunk = max(1, _CHUNK_ENTRIES // n_obs)
    sharpes = np.empty(n_boot)
    for first in range(0, n_boot, chunk):
        rows = min(chunk, n_boot - first)
        sample = r[_stationary_indices(n_obs, rows, 1.0 / length, rng)]
        with np.errstate(over="ignore", invalid="ignore"):  # overflow is checked below
            mean = sample.mean(axis=1)
            std = sample.std(axis=1, ddof=1)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError(_OVERFLOW_MESSAGE)
        # Same zero-volatility rule as sharpe_ratio, at the scale of each resample.
        if np.any(std <= _ZERO_VOLATILITY_RTOL * np.max(np.abs(sample), axis=1)):
            raise ValueError(
                "a bootstrap resample has zero volatility (series too short or nearly "
                "constant); the Sharpe ratio of that resample is undefined."
            )
        sharpes[first : first + rows] = mean / std
    alpha = 1.0 - level
    lower, upper = np.quantile(sharpes, [alpha / 2.0, 1.0 - alpha / 2.0])
    std_error = float(np.std(sharpes, ddof=1)) if n_boot > 1 else 0.0
    return SharpeConfidenceInterval(
        sharpe_ratio=sr,
        lower=float(lower),
        upper=float(upper),
        confidence=level,
        std_error=std_error,
        mean_block_length=length,
        n_bootstrap=n_boot,
    )
