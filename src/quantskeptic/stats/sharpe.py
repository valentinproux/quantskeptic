"""Sharpe ratio statistics.

All functions work on per-period, non-annualized excess returns (see DECISIONS.md D2).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy import stats

from quantskeptic._validation import ReturnsLike, as_returns_array

__all__ = [
    "annualize_sharpe",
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
        If there are fewer than 2 observations, non-finite values, or zero volatility.

    References
    ----------
    Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management 21(1).

    Examples
    --------
    >>> round(sharpe_ratio([0.01, 0.02, 0.03]), 6)
    2.0

    """
    r = as_returns_array(returns)
    std = float(np.std(r, ddof=1))
    if std == 0.0:
        raise ValueError("returns have zero volatility; the Sharpe ratio is undefined.")
    return float(np.mean(r)) / std


def annualize_sharpe(sharpe: float, periods_per_year: float) -> float:
    """Annualize a per-period Sharpe ratio under the IID assumption.

    ``SR_annual = SR * sqrt(periods_per_year)``. Ignores serial correlation; see
    Lo (2002) for the autocorrelation-adjusted version.

    Parameters
    ----------
    sharpe : float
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
    if not periods_per_year > 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}.")
    return float(sharpe) * float(np.sqrt(periods_per_year))


def probabilistic_sharpe_ratio(returns: ReturnsLike, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (PSR).

    Probability that the true per-period Sharpe ratio exceeds ``sr_benchmark``, given
    the sample length and the skewness and kurtosis of the returns:

    ``PSR = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``

    where ``g3`` is the sample skewness and ``g4`` the sample non-excess kurtosis.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations.
    sr_benchmark : float, default 0.0
        Benchmark Sharpe ratio ``SR*``, in the same per-period units.

    Returns
    -------
    float
        PSR in [0, 1].

    Raises
    ------
    ValueError
        On invalid returns or if the variance term of the denominator is not positive
        (extreme skewness / kurtosis combined with a large Sharpe ratio).

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2), Eq. (9).

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> 0.0 <= probabilistic_sharpe_ratio(r) <= 1.0
    True

    """
    r = as_returns_array(returns, min_obs=3)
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
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1.0) / np.sqrt(variance_term)
    return float(stats.norm.cdf(z))


def _sharpe_moments(r: npt.NDArray[np.float64]) -> tuple[float, float, float]:
    """Return ``(SR, skewness, non-excess kurtosis)`` of validated returns.

    Skewness and kurtosis use the bias-corrected (``bias=False``) sample estimators.
    """
    sr = sharpe_ratio(r)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    return sr, skew, kurt


def _sharpe_variance_term(sr: float, skew: float, kurt: float) -> float:
    """``1 - g3 * SR + (g4 - 1) / 4 * SR^2`` (asymptotic variance of SR times T).

    ``kurt`` is the non-excess (Pearson) kurtosis. Raises ``ValueError`` when the term
    is not positive, which can happen for tiny or extreme samples with the sample
    moment estimators.
    """
    variance_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if not variance_term > 0.0:
        raise ValueError(
            "Non-positive variance term 1 - g3*SR + (g4 - 1)/4*SR^2; the moment-based "
            "approximation of the Sharpe ratio variance is not valid for these returns."
        )
    return variance_term


def sharpe_std_error(returns: ReturnsLike) -> float:
    """Compute the standard error of the per-period Sharpe ratio under non-normal returns.

    Asymptotic standard error of the estimated Sharpe ratio for IID returns with
    arbitrary skewness and kurtosis (Mertens 2002; Opdyke 2007), in the form used by
    Bailey & López de Prado (2012):

    ``sigma(SR) = sqrt((1 - g3 * SR + (g4 - 1) / 4 * SR^2) / (T - 1))``

    where ``SR`` is the per-period sample Sharpe ratio, ``g3`` the sample skewness and
    ``g4`` the sample **non-excess** (Pearson) kurtosis (3 for a Gaussian), both
    bias-corrected. For Gaussian returns it reduces to Lo's (2002) IID result
    ``sqrt((1 + SR^2 / 2) / (T - 1))``. Serial correlation is not accounted for.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations.

    Returns
    -------
    float
        Standard error of the per-period Sharpe ratio (same units as ``sharpe_ratio``).

    Raises
    ------
    ValueError
        On invalid returns (fewer than 3 observations, non-finite values, zero
        volatility) or if the variance term is not positive (extreme skewness or
        kurtosis combined with a large Sharpe ratio).

    References
    ----------
    Mertens, E. (2002). Comments on variance of the IID estimator in Lo (2002).
    Working paper, University of Basel.

    Opdyke, J. D. (2007). Comparing Sharpe ratios: so where are the p-values?
    Journal of Asset Management 8(5).

    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2). The variance term is the denominator of Eq. (9).

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.0005, 0.01, 2520)
    >>> se = sharpe_std_error(r)
    >>> bool(abs(se - np.sqrt(1.0 / 2519)) < 1e-3)
    True

    """
    r = as_returns_array(returns, min_obs=3)
    sr, skew, kurt = _sharpe_moments(r)
    variance_term = _sharpe_variance_term(sr, skew, kurt)
    return float(np.sqrt(variance_term / (r.shape[0] - 1)))


def minimum_track_record_length(
    returns: ReturnsLike, sr_benchmark: float = 0.0, alpha: float = 0.05
) -> float:
    """Minimum Track Record Length (MinTRL).

    Number of observations needed for the observed Sharpe ratio to exceed
    ``sr_benchmark`` with confidence ``1 - alpha``, i.e. the track-record length ``T`` at
    which the Probabilistic Sharpe Ratio reaches ``1 - alpha`` for the same sample
    moments:

    ``MinTRL = 1 + (1 - g3 * SR + (g4 - 1) / 4 * SR^2) * (z_alpha / (SR - SR*))^2``

    with ``z_alpha = Phi^-1(1 - alpha)`` (one-sided), ``SR`` the per-period sample Sharpe
    ratio, ``g3`` the sample skewness and ``g4`` the sample **non-excess** kurtosis.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns. At least 3 observations.
    sr_benchmark : float, default 0.0
        Benchmark Sharpe ratio ``SR*``, in the same per-period units.
    alpha : float, default 0.05
        One-sided significance level, in (0, 1).

    Returns
    -------
    float
        MinTRL in number of observations (periods of the input returns, not years),
        not rounded. Returns ``math.inf`` when ``SR <= SR*``: no track record, however
        long, makes the observed Sharpe ratio significantly larger than the benchmark
        (see DECISIONS.md D6).

    Raises
    ------
    ValueError
        On invalid returns, ``alpha`` outside (0, 1), or a non-positive variance term.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk 15(2), section on the minimum track record length.

    Examples
    --------
    >>> import numpy as np
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> mintrl = minimum_track_record_length(r)
    >>> bool(mintrl > 1.0)
    True
    >>> minimum_track_record_length(-r)
    inf

    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    r = as_returns_array(returns, min_obs=3)
    sr, skew, kurt = _sharpe_moments(r)
    variance_term = _sharpe_variance_term(sr, skew, kurt)
    if sr <= sr_benchmark:
        return math.inf
    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    return 1.0 + variance_term * (z_alpha / (sr - sr_benchmark)) ** 2
