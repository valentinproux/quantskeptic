"""Sharpe ratio statistics.

All functions work on per-period, non-annualized excess returns (see DECISIONS.md D2).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from quantskeptic._validation import ReturnsLike, as_returns_array

__all__ = ["annualize_sharpe", "probabilistic_sharpe_ratio", "sharpe_ratio"]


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
    sr = sharpe_ratio(r)
    n_obs = r.shape[0]
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    variance_term = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if variance_term <= 0.0:
        raise ValueError(
            "Non-positive variance term in the PSR denominator; the moment-based "
            "approximation is not valid for these returns."
        )
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(variance_term)
    return float(stats.norm.cdf(z))
