"""Selection-bias-adjusted Sharpe ratio statistics (Bailey & López de Prado 2014)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

__all__ = ["expected_max_sharpe"]


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Compute the expected maximum Sharpe ratio over ``n_trials`` no-skill trials.

    Approximation used by the Deflated Sharpe Ratio for the expected maximum of
    ``N`` independent estimated Sharpe ratios whose true value is 0 and whose variance
    across trials is ``V``:

    ``SR_0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))``

    with ``gamma`` the Euler–Mascheroni constant and ``Phi^-1`` the standard normal
    quantile function. ``SR_0`` is the benchmark the best of ``N`` trials must beat to
    show skill beyond selection bias (it is the ``SR*`` of the DSR).

    The formula is an asymptotic (extreme-value) approximation of ``E[max of N
    normals]``. Against the exact value it is about +2.5 % high for ``N`` in 5–10,
    +0.9 % at ``N = 100``, +0.4 % at ``N = 1000``, and -7.9 % at ``N = 2`` (see
    DECISIONS.md D7); it is returned as published so that DSR values match the paper.

    Parameters
    ----------
    n_trials : int
        Number of (effectively) independent trials ``N`` (>= 1). For ``N = 1`` there is
        no selection, and 0 (the mean of a single no-skill trial) is returned.
    sr_variance : float
        Variance ``V`` of the estimated Sharpe ratios across trials (>= 0), in squared
        Sharpe units. The result is in the same (per-period or annualized) units as
        ``sqrt(V)``.

    Returns
    -------
    float
        Expected maximum Sharpe ratio ``SR_0`` (>= 0).

    Raises
    ------
    ValueError
        If ``n_trials`` is not an integer >= 1 or ``sr_variance`` is negative or not
        finite.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5), expected maximum Sharpe ratio under multiple trials.

    Examples
    --------
    >>> round(expected_max_sharpe(100, 1.0), 4)
    2.5306
    >>> expected_max_sharpe(1, 0.04)
    0.0

    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, int | np.integer) or n_trials < 1:
        raise ValueError(f"n_trials must be an integer >= 1, got {n_trials!r}.")
    if not (math.isfinite(sr_variance) and sr_variance >= 0.0):
        raise ValueError(f"sr_variance must be finite and non-negative, got {sr_variance}.")
    n = int(n_trials)
    if n == 1:
        # Phi^-1(1 - 1/1) = -inf: the formula is undefined, while the expected best of a
        # single no-skill trial is its mean, 0.
        return 0.0
    gamma = float(np.euler_gamma)
    z_mode = float(stats.norm.ppf(1.0 - 1.0 / n))
    z_tail = float(stats.norm.ppf(1.0 - 1.0 / (n * math.e)))
    return math.sqrt(sr_variance) * ((1.0 - gamma) * z_mode + gamma * z_tail)
