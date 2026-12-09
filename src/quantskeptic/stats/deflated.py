"""Selection-bias-adjusted Sharpe ratio statistics (Bailey & López de Prado 2014)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from quantskeptic._validation import (
    ReturnsLike,
    ReturnsMatrixLike,
    as_returns_array,
    as_returns_matrix,
    check_finite_float,
)
from quantskeptic.stats.sharpe import _psr_from_moments, _sharpe_moments, sharpe_ratio

__all__ = [
    "DeflatedSharpeResult",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "expected_max_sharpe",
]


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
    variance = check_finite_float(sr_variance, "sr_variance")
    if not variance >= 0.0:
        raise ValueError(f"sr_variance must be finite and non-negative, got {sr_variance}.")
    n = int(n_trials)
    if n == 1:
        # Phi^-1(1 - 1/1) = -inf: the formula is undefined, while the expected best of a
        # single no-skill trial is its mean, 0.
        return 0.0
    gamma = float(np.euler_gamma)
    # Upper-tail quantiles Phi^-1(1 - q) = isf(q): ``1 - 1/N`` rounds to 1.0 (ppf = inf)
    # once N > 2**53, while isf(1/N) stays accurate for any N.
    z_mode = float(stats.norm.isf(1.0 / n))
    z_tail = float(stats.norm.isf(1.0 / (n * math.e)))
    return math.sqrt(variance) * ((1.0 - gamma) * z_mode + gamma * z_tail)


def _deflated_sharpe_from_moments(
    sr: float,
    n_obs: float,
    skew: float,
    kurt: float,
    n_trials: int,
    sr_variance: float,
) -> tuple[float, float]:
    """Return ``(DSR, SR_0)`` from summary statistics of the selected strategy.

    ``DSR = PSR(SR_0)`` with ``SR_0 = expected_max_sharpe(n_trials, sr_variance)``;
    ``kurt`` is the non-excess kurtosis. Lets tests reproduce published examples that
    are stated in moments rather than return series.
    """
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    return _psr_from_moments(sr, sr0, n_obs, skew, kurt), sr0


def deflated_sharpe_ratio(returns: ReturnsLike, n_trials: int, sr_variance: float) -> float:
    """Deflated Sharpe Ratio (DSR) of a strategy selected among ``n_trials`` trials.

    The DSR is the Probabilistic Sharpe Ratio of the selected strategy measured against
    the Sharpe ratio that the best of ``n_trials`` no-skill trials would reach by luck
    alone, ``SR_0 = expected_max_sharpe(n_trials, sr_variance)``:

    ``DSR = Phi((SR - SR_0) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``

    where ``SR``, ``g3`` (skewness) and ``g4`` (non-excess kurtosis) are the sample
    statistics of ``returns`` (bias-corrected moments, DECISIONS.md D24) and ``T`` its
    length. It thus corrects the PSR for
    selection bias (multiple trials) as well as for non-normality and sample length.

    Because ``SR_0`` is the *expected* maximum, under the null (all trials without
    skill) the DSR of the best trial is centred near 0.5 and exceeds 0.95 far less
    often than 5 % when ``n_trials >= 10``: the test is conservative (DECISIONS.md D8).
    With ``n_trials = 1``, ``SR_0 = 0`` and the DSR equals the PSR against 0.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period excess returns of the selected strategy. At least 3 observations.
    n_trials : int
        Number of (effectively) independent trials ``N`` the strategy was selected from
        (>= 1).
    sr_variance : float
        Variance ``V`` of the per-period Sharpe ratios across the trials (>= 0), in the
        same per-period units as the Sharpe ratio of ``returns``. Annualized variances
        must be divided by ``periods_per_year`` first.

    Returns
    -------
    float
        DSR in [0, 1]: the probability that the true Sharpe ratio of the selected
        strategy exceeds the expected maximum of ``n_trials`` no-skill trials.

    Raises
    ------
    ValueError
        On invalid returns, invalid ``n_trials`` / ``sr_variance``, or if the variance
        term of the PSR denominator is not positive.

    See Also
    --------
    deflated_sharpe_ratio_from_trials : select the best column of a trial matrix and
        estimate ``n_trials`` and ``sr_variance`` from it.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5), definition of the DSR and its numerical example.

    Examples
    --------
    >>> import numpy as np
    >>> from quantskeptic import probabilistic_sharpe_ratio
    >>> r = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    >>> dsr = deflated_sharpe_ratio(r, n_trials=50, sr_variance=0.001)
    >>> 0.0 <= dsr <= probabilistic_sharpe_ratio(r)
    True

    """
    r = as_returns_array(returns, min_obs=3)
    sr, skew, kurt = _sharpe_moments(r)
    dsr, _ = _deflated_sharpe_from_moments(sr, r.shape[0], skew, kurt, n_trials, sr_variance)
    return dsr


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Result of :func:`deflated_sharpe_ratio_from_trials`.

    Attributes
    ----------
    deflated_sharpe_ratio : float
        DSR of the selected (best in-sample) trial, in [0, 1].
    best_index : int
        Column index of the selected trial (first one in case of ties).
    sharpe_ratio : float
        Per-period Sharpe ratio of the selected trial.
    expected_max_sharpe : float
        Benchmark ``SR_0``: expected maximum per-period Sharpe ratio of ``n_trials``
        no-skill trials.
    n_trials : int
        Number of trials ``N`` (columns of the input).
    sr_variance : float
        Sample variance (``ddof=1``) of the per-period Sharpe ratios across trials;
        0 when there is a single trial.

    """

    deflated_sharpe_ratio: float
    best_index: int
    sharpe_ratio: float
    expected_max_sharpe: float
    n_trials: int
    sr_variance: float


def deflated_sharpe_ratio_from_trials(trial_returns: ReturnsMatrixLike) -> DeflatedSharpeResult:
    """Deflated Sharpe Ratio of the best of several backtested trials.

    Convenience wrapper around :func:`deflated_sharpe_ratio`: computes the per-period
    Sharpe ratio of every column, selects the highest one, and deflates it using
    ``N`` = number of columns and ``V`` = sample variance (``ddof=1``) of the column
    Sharpe ratios.

    Treating every column as an independent trial is an assumption: correlated trials
    overstate the effective ``N`` (and so make the DSR more conservative). Use
    :func:`deflated_sharpe_ratio` directly with your own estimate of the effective
    number of trials when they are strongly correlated.

    Parameters
    ----------
    trial_returns : array-like of shape (n_observations, n_trials)
        Per-period excess returns, one column per trial (strategy configuration).
        At least 3 rows and 1 column; every column must have non-zero volatility.

    Returns
    -------
    DeflatedSharpeResult
        DSR, index and Sharpe ratio of the selected trial, ``SR_0``, ``N`` and ``V``.

    Raises
    ------
    ValueError
        On invalid input (not 2-D, too few rows, NaN/inf, a constant column) or if the
        variance term of the PSR denominator is not positive for the selected trial.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5).

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> res = deflated_sharpe_ratio_from_trials(noise_strategies(1000, 100, seed=0))
    >>> res.n_trials
    100
    >>> res.deflated_sharpe_ratio < 0.95  # the best of 100 noise strategies is not skill
    True

    """
    m = as_returns_matrix(trial_returns, min_obs=3, min_cols=1)
    sharpes = np.array([sharpe_ratio(m[:, j]) for j in range(m.shape[1])])
    n_trials = int(m.shape[1])
    # Cross-sectional variance of the trials' Sharpe ratios (Bailey & López de Prado
    # 2014, V[SR_n]); ddof=1 for an unbiased estimate. Undefined for one trial, where
    # SR_0 = 0 regardless, so 0 is used.
    sr_variance = float(np.var(sharpes, ddof=1)) if n_trials > 1 else 0.0
    best = int(np.argmax(sharpes))
    sr, skew, kurt = _sharpe_moments(m[:, best])
    dsr, sr0 = _deflated_sharpe_from_moments(sr, m.shape[0], skew, kurt, n_trials, sr_variance)
    return DeflatedSharpeResult(
        deflated_sharpe_ratio=dsr,
        best_index=best,
        sharpe_ratio=sr,
        expected_max_sharpe=sr0,
        n_trials=n_trials,
        sr_variance=sr_variance,
    )
