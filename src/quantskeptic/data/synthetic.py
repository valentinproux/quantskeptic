"""Synthetic return generators for tests, examples and Monte Carlo studies."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy import signal

from quantskeptic._validation import SeedLike, check_seed

__all__ = [
    "ar1_returns",
    "gaussian_returns",
    "noise_strategies",
    "skewed_returns",
    "student_t_returns",
]


def _check_n_obs_and_vol(n_obs: int, vol: float) -> None:
    if isinstance(n_obs, bool) or not isinstance(n_obs, int | np.integer) or n_obs < 1:
        raise ValueError(f"n_obs must be an integer >= 1, got {n_obs!r}.")
    if not vol >= 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")


def gaussian_returns(
    n_obs: int, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """IID Gaussian per-period returns.

    Parameters
    ----------
    n_obs : int
        Number of observations (>= 1).
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Per-period standard deviation (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs,)

    References
    ----------
    Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4)
    (IID normal returns: the baseline under which the Sharpe ratio's sampling
    distribution is derived).

    Examples
    --------
    >>> gaussian_returns(5, seed=0).shape
    (5,)

    """
    if n_obs < 1:
        raise ValueError(f"n_obs must be >= 1, got {n_obs}.")
    if vol < 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")
    rng = check_seed(seed)
    return rng.normal(loc=mean, scale=vol, size=n_obs)


def noise_strategies(
    n_obs: int, n_strategies: int, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """Matrix of independent zero-mean strategy returns (no true edge).

    The canonical null hypothesis for overfitting studies: any apparent skill of the
    best column is pure selection bias.

    Parameters
    ----------
    n_obs : int
        Number of periods (rows, >= 1).
    n_strategies : int
        Number of strategies / trials (columns, >= 1).
    vol : float, default 0.01
        Per-period standard deviation of every strategy.
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs, n_strategies)

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5) (independent no-skill trials as the null of selection bias).

    Examples
    --------
    >>> noise_strategies(250, 10, seed=1).shape
    (250, 10)

    """
    if n_obs < 1 or n_strategies < 1:
        raise ValueError(f"n_obs and n_strategies must be >= 1, got {n_obs} and {n_strategies}.")
    if vol < 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")
    rng = check_seed(seed)
    return rng.normal(loc=0.0, scale=vol, size=(n_obs, n_strategies))


def student_t_returns(
    n_obs: int, df: float, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """IID fat-tailed returns from a Student-t distribution with a target mean and volatility.

    A standard Student-t variable with ``df`` degrees of freedom has variance
    ``df / (df - 2)``; it is rescaled to unit variance (the "standardized t" of
    Bollerslev 1987), then multiplied by ``vol`` and shifted by ``mean``. The excess
    kurtosis is ``6 / (df - 4)`` for ``df > 4`` (non-excess: ``3 + 6 / (df - 4)``) and
    infinite for ``2 < df <= 4``. Skewness is 0.

    Parameters
    ----------
    n_obs : int
        Number of observations (>= 1).
    df : float
        Degrees of freedom, ``> 2`` so that the variance is finite. Smaller is fatter.
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Per-period standard deviation (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs,)

    Raises
    ------
    ValueError
        If ``n_obs < 1``, ``vol < 0`` or ``df <= 2``.

    References
    ----------
    Bollerslev, T. (1987). A Conditionally Heteroskedastic Time Series Model for
    Speculative Prices and Rates of Return. Review of Economics and Statistics 69(3).

    Examples
    --------
    >>> r = student_t_returns(100_000, df=5, mean=0.001, vol=0.02, seed=0)
    >>> bool(abs(r.std() - 0.02) < 1e-3)
    True

    """
    _check_n_obs_and_vol(n_obs, vol)
    if not df > 2:
        raise ValueError(f"df must be > 2 for a finite variance, got {df}.")
    rng = check_seed(seed)
    unit_variance = rng.standard_t(df, size=int(n_obs)) * math.sqrt((df - 2.0) / df)
    return mean + vol * unit_variance


def ar1_returns(
    n_obs: int, rho: float, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """Stationary Gaussian AR(1) returns with a target mean and unconditional volatility.

    ``r_t - mean = rho * (r_{t-1} - mean) + e_t`` with ``e_t ~ N(0, vol^2 (1 - rho^2))``.
    The first observation is drawn from the stationary distribution ``N(mean, vol^2)``, so
    the whole path is stationary (no burn-in needed): ``std(r_t) = vol`` and
    ``corr(r_t, r_{t+k}) = rho^k`` for every ``t``.

    Parameters
    ----------
    n_obs : int
        Number of observations (>= 1).
    rho : float
        Lag-1 autocorrelation, ``-1 < rho < 1``.
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Unconditional per-period standard deviation (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs,)

    Raises
    ------
    ValueError
        If ``n_obs < 1``, ``vol < 0`` or ``|rho| >= 1``.

    References
    ----------
    Hamilton, J. D. (1994). Time Series Analysis. Princeton University Press, ch. 3
    (stationary AR(1): variance and autocorrelations).

    Examples
    --------
    >>> r = ar1_returns(100_000, rho=0.3, seed=0)
    >>> bool(abs(np.corrcoef(r[:-1], r[1:])[0, 1] - 0.3) < 0.02)
    True

    """
    _check_n_obs_and_vol(n_obs, vol)
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must be in (-1, 1) for a stationary AR(1), got {rho}.")
    rng = check_seed(seed)
    shocks = rng.standard_normal(int(n_obs))
    # x_0 = z_0 ~ N(0, 1) (stationary start); x_t = rho * x_{t-1} + sqrt(1 - rho^2) * z_t
    # keeps Var(x_t) = 1 for every t.
    shocks[1:] *= math.sqrt(1.0 - rho**2)
    unit_ar1 = np.asarray(signal.lfilter([1.0], [1.0, -rho], shocks), dtype=np.float64)
    return mean + vol * unit_ar1


def _skew_mixture_parameters(
    skew: float, mean: float, vol: float, jump_prob: float
) -> tuple[float, float, float]:
    """Parameters ``(base_mean, jump, component_vol)`` of the skewed mixture.

    Mixture ``p * N(base_mean + jump, s^2) + (1 - p) * N(base_mean, s^2)``. With
    ``v = p (1 - p) jump^2 / vol^2`` the share of variance due to jumps:
    mean ``= base_mean + p * jump``, variance ``= s^2 + p (1 - p) jump^2``, and third
    central moment ``= p (1 - p) (1 - 2p) jump^3`` (the common ``s^2`` terms cancel), so
    skewness ``= sign(jump) * (1 - 2p) / sqrt(p (1 - p)) * v^(3/2)``; solved here for ``v``.
    """
    v = (abs(skew) * math.sqrt(jump_prob * (1.0 - jump_prob)) / (1.0 - 2.0 * jump_prob)) ** (
        2.0 / 3.0
    )
    jump = math.copysign(vol * math.sqrt(v / (jump_prob * (1.0 - jump_prob))), skew)
    return mean - jump_prob * jump, jump, vol * math.sqrt(1.0 - v)


def skewed_returns(
    n_obs: int,
    skew: float,
    mean: float = 0.0,
    vol: float = 0.01,
    jump_prob: float = 0.05,
    seed: SeedLike = None,
) -> npt.NDArray[np.float64]:
    """IID skewed returns from a two-component Gaussian "jump" mixture.

    Each period is drawn from ``N(base_mean + jump, s^2)`` with probability ``jump_prob``
    (a rare jump: a crash when ``skew < 0``) and from ``N(base_mean, s^2)`` otherwise.
    ``base_mean``, ``jump`` and ``s`` are solved in closed form so that the distribution
    has exactly the requested mean, standard deviation and skewness. The kurtosis is not
    free: it follows from ``skew`` and ``jump_prob`` (larger ``|skew|`` gives fatter tails).
    ``skew = 0`` gives Gaussian returns.

    Parameters
    ----------
    n_obs : int
        Number of observations (>= 1).
    skew : float
        Target skewness. Must satisfy
        ``|skew| < (1 - 2 * jump_prob) / sqrt(jump_prob * (1 - jump_prob))``
        (about 4.13 for the default ``jump_prob = 0.05``).
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Per-period standard deviation (>= 0).
    jump_prob : float, default 0.05
        Probability of the jump component, in ``(0, 0.5)``.
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_obs,)

    Raises
    ------
    ValueError
        If ``n_obs < 1``, ``vol < 0``, ``jump_prob`` is outside ``(0, 0.5)`` or ``|skew|``
        is not attainable for this ``jump_prob``.

    References
    ----------
    McLachlan, G. & Peel, D. (2000). Finite Mixture Models. Wiley (moments of finite
    normal mixtures).

    Examples
    --------
    >>> from scipy import stats
    >>> r = skewed_returns(200_000, skew=-1.0, vol=0.02, seed=0)
    >>> bool(abs(stats.skew(r) + 1.0) < 0.1)
    True

    """
    _check_n_obs_and_vol(n_obs, vol)
    if not 0.0 < jump_prob < 0.5:
        raise ValueError(f"jump_prob must be in (0, 0.5), got {jump_prob}.")
    max_skew = (1.0 - 2.0 * jump_prob) / math.sqrt(jump_prob * (1.0 - jump_prob))
    if not abs(skew) < max_skew:
        raise ValueError(
            f"|skew| must be < {max_skew:.4g} for jump_prob = {jump_prob}, got {skew}; "
            "use a smaller jump_prob for more extreme skewness."
        )
    base_mean, jump, component_vol = _skew_mixture_parameters(skew, mean, vol, jump_prob)
    rng = check_seed(seed)
    is_jump = rng.random(int(n_obs)) < jump_prob
    return base_mean + jump * is_jump + component_vol * rng.standard_normal(int(n_obs))
