"""Synthetic return generators for tests, examples and Monte Carlo studies."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy import signal

from quantskeptic._validation import (
    ReturnsLike,
    SeedLike,
    as_returns_array,
    check_finite_float,
    check_int,
    check_seed,
)
from quantskeptic.backtest.vectorized import vectorized_backtest

__all__ = [
    "ar1_returns",
    "correlated_strategies",
    "garch_returns",
    "gaussian_returns",
    "noise_strategies",
    "random_signal_strategies",
    "skewed_returns",
    "student_t_returns",
]


def _check_n_observations_and_vol(n_observations: int, vol: float) -> None:
    check_int(n_observations, "n_observations", 1, maximum=None)
    if not check_finite_float(vol, "vol") >= 0:
        raise ValueError(f"vol must be non-negative, got {vol}.")


def _finite_output(returns: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Reject draws that overflowed (finite but huge ``mean`` / ``vol``, e.g. 1e308)."""
    if not np.all(np.isfinite(returns)):
        raise ValueError(
            "the generated returns overflow float64; use per-period mean and vol of a "
            "realistic magnitude."
        )
    return returns


def gaussian_returns(
    n_observations: int, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """IID Gaussian per-period returns.

    Parameters
    ----------
    n_observations : int
        Number of observations (>= 1).
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Per-period standard deviation (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_observations,)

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
    _check_n_observations_and_vol(n_observations, vol)
    mu = check_finite_float(mean, "mean")
    rng = check_seed(seed)
    return _finite_output(rng.normal(loc=mu, scale=vol, size=n_observations))


def noise_strategies(
    n_observations: int, n_strategies: int, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """Matrix of independent zero-mean strategy returns (no true edge).

    The canonical null hypothesis for overfitting studies: any apparent skill of the
    best column is pure selection bias.

    Parameters
    ----------
    n_observations : int
        Number of periods (rows, >= 1).
    n_strategies : int
        Number of strategies / trials (columns, >= 1).
    vol : float, default 0.01
        Per-period standard deviation of every strategy.
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_observations, n_strategies)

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
    _check_n_observations_and_vol(n_observations, vol)
    check_int(n_strategies, "n_strategies", 1, maximum=None)
    rng = check_seed(seed)
    return _finite_output(rng.normal(loc=0.0, scale=vol, size=(n_observations, n_strategies)))


def correlated_strategies(
    n_observations: int,
    n_strategies: int,
    correlation: float,
    vol: float = 0.01,
    seed: SeedLike = None,
) -> npt.NDArray[np.float64]:
    """Matrix of equicorrelated zero-mean Gaussian strategy returns (no true edge).

    The null of :func:`noise_strategies` with the dependence of a real search space: the
    variants of one idea are positively correlated, so the best of ``N`` of them is less
    extreme than the best of ``N`` independent trials. Each row is drawn from
    ``N(0, vol^2 * C)`` with ``C = (1 - c) I + c 1 1'`` (unit diagonal, every off-diagonal
    entry equal to ``c = correlation``), independently over time, as

    ``x_tj = sqrt(1 - c) * z_tj + k * sum_i z_ti``,
    ``k = (sqrt(1 + (N - 1) c) - sqrt(1 - c)) / N``,

    with ``z`` IID standard normal; ``k`` solves ``N k^2 + 2 sqrt(1 - c) k = c``, which gives
    ``Var(x_tj) = 1`` and ``Cov(x_tj, x_tl) = c``. ``correlation = 0`` gives exactly
    :func:`noise_strategies` for the same seed, and ``correlation = 1`` identical columns.

    Parameters
    ----------
    n_observations : int
        Number of periods (rows, >= 1).
    n_strategies : int
        Number of strategies / trials (columns, >= 1).
    correlation : float
        Common pairwise correlation ``c``, in ``[-1 / (n_strategies - 1), 1]`` (the range in
        which ``C`` is positive semi-definite; ``[-1, 1]`` for a single strategy, where it
        has no effect).
    vol : float, default 0.01
        Per-period standard deviation of every strategy (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_observations, n_strategies)

    Raises
    ------
    ValueError
        If ``n_observations`` or ``n_strategies`` is not an integer >= 1, ``vol`` or
        ``correlation`` is not a finite number, ``vol < 0``, ``correlation`` is outside
        ``[-1 / (n_strategies - 1), 1]``, or the returns overflow float64.

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio
    Management 40(5) (correlated trials and the effective number of independent trials).
    Tong, Y. L. (1990). The Multivariate Normal Distribution. Springer, sec. 8.2
    (equicorrelated normal variables: positive semi-definite range of the correlation).

    Examples
    --------
    >>> x = correlated_strategies(100_000, 3, correlation=0.5, seed=0)
    >>> bool(abs(np.corrcoef(x, rowvar=False)[0, 1] - 0.5) < 0.01)
    True

    """
    _check_n_observations_and_vol(n_observations, vol)
    n = check_int(n_strategies, "n_strategies", 1, maximum=None)
    c = check_finite_float(correlation, "correlation")
    lower = -1.0 if n == 1 else -1.0 / (n - 1)
    if not lower <= c <= 1.0:
        raise ValueError(
            f"correlation must be in [{lower:.4g}, 1] for {n} strategies (the range of a "
            f"valid equicorrelation matrix), got {correlation}."
        )
    rng = check_seed(seed)
    z = rng.standard_normal((int(n_observations), n))
    # max(., 0) guards the boundary c = -1 / (N - 1) against a rounding to -1e-17.
    idiosyncratic = math.sqrt(1.0 - c)
    k = (math.sqrt(max(1.0 + (n - 1) * c, 0.0)) - idiosyncratic) / n
    unit = idiosyncratic * z + k * z.sum(axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):  # overflow -> _finite_output
        returns = vol * unit
    return _finite_output(returns)


def student_t_returns(
    n_observations: int, df: float, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """IID fat-tailed returns from a Student-t distribution with a target mean and volatility.

    A standard Student-t variable with ``df`` degrees of freedom has variance
    ``df / (df - 2)``; it is rescaled to unit variance (the "standardized t" of
    Bollerslev 1987), then multiplied by ``vol`` and shifted by ``mean``. The excess
    kurtosis is ``6 / (df - 4)`` for ``df > 4`` (non-excess: ``3 + 6 / (df - 4)``) and
    infinite for ``2 < df <= 4``. Skewness is 0.

    Parameters
    ----------
    n_observations : int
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
    numpy.ndarray of shape (n_observations,)

    Raises
    ------
    ValueError
        If ``n_observations < 1``, ``mean``, ``vol`` or ``df`` is not a finite number, ``vol < 0``,
        ``df <= 2``, or the returns overflow float64.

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
    _check_n_observations_and_vol(n_observations, vol)
    mu = check_finite_float(mean, "mean")
    # df = inf (the Gaussian limit) is rejected: numpy's standard_t returns NaN for it.
    nu = check_finite_float(df, "df")
    if not nu > 2:
        raise ValueError(f"df must be > 2 for a finite variance, got {df}.")
    rng = check_seed(seed)
    unit_variance = rng.standard_t(nu, size=int(n_observations)) * math.sqrt((nu - 2.0) / nu)
    with np.errstate(over="ignore", invalid="ignore"):  # overflow -> _finite_output
        returns = mu + vol * unit_variance
    return _finite_output(returns)


def ar1_returns(
    n_observations: int, rho: float, mean: float = 0.0, vol: float = 0.01, seed: SeedLike = None
) -> npt.NDArray[np.float64]:
    """Stationary Gaussian AR(1) returns with a target mean and unconditional volatility.

    ``r_t - mean = rho * (r_{t-1} - mean) + e_t`` with ``e_t ~ N(0, vol^2 (1 - rho^2))``.
    The first observation is drawn from the stationary distribution ``N(mean, vol^2)``, so
    the whole path is stationary (no burn-in needed): ``std(r_t) = vol`` and
    ``corr(r_t, r_{t+k}) = rho^k`` for every ``t``.

    Parameters
    ----------
    n_observations : int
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
    numpy.ndarray of shape (n_observations,)

    Raises
    ------
    ValueError
        If ``n_observations < 1``, ``mean``, ``vol`` or ``rho`` is not a finite number, ``vol < 0``,
        ``|rho| >= 1``, or the returns overflow float64.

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
    _check_n_observations_and_vol(n_observations, vol)
    mu = check_finite_float(mean, "mean")
    if not -1.0 < check_finite_float(rho, "rho") < 1.0:
        raise ValueError(f"rho must be in (-1, 1) for a stationary AR(1), got {rho}.")
    rho = float(rho)
    rng = check_seed(seed)
    shocks = rng.standard_normal(int(n_observations))
    # x_0 = z_0 ~ N(0, 1) (stationary start); x_t = rho * x_{t-1} + sqrt(1 - rho^2) * z_t
    # keeps Var(x_t) = 1 for every t.
    shocks[1:] *= math.sqrt(1.0 - rho**2)
    unit_ar1 = np.asarray(signal.lfilter([1.0], [1.0, -rho], shocks), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):  # overflow -> _finite_output
        returns = mu + vol * unit_ar1
    return _finite_output(returns)


def garch_returns(
    n_observations: int,
    alpha: float = 0.08,
    beta: float = 0.9,
    mean: float = 0.0,
    vol: float = 0.01,
    burn_in: int = 1000,
    seed: SeedLike = None,
) -> npt.NDArray[np.float64]:
    """Gaussian GARCH(1,1) returns with a target mean and unconditional volatility.

    Volatility clustering without any predictability of the returns themselves:

    ``r_t = mean + e_t``, ``e_t = sigma_t * z_t`` with ``z_t ~ N(0, 1)`` IID, and
    ``sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2``,
    ``omega = vol^2 * (1 - alpha - beta)``,

    so that the unconditional variance ``omega / (1 - alpha - beta)`` equals ``vol^2``. The
    returns are serially uncorrelated (a no-skill null) but their squares are not. With
    ``s = alpha + beta`` and when ``s^2 + 2 alpha^2 < 1`` (finite fourth moment):

    - non-excess kurtosis ``3 (1 - s^2) / (1 - s^2 - 2 alpha^2)`` (``> 3`` when ``alpha > 0``);
    - autocorrelation of the squared returns ``rho_1 = alpha (1 - alpha beta - beta^2) /
      (1 - 2 alpha beta - beta^2)`` at lag 1 and ``rho_k = rho_1 s^(k - 1)`` at lag ``k``.

    The stationary distribution of ``sigma_t^2`` has no closed form, so the recursion starts
    at the unconditional variance ``sigma^2 = vol^2`` and the first ``burn_in`` draws are
    discarded. ``E[sigma_t^2] = vol^2`` holds exactly at every ``t``; the influence of the
    start on the higher moments decays geometrically (as ``s^t`` on the conditional mean of
    ``sigma_t^2``), so the default 1 000 periods are ample unless ``s`` is very close to 1.
    ``alpha = 0`` gives IID Gaussian returns.

    Parameters
    ----------
    n_observations : int
        Number of observations returned (>= 1).
    alpha : float, default 0.08
        Reaction of the variance to the last squared shock (ARCH term), ``>= 0``.
    beta : float, default 0.9
        Persistence of the variance (GARCH term), ``>= 0``, with ``alpha + beta < 1``
        (covariance stationarity). The defaults are typical of daily equity index returns.
    mean : float, default 0.0
        Per-period mean.
    vol : float, default 0.01
        Unconditional per-period standard deviation (>= 0).
    burn_in : int, default 1000
        Number of initial periods simulated and discarded (>= 0).
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray of shape (n_observations,)

    Raises
    ------
    ValueError
        If ``n_observations < 1`` or ``burn_in < 0`` (or either is not an integer), a float
        argument is not a finite number, ``vol < 0``, ``alpha < 0``, ``beta < 0``,
        ``alpha + beta >= 1``, or the returns overflow float64.

    References
    ----------
    Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity.
    Journal of Econometrics 31(3), 307-327 (model, covariance-stationarity condition,
    fourth moment and kurtosis of the GARCH(1,1) process).
    Bollerslev, T. (1988). On the Correlation Structure for the Generalized Autoregressive
    Conditional Heteroskedastic Process. Journal of Time Series Analysis 9(2), 121-131
    (autocorrelations of the squared process).

    Examples
    --------
    >>> r = garch_returns(200_000, alpha=0.1, beta=0.85, vol=0.02, seed=0)
    >>> bool(abs(r.std() - 0.02) < 1e-3)
    True

    """
    _check_n_observations_and_vol(n_observations, vol)
    mu = check_finite_float(mean, "mean")
    a = check_finite_float(alpha, "alpha")
    b = check_finite_float(beta, "beta")
    if a < 0.0 or b < 0.0:
        raise ValueError(f"alpha and beta must be non-negative, got alpha={alpha}, beta={beta}.")
    if not a + b < 1.0:
        raise ValueError(
            f"alpha + beta must be < 1 for a finite unconditional variance, got {a + b}."
        )
    n_burn = check_int(burn_in, "burn_in", 0)
    rng = check_seed(seed)
    z = rng.standard_normal(n_burn + int(n_observations))
    # Unit-variance GARCH (omega = 1 - alpha - beta), scaled by vol at the end: scaling e_t
    # by vol scales omega by vol^2 and leaves alpha and beta unchanged.
    omega = 1.0 - a - b
    unit = np.empty(z.shape[0])
    variance = 1.0  # start at the unconditional variance
    for t, z_t in enumerate(z.tolist()):
        e_t = math.sqrt(variance) * z_t
        unit[t] = e_t
        variance = omega + a * e_t * e_t + b * variance
    with np.errstate(over="ignore", invalid="ignore"):  # overflow -> _finite_output
        returns = mu + vol * unit[n_burn:]
    return _finite_output(returns)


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
    n_observations: int,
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
    n_observations : int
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
    numpy.ndarray of shape (n_observations,)

    Raises
    ------
    ValueError
        If ``n_observations < 1``, a float argument is not a finite number, ``vol < 0``,
        ``jump_prob`` is outside ``(0, 0.5)``, ``|skew|`` is not attainable for this
        ``jump_prob``, or the returns overflow float64.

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
    _check_n_observations_and_vol(n_observations, vol)
    mean = check_finite_float(mean, "mean")
    skew = check_finite_float(skew, "skew")
    if not 0.0 < check_finite_float(jump_prob, "jump_prob") < 0.5:
        raise ValueError(f"jump_prob must be in (0, 0.5), got {jump_prob}.")
    jump_prob = float(jump_prob)
    max_skew = (1.0 - 2.0 * jump_prob) / math.sqrt(jump_prob * (1.0 - jump_prob))
    if not abs(skew) < max_skew:
        raise ValueError(
            f"|skew| must be < {max_skew:.4g} for jump_prob = {jump_prob}, got {skew}; "
            "use a smaller jump_prob for more extreme skewness."
        )
    rng = check_seed(seed)
    with np.errstate(over="ignore", invalid="ignore"):  # overflow -> _finite_output
        base_mean, jump, component_vol = _skew_mixture_parameters(skew, mean, vol, jump_prob)
        is_jump = rng.random(int(n_observations)) < jump_prob
        returns = (
            base_mean + jump * is_jump + component_vol * rng.standard_normal(int(n_observations))
        )
    return _finite_output(returns)


def random_signal_strategies(
    asset_returns: ReturnsLike,
    n_strategies: int,
    min_window: int = 2,
    max_window: int = 100,
    cost_bps: float = 0.0,
    seed: SeedLike = None,
) -> npt.NDArray[np.float64]:
    """Simulate the returns of random moving-average crossover strategies on one asset.

    The typical search space of a strategy-mining exercise: each column is a long/short
    crossover rule with its own pair of windows ``fast < slow``, drawn without replacement
    among all pairs with ``min_window <= fast < slow <= max_window``. On the price path
    ``P[t] = prod_{u <= t} (1 + r[u])``, the position decided at the end of period ``t`` is

    ``w[t] = sign(MA_fast(P)[t] - MA_slow(P)[t])``  (``0`` while ``t < slow - 1``)

    where ``MA_n(P)[t]`` is the mean of ``P[t - n + 1], ..., P[t]``. The positions are run
    through :func:`~quantskeptic.backtest.vectorized_backtest` (one-period lag, so no
    look-ahead, and ``cost_bps`` per unit of turnover). On a market without predictability
    (e.g. :func:`gaussian_returns` with zero mean) every column is a no-skill strategy, but
    the columns are correlated, unlike :func:`noise_strategies`; neighbouring window pairs
    can even trade identically on a short sample, giving equal columns.

    Parameters
    ----------
    asset_returns : array-like of shape (n_observations,)
        Simple per-period returns of the traded asset, all ``> -1``.
    n_strategies : int
        Number of strategies (columns), between 1 and the number of window pairs
        ``C(max_window - min_window + 1, 2)``.
    min_window : int, default 2
        Smallest moving-average window (>= 1; a window of 1 is the price itself).
    max_window : int, default 100
        Largest moving-average window, ``> min_window`` and ``<= n_observations``.
    cost_bps : float, default 0.0
        Transaction cost per unit of turnover, in basis points.
    seed : int, numpy.random.Generator or None
        Source of randomness for the choice of the window pairs.

    Returns
    -------
    numpy.ndarray of shape (n_observations, n_strategies)
        Net per-period returns of each strategy (gross returns when ``cost_bps = 0``).

    Raises
    ------
    ValueError
        If ``asset_returns`` is not 1-D, has NaN/inf or values ``<= -1``; the windows are
        not integers with ``1 <= min_window < max_window <= n_observations``; ``n_strategies``
        is not an integer in ``[1, C(max_window - min_window + 1, 2)]``; ``cost_bps`` is
        invalid;
        or the compounded price path overflows or underflows float64.

    References
    ----------
    Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2014). Pseudo-Mathematics
    and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample
    Performance. Notices of the American Mathematical Society 61(5), 458-471 (searching
    over the parameters of a simple trading rule on random data).

    Examples
    --------
    >>> market = gaussian_returns(500, vol=0.01, seed=0)
    >>> strategies = random_signal_strategies(market, n_strategies=50, seed=1)
    >>> strategies.shape
    (500, 50)

    """
    returns = as_returns_array(asset_returns, min_obs=2)
    n_observations = returns.shape[0]
    if np.any(returns <= -1.0):
        raise ValueError("asset_returns must all be > -1 (a price cannot drop to 0 or below).")
    for name, value in (("min_window", min_window), ("max_window", max_window)):
        check_int(value, name, maximum=None)
    if not 1 <= min_window < max_window <= n_observations:
        raise ValueError(
            "windows must satisfy 1 <= min_window < max_window <= n_observations, got "
            f"min_window={min_window}, max_window={max_window}, n_observations={n_observations}."
        )
    n_pairs = math.comb(max_window - min_window + 1, 2)
    if not 1 <= check_int(n_strategies, "n_strategies", maximum=None) <= n_pairs:
        raise ValueError(
            f"n_strategies must be an integer in [1, {n_pairs}] (the number of window pairs "
            f"for windows {min_window}..{max_window}), got {n_strategies!r}."
        )
    rng = check_seed(seed)
    # Pairs in lexicographic order of (fast, slow); a draw without replacement keeps every
    # column a distinct configuration.
    fast_all, slow_all = np.triu_indices(max_window - min_window + 1, k=1)
    chosen = rng.choice(n_pairs, size=int(n_strategies), replace=False)
    fast = fast_all[chosen] + min_window
    slow = slow_all[chosen] + min_window

    with np.errstate(over="ignore", under="ignore"):  # checked just below
        prices = np.cumprod(1.0 + returns)
    # A compounded path beyond float64 (inf) or underflowing to 0 would give meaningless
    # crossover signals (overflow raises).
    if not (np.all(np.isfinite(prices)) and np.all(prices > 0.0)):
        raise ValueError(
            "the compounded price path of asset_returns overflows or underflows float64; "
            "the returns are far too large in magnitude or the series too long."
        )
    moving_averages: dict[int, npt.NDArray[np.float64]] = {}
    for window in np.union1d(fast, slow).tolist():
        ma = np.full(n_observations, np.nan)
        # Direct mean of each window (no running-sum drift): ma[t] uses P[t - w + 1 .. t].
        ma[window - 1 :] = np.lib.stride_tricks.sliding_window_view(prices, window).mean(axis=1)
        moving_averages[window] = ma

    out = np.empty((n_observations, int(n_strategies)))
    for j, (f, s) in enumerate(zip(fast.tolist(), slow.tolist(), strict=True)):
        positions = np.zeros(n_observations)
        # Both averages exist from t = slow - 1 on (fast < slow); flat before.
        positions[s - 1 :] = np.sign(moving_averages[f][s - 1 :] - moving_averages[s][s - 1 :])
        out[:, j] = vectorized_backtest(positions, returns, cost_bps=cost_bps).net_returns
    return out
