"""Data-snooping tests: White's Reality Check, Hansen's SPA test and Romano–Wolf StepM.

When the best of N strategies is picked by its backtest, its individual t-statistic is
biased upwards. Both tests ask whether *any* strategy beats a benchmark, taking the search
over all N strategies into account: the null hypothesis is ``max_k E[d_k] <= 0`` for the
performance differentials ``d_k = r_k - r_benchmark``, and the distribution of the maximum
under the null is approximated by the stationary bootstrap (Politis & Romano 1994), which
keeps both the serial dependence and the cross-correlation of the strategies. StepM goes
one step further and identifies which strategies beat the benchmark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quantskeptic._validation import (
    ReturnsLike,
    ReturnsMatrixLike,
    SeedLike,
    as_returns_array,
    as_returns_matrix,
    check_bool,
    check_finite_float,
    check_int,
    check_mean_block_length,
    check_same_index,
    check_seed,
)
from quantskeptic.stats.bootstrap import _CHUNK_ENTRIES, _stationary_indices
from quantskeptic.stats.sharpe import _ZERO_VOLATILITY_RTOL

__all__ = [
    "RealityCheckResult",
    "SPAResult",
    "StepMResult",
    "reality_check",
    "stepm",
    "superior_predictive_ability",
]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_STAT_OVERFLOW_MESSAGE = (
    "the performance differentials overflow float64; values this large are not per-period returns."
)


@dataclass(frozen=True)
class RealityCheckResult:
    """Result of :func:`reality_check`.

    Attributes
    ----------
    statistic : float
        White's statistic ``V = max_k sqrt(T) * mean(d_k)``, in per-period return units.
    pvalue : float
        Bootstrap p-value of ``H0: max_k E[d_k] <= 0``.
    best_index : int
        Column of the strategy with the largest mean differential (first one on ties).
    mean_block_length : float
        Mean block length of the stationary bootstrap.
    n_bootstrap : int
        Number of bootstrap resamples.

    """

    statistic: float
    pvalue: float
    best_index: int
    mean_block_length: float
    n_bootstrap: int


@dataclass(frozen=True)
class SPAResult:
    """Result of :func:`superior_predictive_ability`.

    Attributes
    ----------
    statistic : float
        Hansen's studentized statistic ``max(0, max_k sqrt(T) * mean(d_k) / omega_k)``.
    pvalue : float
        Consistent p-value ``SPA_c`` (Hansen's recommended test).
    pvalue_lower : float
        Lower bound ``SPA_l`` of the p-value (liberal: every strategy with a negative mean
        is treated as being on the boundary of the null only by its sample mean).
    pvalue_upper : float
        Upper bound ``SPA_u`` (conservative: least favourable configuration, every mean
        differential 0, as in the Reality Check). ``pvalue_lower <= pvalue <= pvalue_upper``.
    best_index : int
        Column with the largest studentized mean differential (first one on ties).
    mean_block_length : float
        Mean block length of the stationary bootstrap.
    n_bootstrap : int
        Number of bootstrap resamples.
    restudentize : bool
        Whether the standard deviations were recomputed on each resample.

    """

    statistic: float
    pvalue: float
    pvalue_lower: float
    pvalue_upper: float
    best_index: int
    mean_block_length: float
    n_bootstrap: int
    restudentize: bool


@dataclass(frozen=True)
class StepMResult:
    """Result of :func:`stepm`.

    Attributes
    ----------
    rejected : numpy.ndarray of bool, shape (n_strategies,)
        ``True`` for the strategies found to beat the benchmark (``E[d_k] > 0``), with
        familywise error rate ``alpha``.
    statistics : numpy.ndarray of float, shape (n_strategies,)
        Individual statistics: ``sqrt(T) d̄_k / omega_k`` if studentized, else
        ``sqrt(T) d̄_k`` in per-period return units.
    critical_values : numpy.ndarray of float, shape (n_steps,)
        Critical value ``c_j`` of each step, in the units of ``statistics``; non-increasing.
        The last step is the one that rejected nothing new (or rejected the last strategy).
        Infinite if more than ``alpha`` of the resamples are constant (a few observations).
    adjusted_pvalues : numpy.ndarray of float, shape (n_strategies,)
        Romano & Wolf (2016) step-down adjusted p-values: the smallest familywise error rate
        at which StepM, on the same resamples, rejects ``H_k``; ``rejected`` equals
        ``adjusted_pvalues <= alpha``. 1 for a non-positive statistic.
    alpha : float
        Familywise error rate.
    studentize : bool
        Whether the statistics are studentized.
    mean_block_length : float
        Mean block length of the stationary bootstrap.
    n_bootstrap : int
        Number of bootstrap resamples.
    restudentize : bool
        Whether the standard deviations were recomputed on each resample.

    """

    rejected: BoolArray
    statistics: FloatArray
    critical_values: FloatArray
    adjusted_pvalues: FloatArray
    alpha: float
    studentize: bool
    mean_block_length: float
    n_bootstrap: int
    restudentize: bool


def _differentials(
    returns: ReturnsMatrixLike, benchmark: ReturnsLike | None, min_obs: int
) -> tuple[FloatArray, int]:
    """Validate and return the ``(T, N)`` differentials ``r_k - b``, scaled by a power of two.

    Returns ``(d, exponent)`` with the original differentials equal to ``d * 2**exponent``.
    Both statistics are computed in units where ``max |d|`` lies in ``[0.5, 1)``: the
    p-values are invariant to that scale, and squares neither underflow nor overflow.
    Multiplying by a power of two is exact, so the scale does not change any rounding.
    """
    r = as_returns_matrix(returns, min_obs=min_obs)
    if benchmark is None:
        d = r
    else:
        check_same_index(returns, benchmark, "returns", "benchmark")
        b = as_returns_array(benchmark, min_obs=min_obs)
        if b.shape[0] != r.shape[0]:
            raise ValueError(
                f"benchmark must have one value per row of returns ({r.shape[0]}), "
                f"got {b.shape[0]}."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            d = r - b[:, None]
        if not np.all(np.isfinite(d)):
            raise ValueError(_STAT_OVERFLOW_MESSAGE)
    exponent = math.frexp(float(np.max(np.abs(d))))[1]  # 0 for an all-zero matrix
    d = np.ldexp(d, -exponent)
    # Same zero-volatility rule as sharpe_ratio: a constant differential (for instance a
    # strategy equal to the benchmark) has no sampling variability to test against.
    with np.errstate(under="ignore"):
        std = d.std(axis=0)
    constant = std <= _ZERO_VOLATILITY_RTOL * np.max(np.abs(d), axis=0)
    if np.any(constant):
        columns = np.flatnonzero(constant).tolist()
        raise ValueError(
            f"the performance differential of column(s) {columns} against the benchmark is "
            "constant (e.g. the strategy is the benchmark); remove them before testing."
        )
    return d, exponent


def _block_length(mean_block_length: float | None, n_obs: int) -> float:
    if mean_block_length is None:
        return float(n_obs ** (1.0 / 3.0))
    return check_mean_block_length(mean_block_length)


def _bootstrap_means(d: FloatArray, p: float, n_boot: int, rng: np.random.Generator) -> FloatArray:
    """``(n_boot, N)`` column means of stationary-bootstrap resamples of the rows of ``d``.

    The mean of a resample is ``counts @ d / T``, where ``counts[t]`` is the number of times
    row ``t`` was drawn; this avoids materialising the ``(n_boot, T, N)`` resampled array.
    """
    n_obs, n_cols = d.shape
    chunk = max(1, _CHUNK_ENTRIES // n_obs)
    means = np.empty((n_boot, n_cols))
    for first in range(0, n_boot, chunk):
        rows = min(chunk, n_boot - first)
        idx = _stationary_indices(n_obs, rows, p, rng)
        flat = idx + (np.arange(rows, dtype=np.intp) * n_obs)[:, None]
        counts = np.bincount(flat.ravel(), minlength=rows * n_obs).reshape(rows, n_obs)
        means[first : first + rows] = (counts @ d) / n_obs
    return means


def _variance_weights(n_obs: int, p: float) -> FloatArray:
    """Weights ``w`` with ``Var*(sqrt(T) * mean(x*)) = |rfft(x)[1:]|^2 @ w``.

    The stationary-bootstrap variance of a series ``x`` is
    ``R(0) + 2 sum_{i=1}^{T-1} (1 - i/T) (1 - p)^i R(i)`` with ``R(i)`` its circular
    autocovariances (Politis & Romano 1994, written with circular autocovariances as in
    METHODS §15). As ``R(i) = R(T - i)``, this is ``sum_i kappa(i) R(i)`` with the symmetric
    weights ``kappa(0) = 1``, ``kappa(i) = (1 - i/T)(1 - p)^i + (i/T)(1 - p)^(T - i)`` of
    Hansen (2005). By Parseval's theorem it equals ``sum_f K(f) |X(f)|^2 / T^2``, where ``K``
    and ``X`` are the discrete Fourier transforms of ``kappa`` and ``x``; the frequency 0
    is left out because ``R`` is centered.
    """
    lags = np.arange(n_obs)
    with np.errstate(under="ignore"):
        decay = (1.0 - lags / n_obs) * (1.0 - p) ** lags
    kappa = decay.copy()
    kappa[1:] += decay[:0:-1]
    weights: FloatArray = np.fft.rfft(kappa).real / n_obs**2
    # rfft keeps the frequencies 0..T/2; the others are mirror images of 1..(T-1)/2.
    weights[1 : (n_obs + 1) // 2] *= 2.0
    return weights[1:]


def _stationary_bootstrap_variance(x: FloatArray, weights: FloatArray) -> FloatArray:
    """Bootstrap variance ``omega^2`` of each row of ``x`` (:func:`_variance_weights`).

    ``x`` has shape ``(..., T)`` and should be roughly centered, for precision only.
    """
    spectrum = np.fft.rfft(x, axis=-1)[..., 1:]
    variance: FloatArray = (spectrum.real**2 + spectrum.imag**2) @ weights
    return variance


def _bootstrap_std(d: FloatArray, length: float) -> FloatArray:
    """``omega_k``: square root of :func:`_stationary_bootstrap_variance`, checked positive."""
    weights = _variance_weights(d.shape[0], 1.0 / length)
    variance = _stationary_bootstrap_variance((d - d.mean(axis=0)).T, weights)
    # omega^2 is a variance of a non-constant resampled mean, positive in exact arithmetic;
    # it only vanishes when p is so small that every resample is a rotation of the sample.
    if not np.all(variance > _ZERO_VOLATILITY_RTOL * np.mean(d * d, axis=0)):
        raise ValueError(
            "the bootstrap variance of a mean differential vanishes: mean_block_length "
            f"({length!r}) is too long for T = {d.shape[0]}; use a shorter block."
        )
    omega: FloatArray = np.sqrt(variance)
    return omega


def _bootstrap_tstats(
    d: FloatArray, p: float, n_boot: int, rng: np.random.Generator, mu: FloatArray
) -> FloatArray:
    """Re-studentized bootstrap statistics on the same resamples as :func:`_bootstrap_means`.

    Returns ``sqrt(T) (mean(d*_b,k) - mean(d_k) + mu_j,k) / omega*_b,k``, of shape
    ``(J, n_boot, N)`` for recentering terms ``mu`` of shape ``(J, N)``, where
    ``omega*_b,k`` is the estimator ``omega_k`` recomputed on resample ``b``. In very short
    samples a resample can be constant (``omega* = 0``): its statistic is then infinite, with
    the sign of the numerator, which counts it against a rejection.
    """
    n_obs, n_cols = d.shape
    # One contiguous row per strategy; deviations from the sample mean, so that the mean of
    # a resample is directly mean(d*) - mean(d).
    deviations = (d - d.mean(axis=0)).T.copy()
    floor = _ZERO_VOLATILITY_RTOL * np.mean(d * d, axis=0)
    weights = _variance_weights(n_obs, p)
    out = np.empty((mu.shape[0], n_boot, n_cols))
    # Same chunks of indices as _bootstrap_means: same resamples for the same seed.
    chunk = max(1, _CHUNK_ENTRIES // n_obs)
    for first in range(0, n_boot, chunk):
        rows = slice(first, min(first + chunk, n_boot))
        idx = _stationary_indices(n_obs, rows.stop - rows.start, p, rng)
        for k in range(n_cols):
            sample = deviations[k][idx]
            variance = _stationary_bootstrap_variance(sample, weights)
            omega = np.sqrt(np.where(variance > floor[k], variance, 0.0))
            numerator = math.sqrt(n_obs) * (sample.mean(axis=1) + mu[:, k, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                stat = numerator / omega
            out[:, rows, k] = np.where(np.isnan(stat), 0.0, stat)
    return out


def reality_check(
    returns: ReturnsMatrixLike,
    benchmark: ReturnsLike | None = None,
    mean_block_length: float | None = None,
    n_bootstrap: int = 1000,
    seed: SeedLike = None,
) -> RealityCheckResult:
    """White's (2000) Reality Check for data snooping: does any strategy beat a benchmark.

    With differentials ``d_k,t = r_k,t - b_t`` (``b = 0`` if no benchmark is given, i.e.
    the returns are already in excess of the benchmark) and their means ``d̄_k``, the
    statistic is ``V = max_k sqrt(T) d̄_k``. Its null distribution at the least favourable
    configuration (every ``E[d_k] = 0``) is approximated by
    ``V*_b = max_k sqrt(T) (d̄*_k,b - d̄_k)``, where ``d̄*_b`` are the column means of
    stationary-bootstrap resamples of the rows of ``d`` (whole rows, so the dependence
    across strategies is kept). The p-value is the share of ``V*_b > V``.

    The test is conservative when poor strategies are included: they enter the bootstrap
    maximum as if their mean were 0. :func:`superior_predictive_ability` corrects this.

    Parameters
    ----------
    returns : array-like of shape (n_observations, n_strategies)
        Per-period returns of the ``N`` strategies searched over (at least 2 rows).
    benchmark : array-like of shape (n_observations,), optional
        Per-period returns of the benchmark over the same periods. If omitted, the
        benchmark is 0 and ``returns`` must already be excess returns. A pandas benchmark
        and pandas ``returns`` must have equal indexes (they are paired by position).
    mean_block_length : float, optional
        Expected block length of the stationary bootstrap (``>= 1``), default ``T ** (1/3)``
        as in :func:`sharpe_ratio_confidence_interval`; ``1`` is the IID bootstrap.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples (``>= 1``).
    seed : int, numpy.random.Generator or None
        Source of randomness. With the same seed and settings, :func:`reality_check` and
        :func:`superior_predictive_ability` use the same resamples.

    Returns
    -------
    RealityCheckResult
        Statistic (per-period return units), p-value, best column and settings used.

    Raises
    ------
    ValueError
        On invalid inputs, if the benchmark length or pandas index differs from that of
        ``returns``, if the differential of a strategy is constant (e.g. it is the
        benchmark), or if the values overflow.

    References
    ----------
    White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5), 1097-1126.
    Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. Journal of the
    American Statistical Association 89(428), 1303-1313.

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> noise = noise_strategies(500, 20, seed=0)
    >>> res = reality_check(noise, n_bootstrap=500, seed=1)
    >>> bool(res.pvalue > 0.05), res.n_bootstrap
    (True, 500)

    """
    d, exponent = _differentials(returns, benchmark, min_obs=2)
    n_obs = d.shape[0]
    length = _block_length(mean_block_length, n_obs)
    n_boot = check_int(n_bootstrap, "n_bootstrap", 1)
    rng = check_seed(seed)

    mean = d.mean(axis=0)
    root_t = math.sqrt(n_obs)
    best = int(np.argmax(mean))
    statistic = root_t * float(mean[best])
    boot = _bootstrap_means(d, 1.0 / length, n_boot, rng)
    boot_stat = root_t * np.max(boot - mean, axis=1)
    pvalue = float(np.mean(boot_stat > statistic))
    try:  # back to return units; math.ldexp raises instead of returning inf
        reported = math.ldexp(statistic, exponent)
    except OverflowError:
        raise ValueError(_STAT_OVERFLOW_MESSAGE) from None
    return RealityCheckResult(
        statistic=reported,
        pvalue=pvalue,
        best_index=best,
        mean_block_length=length,
        n_bootstrap=n_boot,
    )


def superior_predictive_ability(
    returns: ReturnsMatrixLike,
    benchmark: ReturnsLike | None = None,
    mean_block_length: float | None = None,
    n_bootstrap: int = 1000,
    seed: SeedLike = None,
    restudentize: bool = True,
) -> SPAResult:
    """Hansen's (2005) test for Superior Predictive Ability of the best of N strategies.

    Same null hypothesis as :func:`reality_check` (``max_k E[d_k] <= 0``) with two changes
    that make the test more powerful and much less sensitive to the inclusion of poor
    strategies:

    1. **Studentization:** ``T_SPA = max(0, max_k sqrt(T) d̄_k / omega_k)``, where
       ``omega_k^2`` is the exact stationary-bootstrap variance of ``sqrt(T) d̄*_k``.
    2. **Recentering:** bootstrap statistics
       ``T*_b = max(0, max_k sqrt(T) (d̄*_k,b - d̄_k + mu_k) / omega_k)``, where ``mu_k``
       estimates how far strategy ``k`` lies below the null boundary:

       - consistent (``pvalue``): ``mu_k = d̄_k`` if
         ``sqrt(T) d̄_k / omega_k < -sqrt(2 log log T)``, else ``0``;
       - lower bound (``pvalue_lower``): ``mu_k = min(d̄_k, 0)``;
       - upper bound (``pvalue_upper``): ``mu_k = 0`` (least favourable configuration).

    By default the bootstrap statistics are divided by ``omega*_b,k``, the same estimator
    recomputed on each resample, instead of ``omega_k``. Hansen's fixed ``omega_k`` (use
    ``restudentize=False``) ignores the sampling error of the variance estimate and rejects
    too often in short samples: with 20 independent strategies without edge and a nominal
    5 %, 13.0 % at ``T = 100`` and 7.3 % at ``T = 500``, against 5.8 % and 5.5 %
    re-studentized (``experiments/results/snooping_power.md``). Romano & Wolf
    (2005, section 4) recommend the recomputation.

    Each p-value is the share of ``T*_b > T_SPA``, and 1 when ``T_SPA = 0`` (no strategy
    beats the benchmark in the sample, so the null cannot be rejected). Clearly poor
    strategies (consistent version) no longer inflate the bootstrap maximum, so adding them
    barely changes the p-value, unlike the Reality Check's.

    Parameters
    ----------
    returns : array-like of shape (n_observations, n_strategies)
        Per-period returns of the ``N`` strategies searched over (at least 3 rows, so that
        ``log log T > 0``).
    benchmark : array-like of shape (n_observations,), optional
        Per-period returns of the benchmark over the same periods. If omitted, the
        benchmark is 0 and ``returns`` must already be excess returns. A pandas benchmark
        and pandas ``returns`` must have equal indexes (they are paired by position).
    mean_block_length : float, optional
        Expected block length of the stationary bootstrap (``>= 1``), default ``T ** (1/3)``;
        ``1`` is the IID bootstrap.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples (``>= 1``).
    seed : int, numpy.random.Generator or None
        Source of randomness (same resamples as :func:`reality_check` for the same seed).
    restudentize : bool, default True
        Studentize each resample by its own ``omega*`` (recommended) instead of the
        ``omega`` of the original sample. ``False`` is the
        original test of Hansen (2005); it is faster (no ``(T, N)`` transform per resample)
        and close to the default when ``T`` is large compared with the block length.

    Returns
    -------
    SPAResult
        Studentized statistic, consistent p-value and its lower and upper bounds, best
        column and settings used.

    Raises
    ------
    ValueError
        On invalid inputs, if the benchmark length or pandas index differs from that of
        ``returns``, if the differential of a strategy is constant, or if a bootstrap
        variance ``omega_k^2`` vanishes (a block length so long that every resample is a
        rotation of the sample).

    References
    ----------
    Hansen, P. R. (2005). A Test for Superior Predictive Ability. Journal of Business &
    Economic Statistics 23(4), 365-380 (studentized statistic, recentering ``mu^l``,
    ``mu^c``, ``mu^u`` and stationary-bootstrap implementation).
    Romano, J. P. & Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data
    Snooping. Econometrica 73(4), 1237-1282 (standard errors recomputed on each resample).
    White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5), 1097-1126.
    Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. Journal of the
    American Statistical Association 89(428), 1303-1313 (bootstrap variance of the mean).

    Examples
    --------
    >>> import numpy as np
    >>> from quantskeptic.data import noise_strategies
    >>> r = noise_strategies(1000, 20, seed=0)
    >>> r[:, 3] += 0.0015  # one genuinely better strategy
    >>> res = superior_predictive_ability(r, n_bootstrap=500, seed=1)
    >>> res.best_index, bool(res.pvalue < 0.05)
    (3, True)
    >>> bool(res.pvalue_lower <= res.pvalue <= res.pvalue_upper)
    True

    """
    d, _ = _differentials(returns, benchmark, min_obs=3)
    n_obs = d.shape[0]
    length = _block_length(mean_block_length, n_obs)
    n_boot = check_int(n_bootstrap, "n_bootstrap", 1)
    rng = check_seed(seed)
    recompute = check_bool(restudentize, "restudentize")
    p = 1.0 / length

    mean = d.mean(axis=0)
    omega = _bootstrap_std(d, length)
    root_t = math.sqrt(n_obs)
    tstats = root_t * mean / omega
    best = int(np.argmax(tstats))
    statistic = max(float(tstats[best]), 0.0)

    threshold = -math.sqrt(2.0 * math.log(math.log(n_obs)))
    recentering = np.array(
        [
            np.minimum(mean, 0.0),  # lower
            np.where(tstats < threshold, mean, 0.0),  # consistent
            np.zeros_like(mean),  # upper
        ]
    )
    if recompute:
        boot = _bootstrap_tstats(d, p, n_boot, rng, recentering)
    else:
        boot = (
            root_t * (_bootstrap_means(d, p, n_boot, rng) - mean + recentering[:, None, :]) / omega
        )
    boot_stat = np.maximum(np.max(boot, axis=2), 0.0)
    # Both T_SPA and T* have a point mass at 0. With no strategy above the benchmark in
    # the sample (T_SPA = 0) the null cannot be rejected: P*(T* >= 0) = 1. The strict
    # share of T* > 0 would reject whenever the recentering pushes every bootstrap
    # maximum below 0, i.e. precisely when all strategies are clearly worse.
    lower, consistent, upper = (
        1.0 if statistic == 0.0 else float(np.mean(row > statistic)) for row in boot_stat
    )
    return SPAResult(
        statistic=statistic,
        pvalue=consistent,
        pvalue_lower=lower,
        pvalue_upper=upper,
        best_index=best,
        mean_block_length=length,
        n_bootstrap=n_boot,
        restudentize=recompute,
    )


def _critical_value(maxima: FloatArray, alpha: float) -> float:
    """Smallest bootstrap maximum ``c`` with ``#{M*_b > c} <= alpha * B``.

    ``s >= c`` holds exactly when the bootstrap p-value ``#{M*_b > s} / B`` of ``s`` is at
    most ``alpha``, the p-value convention of :func:`reality_check`. It is the ``(1 - alpha)``
    quantile of the bootstrap maxima ("inverted cdf" definition).
    """
    ordered = np.sort(maxima)
    n_boot = ordered.shape[0]
    n_greater = n_boot - np.searchsorted(ordered, ordered, side="right")
    # n_greater is non-increasing and 0 at the largest value: argmax finds the first True.
    # Compare the share, not the count with alpha * B: the product is rounded (0.29 * 100 =
    # 28.999...), so the count form could disagree with the p-value convention.
    return float(ordered[int(np.argmax(n_greater / n_boot <= alpha))])


def _stepdown_adjusted_pvalues(statistics: FloatArray, boot: FloatArray) -> FloatArray:
    """Romano & Wolf (2016) step-down adjusted p-values of StepM on the resamples ``boot``.

    With the statistics in decreasing order ``s_(1) >= ... >= s_(N)``, the raw p-value of
    ``s_(j)`` is ``#{max_{k: s_k <= s_(j)} s*_b,k > s_(j)} / B``, the bootstrap p-value of
    ``s_(j)`` against the maximum over the hypotheses StepM still tests when it reaches
    ``s_(j)``; the adjusted p-value is the running maximum of the raw ones in that order, so
    that ``p_adj <= alpha`` exactly when StepM rejects at level ``alpha``. Tied statistics
    get the same p-value; a non-positive statistic gets 1, as StepM never rejects it.
    """
    order = np.argsort(statistics, kind="stable")  # increasing
    s_sorted = statistics[order]
    # Running maximum over the hypotheses with the smallest statistics: column i is the max
    # over positions 0..i. A tied statistic further left misses its tied partners, but the
    # monotone pass below gives it the partner's (larger) raw p-value, as StepM would.
    running_max = np.maximum.accumulate(boot[:, order], axis=1)
    raw = np.mean(running_max > s_sorted, axis=0)
    raw[s_sorted <= 0.0] = 1.0
    # Monotone in the step-down order (decreasing statistics): reversed running maximum.
    adjusted_sorted = np.maximum.accumulate(raw[::-1])[::-1]
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def stepm(
    returns: ReturnsMatrixLike,
    benchmark: ReturnsLike | None = None,
    alpha: float = 0.05,
    studentize: bool = True,
    mean_block_length: float | None = None,
    n_bootstrap: int = 1000,
    seed: SeedLike = None,
    restudentize: bool = True,
) -> StepMResult:
    """Romano & Wolf (2005) StepM: identify which of N strategies beat the benchmark.

    The Reality Check and the SPA test only say whether *some* strategy beats the
    benchmark. StepM tests every individual hypothesis ``H_k: E[d_k] <= 0`` for the
    differentials ``d_k = r_k - b`` and identifies the strategies with ``E[d_k] > 0``,
    controlling the familywise error rate (the probability of declaring at least one
    strategy that does not beat the benchmark) at ``alpha``, asymptotically:

    1. Statistics ``s_k = sqrt(T) d̄_k / omega_k`` (``omega_k`` the stationary-bootstrap
       standard deviation of :func:`superior_predictive_ability`), or ``sqrt(T) d̄_k``
       without studentization; bootstrap ``s*_b,k = sqrt(T) (d̄*_b,k - d̄_k) / omega*_b,k``,
       with ``omega*_b,k`` recomputed on resample ``b`` (see ``restudentize``).
    2. Step ``j``: with ``A_j`` the strategies not yet rejected (all at step 1), the critical
       value ``c_j`` is the ``1 - alpha`` quantile of ``max_{k in A_j} s*_b,k`` over the
       resamples; reject every ``k in A_j`` with ``s_k >= c_j`` and ``s_k > 0``.
    3. Repeat until a step rejects nothing new.

    The result also carries Romano & Wolf (2016) step-down adjusted p-values: the smallest
    ``alpha`` at which StepM, on the same resamples, rejects each hypothesis, so that
    ``rejected`` equals ``adjusted_pvalues <= alpha`` for every ``alpha``.

    Removing rejected strategies lowers the critical value, so StepM rejects at least the
    strategies a single-step test rejects. Step 1 is the single-step test: it rejects the
    best strategy exactly when the :func:`reality_check` p-value (``studentize=False``) or
    the ``pvalue_upper`` of :func:`superior_predictive_ability` (``studentize=True``, the
    default) is at most ``alpha``, with the same seed and the same ``restudentize``. Only
    strategies with a positive sample mean differential can be rejected.

    Parameters
    ----------
    returns : array-like of shape (n_observations, n_strategies)
        Per-period returns of the ``N`` strategies (at least 2 rows).
    benchmark : array-like of shape (n_observations,), optional
        Per-period returns of the benchmark over the same periods. If omitted, the
        benchmark is 0 and ``returns`` must already be excess returns. A pandas benchmark
        and pandas ``returns`` must have equal indexes (they are paired by position).
    alpha : float, default 0.05
        Familywise error rate, in ``(0, 1)``.
    studentize : bool, default True
        Studentize the statistics by the bootstrap standard deviations ``omega_k``.
    mean_block_length : float, optional
        Expected block length of the stationary bootstrap (``>= 1``), default ``T ** (1/3)``;
        ``1`` is the IID bootstrap.
    n_bootstrap : int, default 1000
        Number of bootstrap resamples (``>= 1``).
    seed : int, numpy.random.Generator or None
        Source of randomness (same resamples as :func:`reality_check` for the same seed).
    restudentize : bool, default True
        Studentize each resample by its own ``omega*`` (recommended) instead of the
        ``omega`` of the original sample. ``True`` is
        the studentized StepM of Romano & Wolf (2005); ``False`` is faster but exceeds the
        level ``alpha`` in short samples (see :func:`superior_predictive_ability`).
        Ignored if ``studentize`` is ``False``.

    Returns
    -------
    StepMResult
        Rejected strategies, their statistics, the critical value of each step, the
        step-down adjusted p-values and the settings used.

    Raises
    ------
    ValueError
        On invalid inputs or parameters, if the benchmark length or pandas
        index differs from that of ``returns``, if the differential of a strategy is
        constant, if a bootstrap variance vanishes (block
        too long, studentized version), or if the unstudentized statistics overflow.

    References
    ----------
    Romano, J. P. & Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data
    Snooping. Econometrica 73(4), 1237-1282 (StepM algorithm, basic and studentized).
    Romano, J. P. & Wolf, M. (2016). Efficient Computation of Adjusted p-Values for
    Resampling-Based Stepdown Multiple Testing. Statistics & Probability Letters 113
    (adjusted p-values).
    White, H. (2000). A Reality Check for Data Snooping. Econometrica 68(5), 1097-1126.
    Hansen, P. R. (2005). A Test for Superior Predictive Ability. Journal of Business &
    Economic Statistics 23(4), 365-380 (the variance estimator ``omega_k^2``).

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> r = noise_strategies(1000, 20, seed=0)
    >>> r[:, [4, 11]] += 0.002  # two genuinely better strategies
    >>> res = stepm(r, n_bootstrap=500, seed=1)
    >>> np.flatnonzero(res.rejected).tolist()
    [4, 11]
    >>> bool(np.all(np.diff(res.critical_values) <= 0))
    True
    >>> bool(np.array_equal(res.rejected, res.adjusted_pvalues <= 0.05))
    True

    """
    d, exponent = _differentials(returns, benchmark, min_obs=2)
    level = check_finite_float(alpha, "alpha")
    if not 0.0 < level < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    studentized = check_bool(studentize, "studentize")
    n_obs, n_cols = d.shape
    length = _block_length(mean_block_length, n_obs)
    n_boot = check_int(n_bootstrap, "n_bootstrap", 1)
    rng = check_seed(seed)
    recompute = check_bool(restudentize, "restudentize") and studentized

    mean = d.mean(axis=0)
    scale = _bootstrap_std(d, length) if studentized else np.ones(n_cols)
    root_t = math.sqrt(n_obs)
    statistics = root_t * mean / scale
    p = 1.0 / length
    if recompute:
        boot = _bootstrap_tstats(d, p, n_boot, rng, np.zeros((1, n_cols)))[0]
    else:
        boot = root_t * (_bootstrap_means(d, p, n_boot, rng) - mean) / scale

    rejected = np.zeros(n_cols, dtype=bool)
    critical_values = []
    while True:
        active = ~rejected
        critical = _critical_value(np.max(boot[:, active], axis=1), level)
        critical_values.append(critical)
        new = active & (statistics >= critical) & (statistics > 0.0)
        rejected |= new
        if not new.any() or rejected.all():
            break

    adjusted = _stepdown_adjusted_pvalues(statistics, boot)
    crit = np.array(critical_values)
    if not studentized:  # back to return units (scaled by 2**exponent in _differentials)
        with np.errstate(over="ignore"):
            statistics = np.ldexp(statistics, exponent)
            crit = np.ldexp(crit, exponent)
        if not (np.all(np.isfinite(statistics)) and np.all(np.isfinite(crit))):
            raise ValueError(_STAT_OVERFLOW_MESSAGE)
    return StepMResult(
        rejected=rejected,
        statistics=statistics,
        critical_values=crit,
        adjusted_pvalues=adjusted,
        alpha=level,
        studentize=studentized,
        mean_block_length=length,
        n_bootstrap=n_boot,
        restudentize=recompute,
    )
