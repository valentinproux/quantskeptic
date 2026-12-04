"""Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from quantskeptic._validation import ReturnsMatrixLike, as_returns_matrix
from quantskeptic.stats.sharpe import _ZERO_VOLATILITY_RTOL

__all__ = [
    "DegradationResult",
    "PBOResult",
    "degradation_regression",
    "probability_of_backtest_overfitting",
]

PBOMetric = Literal["sharpe", "mean"]
#: A user metric maps a ``(n_rows, N)`` returns block to ``N`` scores (higher is better).
MetricCallable: TypeAlias = Callable[[npt.NDArray[np.float64]], npt.ArrayLike]


@dataclass(frozen=True)
class PBOResult:
    """Result of :func:`probability_of_backtest_overfitting`.

    All arrays have one entry per CSCV combination, in the lexicographic order of
    ``itertools.combinations(range(n_blocks), n_blocks // 2)`` (the in-sample blocks).

    Attributes
    ----------
    pbo : float
        Probability of Backtest Overfitting: share of combinations whose logit is
        ``<= 0``, i.e. where the in-sample best configuration ranks at or below the
        out-of-sample median. In [0, 1].
    logits : numpy.ndarray of shape (n_combinations,)
        ``lambda_c = ln(w_c / (1 - w_c))`` with ``w_c`` the relative out-of-sample rank
        of the selected configuration.
    relative_ranks : numpy.ndarray of shape (n_combinations,)
        ``w_c = rank / (N + 1)`` in ``(0, 1)``, ranks ``1..N`` ascending (average rank on
        ties).
    selected : numpy.ndarray of shape (n_combinations,)
        Column index ``n*`` of the in-sample best configuration (first one on ties).
    is_performance : numpy.ndarray of shape (n_combinations,)
        In-sample performance of the selected configuration.
    oos_performance : numpy.ndarray of shape (n_combinations,)
        Out-of-sample performance of the same configuration.
    prob_loss : float
        Share of combinations where ``oos_performance < 0``. It is a probability of
        loss only for metrics whose break-even level is 0 (Sharpe ratio, mean, total
        return); for other custom metrics it is just the share of negative scores.
    n_blocks : int
        Number of blocks ``S``.
    n_dropped : int
        Number of leading rows dropped so that the ``S`` blocks have equal size.

    """

    pbo: float
    logits: npt.NDArray[np.float64]
    relative_ranks: npt.NDArray[np.float64]
    selected: npt.NDArray[np.intp]
    is_performance: npt.NDArray[np.float64]
    oos_performance: npt.NDArray[np.float64]
    prob_loss: float
    n_blocks: int
    n_dropped: int

    @property
    def n_combinations(self) -> int:
        """Number of CSCV combinations ``C(S, S/2)``."""
        return int(self.logits.shape[0])


def probability_of_backtest_overfitting(
    perf_matrix: ReturnsMatrixLike,
    n_blocks: int = 16,
    metric: PBOMetric | MetricCallable = "sharpe",
) -> PBOResult:
    """Estimate the Probability of Backtest Overfitting (PBO) with CSCV.

    Combinatorially Symmetric Cross-Validation (CSCV) splits the ``T`` rows of the
    ``(T, N)`` matrix of per-period returns of ``N`` strategy configurations into ``S``
    contiguous blocks of equal size. For each of the ``C(S, S/2)`` ways to pick half of
    the blocks as the in-sample (IS) set, with the other half as the out-of-sample
    (OOS) set, it selects the configuration ``n*`` with the best IS performance and
    records its relative OOS rank ``w = rank / (N + 1)`` (ranks ``1..N`` ascending) and
    the logit ``lambda = ln(w / (1 - w))``. The PBO is the share of combinations with
    ``lambda <= 0``: how often the IS optimum does no better than the OOS median.

    Without any skill, the OOS rank of ``n*`` is uniform and the PBO is about 0.5
    (exactly ``floor((N + 1) / 2) / N`` in expectation for IID configurations); a PBO
    close to 0 means the selection procedure picks configurations that keep their edge
    out of sample.

    When ``T`` is not a multiple of ``S`` the first ``T mod S`` rows (the oldest) are
    dropped. On ties, ``n*`` is the first best column and the OOS rank is the average
    rank of the tied values.

    Parameters
    ----------
    perf_matrix : array-like of shape (n_observations, n_configurations)
        Per-period returns, one column per strategy configuration (trial). At least 2
        columns.
    n_blocks : int, default 16
        Number of blocks ``S``: even, at least 2, and small enough that each half has at
        least 2 rows (``(S/2) * floor(T/S) >= 2``).
    metric : {"sharpe", "mean"} or callable, default "sharpe"
        Performance statistic computed per column on the IS and OOS rows: the
        per-period Sharpe ratio (``mean / std``, ``ddof=1``), the mean return, or a
        callable that receives the ``(n_rows, N)`` float array of the IS (or OOS) rows,
        in time order, and returns ``N`` finite scores, higher meaning better, e.g.
        ``lambda r: r.sum(axis=0)`` for the total return. Reduce over ``axis=0`` so that
        all columns are scored in one call; it is called twice per combination.

    Returns
    -------
    PBOResult
        PBO, logits, relative ranks, the selected configuration and its IS/OOS
        performance per combination, and the probability of loss.

    Raises
    ------
    ValueError
        If the matrix is invalid (not 2-D, NaN/inf, fewer than 2 columns), ``n_blocks``
        is odd, smaller than 2 or too large for ``T``, ``metric`` is unknown, a
        column has zero volatility on an IS or OOS set with ``metric="sharpe"``, or a
        callable metric returns anything other than ``N`` finite values.

    References
    ----------
    Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability
    of Backtest Overfitting. Journal of Computational Finance 20(4), 39-69. CSCV
    algorithm (steps 1-6) and the "performance degradation and probability of loss"
    section.

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> result = probability_of_backtest_overfitting(
    ...     noise_strategies(1000, 20, seed=0), n_blocks=8
    ... )
    >>> result.n_combinations
    70
    >>> 0.0 <= result.pbo <= 1.0
    True

    A custom metric scores all columns of a block at once:

    >>> total_return = probability_of_backtest_overfitting(
    ...     noise_strategies(1000, 20, seed=0), n_blocks=8, metric=lambda r: r.sum(axis=0)
    ... )
    >>> total_return.n_combinations
    70

    """
    matrix = as_returns_matrix(perf_matrix, min_obs=2, min_cols=2)
    n_obs, n_configs = matrix.shape
    if not callable(metric) and metric not in ("sharpe", "mean"):
        raise ValueError(f"metric must be 'sharpe', 'mean' or a callable, got {metric!r}.")
    _check_n_blocks(n_blocks, n_obs)

    # Step 1: S contiguous blocks of equal size; the oldest T mod S rows are dropped.
    block_size = n_obs // n_blocks
    n_dropped = n_obs - block_size * n_blocks
    blocks = matrix[n_dropped:].reshape(n_blocks, block_size, n_configs)

    combinations = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    n_comb = len(combinations)
    logits = np.empty(n_comb)
    relative_ranks = np.empty(n_comb)
    selected = np.empty(n_comb, dtype=np.intp)
    is_perf = np.empty(n_comb)
    oos_perf = np.empty(n_comb)

    all_blocks = set(range(n_blocks))
    for c, train_blocks in enumerate(combinations):
        # Step 2: IS set = the chosen blocks, OOS set = the complement (time order kept).
        test_blocks = sorted(all_blocks.difference(train_blocks))
        train = blocks[list(train_blocks)].reshape(-1, n_configs)
        test = blocks[test_blocks].reshape(-1, n_configs)
        # Step 3: performance of every configuration on each set.
        r_train = _performance(train, metric)
        r_test = _performance(test, metric)
        # Step 4: IS optimum and its relative OOS rank (ranks 1..N ascending).
        best = int(np.argmax(r_train))
        # Average rank on ties: (#values below) + (#values equal, itself included + 1) / 2.
        below = np.count_nonzero(r_test < r_test[best])
        equal = np.count_nonzero(r_test == r_test[best])
        rank = below + (equal + 1) / 2.0
        w = rank / (n_configs + 1)
        # Step 5: logit; w is in [1/(N+1), N/(N+1)] so the logit is always finite.
        selected[c] = best
        relative_ranks[c] = w
        logits[c] = math.log(w / (1.0 - w))
        is_perf[c] = r_train[best]
        oos_perf[c] = r_test[best]

    # Step 6: PBO = share of combinations with lambda <= 0 (Bailey et al. 2017, eq. for phi).
    pbo = float(np.mean(logits <= 0.0))
    prob_loss = float(np.mean(oos_perf < 0.0))
    return PBOResult(
        pbo=pbo,
        logits=logits,
        relative_ranks=relative_ranks,
        selected=selected,
        is_performance=is_perf,
        oos_performance=oos_perf,
        prob_loss=prob_loss,
        n_blocks=n_blocks,
        n_dropped=n_dropped,
    )


@dataclass(frozen=True)
class DegradationResult:
    """Result of :func:`degradation_regression`.

    Attributes
    ----------
    slope : float
        OLS slope ``beta`` of out-of-sample on in-sample performance of the selected
        configurations. Negative values mean that a better in-sample optimum is followed
        by a worse out-of-sample result (performance degradation).
    intercept : float
        OLS intercept ``alpha``.
    r_squared : float
        Coefficient of determination of the fit, in [0, 1].
    n_points : int
        Number of ``(IS, OOS)`` pairs used, one per CSCV combination.

    """

    slope: float
    intercept: float
    r_squared: float
    n_points: int


def degradation_regression(result: PBOResult) -> DegradationResult:
    """Regress out-of-sample on in-sample performance of the CSCV-selected configurations.

    Fits by ordinary least squares, over the CSCV combinations ``c``,

    ``R_oos(n*_c) = alpha + beta * R_is(n*_c) + eps_c``

    where ``n*_c`` is the in-sample best configuration of combination ``c`` (the
    ``is_performance`` and ``oos_performance`` arrays of a :class:`PBOResult`). A negative
    slope ``beta`` is the signature of overfitting: the more the in-sample optimum
    outperforms, the more it underperforms out of sample. With ``metric="mean"`` and the
    same configuration selected in every combination, ``beta = -1`` exactly, because the IS
    and OOS halves average to the full-sample mean.

    Parameters
    ----------
    result : PBOResult
        Output of :func:`probability_of_backtest_overfitting`.

    Returns
    -------
    DegradationResult
        Slope, intercept, ``R^2`` and number of points.

    Raises
    ------
    ValueError
        If ``result`` is not a :class:`PBOResult`, has fewer than 2 combinations, or its
        in-sample or out-of-sample performances are constant (slope or ``R^2``
        undefined).

    References
    ----------
    Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability
    of Backtest Overfitting. Journal of Computational Finance 20(4), 39-69. The
    "performance degradation and probability of loss" section (regression of OOS on IS
    performance of the in-sample optimum).

    Examples
    --------
    >>> from quantskeptic.data import noise_strategies
    >>> pbo = probability_of_backtest_overfitting(noise_strategies(1000, 20, seed=0), n_blocks=8)
    >>> fit = degradation_regression(pbo)
    >>> fit.n_points
    70
    >>> 0.0 <= fit.r_squared <= 1.0
    True

    """
    if not isinstance(result, PBOResult):
        raise ValueError(
            f"result must be a PBOResult from probability_of_backtest_overfitting, "
            f"got {type(result).__name__}."
        )
    x = np.asarray(result.is_performance, dtype=np.float64)
    y = np.asarray(result.oos_performance, dtype=np.float64)
    n = int(x.shape[0])
    if n < 2:
        raise ValueError(f"at least 2 combinations are needed for a regression, got {n}.")
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(dx @ dx)
    syy = float(dy @ dy)
    # Same scale-aware zero test as the zero-volatility rule (M1.8): centred sums of
    # squares below rounding noise of the values mean the series is constant.
    tol = _ZERO_VOLATILITY_RTOL
    if math.sqrt(sxx / n) <= tol * float(np.max(np.abs(x))):
        raise ValueError(
            "in-sample performances of the selected configurations are constant; "
            "the regression slope is undefined."
        )
    if math.sqrt(syy / n) <= tol * float(np.max(np.abs(y))):
        raise ValueError(
            "out-of-sample performances of the selected configurations are constant; "
            "R^2 is undefined."
        )
    sxy = float(dx @ dy)
    slope = sxy / sxx
    intercept = float(y.mean()) - slope * float(x.mean())
    # R^2 = corr(x, y)^2 for a simple regression with intercept; clip rounding excess.
    r_squared = min(1.0, sxy * sxy / (sxx * syy))
    return DegradationResult(slope=slope, intercept=intercept, r_squared=r_squared, n_points=n)


def _check_n_blocks(n_blocks: int, n_obs: int) -> None:
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int | np.integer):
        raise ValueError(f"n_blocks must be an int, got {type(n_blocks).__name__}.")
    if n_blocks < 2 or n_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be an even integer >= 2, got {n_blocks}.")
    if n_blocks > n_obs:
        raise ValueError(
            f"n_blocks ({n_blocks}) cannot exceed the number of observations ({n_obs})."
        )
    half_rows = (n_blocks // 2) * (n_obs // n_blocks)
    if half_rows < 2:
        raise ValueError(
            f"with {n_obs} observations and n_blocks={n_blocks}, each in-sample/out-of-sample "
            f"half has {half_rows} row(s); at least 2 are needed. Use fewer blocks."
        )


def _performance(
    returns: npt.NDArray[np.float64], metric: PBOMetric | MetricCallable
) -> npt.NDArray[np.float64]:
    """Column-wise performance statistic of a ``(rows, N)`` returns block."""
    if callable(metric):
        return _call_metric(returns, metric)
    mean = returns.mean(axis=0)
    if metric == "mean":
        return mean
    std = returns.std(axis=0, ddof=1)
    # Same zero-volatility rule as `sharpe_ratio` (see M1.8), applied per column.
    scale = np.max(np.abs(returns), axis=0)
    zero_vol = std <= _ZERO_VOLATILITY_RTOL * scale
    if np.any(zero_vol):
        cols = np.flatnonzero(zero_vol).tolist()
        raise ValueError(
            f"columns {cols} have zero volatility on an in-sample or out-of-sample set; "
            "the Sharpe ratio is undefined. Use metric='mean' or remove these columns."
        )
    return np.asarray(mean / std, dtype=np.float64)


def _call_metric(
    returns: npt.NDArray[np.float64], metric: MetricCallable
) -> npt.NDArray[np.float64]:
    """Apply a user metric to a copy of the block and validate its ``N`` scores."""
    n_configs = returns.shape[1]
    # A copy, so that a metric mutating its input cannot alter the other combinations.
    scores = np.asarray(metric(returns.copy()), dtype=np.float64)
    if scores.shape != (n_configs,):
        raise ValueError(
            f"the metric callable must return one score per column, shape ({n_configs},), "
            f"got shape {scores.shape}. Reduce over axis=0."
        )
    if not np.all(np.isfinite(scores)):
        bad = np.flatnonzero(~np.isfinite(scores)).tolist()
        raise ValueError(
            f"the metric callable returned NaN or infinite scores for columns {bad} on an "
            "in-sample or out-of-sample set."
        )
    return scores
