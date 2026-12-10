"""Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation."""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, NoReturn, TypeAlias

import numpy as np
import numpy.typing as npt

from quantskeptic._validation import (
    MAX_COMBINATIONS,
    ReturnsMatrixLike,
    as_float_array,
    as_returns_matrix,
    check_n_combinations,
)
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
        ties, scores within ``1e-9`` relative of each other counting as tied).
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
    rank of the tied values. Two scores of the same IS or OOS set are tied when they
    differ by at most ``1e-9`` times the largest absolute score of that set, so that ties
    of rounded (grid-valued) returns are not broken by floating-point rounding.

    Parameters
    ----------
    perf_matrix : array-like of shape (n_observations, n_configurations)
        Per-period returns, one column per strategy configuration (trial). At least 2
        columns.
    n_blocks : int, default 16
        Number of blocks ``S``: even, at least 2, and small enough that each half has at
        least 2 rows (``(S/2) * floor(T/S) >= 2``). ``C(S, S/2)`` may not exceed
        ``1 000 000`` combinations, so ``S <= 22``: run time and memory grow with this
        count (``S = 24`` already needs about 1.3 GB).
    metric : {"sharpe", "mean"} or callable, default "sharpe"
        Performance statistic computed per column on the IS and OOS rows: the
        per-period Sharpe ratio (``mean / std``, ``ddof=1``), the mean return, or a
        callable that receives the ``(n_rows, N)`` float array of the IS (or OOS) rows,
        in time order, and returns ``N`` finite scores, higher meaning better, e.g.
        ``lambda r: r.sum(axis=0)`` for the total return. Reduce over ``axis=0`` so that
        all columns are scored in one call; it is called twice per combination.
        The built-in metrics are combined from per-block statistics and are much faster
        than an equivalent callable (``C(S, S/2) = 12 870`` combinations for ``S = 16``).

    Returns
    -------
    PBOResult
        PBO, logits, relative ranks, the selected configuration and its IS/OOS
        performance per combination, and the probability of loss.

    Raises
    ------
    ValueError
        If the matrix is invalid (not 2-D, NaN/inf, fewer than 2 columns), ``n_blocks``
        is odd, smaller than 2, too large for ``T`` or gives more than 1 000 000
        combinations, ``metric`` is unknown, a column has zero volatility on an IS or
        OOS set with ``metric="sharpe"``, the values are so large that a built-in metric
        would overflow float64, or a callable metric returns anything other than ``N``
        finite values.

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
    if not callable(metric):
        _check_no_overflow(matrix, metric)

    # Step 1: S contiguous blocks of equal size; the oldest T mod S rows are dropped.
    block_size = n_obs // n_blocks
    n_dropped = n_obs - block_size * n_blocks
    blocks = matrix[n_dropped:].reshape(n_blocks, block_size, n_configs)

    # Step 2: IS blocks of each combination (lexicographic order) and their complement,
    # the OOS blocks, both as sorted block indices so that rows keep time order.
    is_blocks, oos_blocks = _split_blocks(n_blocks)
    n_comb = is_blocks.shape[0]
    logits = np.empty(n_comb)
    relative_ranks = np.empty(n_comb)
    selected = np.empty(n_comb, dtype=np.intp)
    is_perf = np.empty(n_comb)
    oos_perf = np.empty(n_comb)

    # Step 3: performance of every configuration on each set, a chunk of combinations at a
    # time (vectorized from block statistics for the built-in metrics, see M4.4 / D17).
    if callable(metric):
        chunks = _callable_performance(blocks, is_blocks, oos_blocks, metric)
    else:
        chunks = _builtin_performance(blocks, is_blocks, oos_blocks, metric)
    for rows, r_train, r_test in chunks:
        # Step 4: IS optimum (first maximum on ties) and its relative OOS rank, ranks 1..N
        # ascending, average rank on ties: (#values below) + (#equal incl. itself + 1) / 2.
        # Scores closer than `_TIE_RTOL` times the largest |score| of the set count as tied
        # (D23): sums of the same values in a different order differ by rounding, so on
        # grid-valued returns bit equality misses most ties.
        best, below, equal = _select_and_rank(r_train, r_test)
        picked = np.arange(best.shape[0])
        best_oos = r_test[picked, best]
        w = (below + (equal + 1) / 2.0) / (n_configs + 1)
        # Step 5: logit; w is in [1/(N+1), N/(N+1)] so the logit is always finite.
        selected[rows] = best
        relative_ranks[rows] = w
        logits[rows] = np.log(w / (1.0 - w))
        is_perf[rows] = r_train[picked, best]
        oos_perf[rows] = best_oos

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
    ``is_performance`` and ``oos_performance`` arrays of a :class:`PBOResult`). The slope
    is a diagnostic, not a test of overfitting: the IS and OOS halves of one sample are
    mechanically anti-correlated, so ``beta`` is negative even for a genuine edge. With
    ``metric="mean"`` and the same configuration selected in every combination,
    ``beta = -1`` exactly, because the IS and OOS halves average to the full-sample mean.
    Compare slopes across searches on the same data rather than reading the sign alone.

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
    check_n_combinations(
        n_blocks,
        n_blocks // 2,
        f"CSCV with n_blocks={n_blocks}",
        f"use n_blocks <= {_MAX_N_BLOCKS} (the papers use 16)",
    )


#: Largest even ``S`` with ``C(S, S/2) <= MAX_COMBINATIONS`` (22 for the limit of 1e6).
_MAX_N_BLOCKS = max(s for s in range(2, 64, 2) if math.comb(s, s // 2) <= MAX_COMBINATIONS)

#: Relative tolerance under which two scores of one IS or OOS set are tied, as a fraction of
#: the largest |score| of that set (D23). Rounding of the per-set statistics is around
#: 1e-15 relative; distinct values of grid-valued returns are about 1e-3 relative apart.
_TIE_RTOL = 1e-9


def _select_and_rank(
    r_train: npt.NDArray[np.float64], r_test: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """IS optimum and OOS counts below / equal to it, ties within ``_TIE_RTOL``.

    For each row (combination) returns the first column whose IS score is within the tie
    tolerance of the row maximum, the number of OOS scores strictly below the OOS score of
    that column (beyond the tolerance) and the number tied with it (itself included).
    """
    tol_train = _TIE_RTOL * np.abs(r_train).max(axis=1)
    near_max = r_train >= (r_train.max(axis=1) - tol_train)[:, None]
    best = np.argmax(near_max, axis=1)
    best_oos = r_test[np.arange(best.shape[0]), best]
    tol_test = (_TIE_RTOL * np.abs(r_test).max(axis=1))[:, None]
    diff = r_test - best_oos[:, None]
    below = np.count_nonzero(diff < -tol_test, axis=1)
    equal = np.count_nonzero(np.abs(diff) <= tol_test, axis=1)
    return best.astype(np.intp), below, equal


#: Upper bound on the number of ``(combination, block, configuration)`` statistics gathered
#: at once (about 16 MB of float64), so memory stays flat for large ``C(S, S/2) * N``.
_CHUNK_ELEMENTS = 2_000_000

_PerfChunk: TypeAlias = tuple[slice, npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _split_blocks(n_blocks: int) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """IS block indices of every CSCV combination and the complementary OOS indices.

    Both arrays have shape ``(C(S, S/2), S/2)`` with sorted rows; the IS rows follow the
    lexicographic order of ``itertools.combinations(range(S), S/2)``.
    """
    half = n_blocks // 2
    is_blocks = np.array(list(itertools.combinations(range(n_blocks), half)), dtype=np.intp)
    in_sample = np.zeros((is_blocks.shape[0], n_blocks), dtype=bool)
    np.put_along_axis(in_sample, is_blocks, True, axis=1)
    # np.nonzero scans row by row, so each row of the complement is sorted.
    oos_blocks = np.nonzero(~in_sample)[1].reshape(-1, half).astype(np.intp)
    return is_blocks, oos_blocks


def _chunk_slices(n_comb: int, per_comb: int) -> Iterator[slice]:
    step = max(1, _CHUNK_ELEMENTS // max(1, per_comb))
    for lo in range(0, n_comb, step):
        yield slice(lo, min(lo + step, n_comb))


def _builtin_performance(
    blocks: npt.NDArray[np.float64],
    is_blocks: npt.NDArray[np.intp],
    oos_blocks: npt.NDArray[np.intp],
    metric: PBOMetric,
) -> Iterator[_PerfChunk]:
    """Yield IS/OOS Sharpe ratios or means of all configurations, by chunk of combinations.

    The IS (OOS) set is a union of whole blocks of equal size ``m``, so its statistics are
    combined from per-block statistics computed once: ``O(S * N)`` work per combination
    instead of ``O(T * N)``. Reductions run block by block in the same order for every
    column, so identical columns get bit-identical statistics (ties are preserved).
    """
    n_blocks, block_size, n_configs = blocks.shape
    half_rows = (n_blocks // 2) * block_size
    block_sum = blocks.sum(axis=1)  # (S, N)
    if metric == "sharpe":
        # Pairwise (parallel) variance decomposition, Chan, Golub & LeVeque (1983):
        # SS(union) = sum_b SS_b + m * sum_b (mean_b - mean_union)^2, with each SS_b by the
        # two-pass formula inside its block. Unlike `sum(x^2) - (sum x)^2 / n` this has no
        # cancellation when |mean| >> std, and a set whose values are all equal gets
        # SS = 0 exactly (rounding-level at worst), as the two-pass `np.std` does.
        block_mean = block_sum / block_size
        block_ss = ((blocks - block_mean[:, None, :]) ** 2).sum(axis=1)
        block_maxabs = np.abs(blocks).max(axis=1)
    for rows in _chunk_slices(is_blocks.shape[0], (n_blocks // 2) * n_configs):
        scores = []
        for side in (is_blocks[rows], oos_blocks[rows]):
            mean = block_sum[side].sum(axis=1) / half_rows
            if metric == "mean":
                scores.append(mean)
                continue
            between = block_mean[side] - mean[:, None, :]
            ss = block_ss[side].sum(axis=1) + block_size * (between * between).sum(axis=1)
            std = np.sqrt(ss / (half_rows - 1))
            # Same zero-volatility rule as `sharpe_ratio` (M1.8), per column and set, with
            # the scale max|r| over the set = the max of its blocks' max|r|.
            zero_vol = std <= _ZERO_VOLATILITY_RTOL * block_maxabs[side].max(axis=1)
            if np.any(zero_vol):
                _raise_zero_volatility(zero_vol)
            scores.append(mean / std)
        yield rows, scores[0], scores[1]


def _check_no_overflow(matrix: npt.NDArray[np.float64], metric: PBOMetric) -> None:
    """Refuse values so large that the built-in metric would overflow float64.

    With ``M = max |r|`` over ``T`` rows, every sum in `_builtin_performance` is at most
    ``T M`` and every sum of squares at most ``T (2 M)^2`` (deviations from a mean are at
    most ``2 M``). Checking these bounds up front keeps the chunked computation free of
    overflow, as ``sharpe_ratio`` does for a single series (D25).
    """
    n_obs = matrix.shape[0]
    max_abs = float(np.max(np.abs(matrix)))
    limit = sys.float_info.max / n_obs
    if metric == "sharpe":
        limit = math.sqrt(limit) / 2.0
    if max_abs > limit:
        raise ValueError(
            f"perf_matrix values up to {max_abs:.3g} overflow float64 in the {metric!r} "
            "metric; values this large are not per-period returns."
        )


def _raise_zero_volatility(zero_vol: npt.NDArray[np.bool_]) -> NoReturn:
    first = int(np.flatnonzero(zero_vol.any(axis=1))[0])
    cols = np.flatnonzero(zero_vol[first]).tolist()
    raise ValueError(
        f"columns {cols} have zero volatility on an in-sample or out-of-sample set; "
        "the Sharpe ratio is undefined. Use metric='mean' or remove these columns."
    )


def _callable_performance(
    blocks: npt.NDArray[np.float64],
    is_blocks: npt.NDArray[np.intp],
    oos_blocks: npt.NDArray[np.intp],
    metric: MetricCallable,
) -> Iterator[_PerfChunk]:
    """Yield IS/OOS scores of a user metric, called twice per combination (no shortcut)."""
    n_configs = blocks.shape[2]
    for rows in _chunk_slices(is_blocks.shape[0], blocks.shape[1] * n_configs):
        idx = range(rows.start, rows.stop)
        r_train = np.empty((len(idx), n_configs))
        r_test = np.empty((len(idx), n_configs))
        for i, c in enumerate(idx):
            r_train[i] = _call_metric(blocks[is_blocks[c]].reshape(-1, n_configs), metric)
            r_test[i] = _call_metric(blocks[oos_blocks[c]].reshape(-1, n_configs), metric)
        yield rows, r_train, r_test


def _call_metric(
    returns: npt.NDArray[np.float64], metric: MetricCallable
) -> npt.NDArray[np.float64]:
    """Apply a user metric to a copy of the block and validate its ``N`` scores."""
    n_configs = returns.shape[1]
    # A copy, so that a metric mutating its input cannot alter the other combinations.
    scores = as_float_array(metric(returns.copy()), "the metric callable output")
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
