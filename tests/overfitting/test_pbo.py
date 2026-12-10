from __future__ import annotations

import dataclasses
import itertools
import math
import tracemalloc
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import quantskeptic
import quantskeptic._validation as qs_validation
from quantskeptic import (
    DegradationResult,
    PBOResult,
    degradation_regression,
    probability_of_backtest_overfitting,
    sharpe_ratio,
)
from quantskeptic.data import noise_strategies
from quantskeptic.overfitting import pbo as pbo_module
from quantskeptic.overfitting.pbo import PBOMetric


def _reference_pbo(
    matrix: np.ndarray, n_blocks: int, metric: str | Callable[[np.ndarray], np.ndarray]
) -> tuple[float, list[float], list[int], list[float], list[float]]:
    """Plain-loop CSCV written directly from the CSCV steps of Bailey et al. (2017).

    Independent of the implementation: per-column statistics via `sharpe_ratio` /
    `np.mean` (a callable metric is applied to one column at a time), ranks counted by
    hand (ties: average rank), lambda <= 0 counted by hand.
    """
    n_obs, n_cols = matrix.shape
    size = n_obs // n_blocks
    start = n_obs - size * n_blocks
    rows = [list(range(start + b * size, start + (b + 1) * size)) for b in range(n_blocks)]

    def perf(sub: np.ndarray, j: int) -> float:
        col = sub[:, j]
        if callable(metric):
            return float(np.asarray(metric(sub[:, [j]]))[0])
        return sharpe_ratio(col) if metric == "sharpe" else float(np.mean(col))

    logits: list[float] = []
    selected: list[int] = []
    is_perf: list[float] = []
    oos_perf: list[float] = []
    for train_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        train_rows = [r for b in train_blocks for r in rows[b]]
        test_rows = [r for b in range(n_blocks) if b not in train_blocks for r in rows[b]]
        r_is = [perf(matrix[train_rows], j) for j in range(n_cols)]
        r_oos = [perf(matrix[test_rows], j) for j in range(n_cols)]
        best = max(range(n_cols), key=lambda j: (r_is[j], -j))  # first maximum
        below = sum(1 for v in r_oos if v < r_oos[best])
        equal = sum(1 for v in r_oos if v == r_oos[best])  # includes `best` itself
        rank = below + (equal + 1) / 2.0
        w = rank / (n_cols + 1)
        logits.append(math.log(w / (1 - w)))
        selected.append(best)
        is_perf.append(r_is[best])
        oos_perf.append(r_oos[best])
    pbo = sum(1 for lam in logits if lam <= 0) / len(logits)
    return pbo, logits, selected, is_perf, oos_perf


# ------------------------------------------------------------------ known values


def test_hand_computed_example_mean_metric() -> None:
    # S = 2 blocks of 2 rows. Block means (A, B): col0 (1, -1), col1 (0, 2), col2 (0.5, 0).
    # IS = A: n* = col0, OOS means (-1, 2, 0) -> rank 1, w = 1/4, lambda = ln(1/3) <= 0.
    # IS = B: n* = col1, OOS means (1, 0, 0.5) -> rank 1, w = 1/4, lambda = ln(1/3) <= 0.
    m = np.array([[1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [-1.0, 2.0, 0.0], [-1.0, 2.0, 0.0]])
    res = probability_of_backtest_overfitting(m, n_blocks=2, metric="mean")
    assert res.pbo == 1.0
    np.testing.assert_allclose(res.logits, [math.log(1 / 3)] * 2)
    np.testing.assert_allclose(res.relative_ranks, [0.25, 0.25])
    np.testing.assert_array_equal(res.selected, [0, 1])
    np.testing.assert_allclose(res.is_performance, [1.0, 2.0])
    np.testing.assert_allclose(res.oos_performance, [-1.0, 0.0])
    assert res.prob_loss == 0.5  # -1 < 0 counts, 0 does not (strict)
    assert res.n_combinations == 2
    assert res.n_blocks == 2
    assert res.n_dropped == 0


def test_hand_computed_example_sharpe_metric() -> None:
    # S = 2, 2 configurations. col0: block A (1, 3) SR = 2/sqrt(2), block B (1, -1) SR = 0.
    # col1: block A (0, 1) SR = 0.5/sqrt(0.5) = 1/sqrt(2), block B (2, 4) SR = 3/sqrt(2).
    # IS = A: n* = col0 (sqrt(2) > 1/sqrt(2)); OOS (0, 3/sqrt(2)) -> rank 1, w = 1/3.
    # IS = B: n* = col1; OOS (sqrt(2), 1/sqrt(2)) -> rank 1, w = 1/3. PBO = 1.
    m = np.array([[1.0, 0.0], [3.0, 1.0], [1.0, 2.0], [-1.0, 4.0]])
    res = probability_of_backtest_overfitting(m, n_blocks=2)
    assert res.pbo == 1.0
    np.testing.assert_array_equal(res.selected, [0, 1])
    np.testing.assert_allclose(res.is_performance, [math.sqrt(2), 3 / math.sqrt(2)])
    np.testing.assert_allclose(res.oos_performance, [0.0, 1 / math.sqrt(2)], atol=1e-15)
    np.testing.assert_allclose(res.logits, [math.log(0.5)] * 2)
    assert res.prob_loss == 0.0


@pytest.mark.parametrize("metric", ["sharpe", "mean"])
@pytest.mark.parametrize(
    ("n_obs", "n_cols", "n_blocks", "seed"),
    [(40, 2, 2, 0), (61, 5, 4, 1), (100, 7, 6, 2), (203, 10, 8, 3), (150, 3, 10, 4)],
)
def test_matches_plain_loop_reference(
    metric: PBOMetric, n_obs: int, n_cols: int, n_blocks: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    # Heterogeneous drifts so that both selected columns and ranks vary across splits.
    m = rng.normal(0.0, 0.01, (n_obs, n_cols)) + rng.normal(0.0, 0.003, n_cols)
    res = probability_of_backtest_overfitting(m, n_blocks=n_blocks, metric=metric)
    pbo, logits, selected, is_perf, oos_perf = _reference_pbo(m, n_blocks, metric)
    assert res.pbo == pbo
    np.testing.assert_allclose(res.logits, logits, rtol=1e-12)
    np.testing.assert_array_equal(res.selected, selected)
    np.testing.assert_allclose(res.is_performance, is_perf, rtol=1e-10)
    np.testing.assert_allclose(res.oos_performance, oos_perf, rtol=1e-10)
    assert res.prob_loss == np.mean(np.array(oos_perf) < 0)
    assert res.n_combinations == math.comb(n_blocks, n_blocks // 2)
    assert res.n_dropped == n_obs % n_blocks


# ------------------------------------------------- vectorized implementation (M4.4)


def _assert_matches_reference(m: np.ndarray, n_blocks: int, metric: PBOMetric) -> None:
    res = probability_of_backtest_overfitting(m, n_blocks=n_blocks, metric=metric)
    pbo, logits, selected, is_perf, oos_perf = _reference_pbo(m, n_blocks, metric)
    assert res.pbo == pbo
    np.testing.assert_allclose(res.logits, logits, rtol=1e-12)
    np.testing.assert_array_equal(res.selected, selected)
    np.testing.assert_allclose(res.is_performance, is_perf, rtol=1e-10)
    np.testing.assert_allclose(res.oos_performance, oos_perf, rtol=1e-10)


@pytest.mark.parametrize("metric", ["sharpe", "mean"])
def test_vectorized_matches_reference_with_many_blocks(metric: PBOMetric) -> None:
    # S = 12 (924 combinations, 6 blocks per half) with 5 remainder rows dropped.
    rng = np.random.default_rng(30)
    m = rng.normal(0.0, 0.01, (77, 6)) + rng.normal(0.0, 0.004, 6)
    _assert_matches_reference(m, 12, metric)


@pytest.mark.parametrize("metric", ["sharpe", "mean"])
def test_vectorized_keeps_exact_ties_of_duplicated_columns(metric: PBOMetric) -> None:
    # Columns 3 and 4 are copies of column 0: their block statistics must stay bit-identical
    # so that n* is never a later copy and the three copies tie in every OOS set.
    rng = np.random.default_rng(31)
    base = rng.normal(0.0, 0.01, (90, 3)) + np.array([0.004, 0.0, -0.002])
    m = np.column_stack([base, base[:, 0], base[:, 0]])
    res = probability_of_backtest_overfitting(m, n_blocks=6, metric=metric)
    assert not np.any(np.isin(res.selected, [3, 4]))
    picked_copy = res.selected == 0
    assert picked_copy.any()
    # Three tied copies: rank = (#values below) + (3 + 1) / 2, an integer.
    ranks = res.relative_ranks[picked_copy] * (m.shape[1] + 1)
    np.testing.assert_allclose(ranks, np.round(ranks), atol=1e-12)
    _assert_matches_reference(m, 6, metric)


def test_sharpe_is_accurate_when_mean_dwarfs_volatility() -> None:
    # Pathological |mean| / std ~ 1e6. A one-pass `sum(x^2) - (sum x)^2 / n` has a relative
    # variance error ~ eps (mean/std)^2: measured 6e-5 to 5e-4 here. The per-block
    # decomposition only inherits the rounding of the block means, ~ eps * mean/std * few:
    # measured 2e-11 to 6e-11 on 5 seeds. rtol 1e-8 leaves a 100x margin over the latter
    # and still fails the one-pass formula by more than 3 orders of magnitude.
    rng = np.random.default_rng(32)
    m = 1e3 + rng.normal(0.0, 1e-3, (120, 5)) + rng.normal(0.0, 3e-4, 5)
    res = probability_of_backtest_overfitting(m, n_blocks=8)
    pbo, _, selected, is_perf, oos_perf = _reference_pbo(m, 8, "sharpe")
    assert res.pbo == pbo
    np.testing.assert_array_equal(res.selected, selected)
    np.testing.assert_allclose(res.is_performance, is_perf, rtol=1e-8)
    np.testing.assert_allclose(res.oos_performance, oos_perf, rtol=1e-8)


_CHUNK_METRICS: dict[str, PBOMetric | Callable[[np.ndarray], np.ndarray]] = {
    "sharpe": "sharpe",
    "mean": "mean",
    "callable": lambda r: r.sum(axis=0) / (1.0 + r.std(axis=0)),
}


@pytest.mark.parametrize("name", list(_CHUNK_METRICS))
def test_result_does_not_depend_on_chunk_size(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    metric = _CHUNK_METRICS[name]
    m = noise_strategies(160, 6, seed=33) + np.linspace(-0.002, 0.002, 6)
    whole = probability_of_backtest_overfitting(m, n_blocks=8, metric=metric)
    # One combination per chunk (70 chunks), then an uneven split (chunks of 3 + remainder).
    for limit in (1, 3 * 4 * 6):
        monkeypatch.setattr(pbo_module, "_CHUNK_ELEMENTS", limit)
        chunked = probability_of_backtest_overfitting(m, n_blocks=8, metric=metric)
        assert chunked.pbo == whole.pbo
        np.testing.assert_array_equal(chunked.logits, whole.logits)
        np.testing.assert_array_equal(chunked.selected, whole.selected)
        np.testing.assert_array_equal(chunked.is_performance, whole.is_performance)
        np.testing.assert_array_equal(chunked.oos_performance, whole.oos_performance)


def test_zero_volatility_error_names_columns_of_the_first_offending_set() -> None:
    # S = 2: column 1 is flat on block 0 and column 2 on block 1. The first combination has
    # IS = block 0, so the error reports column 1, as a combination-by-combination loop would.
    m = noise_strategies(40, 3, seed=34)
    m[:20, 1] = 0.0
    m[20:, 2] = 0.0
    with pytest.raises(ValueError, match=r"columns \[1\] have zero volatility"):
        probability_of_backtest_overfitting(m, n_blocks=2)


@pytest.mark.parametrize("level", [0.0, 0.01, -0.0137, 1e3 + 0.1])
@pytest.mark.parametrize("n_blocks", [2, 4])
def test_constant_on_one_half_only_raises_for_any_level(level: float, n_blocks: int) -> None:
    # Flat at `level` on the first half, active on the second: the half's own std must come
    # out at rounding level (caught by the M1.8 rule), not polluted by the distance between
    # `level` and the other half's values (a globally centred sum of squares failed this).
    m = noise_strategies(40, 3, seed=35)
    m[:20, 0] = level
    m[20:, 0] += 0.05
    with pytest.raises(ValueError, match=r"columns \[0\] have zero volatility"):
        probability_of_backtest_overfitting(m, n_blocks=n_blocks)


# ---------------------------------------------------------- sanity / calibration


def test_noise_gives_pbo_near_one_half() -> None:
    # Backlog M4.1 acceptance: pure noise => PBO in [0.35, 0.65] for a fixed seed.
    res = probability_of_backtest_overfitting(noise_strategies(1000, 50, seed=7), n_blocks=16)
    assert res.n_combinations == 12870
    assert 0.35 <= res.pbo <= 0.65


def test_strong_single_edge_gives_pbo_near_zero() -> None:
    # One configuration with per-period SR = 0.3 among 19 noise ones: on 500-row halves the
    # SR standard error is ~0.045, so it is selected and ranks first out of sample nearly
    # always. Backlog M4.1 acceptance: PBO < 0.05.
    m = noise_strategies(1000, 20, seed=11)
    m[:, 5] += 0.003
    res = probability_of_backtest_overfitting(m, n_blocks=16)
    assert res.pbo < 0.05
    assert np.mean(res.selected == 5) > 0.99
    assert res.prob_loss < 0.01


@pytest.mark.parametrize("n_cols", [2, 3, 4, 5])
def test_noise_pbo_expectation_matches_closed_form(n_cols: int) -> None:
    # With IID configurations and disjoint IS/OOS rows, the OOS rank of n* is uniform on
    # 1..N, so E[PBO] = P(rank <= (N + 1) / 2) = floor((N + 1) / 2) / N (2/3 for N = 3,
    # 1/2 for even N). Averaged over 300 independent seeds: the per-matrix PBO sd is
    # 0.27-0.34 for these N (measured on this exact setting), so the standard error of the
    # mean is <= 0.020 and the 0.07 tolerance is > 3.5 se (observed deviations <= 0.028).
    expected = ((n_cols + 1) // 2) / n_cols
    pbos = [
        probability_of_backtest_overfitting(
            noise_strategies(120, n_cols, seed=1000 * n_cols + s), n_blocks=6
        ).pbo
        for s in range(300)
    ]
    assert abs(np.mean(pbos) - expected) < 0.07


def test_noise_oos_rank_of_selected_is_uniform() -> None:
    # Pooled over seeds, the relative rank w = rank / (N + 1) of n* is uniform on
    # {1..N} / (N + 1). Chi-square goodness of fit on one combination per seed
    # (independent draws); the seed set is fixed, so the test is deterministic.
    n_cols = 5
    ranks = [
        round(
            probability_of_backtest_overfitting(
                noise_strategies(60, n_cols, seed=s), n_blocks=4
            ).relative_ranks[0]
            * (n_cols + 1)
        )
        for s in range(500)
    ]
    counts = np.bincount(ranks, minlength=n_cols + 1)[1:]
    assert counts.sum() == 500
    assert stats.chisquare(counts).pvalue > 0.01


# ------------------------------------------------------------------- properties


def test_invariant_to_positive_column_scaling_for_sharpe() -> None:
    m = noise_strategies(300, 6, seed=3) + np.linspace(-0.002, 0.002, 6)
    scales = np.array([1.0, 2.0, 0.5, 10.0, 3.0, 0.1])
    a = probability_of_backtest_overfitting(m, n_blocks=6)
    b = probability_of_backtest_overfitting(m * scales, n_blocks=6)
    assert a.pbo == b.pbo
    np.testing.assert_array_equal(a.selected, b.selected)
    np.testing.assert_allclose(a.logits, b.logits)


def test_column_permutation_permutes_selection_only() -> None:
    m = noise_strategies(240, 8, seed=4) + np.linspace(-0.001, 0.002, 8)
    perm = np.array([3, 0, 7, 1, 6, 2, 5, 4])
    a = probability_of_backtest_overfitting(m, n_blocks=8)
    b = probability_of_backtest_overfitting(m[:, perm], n_blocks=8)
    assert a.pbo == b.pbo
    np.testing.assert_allclose(a.logits, b.logits)
    np.testing.assert_array_equal(perm[b.selected], a.selected)
    np.testing.assert_allclose(a.oos_performance, b.oos_performance)


def test_logits_relative_ranks_and_pbo_are_consistent() -> None:
    res = probability_of_backtest_overfitting(noise_strategies(200, 9, seed=5), n_blocks=8)
    w = res.relative_ranks
    assert np.all((w > 0) & (w < 1))
    np.testing.assert_allclose(res.logits, np.log(w / (1 - w)))
    # Ranks are integers 1..N without ties.
    np.testing.assert_allclose(w * 10, np.round(w * 10))
    assert res.pbo == np.mean(res.logits <= 0)
    assert res.prob_loss == np.mean(res.oos_performance < 0)


def test_remainder_rows_are_dropped_from_the_start() -> None:
    m = noise_strategies(103, 4, seed=6)
    full = probability_of_backtest_overfitting(m, n_blocks=10)
    trimmed = probability_of_backtest_overfitting(m[3:], n_blocks=10)
    assert full.n_dropped == 3
    assert trimmed.n_dropped == 0
    np.testing.assert_array_equal(full.logits, trimmed.logits)
    np.testing.assert_array_equal(full.oos_performance, trimmed.oos_performance)
    # Changing a dropped row has no effect; changing a kept row does.
    changed = m.copy()
    changed[0] = 1.0
    assert np.array_equal(
        probability_of_backtest_overfitting(changed, n_blocks=10).is_performance,
        full.is_performance,
    )
    changed[-1] = 1.0
    assert not np.array_equal(
        probability_of_backtest_overfitting(changed, n_blocks=10).is_performance,
        full.is_performance,
    )


def test_ties_first_best_selected_and_average_oos_rank() -> None:
    # Columns 0 and 1 are identical: both tie in sample (n* = 0) and out of sample, where
    # they share rank (k + k + 1) / 2.
    rng = np.random.default_rng(8)
    base = rng.normal(0.0, 0.01, (80, 3))
    m = np.column_stack([base[:, 0] + 0.01, base[:, 0] + 0.01, base[:, 1], base[:, 2]])
    res = probability_of_backtest_overfitting(m, n_blocks=4, metric="mean")
    assert np.all(res.selected == 0)
    np.testing.assert_allclose(res.relative_ranks, 3.5 / 5)  # ranks 3 and 4 tied -> 3.5


def _exact_grid_pbo(ticks: np.ndarray, n_blocks: int, metric: PBOMetric) -> list[Fraction]:
    """Relative ranks of CSCV computed in exact integer arithmetic (R2026-49.1).

    ``ticks`` are integer returns in units of the grid step. Within one IS or OOS set all
    columns have the same number of rows ``n``, so the mean ranks like the integer sum
    ``s`` and the Sharpe ratio ``s / sqrt(n q - s^2)`` (``q`` = sum of squares) ranks like
    the exact rational ``sign(s) s^2 / (n q - s^2)``. No floating point is involved, so
    every tie is detected exactly; selection and ranks follow D14 (first IS best, average
    OOS rank).
    """
    n_obs, n_cols = ticks.shape
    size = n_obs // n_blocks
    start = n_obs - size * n_blocks
    blocks = [ticks[start + b * size : start + (b + 1) * size] for b in range(n_blocks)]

    def keys(side: list[int]) -> list[Fraction]:
        rows = np.concatenate([blocks[b] for b in side])
        n = rows.shape[0]
        out = []
        for j in range(n_cols):
            col = [int(v) for v in rows[:, j]]
            s, q = sum(col), sum(v * v for v in col)
            if metric == "mean":
                out.append(Fraction(s))
            else:
                sign = (s > 0) - (s < 0)
                out.append(sign * Fraction(s * s, n * q - s * s))
        return out

    ranks = []
    for train in itertools.combinations(range(n_blocks), n_blocks // 2):
        r_is = keys(list(train))
        r_oos = keys([b for b in range(n_blocks) if b not in train])
        best = max(range(n_cols), key=lambda j: (r_is[j], -j))
        below = sum(v < r_oos[best] for v in r_oos)
        equal = sum(v == r_oos[best] for v in r_oos)
        ranks.append(Fraction(2 * below + equal + 1, 2 * (n_cols + 1)))
    return ranks


@pytest.mark.parametrize(
    ("metric", "n_obs", "n_cols", "ticks_std"),
    # Coarser grid for the Sharpe ratio: its ties need equal sums *and* sums of squares.
    [("mean", 160, 6, 10.0), ("sharpe", 64, 10, 2.0)],
)
def test_grid_valued_returns_match_exact_integer_reference(
    metric: PBOMetric, n_obs: int, n_cols: int, ticks_std: float
) -> None:
    # R2026-49.1: returns on a 0.001 grid tie often in rational arithmetic, but sums taken
    # in a different order differ by rounding. Before the tie tolerance (D23), the built-in
    # mean disagreed with this exact reference on 41 of 200 matrices of 160 x 6. The
    # relative ranks are k / (2 (N + 1)), so they must match the exact values to rounding.
    rng = np.random.default_rng(2026)
    callables: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "mean": lambda r: r.mean(axis=0),
        "sharpe": lambda r: r.mean(axis=0) / r.std(axis=0, ddof=1),
    }
    n_even_ties = 0
    for _ in range(25):
        ticks = np.rint(rng.normal(0.0, ticks_std, (n_obs, n_cols))).astype(np.int64)
        exact = np.array([float(w) for w in _exact_grid_pbo(ticks, 8, metric)])
        # 2 (N + 1) w = 2 below + equal + 1 is odd when an even number of OOS scores tie.
        n_even_ties += int(np.count_nonzero(np.rint(exact * 2 * (n_cols + 1)) % 2 == 1))
        builtin = probability_of_backtest_overfitting(ticks * 0.001, 8, metric)
        custom = probability_of_backtest_overfitting(ticks * 0.001, 8, callables[metric])
        np.testing.assert_allclose(builtin.relative_ranks, exact, rtol=0, atol=1e-12)
        np.testing.assert_allclose(custom.relative_ranks, exact, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(builtin.selected, custom.selected)
        assert builtin.pbo == custom.pbo == float(np.mean(exact <= 0.5))
    assert n_even_ties >= 5  # the data does exercise OOS ties


def test_tie_tolerance_is_relative_to_the_largest_score() -> None:
    # Scores within 1e-9 x max|score| of each other tie; a gap of 1e-6 relative does not.
    r_train = np.array([[1.0, 1.0 + 1e-12, 0.5], [1.0, 1.0 + 1e-6, 0.5]])
    r_test = np.array([[2e-3, 2e-3 * (1 - 1e-12), -1e-3], [2e-3, 2e-3 * (1 - 1e-6), -1e-3]])
    best, below, equal = pbo_module._select_and_rank(r_train, r_test)
    np.testing.assert_array_equal(best, [0, 1])  # first column within tolerance of the max
    np.testing.assert_array_equal(below, [1, 1])
    np.testing.assert_array_equal(equal, [2, 1])


def test_tie_tolerance_handles_all_zero_scores() -> None:
    # A set where every score is exactly 0 has scale 0: all columns tie (n* = first).
    zeros = np.zeros((1, 4))
    best, below, equal = pbo_module._select_and_rank(zeros, zeros)
    assert (int(best[0]), int(below[0]), int(equal[0])) == (0, 0, 4)


def test_dataframe_input_equals_array_input() -> None:
    m = noise_strategies(120, 5, seed=9)
    df = pd.DataFrame(m, index=pd.bdate_range("2020-01-01", periods=120))
    a = probability_of_backtest_overfitting(m, n_blocks=6)
    b = probability_of_backtest_overfitting(df, n_blocks=6)
    np.testing.assert_array_equal(a.logits, b.logits)
    assert a.pbo == b.pbo


def test_result_is_frozen_and_exported() -> None:
    res = probability_of_backtest_overfitting(noise_strategies(40, 2, seed=0), n_blocks=2)
    assert isinstance(res, PBOResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.pbo = 0.0  # type: ignore[misc]
    assert quantskeptic.probability_of_backtest_overfitting is probability_of_backtest_overfitting
    assert res.selected.dtype == np.intp


# ------------------------------------------------------------------- edge cases


@pytest.mark.parametrize("n_blocks", [3, 7, 0, -2, 1])
def test_invalid_n_blocks_raises(n_blocks: int) -> None:
    with pytest.raises(ValueError, match="even integer"):
        probability_of_backtest_overfitting(noise_strategies(50, 3, seed=0), n_blocks=n_blocks)


@pytest.mark.parametrize("n_blocks", [2.0, True, "4"])
def test_non_integer_n_blocks_raises(n_blocks: object) -> None:
    with pytest.raises(ValueError, match="must be an int"):
        probability_of_backtest_overfitting(noise_strategies(50, 3, seed=0), n_blocks=n_blocks)  # type: ignore[arg-type]


def test_n_blocks_larger_than_t_raises() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        probability_of_backtest_overfitting(noise_strategies(10, 3, seed=0), n_blocks=12)


def test_halves_too_small_raises() -> None:
    # T = 3, S = 2: blocks of 1 row, each half has a single row (no Sharpe ratio).
    with pytest.raises(ValueError, match="at least 2 are needed"):
        probability_of_backtest_overfitting(noise_strategies(3, 3, seed=0), n_blocks=2)


def test_single_column_raises() -> None:
    with pytest.raises(ValueError, match="at least 2 columns"):
        probability_of_backtest_overfitting(noise_strategies(50, 1, seed=0), n_blocks=2)


def test_nan_raises() -> None:
    m = noise_strategies(50, 3, seed=0)
    m[10, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        probability_of_backtest_overfitting(m, n_blocks=2)


def test_one_dimensional_input_raises() -> None:
    with pytest.raises(ValueError, match="2-D"):
        probability_of_backtest_overfitting(np.zeros(20), n_blocks=2)


def test_unknown_metric_raises() -> None:
    with pytest.raises(ValueError, match="metric"):
        probability_of_backtest_overfitting(
            noise_strategies(50, 3, seed=0),
            n_blocks=2,
            metric="sortino",  # type: ignore[arg-type]
        )


def test_zero_volatility_column_raises_for_sharpe_but_not_mean() -> None:
    # A non-representable constant (std ~1e-18, not 0) must be caught, as in M1.8.
    m = noise_strategies(40, 3, seed=0)
    m[:, 2] = 0.01
    with pytest.raises(ValueError, match=r"columns \[2\] have zero volatility"):
        probability_of_backtest_overfitting(m, n_blocks=4)
    res = probability_of_backtest_overfitting(m, n_blocks=4, metric="mean")
    assert np.all(res.selected == 2)  # 0.01 per period beats noise of vol 0.01 / mean 0


def test_zero_volatility_on_one_half_only_raises() -> None:
    # Flat (all-zero) during the first half only: the full-sample std is positive, but the
    # Sharpe ratio is undefined on the IS/OOS sets containing only flat blocks.
    m = noise_strategies(40, 3, seed=1)
    m[:20, 0] = 0.0
    with pytest.raises(ValueError, match="zero volatility"):
        probability_of_backtest_overfitting(m, n_blocks=2)


# ------------------------------------------------------- degradation_regression


def _result_from_pairs(is_perf: list[float], oos_perf: list[float]) -> PBOResult:
    n = len(is_perf)
    return PBOResult(
        pbo=0.5,
        logits=np.zeros(n),
        relative_ranks=np.full(n, 0.5),
        selected=np.zeros(n, dtype=np.intp),
        is_performance=np.asarray(is_perf, dtype=np.float64),
        oos_performance=np.asarray(oos_perf, dtype=np.float64),
        prob_loss=0.0,
        n_blocks=2,
        n_dropped=0,
    )


def test_degradation_hand_computed_example() -> None:
    # x = (1, 2, 3), y = (1, 3, 2): Sxx = 2, Sxy = 1, Syy = 2 -> beta = 0.5,
    # alpha = 2 - 0.5 * 2 = 1, R^2 = 1 / (2 * 2) = 0.25.
    fit = degradation_regression(_result_from_pairs([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]))
    assert fit == DegradationResult(slope=0.5, intercept=1.0, r_squared=0.25, n_points=3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_degradation_matches_scipy_linregress(seed: int) -> None:
    m = noise_strategies(400, 12, seed=seed) + np.linspace(-0.001, 0.001, 12)
    res = probability_of_backtest_overfitting(m, n_blocks=8)
    fit = degradation_regression(res)
    ref = stats.linregress(res.is_performance, res.oos_performance)
    assert fit.slope == pytest.approx(ref.slope, rel=1e-10)
    assert fit.intercept == pytest.approx(ref.intercept, rel=1e-10, abs=1e-14)
    assert fit.r_squared == pytest.approx(ref.rvalue**2, rel=1e-10)
    assert fit.n_points == 70


def test_degradation_slope_is_minus_one_for_a_fixed_selection_with_mean_metric() -> None:
    # Closed form: IS and OOS halves have the same size, so for any fixed column
    # mean_IS + mean_OOS = 2 * mean_full, i.e. y = 2 * mean_full - x exactly.
    m = noise_strategies(803, 10, seed=12)
    m[:, 4] += 0.005
    res = probability_of_backtest_overfitting(m, n_blocks=10, metric="mean")
    assert np.all(res.selected == 4)
    fit = degradation_regression(res)
    assert fit.slope == pytest.approx(-1.0, rel=1e-10)
    assert fit.intercept == pytest.approx(2.0 * m[res.n_dropped :, 4].mean(), rel=1e-10)
    assert fit.r_squared == pytest.approx(1.0, rel=1e-10)


def test_degradation_slope_negative_on_average_under_noise() -> None:
    # Overfitting signature (Bailey et al. 2017): selecting on noise, a higher IS optimum
    # tends to be followed by a lower OOS value. It holds on average, not for every matrix
    # (one 30-column matrix gave beta = +0.02). Measured on this exact setting (N = 10,
    # T = 500, S = 8): mean beta = -0.64, per-matrix sd 0.33 over 300 seeds, so the 40-seed
    # mean has se ~0.055 and the -0.3 threshold is > 6 se away.
    fits = [
        degradation_regression(
            probability_of_backtest_overfitting(noise_strategies(500, 10, seed=100 + s), 8)
        )
        for s in range(40)
    ]
    assert np.mean([f.slope for f in fits]) < -0.3
    assert all(0.0 <= f.r_squared <= 1.0 for f in fits)


def test_degradation_rejects_non_result() -> None:
    with pytest.raises(ValueError, match="must be a PBOResult"):
        degradation_regression((np.zeros(3), np.zeros(3)))  # type: ignore[arg-type]


def test_degradation_needs_two_points() -> None:
    with pytest.raises(ValueError, match="at least 2 combinations"):
        degradation_regression(_result_from_pairs([1.0], [2.0]))


@pytest.mark.parametrize(
    ("is_perf", "oos_perf", "match"),
    [
        ([0.1, 0.1, 0.1], [0.0, 1.0, 2.0], "in-sample"),
        ([0.1] * 3, [0.3, 0.2, 0.1], "in-sample"),
        ([1.0, 2.0, 3.0], [0.1, 0.1, 0.1], "out-of-sample"),
        ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], "out-of-sample"),
    ],
)
def test_degradation_constant_series_raise(
    is_perf: list[float], oos_perf: list[float], match: str
) -> None:
    # 0.1 is not representable: centred sums of squares are ~1e-34, not 0 (cf. M1.8).
    with pytest.raises(ValueError, match=match):
        degradation_regression(_result_from_pairs(is_perf, oos_perf))


# ------------------------------------------------------------ callable metrics (M4.3)


def _neg_max_drawdown(r: np.ndarray) -> np.ndarray:
    """Minus the maximum drawdown of cumulative (summed) returns, column-wise.

    Path dependent, so it also checks that the rows reach the metric in time order.
    """
    cum = np.cumsum(r, axis=0)
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, r.shape[1])), cum]), axis=0)[1:]
    return np.asarray(-np.max(peak - cum, axis=0))


def test_callable_mean_equals_builtin_mean() -> None:
    m = noise_strategies(300, 7, seed=21) + np.linspace(-0.001, 0.001, 7)
    a = probability_of_backtest_overfitting(m, n_blocks=8, metric="mean")
    b = probability_of_backtest_overfitting(m, n_blocks=8, metric=lambda r: r.mean(axis=0))
    assert a.pbo == b.pbo
    assert a.prob_loss == b.prob_loss
    np.testing.assert_array_equal(a.logits, b.logits)
    np.testing.assert_array_equal(a.selected, b.selected)
    # Not bit-identical since M4.4 (D17): the built-in mean sums whole blocks, the callable
    # sums rows in time order. Both are exact up to rounding: |diff| ~ eps * sum|r| / n
    # ~ 1e-18 here (values ~1e-3), so rtol 1e-12 plus atol 1e-15 for means near zero.
    np.testing.assert_allclose(a.is_performance, b.is_performance, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a.oos_performance, b.oos_performance, rtol=1e-12, atol=1e-15)


def test_callable_sharpe_equals_builtin_sharpe() -> None:
    m = noise_strategies(300, 7, seed=22) + np.linspace(-0.001, 0.001, 7)
    a = probability_of_backtest_overfitting(m, n_blocks=6)
    b = probability_of_backtest_overfitting(
        m, n_blocks=6, metric=lambda r: r.mean(axis=0) / r.std(axis=0, ddof=1)
    )
    assert a.pbo == b.pbo
    np.testing.assert_array_equal(a.selected, b.selected)
    np.testing.assert_allclose(a.is_performance, b.is_performance, rtol=1e-12)
    np.testing.assert_allclose(a.oos_performance, b.oos_performance, rtol=1e-12)


@pytest.mark.parametrize(
    "metric",
    [_neg_max_drawdown, lambda r: np.quantile(r, 0.25, axis=0), lambda r: r.sum(axis=0)],
    ids=["neg_max_drawdown", "quantile_25", "total_return"],
)
@pytest.mark.parametrize(("n_obs", "n_blocks", "seed"), [(101, 4, 0), (240, 8, 1)])
def test_callable_matches_column_by_column_reference(
    metric: Callable[[np.ndarray], np.ndarray], n_obs: int, n_blocks: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0, 0.01, (n_obs, 6)) + rng.normal(0.0, 0.003, 6)
    res = probability_of_backtest_overfitting(m, n_blocks=n_blocks, metric=metric)
    pbo, logits, selected, is_perf, oos_perf = _reference_pbo(m, n_blocks, metric)
    assert res.pbo == pbo
    np.testing.assert_allclose(res.logits, logits, rtol=1e-12)
    np.testing.assert_array_equal(res.selected, selected)
    np.testing.assert_allclose(res.is_performance, is_perf, rtol=1e-10)
    np.testing.assert_allclose(res.oos_performance, oos_perf, rtol=1e-10)


def test_callable_receives_rows_in_time_order_twice_per_combination() -> None:
    # Column 0 holds the row number: in every call it must be strictly increasing, cover
    # exactly half of the kept rows, and IS + OOS of one combination must cover them all.
    n_obs, n_blocks = 43, 6  # 1 leading row dropped, blocks of 7 rows
    m = noise_strategies(n_obs, 3, seed=23)
    m[:, 0] = np.arange(n_obs, dtype=np.float64)
    seen: list[np.ndarray] = []

    def recording_metric(r: np.ndarray) -> np.ndarray:
        seen.append(r[:, 0].copy())
        return np.asarray(r.mean(axis=0))

    res = probability_of_backtest_overfitting(m, n_blocks=n_blocks, metric=recording_metric)
    assert len(seen) == 2 * res.n_combinations == 2 * math.comb(6, 3)
    for is_rows, oos_rows in zip(seen[::2], seen[1::2], strict=True):
        assert np.all(np.diff(is_rows) > 0)
        assert np.all(np.diff(oos_rows) > 0)
        assert is_rows.size == oos_rows.size == 21
        np.testing.assert_array_equal(
            np.sort(np.concatenate([is_rows, oos_rows])), np.arange(1, 43)
        )


def test_callable_mutating_its_input_does_not_change_results() -> None:
    m = noise_strategies(200, 5, seed=24)

    def destructive_mean(r: np.ndarray) -> np.ndarray:
        out = r.mean(axis=0)
        r[:] = 1e6  # must not leak into the other combinations
        return np.asarray(out)

    # Compared with the same computation without mutation (exact equality); the built-in
    # mean sums by block since M4.4 and is only equal to rounding (D17).
    a = probability_of_backtest_overfitting(m, n_blocks=6, metric=lambda r: r.mean(axis=0))
    b = probability_of_backtest_overfitting(m, n_blocks=6, metric=destructive_mean)
    np.testing.assert_array_equal(a.logits, b.logits)
    np.testing.assert_array_equal(a.oos_performance, b.oos_performance)


def test_callable_metric_works_with_degradation_regression() -> None:
    # Same closed form as for metric="mean": the total return of complementary halves sums
    # to the full-sample total, so a fixed selection gives beta = -1.
    m = noise_strategies(400, 6, seed=25)
    m[:, 1] += 0.005
    res = probability_of_backtest_overfitting(m, n_blocks=8, metric=lambda r: r.sum(axis=0))
    assert np.all(res.selected == 1)
    fit = degradation_regression(res)
    assert fit.slope == pytest.approx(-1.0, rel=1e-10)
    assert fit.intercept == pytest.approx(m[:, 1].sum(), rel=1e-10)


@pytest.mark.parametrize(
    ("metric", "match"),
    [
        (lambda r: r.mean(), r"shape \(4,\)"),  # scalar: forgot axis=0
        (lambda r: r.mean(axis=1), r"shape \(4,\)"),  # wrong axis
        (lambda r: r[:, :2].mean(axis=0), r"shape \(4,\)"),
        (
            lambda r: np.full(r.shape[1], np.nan),
            r"NaN or infinite scores for columns \[0, 1, 2, 3\]",
        ),
        (lambda r: np.array([0.0, np.inf, 1.0, 2.0]), r"columns \[1\]"),
    ],
)
def test_callable_metric_invalid_output_raises(
    metric: Callable[[np.ndarray], np.ndarray], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        probability_of_backtest_overfitting(noise_strategies(40, 4, seed=0), 2, metric=metric)


@pytest.mark.parametrize("metric", [3, None, ["sharpe"]])
def test_non_callable_non_string_metric_raises(metric: object) -> None:
    with pytest.raises(ValueError, match="or a callable"):
        probability_of_backtest_overfitting(noise_strategies(40, 4, seed=0), 2, metric=metric)  # type: ignore[arg-type]


# ---------------------------------------------------------------- combination limit (M7.5, D31)


def test_combination_limit_constants() -> None:
    # Independent values: C(22, 11) = 705 432 and C(24, 12) = 2 704 156 (Pascal's triangle),
    # so S = 22 is the largest admissible number of blocks under the 1e6 limit.
    assert qs_validation.MAX_COMBINATIONS == 1_000_000
    assert math.comb(22, 11) == 705_432 <= qs_validation.MAX_COMBINATIONS
    assert math.comb(24, 12) == 2_704_156 > qs_validation.MAX_COMBINATIONS
    assert pbo_module._MAX_N_BLOCKS == 22


@pytest.mark.parametrize("n_blocks", [24, 26, 40, 64])
def test_too_many_combinations_raise_before_allocating(n_blocks: int) -> None:
    # Before M7.5, n_blocks = 40 tried to build C(40, 20) ~ 1.4e11 rows (MemoryError or
    # killed). The check runs before any combination is enumerated: peak memory stays at
    # the size of the input (128 x 2 floats), far from the 2.7e6-row arrays of S = 24.
    m = noise_strategies(128, 2, seed=0)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=r"more than the limit of 1,000,000.*n_blocks <= 22"):
            probability_of_backtest_overfitting(m, n_blocks=n_blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000


def test_combination_limit_is_inclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    # Limit lowered to C(8, 4) = 70: S = 8 sits exactly at the limit and is unchanged,
    # S = 10 (252 combinations) is just above it and raises.
    m = noise_strategies(200, 5, seed=1)
    reference = probability_of_backtest_overfitting(m, n_blocks=8)
    monkeypatch.setattr(qs_validation, "MAX_COMBINATIONS", 70)
    at_limit = probability_of_backtest_overfitting(m, n_blocks=8)
    assert at_limit.n_combinations == 70
    np.testing.assert_array_equal(at_limit.logits, reference.logits)
    with pytest.raises(ValueError, match=r"C\(10, 5\) = 252 combinations"):
        probability_of_backtest_overfitting(m, n_blocks=10)
