"""Tests for label concurrency, average uniqueness and the sequential bootstrap (M7.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import quantskeptic as qs
from quantskeptic.cv.uniqueness import (
    _bar_spans,
    _sequential_draw_probabilities,
    average_uniqueness,
    num_concurrent_events,
    sequential_bootstrap,
)

# AFML section 4.5.3 (snippet 4.6): three labels [0, 2], [2, 3], [4, 5] on bars 0..5.
BOOK_T1 = pd.Series([2, 3, 5], index=[0, 2, 4])
BOOK_BARS = range(6)


# ---------------------------------------------------------------- reference implementation


def _indicator_matrix(t1: pd.Series, bars: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Dense indicator matrix ``1_{t,i}`` (bars x labels), AFML snippet 4.3, by brute force."""
    b = np.asarray(bars)
    t0 = t1.index.to_numpy()
    ends = t1.to_numpy()
    return ((b[:, None] >= t0[None, :]) & (b[:, None] <= ends[None, :])).astype(np.float64)


def _reference_avg_uniqueness(ind: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """AFML snippet 4.4 (``getAvgUniqueness``) on a dense indicator matrix."""
    c = ind.sum(axis=1)
    u = np.divide(ind, c[:, None], out=np.zeros_like(ind), where=c[:, None] > 0)
    return np.asarray(u.sum(axis=0) / ind.sum(axis=0))


def _reference_probabilities(
    ind: npt.NDArray[np.float64], phi: list[int]
) -> npt.NDArray[np.float64]:
    """AFML snippet 4.5 (``seqBootstrap``): one step, ``c = indM[phi].sum(axis=1) + 1``."""
    c = ind[:, phi].sum(axis=1) + 1.0
    u = ind / c[:, None]
    avg = u.sum(axis=0) / ind.sum(axis=0)
    return np.asarray(avg / avg.sum())


def _random_t1(rng: np.random.Generator, n_obs: int, n_bars: int, max_h: int) -> pd.Series:
    """AFML snippet 4.7 (``getRndT1``): random starts, holding periods in [1, max_h)."""
    t0 = np.sort(rng.integers(0, n_bars, size=n_obs))
    ends = t0 + rng.integers(1, max_h, size=n_obs)
    return pd.Series(ends, index=t0)


def _sample_uniqueness(ind: npt.NDArray[np.float64], phi: npt.NDArray[np.intp]) -> float:
    """Mean average uniqueness of a drawn sample (AFML snippet 4.8, repeats count)."""
    return float(_reference_avg_uniqueness(ind[:, phi]).mean())


# ---------------------------------------------------------------- known values (AFML 4.5.3)


def test_book_example_concurrency_and_uniqueness() -> None:
    # c_t = [1, 1, 2, 1, 1, 1]: bar 2 is shared by the first two labels.
    assert num_concurrent_events(BOOK_T1, BOOK_BARS).tolist() == [1, 1, 2, 1, 1, 1]
    # ū = mean of 1/c_t over each span: (1 + 1 + 1/2)/3, (1/2 + 1)/2, (1 + 1)/2.
    np.testing.assert_allclose(
        average_uniqueness(BOOK_T1, BOOK_BARS), [5 / 6, 3 / 4, 1.0], rtol=0, atol=1e-15
    )


def test_book_example_draw_probabilities() -> None:
    # AFML section 4.5.3: first draw uniform; after drawing label 1 (the middle one),
    # δ = (5/6, 1/2, 1) / (14/6) = {5/14, 3/14, 6/14}; after drawing label 2 as well,
    # δ = (5/6, 1/2, 1/2) / (11/6) = {5/11, 3/11, 3/11}.
    start, end, n_bars = _bar_spans(BOOK_T1, BOOK_BARS)
    count = np.zeros(n_bars, dtype=np.int64)
    np.testing.assert_allclose(_sequential_draw_probabilities(start, end, count), [1 / 3] * 3)
    count[start[1] : end[1] + 1] += 1
    np.testing.assert_allclose(
        _sequential_draw_probabilities(start, end, count), [5 / 14, 3 / 14, 6 / 14], atol=1e-15
    )
    count[start[2] : end[2] + 1] += 1
    np.testing.assert_allclose(
        _sequential_draw_probabilities(start, end, count), [5 / 11, 3 / 11, 3 / 11], atol=1e-15
    )


def test_book_example_draw_frequencies_monte_carlo() -> None:
    # Empirical check of the sampler itself (not only its probabilities): over 6 000 samples
    # of two draws, the first is uniform and the second, given that the first was label 1,
    # follows {5/14, 3/14, 6/14}. ~2 000 conditional draws: binomial SE <= 0.011, so a
    # tolerance of 0.045 (4 SE) fails with probability < 1e-4 per cell for a correct sampler.
    rng = np.random.default_rng(20261209)
    draws = np.array([sequential_bootstrap(BOOK_T1, 2, BOOK_BARS, seed=rng) for _ in range(6000)])
    first = np.bincount(draws[:, 0], minlength=3) / len(draws)
    np.testing.assert_allclose(first, [1 / 3] * 3, atol=0.03)
    second = draws[draws[:, 0] == 1, 1]
    freq = np.bincount(second, minlength=3) / len(second)
    np.testing.assert_allclose(freq, [5 / 14, 3 / 14, 6 / 14], atol=0.045)


# ---------------------------------------------------------------- reference implementation


@pytest.mark.parametrize("seed", range(5))
def test_matches_dense_reference_on_random_spans(seed: int) -> None:
    rng = np.random.default_rng(seed)
    t1 = _random_t1(rng, n_obs=25, n_bars=60, max_h=8)
    bars = np.arange(int(t1.max()) + 1)
    ind = _indicator_matrix(t1, bars)
    np.testing.assert_array_equal(num_concurrent_events(t1, bars), ind.sum(axis=1))
    np.testing.assert_allclose(
        average_uniqueness(t1, bars), _reference_avg_uniqueness(ind), rtol=1e-13
    )
    # Replay a sequential bootstrap path: every step's probabilities match snippet 4.5.
    draws = sequential_bootstrap(t1, 40, bars, seed=seed)
    start, end, n_bars = _bar_spans(t1, bars)
    count = np.zeros(n_bars, dtype=np.int64)
    for k, j in enumerate(draws):
        np.testing.assert_allclose(
            _sequential_draw_probabilities(start, end, count),
            _reference_probabilities(ind, [int(d) for d in draws[:k]]),
            rtol=1e-12,
        )
        count[start[j] : end[j] + 1] += 1


def test_sequential_bootstrap_is_more_unique_than_standard_bootstrap() -> None:
    # AFML section 4.5.4 (snippets 4.7-4.9): 10 labels on 100 bars, holding periods < 5;
    # the book reports median uniqueness ~0.6 for the standard bootstrap and ~0.7 for the
    # sequential one. 300 replications: the difference of means has SE ~0.006, so a margin
    # of 0.05 is ~8 SE below the expected gap (~0.1) and still far from 0.
    rng = np.random.default_rng(7)
    standard, sequential = [], []
    for _ in range(300):
        t1 = _random_t1(rng, n_obs=10, n_bars=100, max_h=5)
        bars = np.arange(int(t1.max()) + 1)
        ind = _indicator_matrix(t1, bars)
        standard.append(_sample_uniqueness(ind, rng.integers(0, 10, size=10)))
        phi = sequential_bootstrap(t1, bar_index=bars, seed=rng)
        sequential.append(_sample_uniqueness(ind, phi))
    assert np.mean(sequential) - np.mean(standard) > 0.05
    assert 0.5 < np.median(standard) < 0.7
    assert 0.6 < np.median(sequential) < 0.8


# ---------------------------------------------------------------- properties


def test_non_overlapping_labels_are_fully_unique() -> None:
    t1 = pd.Series([1, 3, 5, 9], index=[0, 2, 4, 6])
    assert num_concurrent_events(t1, range(10)).tolist() == [1] * 10
    np.testing.assert_array_equal(average_uniqueness(t1, range(10)), np.ones(4))
    # Without overlaps the sequential bootstrap still penalises repeats: a label drawn
    # m = 3 times has ū = 1 / (1 + m), so it is not the standard (uniform) bootstrap.
    start, end, n_bars = _bar_spans(t1, range(10))
    count = np.zeros(n_bars, dtype=np.int64)
    count[start[1] : end[1] + 1] += 3
    probabilities = _sequential_draw_probabilities(start, end, count)
    # Drawn labels are penalised (1 / (1 + 3)), the others stay equally likely.
    np.testing.assert_allclose(probabilities, np.array([1, 0.25, 1, 1]) / 3.25)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_identical_spans_share_uniqueness_equally(n: int) -> None:
    t1 = pd.Series([4] * n, index=[1] * n)
    np.testing.assert_allclose(average_uniqueness(t1, range(6)), np.full(n, 1 / n))
    assert num_concurrent_events(t1, range(6)).tolist() == [0, n, n, n, n, 0]


def test_default_bar_grid_is_the_distinct_label_starts() -> None:
    t1 = pd.Series([3, 3, 6, 8], index=[0, 0, 4, 5])  # tied starts
    np.testing.assert_array_equal(
        average_uniqueness(t1), average_uniqueness(t1, bar_index=[0, 4, 5])
    )
    # Bars 0, 4, 5: c = [2, 1, 2]; ends beyond the last bar only cover the bars that exist.
    assert num_concurrent_events(t1).tolist() == [2, 1, 2]
    np.testing.assert_allclose(average_uniqueness(t1), [0.5, 0.5, 0.75, 0.5])


def test_uniqueness_is_in_unit_interval_and_concurrency_counts_label_bars() -> None:
    rng = np.random.default_rng(3)
    t1 = _random_t1(rng, n_obs=200, n_bars=500, max_h=30)
    bars = np.arange(600)
    u = average_uniqueness(t1, bars)
    assert np.all((u > 0.0) & (u <= 1.0))
    c = num_concurrent_events(t1, bars)
    # Each label contributes one count per bar it covers.
    assert c.sum() == int((t1.to_numpy() - t1.index.to_numpy() + 1).sum())


def test_datetime_labels_and_bars() -> None:
    bars = pd.date_range("2026-01-01", periods=6, freq="D", unit="us")
    t1 = pd.Series(bars[[2, 3, 5]].as_unit("ns"), index=bars[[0, 2, 4]])
    assert num_concurrent_events(t1, bars).tolist() == [1, 1, 2, 1, 1, 1]
    np.testing.assert_allclose(average_uniqueness(t1, bars), [5 / 6, 3 / 4, 1.0])
    # Intraday bars between label times change the grid, hence the weights.
    hourly = pd.date_range("2026-01-01", "2026-01-06", freq="12h")
    assert num_concurrent_events(t1, hourly).sum() == 5 + 3 + 3


def test_float_bars_with_integer_labels() -> None:
    np.testing.assert_allclose(
        average_uniqueness(BOOK_T1, np.arange(6, dtype=float)), [5 / 6, 3 / 4, 1.0]
    )
    # Half-bars double the grid resolution; overlaps at bar 2 only.
    c = num_concurrent_events(BOOK_T1, np.arange(0.0, 5.5, 0.5))
    assert c.tolist() == [1, 1, 1, 1, 2, 1, 1, 0, 1, 1, 1]


def test_sequential_bootstrap_reproducible_and_shaped() -> None:
    t1 = _random_t1(np.random.default_rng(1), n_obs=30, n_bars=80, max_h=10)
    a = sequential_bootstrap(t1, seed=11)
    b = sequential_bootstrap(t1, seed=11)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (30,)
    assert a.dtype == np.intp
    assert np.all((a >= 0) & (a < 30))
    assert sequential_bootstrap(t1, n_samples=np.int64(7), seed=0).shape == (7,)


def test_exported_at_top_level() -> None:
    for name in ("average_uniqueness", "num_concurrent_events", "sequential_bootstrap"):
        assert name in qs.__all__
        assert name in qs.cv.__all__


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    ("t1", "bar_index", "match"),
    [
        ([2, 3], None, "pandas Series"),
        (pd.Series([], dtype=float), None, "at least one label"),
        (pd.Series([1, 0], index=[0, 1]), None, "end at or after"),
        (pd.Series([1, 3], index=[2, 0]), None, "sorted"),
        (pd.Series([1.0, np.nan], index=[0, 1]), None, "NaN"),
        (BOOK_T1, [], "at least one bar"),
        (BOOK_T1, [0, 2, 1, 3], "strictly increasing"),
        (BOOK_T1, [0, 1, 1, 2], "strictly increasing"),
        (BOOK_T1, [0.0, np.nan], "NaN"),
        (BOOK_T1, [0.0, np.inf], "finite"),
        (BOOK_T1, ["a", "b"], "numeric"),
        (BOOK_T1, [True, False], "numeric"),
        (BOOK_T1, pd.date_range("2026-01-01", periods=3), "numeric"),
        (BOOK_T1, [0, 1, 2], "cover no bar"),  # label [4, 5] has no bar
        (BOOK_T1, [[0, 1], [2, 3]], "1-D"),
        (BOOK_T1, [[0], [1, 2]], "1-D"),  # ragged
        (BOOK_T1, 3, "1-D"),
    ],
)
def test_invalid_spans_and_bars_raise(t1: Any, bar_index: Any, match: str) -> None:
    for func in (num_concurrent_events, average_uniqueness, sequential_bootstrap):
        with pytest.raises(ValueError, match=match):
            func(t1, bar_index=bar_index)


def test_datetime_bar_mismatches_raise() -> None:
    days = pd.date_range("2026-01-01", periods=6, freq="D")
    t1 = pd.Series(days[[2, 3, 5]], index=days[[0, 2, 4]])
    with pytest.raises(ValueError, match="datetimes"):
        average_uniqueness(t1, bar_index=range(6))
    with pytest.raises(ValueError, match="timezone"):
        average_uniqueness(t1, bar_index=days.tz_localize("UTC"))


@pytest.mark.parametrize("n_samples", [0, -1, 1.5, True, "3", 2**63, 2**70])
def test_invalid_n_samples_raise(n_samples: Any) -> None:
    with pytest.raises(ValueError, match="n_samples"):
        sequential_bootstrap(BOOK_T1, n_samples=n_samples)


@pytest.mark.parametrize("seed", [True, 1.5, "0"])
def test_invalid_seed_raises(seed: Any) -> None:
    with pytest.raises(ValueError, match="seed"):
        sequential_bootstrap(BOOK_T1, seed=seed)
