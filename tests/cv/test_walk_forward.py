from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import quantskeptic
from quantskeptic import PurgedKFold, WalkForwardSplit


def _as_lists(cv: Any, x: Any) -> list[tuple[list[int], list[int]]]:
    return [(tr.tolist(), te.tolist()) for tr, te in cv.split(x)]


def _brute_force(
    n: int,
    n_splits: int,
    test_size: int,
    gap: int,
    train_size: int | None,
    t0: list[int],
    t1: list[int],
) -> list[tuple[list[int], list[int]]]:
    """Loop reference from METHODS §10/§12: window, then drop spans overlapping the test."""
    out = []
    for k in range(n_splits):
        start = n - (n_splits - k) * test_size
        test = list(range(start, start + test_size))
        lo = 0 if train_size is None else start - gap - train_size
        big_t0, big_t1 = t0[test[0]], max(t1[i] for i in test)
        train = [
            i
            for i in range(lo, start - gap)
            if not (t0[i] <= big_t1 and t1[i] >= big_t0)  # purging
        ]
        out.append((train, test))
    return out


# ---------------------------------------------------------------- known values


def test_hand_example_expanding_with_gap() -> None:
    cv = WalkForwardSplit(n_splits=3, test_size=2, gap=1)
    assert _as_lists(cv, range(10)) == [
        ([0, 1, 2], [4, 5]),
        ([0, 1, 2, 3, 4], [6, 7]),
        ([0, 1, 2, 3, 4, 5, 6], [8, 9]),
    ]


def test_hand_example_rolling_default_train_size() -> None:
    # First fold has 4 past observations (10 - 3 * 2), so every fold trains on 4.
    cv = WalkForwardSplit(n_splits=3, test_size=2, expanding=False)
    assert _as_lists(cv, range(10)) == [
        ([0, 1, 2, 3], [4, 5]),
        ([2, 3, 4, 5], [6, 7]),
        ([4, 5, 6, 7], [8, 9]),
    ]


def test_hand_example_purging_by_t1() -> None:
    # 3-bar labels (t1 = t0 + 2): the 2 observations before each test block (or before the
    # gap) end inside the test span and are purged.
    n = 12
    t1 = pd.Series(np.minimum(np.arange(n) + 2, n - 1), index=range(n))
    cv = WalkForwardSplit(n_splits=2, test_size=3, t1=t1)
    assert _as_lists(cv, range(n)) == [
        ([0, 1, 2, 3], [6, 7, 8]),
        ([0, 1, 2, 3, 4, 5, 6], [9, 10, 11]),
    ]
    # gap = 1 already removes one of the two overlapping observations.
    cv_gap = WalkForwardSplit(n_splits=2, test_size=3, gap=1, t1=t1)
    assert _as_lists(cv_gap, range(n))[0] == ([0, 1, 2, 3], [6, 7, 8])


# ---------------------------------------------------------------- scikit-learn equivalence


@pytest.mark.parametrize(
    ("n", "k", "test_size", "gap"),
    [
        (20, 3, None, 0),
        (20, 3, None, 2),
        (23, 4, 3, 1),
        (50, 5, 7, 4),
        (9, 2, None, 0),
        (100, 2, 1, 10),
    ],
)
def test_expanding_matches_time_series_split(
    n: int, k: int, test_size: int | None, gap: int
) -> None:
    model_selection = pytest.importorskip("sklearn.model_selection")
    ref = model_selection.TimeSeriesSplit(n_splits=k, test_size=test_size, gap=gap)
    x = np.zeros((n, 2))
    expected = [(tr.tolist(), te.tolist()) for tr, te in ref.split(x)]
    assert _as_lists(WalkForwardSplit(k, test_size=test_size, gap=gap), x) == expected


@pytest.mark.parametrize(
    ("n", "k", "test_size", "gap", "train_size"),
    [(30, 4, 5, 2, 8), (40, 3, None, 0, 10), (25, 2, 3, 1, 18)],
)
def test_rolling_matches_time_series_split_max_train_size(
    n: int, k: int, test_size: int | None, gap: int, train_size: int
) -> None:
    model_selection = pytest.importorskip("sklearn.model_selection")
    ref = model_selection.TimeSeriesSplit(
        n_splits=k, test_size=test_size, gap=gap, max_train_size=train_size
    )
    x = np.zeros((n, 2))
    expected = [(tr.tolist(), te.tolist()) for tr, te in ref.split(x)]
    cv = WalkForwardSplit(k, train_size=train_size, test_size=test_size, gap=gap, expanding=False)
    assert _as_lists(cv, x) == expected


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("seed", range(30))
def test_matches_brute_force_on_random_configurations(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 90))
    k = int(rng.integers(2, 5))
    test_size = int(rng.integers(1, n // (k + 1) + 1))
    gap = int(rng.integers(0, 4))
    available = n - k * test_size - gap
    expanding = bool(rng.integers(0, 2))
    train_size = None if expanding else int(rng.integers(1, available + 1))
    lengths = rng.integers(0, int(rng.integers(1, 6)), size=n)
    t1 = pd.Series(np.arange(n) + lengths, index=range(n))
    cv = WalkForwardSplit(
        k, train_size=train_size, test_size=test_size, gap=gap, expanding=expanding, t1=t1
    )
    ref_train_size = None if expanding else train_size
    ref = _brute_force(n, k, test_size, gap, ref_train_size, t1.index.tolist(), t1.tolist())
    if any(not train for train, _ in ref):
        with pytest.raises(ValueError, match="no training observation"):
            _as_lists(cv, np.zeros(n))
    else:
        assert _as_lists(cv, np.zeros(n)) == ref


@pytest.mark.parametrize("expanding", [True, False])
def test_train_always_precedes_test_and_respects_gap(expanding: bool) -> None:
    rng = np.random.default_rng(4)
    n = 80
    t1 = pd.Series(np.arange(n) + rng.integers(0, 4, size=n), index=range(n))
    cv = WalkForwardSplit(5, test_size=8, gap=2, expanding=expanding, t1=t1)
    sizes = []
    for train, test in cv.split(np.zeros(n)):
        assert train.max() < test.min() - 2
        assert np.all(np.diff(test) == 1)
        # No training label overlaps the test span [T0, T1].
        assert not np.any(t1.to_numpy()[train] >= test.min())
        sizes.append(train.size)
    if expanding:
        assert sizes == sorted(sizes)


def test_rolling_window_has_constant_length_without_t1() -> None:
    cv = WalkForwardSplit(6, test_size=5, gap=3, expanding=False, train_size=12)
    for train, test in cv.split(np.zeros(100)):
        assert train.size == 12
        assert train.tolist() == list(range(test[0] - 3 - 12, test[0] - 3))


def test_test_blocks_cover_the_last_observations() -> None:
    tests = [te for _, te in WalkForwardSplit(4, test_size=6).split(np.zeros(50))]
    assert np.concatenate(tests).tolist() == list(range(26, 50))


def test_purging_matches_purged_kfold_helper_on_datetimes() -> None:
    # Same purging rule as PurgedKFold: training obs before a test block are those of the
    # K-fold split restricted to the past.
    days = pd.date_range("2024-01-01", periods=30, freq="B", tz="UTC")
    t1 = pd.Series(days.shift(3, freq="B"), index=days).clip(upper=days[-1])
    x = pd.DataFrame({"f": np.zeros(30)}, index=days)
    wf = _as_lists(WalkForwardSplit(2, test_size=10, t1=t1), x)
    kf = _as_lists(PurgedKFold(3, t1=t1), x)
    assert wf == [
        ([tr for tr in kf[1][0] if tr < 10], kf[1][1]),
        ([tr for tr in kf[2][0] if tr < 20], kf[2][1]),
    ]
    assert wf[0][0] == list(range(7))  # 3-business-day labels: 7, 8, 9 are purged


# ---------------------------------------------------------------- scikit-learn integration


def test_cross_val_score_integration() -> None:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(1)
    n = 150
    x = rng.normal(size=(n, 2))
    y = x @ np.array([0.8, -0.3]) + 0.1 * rng.normal(size=n)
    t1 = pd.Series(np.minimum(np.arange(n) + 3, n - 1), index=pd.RangeIndex(n))
    for cv in [
        WalkForwardSplit(4, gap=1, t1=t1),
        WalkForwardSplit(4, train_size=25, expanding=False, t1=t1),
    ]:
        scores = sklearn_ms.cross_val_score(linear.LinearRegression(), x, y, cv=cv)
        assert scores.shape == (4,)
        assert np.all(scores > 0.9)


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_splits": 3.0}, "n_splits"),
        ({"n_splits": True}, "n_splits"),
        ({"train_size": 10}, "expanding=False"),
        ({"train_size": 0, "expanding": False}, "train_size"),
        ({"train_size": 2.5, "expanding": False}, "train_size"),
        ({"test_size": 0}, "test_size"),
        ({"test_size": True}, "test_size"),
        ({"gap": -1}, "gap"),
        ({"gap": None}, "gap"),
        ({"gap": 1.0}, "gap"),
        ({"expanding": "yes"}, "expanding"),
        ({"t1": [1, 2, 3]}, "Series"),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        WalkForwardSplit(**kwargs)


def _first(cv: WalkForwardSplit, x: Any) -> None:
    next(iter(cv.split(x)))


def test_too_few_observations() -> None:
    with pytest.raises(ValueError, match="default test_size"):
        _first(WalkForwardSplit(5), np.zeros(5))
    with pytest.raises(ValueError, match="no training observation left for the first fold"):
        _first(WalkForwardSplit(3, test_size=3, gap=1), np.zeros(10))
    with pytest.raises(ValueError, match="exceeds"):
        _first(WalkForwardSplit(3, test_size=2, train_size=5, expanding=False), np.zeros(10))


def test_purging_can_empty_a_fold() -> None:
    t1 = pd.Series([9] * 10, index=range(10))
    with pytest.raises(ValueError, match="after purging"):
        _first(WalkForwardSplit(2, test_size=3, t1=t1), np.zeros(10))


def test_t1_must_match_x() -> None:
    t1 = pd.Series(np.arange(10) + 1, index=range(10))
    with pytest.raises(ValueError, match="entries"):
        _first(WalkForwardSplit(2, t1=t1), np.zeros(12))
    x = pd.Series(np.zeros(10), index=range(5, 15))
    with pytest.raises(ValueError, match=r"x\.index"):
        _first(WalkForwardSplit(2, t1=t1), x)


def test_repr_get_n_splits_and_export() -> None:
    cv = WalkForwardSplit(3, test_size=2, gap=1)
    assert cv.get_n_splits() == 3
    assert repr(cv) == (
        "WalkForwardSplit(n_splits=3, train_size=None, test_size=2, gap=1, expanding=True, t1=None)"
    )
    assert "Series of 4" in repr(WalkForwardSplit(2, t1=pd.Series(range(4), index=range(4))))
    assert quantskeptic.WalkForwardSplit is WalkForwardSplit
    assert quantskeptic.cv.WalkForwardSplit is WalkForwardSplit
