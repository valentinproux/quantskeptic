from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

import quantskeptic
from quantskeptic import PurgedKFold

# ---------------------------------------------------------------- helpers


def _random_spans(n: int, max_len: int, seed: int) -> pd.Series:
    """Integer label spans t1_i = i + L_i with random lengths L_i in [0, max_len]."""
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    return pd.Series(starts + rng.integers(0, max_len + 1, size=n), index=starts)


def _brute_force_split(
    t0: list[Any], t1: list[Any], n_splits: int, embargo: float
) -> list[tuple[list[int], list[int]]]:
    """Reference written from METHODS §10 with plain Python loops (no NumPy tricks)."""
    n = len(t0)
    h = math.ceil(round(embargo * n, 9))
    sizes = [n // n_splits + (1 if k < n % n_splits else 0) for k in range(n_splits)]
    out = []
    start = 0
    for size in sizes:
        test = list(range(start, start + size))
        start += size
        big_t0 = t0[test[0]]
        big_t1 = max(t1[i] for i in test)
        # Embargo: the h observations whose start comes first after T1.
        after = [i for i in range(n) if t0[i] > big_t1][:h]
        train = [
            i
            for i in range(n)
            if i not in test
            and not (t0[i] <= big_t1 and t1[i] >= big_t0)  # overlap of [t0_i, t1_i] and [T0, T1]
            and i not in after
        ]
        out.append((train, test))
    return out


def _as_lists(cv: PurgedKFold, x: Any) -> list[tuple[list[int], list[int]]]:
    return [(tr.tolist(), te.tolist()) for tr, te in cv.split(x)]


# ---------------------------------------------------------------- known values


def test_hand_example_two_bar_labels_with_embargo() -> None:
    # Labels span two bars (t1 = t0 + 1, clipped at the last bar); T = 10, 5 folds, 10 %
    # embargo -> h = 1 observation.
    t1 = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 9], index=range(10))
    splits = _as_lists(PurgedKFold(n_splits=5, t1=t1, embargo=0.1), range(10))
    assert splits == [
        # test [0, 1], span [0, 2]: purge 2 (starts at 2); embargo 3.
        ([4, 5, 6, 7, 8, 9], [0, 1]),
        # test [2, 3], span [2, 4]: purge 1 (ends at 2) and 4; embargo 5.
        ([0, 6, 7, 8, 9], [2, 3]),
        ([0, 1, 2, 8, 9], [4, 5]),
        ([0, 1, 2, 3, 4], [6, 7]),
        ([0, 1, 2, 3, 4, 5, 6], [8, 9]),
    ]


def test_without_t1_and_embargo_equals_contiguous_kfold_by_hand() -> None:
    for n, k in [(10, 3), (11, 4), (7, 7), (100, 5), (13, 2)]:
        expected = np.array_split(np.arange(n), k)
        splits = PurgedKFold(k).split(np.zeros(n))
        for (train, test), exp_test in zip(splits, expected, strict=True):
            assert test.tolist() == exp_test.tolist()
            assert train.tolist() == sorted(set(range(n)) - set(exp_test.tolist()))


def test_without_t1_and_embargo_equals_sklearn_kfold() -> None:
    model_selection = pytest.importorskip("sklearn.model_selection")
    x = np.zeros((23, 2))
    ours = _as_lists(PurgedKFold(n_splits=4), x)
    ref = [(tr.tolist(), te.tolist()) for tr, te in model_selection.KFold(4).split(x)]
    assert ours == ref


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force_reference_on_random_spans(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(12, 80))
    k = int(rng.integers(2, 6))
    embargo = float(rng.choice([0.0, 0.01, 0.05, 0.1]))
    t1 = _random_spans(n, max_len=int(rng.integers(0, 6)), seed=seed)
    try:
        ours = _as_lists(PurgedKFold(k, t1=t1, embargo=embargo), np.zeros(n))
    except ValueError:  # a fold may lose all its training data with long spans
        ref = _brute_force_split(t1.index.tolist(), t1.tolist(), k, embargo)
        assert any(not train for train, _ in ref)
        return
    assert ours == _brute_force_split(t1.index.tolist(), t1.tolist(), k, embargo)


@pytest.mark.parametrize("seed", range(40))
def test_no_training_label_overlaps_any_test_label(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(30, 120))
    t1 = _random_spans(n, max_len=int(rng.integers(1, 8)), seed=1000 + seed)
    t0v, t1v = t1.index.to_numpy(), t1.to_numpy()
    for train, test in PurgedKFold(int(rng.integers(2, 6)), t1=t1).split(np.zeros(n)):
        assert set(train).isdisjoint(test)
        for i in test:
            overlap = (t0v[train] <= t1v[i]) & (t1v[train] >= t0v[i])
            assert not overlap.any()


@pytest.mark.parametrize(("n", "k", "embargo"), [(100, 5, 0.03), (97, 4, 0.07), (50, 2, 0.01)])
def test_embargo_removes_exactly_ceil_embargo_t_following_observations(
    n: int, k: int, embargo: float
) -> None:
    h = math.ceil(round(embargo * n, 9))
    assert h == math.ceil(embargo * n - 1e-9)  # 0.07 * 97 = 6.79 -> 7, 0.03 * 100 -> 3
    plain = list(PurgedKFold(k).split(np.zeros(n)))
    embargoed = list(PurgedKFold(k, embargo=embargo).split(np.zeros(n)))
    for (tr0, te0), (tr1, te1) in zip(plain, embargoed, strict=True):
        assert te0.tolist() == te1.tolist()
        removed = sorted(set(tr0.tolist()) - set(tr1.tolist()))
        last = int(te0[-1])
        assert removed == list(range(last + 1, min(n, last + 1 + h)))


def test_embargo_float_rounding_does_not_add_an_observation() -> None:
    # 0.07 * 100 = 7.000000000000001 in floating point; ceil must still give 7.
    removed = [
        len(a) - len(b)
        for (a, _), (b, _) in zip(
            PurgedKFold(5).split(np.zeros(100)),
            PurgedKFold(5, embargo=0.07).split(np.zeros(100)),
            strict=True,
        )
    ]
    assert removed == [7, 7, 7, 7, 0]


def test_tied_start_times_match_brute_force() -> None:
    # Several labels can start at the same time (e.g. events on the same bar).
    t0 = [0, 0, 1, 1, 1, 2, 3, 3, 4, 5, 5, 6]
    t1_vals = [0, 1, 1, 2, 1, 2, 3, 4, 4, 5, 6, 6]
    t1 = pd.Series(t1_vals, index=t0)
    for k, embargo in [(2, 0.0), (3, 0.1), (4, 0.2)]:
        ref = _brute_force_split(t0, t1_vals, k, embargo)
        assert all(train for train, _ in ref)
        assert _as_lists(PurgedKFold(k, t1=t1, embargo=embargo), np.zeros(12)) == ref


def test_folds_partition_the_observations() -> None:
    t1 = _random_spans(57, max_len=3, seed=5)
    tests = [te for _, te in PurgedKFold(4, t1=t1, embargo=0.05).split(np.zeros(57))]
    assert np.concatenate(tests).tolist() == list(range(57))
    for te in tests:
        assert np.all(np.diff(te) == 1)  # contiguous blocks


def test_longer_spans_never_enlarge_training_sets() -> None:
    n = 60
    short = _random_spans(n, max_len=1, seed=9)
    long = short + 4
    for (tr_s, _), (tr_l, _) in zip(
        PurgedKFold(5, t1=short).split(np.zeros(n)),
        PurgedKFold(5, t1=long).split(np.zeros(n)),
        strict=True,
    ):
        assert set(tr_l.tolist()) <= set(tr_s.tolist())


# ---------------------------------------------------------------- index types


def test_datetime_index_matches_integer_index() -> None:
    n = 40
    t1_int = _random_spans(n, max_len=4, seed=3)
    days = pd.date_range("2024-01-01", periods=n + 10, freq="D")
    t1_dt = pd.Series(days[t1_int.to_numpy()], index=days[:n])
    x = pd.DataFrame({"f": np.arange(n)}, index=days[:n])
    a = _as_lists(PurgedKFold(4, t1=t1_int, embargo=0.05), np.zeros(n))
    b = _as_lists(PurgedKFold(4, t1=t1_dt, embargo=0.05), x)
    assert a == b


def test_timezone_aware_datetimes_are_supported() -> None:
    days = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    t1 = pd.Series(days.shift(2), index=days)
    splits = _as_lists(PurgedKFold(3, t1=t1), np.zeros(12))
    assert splits[1][1] == [4, 5, 6, 7]
    assert splits[1][0] == [0, 1, 10, 11]  # 2, 3 end inside the test span; 8, 9 start in it


def test_irregular_datetime_spacing_uses_times_not_positions() -> None:
    # Observation 3 starts long after the test fold ends: no purge even though adjacent.
    t0 = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-03-01"])
    t1 = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-03-02"]), t0)
    splits = _as_lists(PurgedKFold(2, t1=t1), np.zeros(4))
    assert splits[0] == ([3], [0, 1])
    assert splits[1] == ([0], [2, 3])  # 1 ends 2024-01-03, inside [2024-01-03, 2024-03-02]


@pytest.mark.parametrize(("index_unit", "values_unit"), [("us", "ns"), ("s", "us"), ("us", "s")])
def test_datetime_units_of_index_and_values_may_differ(index_unit: str, values_unit: str) -> None:
    # pandas 3 date_range defaults to microseconds; label ends often come from ns arrays.
    n = 30
    t1_int = _random_spans(n, max_len=3, seed=5)
    days = pd.date_range("2024-01-01", periods=n + 10, freq="D")
    t1_dt = pd.Series(
        days[t1_int.to_numpy()].as_unit(values_unit), index=days[:n].as_unit(index_unit)
    )
    expected = _as_lists(PurgedKFold(3, t1=t1_int, embargo=0.05), np.zeros(n))
    assert _as_lists(PurgedKFold(3, t1=t1_dt, embargo=0.05), np.zeros(n)) == expected


def test_large_integer_times_are_not_rounded() -> None:
    # Epoch-nanosecond integers 100 ns apart: float64 (53-bit mantissa) would merge them.
    n = 20
    start = 1_700_000_000_000_000_000
    t0 = start + 100 * np.arange(n, dtype=np.int64)
    t1 = pd.Series(t0, index=t0)
    expected = _as_lists(PurgedKFold(5), np.zeros(n))
    assert _as_lists(PurgedKFold(5, t1=t1), np.zeros(n)) == expected


def test_range_index_and_float_index() -> None:
    t1 = pd.Series(np.arange(10) + 1.5, index=pd.RangeIndex(10))
    t1f = pd.Series(np.arange(10) + 1.5, index=np.arange(10, dtype=float))
    assert _as_lists(PurgedKFold(5, t1=t1), np.zeros(10)) == _as_lists(
        PurgedKFold(5, t1=t1f), np.zeros(10)
    )


# ---------------------------------------------------------------- scikit-learn


def test_cross_val_score_integration() -> None:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 3))
    y = x @ np.array([1.0, -0.5, 0.2]) + 0.1 * rng.normal(size=n)
    t1 = pd.Series(np.minimum(np.arange(n) + 5, n - 1), index=pd.RangeIndex(n))
    cv = PurgedKFold(n_splits=5, t1=t1, embargo=0.01)
    scores = sklearn_ms.cross_val_score(linear.LinearRegression(), x, y, cv=cv)
    assert scores.shape == (5,)
    assert np.all(scores > 0.9)
    assert cv.get_n_splits() == 5
    grid = sklearn_ms.GridSearchCV(linear.Ridge(), {"alpha": [0.1, 1.0]}, cv=cv).fit(x, y)
    assert grid.n_splits_ == 5


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_splits": 1}, "n_splits"),
        ({"n_splits": 2.0}, "n_splits"),
        ({"n_splits": True}, "n_splits"),
        ({"embargo": -0.1}, "embargo"),
        ({"embargo": 1.0}, "embargo"),
        ({"embargo": float("nan")}, "embargo"),
        ({"embargo": "0.1"}, "embargo"),
        ({"embargo": True}, "embargo"),
        ({"t1": np.arange(10)}, "Series"),
    ],
)
def test_invalid_parameters(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PurgedKFold(**kwargs)


def _first_split(cv: PurgedKFold, x: Any) -> None:
    next(iter(cv.split(x)))


@pytest.mark.parametrize(
    ("t1", "match"),
    [
        (pd.Series(np.arange(5) + 1), "entries"),  # wrong length for 10 rows
        (pd.Series([1.0, np.nan] * 5, index=range(10)), "NaN"),
        (pd.Series(np.arange(10), index=np.arange(10)[::-1]), "sorted"),
        (pd.Series(np.arange(10) - 1, index=range(10)), "t1 >="),
        (pd.Series(list("abcdefghij"), index=range(10)), "numeric"),
        (pd.Series(np.arange(10.0), index=list("abcdefghij")), "numeric"),
        (pd.Series(np.arange(10), index=pd.date_range("2024", periods=10)), "datetimes"),
        (
            pd.Series(
                pd.date_range("2024", periods=10, tz="UTC"),
                index=pd.date_range("2024", periods=10),
            ),
            "timezone",
        ),
        (pd.Series([np.inf] * 10, index=range(10)), "finite"),
    ],
)
def test_invalid_t1(t1: pd.Series, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _first_split(PurgedKFold(2, t1=t1), np.zeros(10))


def test_x_index_must_match_t1_index() -> None:
    t1 = pd.Series(np.arange(10) + 1, index=range(10))
    x = pd.DataFrame({"f": np.zeros(10)}, index=range(1, 11))
    with pytest.raises(ValueError, match=r"x\.index"):
        _first_split(PurgedKFold(2, t1=t1), x)


def test_too_few_observations() -> None:
    with pytest.raises(ValueError, match="n_splits=5"):
        _first_split(PurgedKFold(5), np.zeros(4))


def test_fold_without_training_data_raises() -> None:
    # Every label spans the whole sample: everything overlaps every test fold.
    t1 = pd.Series([9] * 10, index=range(10))
    with pytest.raises(ValueError, match="no training observation"):
        _first_split(PurgedKFold(2, t1=t1), np.zeros(10))


def test_repr_and_export() -> None:
    assert repr(PurgedKFold(3, embargo=0.01)) == "PurgedKFold(n_splits=3, t1=None, embargo=0.01)"
    t1 = pd.Series(np.arange(4), index=range(4))
    assert "Series of 4" in repr(PurgedKFold(2, t1=t1))
    assert quantskeptic.PurgedKFold is PurgedKFold
    assert quantskeptic.cv.PurgedKFold is PurgedKFold
