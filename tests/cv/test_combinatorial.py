from __future__ import annotations

import itertools
import math
import tracemalloc
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import pytest

import quantskeptic
from quantskeptic import CombinatorialPurgedCV, PurgedKFold

# ---------------------------------------------------------------- helpers


def _random_spans(n: int, max_len: int, seed: int) -> pd.Series:
    """Integer label spans t1_i = i + L_i with random lengths L_i in [0, max_len]."""
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    return pd.Series(starts + rng.integers(0, max_len + 1, size=n), index=starts)


def _brute_force_split(
    t0: list[Any], t1: list[Any], n_groups: int, k: int, embargo: float
) -> list[tuple[list[int], list[int]]]:
    """Reference written from METHODS §10-§11 with plain Python loops (no NumPy tricks)."""
    n = len(t0)
    h = math.ceil(round(embargo * n, 9))
    sizes = [n // n_groups + (1 if g < n % n_groups else 0) for g in range(n_groups)]
    groups, start = [], 0
    for size in sizes:
        groups.append(list(range(start, start + size)))
        start += size
    out = []
    for combo in itertools.combinations(range(n_groups), k):
        test = [i for g in combo for i in groups[g]]
        removed = set(test)
        for g in combo:
            big_t0 = t0[groups[g][0]]
            big_t1 = max(t1[i] for i in groups[g])
            for i in range(n):
                if t0[i] <= big_t1 and t1[i] >= big_t0:  # purge: spans overlap
                    removed.add(i)
            removed.update([i for i in range(n) if t0[i] > big_t1][:h])  # embargo
        out.append(([i for i in range(n) if i not in removed], test))
    return out


def _as_lists(cv: Any, x: Any) -> list[tuple[list[int], list[int]]]:
    return [(tr.tolist(), te.tolist()) for tr, te in cv.split(x)]


# ---------------------------------------------------------------- known values


def test_afml_example_n6_k2_has_15_splits_and_5_paths() -> None:
    # AFML section 12.4.1: N = 6 groups, k = 2 test groups -> C(6, 2) = 15 splits and
    # phi = C(5, 1) = 5 paths (each group is tested 5 times).
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    splits = _as_lists(cv, np.zeros(60))
    assert cv.get_n_splits() == len(splits) == 15
    tested = Counter(i for _, test in splits for i in test)
    assert set(tested.values()) == {5}
    assert len(tested) == 60


@pytest.mark.parametrize(("n_groups", "k"), [(2, 1), (5, 1), (5, 2), (6, 3), (7, 4), (8, 7)])
def test_number_of_splits_and_test_frequency(n_groups: int, k: int) -> None:
    n = 3 * n_groups + 2  # unequal group sizes
    cv = CombinatorialPurgedCV(n_groups, k)
    splits = _as_lists(cv, np.zeros(n))
    assert len(splits) == cv.get_n_splits() == math.comb(n_groups, k)
    groups = np.array_split(np.arange(n), n_groups)
    for group in groups:
        n_tested = sum(set(group.tolist()) <= set(test) for _, test in splits)
        assert n_tested == math.comb(n_groups - 1, k - 1)
    # Without t1 or embargo the training set is the complement of the test groups.
    for train, test in splits:
        assert train == sorted(set(range(n)) - set(test))


def test_hand_example_two_bar_labels() -> None:
    # T = 12, N = 4 groups of 3 ([0-2], [3-5], [6-8], [9-11]), k = 2; labels span two bars
    # (t1 = t0 + 1, clipped at 11). Group spans [T0, T1]: [0, 3], [3, 6], [6, 9], [9, 11].
    t1 = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11], index=range(12))
    splits = _as_lists(CombinatorialPurgedCV(4, 2, t1=t1), range(12))
    assert splits == [
        ([7, 8, 9, 10, 11], [0, 1, 2, 3, 4, 5]),  # purge 6 (starts at T1 = 6)
        ([4, 10, 11], [0, 1, 2, 6, 7, 8]),  # purge 3 (group 0), 5 and 9 (group 2)
        ([4, 5, 6, 7], [0, 1, 2, 9, 10, 11]),  # purge 3 (group 0), 8 (ends at 9)
        ([0, 1, 10, 11], [3, 4, 5, 6, 7, 8]),  # purge 2 (ends at 3), 9
        ([0, 1, 7], [3, 4, 5, 9, 10, 11]),  # purge 2, 6 (group 1), 8 (group 3)
        ([0, 1, 2, 3, 4], [6, 7, 8, 9, 10, 11]),  # purge 5 (ends at 6)
    ]


def test_hand_example_with_embargo() -> None:
    # Same labels, 10 % embargo -> h = ceil(1.2) = 2 observations after each test group.
    t1 = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11], index=range(12))
    cv = CombinatorialPurgedCV(4, 2, t1=t1, embargo=0.1)
    first = next(iter(cv.split(range(12))))
    assert first[0].tolist() == [9, 10, 11]  # purge 6, embargo 7 and 8
    # Groups 0 and 2: group 0 keeps 6-11 (purge 3, embargo 4, 5), group 2 keeps 0-4
    # (purge 5, 9, embargo 10, 11) -> nothing left to train on.
    with pytest.raises(ValueError, match=r"test groups \[0, 2\] has no training"):
        _as_lists(cv, range(12))


# ---------------------------------------------------------------- independent references


@pytest.mark.parametrize("seed", range(30))
def test_matches_brute_force_reference_on_random_spans(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 80))
    n_groups = int(rng.integers(3, 8))
    k = int(rng.integers(1, n_groups))
    embargo = float(rng.choice([0.0, 0.01, 0.03, 0.05]))
    t1 = _random_spans(n, max_len=int(rng.integers(0, 4)), seed=seed)
    expected = _brute_force_split(list(t1.index), list(t1), n_groups, k, embargo)
    if any(not train for train, _ in expected):
        with pytest.raises(ValueError, match="no training observation"):
            _as_lists(CombinatorialPurgedCV(n_groups, k, t1=t1, embargo=embargo), range(n))
    else:
        got = _as_lists(CombinatorialPurgedCV(n_groups, k, t1=t1, embargo=embargo), range(n))
        assert got == expected


@pytest.mark.parametrize(("n_groups", "embargo"), [(2, 0.0), (4, 0.05), (7, 0.02)])
def test_one_test_group_equals_purged_kfold(n_groups: int, embargo: float) -> None:
    t1 = _random_spans(70, max_len=2, seed=n_groups)
    cpcv = CombinatorialPurgedCV(n_groups, 1, t1=t1, embargo=embargo)
    kfold = PurgedKFold(n_groups, t1=t1, embargo=embargo)
    assert _as_lists(cpcv, np.zeros(70)) == _as_lists(kfold, np.zeros(70))


@pytest.mark.parametrize("seed", range(20))
def test_adjacent_test_groups_equal_one_merged_block(seed: int) -> None:
    # Purging/embargo per test group equals purging/embargo around the merged contiguous
    # block when the test groups are adjacent: check against PurgedKFold-style logic on the
    # merged block (spans overlap test -> purged; h first observations after T1 dropped).
    rng = np.random.default_rng(100 + seed)
    n = 60
    t1 = _random_spans(n, max_len=int(rng.integers(1, 5)), seed=seed)
    h = 2
    t0_arr, t1_arr = t1.index.to_numpy(), t1.to_numpy()
    cv = CombinatorialPurgedCV(6, 2, t1=t1, embargo=h / n)
    for train, test in cv.split(np.zeros(n)):
        if test[-1] - test[0] + 1 != len(test):
            continue  # not adjacent
        big_t0, big_t1 = t0_arr[test[0]], t1_arr[test].max()
        overlap = (t0_arr <= big_t1) & (t1_arr >= big_t0)
        after = np.flatnonzero(t0_arr > big_t1)[:h]
        keep = ~overlap
        keep[after] = False
        assert train.tolist() == np.flatnonzero(keep).tolist()


@pytest.mark.parametrize("seed", range(20))
def test_no_training_label_overlaps_any_test_label(seed: int) -> None:
    t1 = _random_spans(80, max_len=5, seed=seed)
    t0_arr, t1_arr = t1.index.to_numpy(), t1.to_numpy()
    for train, test in CombinatorialPurgedCV(5, 2, t1=t1).split(np.zeros(80)):
        assert not set(train) & set(test)
        for i in train:
            for j in test:
                assert t1_arr[i] < t0_arr[j] or t0_arr[i] > t1_arr[j]


def test_embargo_drops_observations_after_each_test_group() -> None:
    # Instantaneous labels: embargo h removes the h observations after each test group.
    n, h = 40, 3
    cv = CombinatorialPurgedCV(4, 2, embargo=h / n)
    for train, test in _as_lists(cv, np.zeros(n)):
        test_set = set(test)
        ends = [i for i in test if i + 1 not in test_set and i + 1 < n]
        removed = set(test)
        for end in ends:
            removed.update(range(end + 1, min(n, end + 1 + h)))
        assert train == sorted(set(range(n)) - removed)


def test_longer_spans_never_enlarge_training_sets() -> None:
    short = _random_spans(50, max_len=1, seed=7)
    long = pd.Series(short.to_numpy() + 2, index=short.index)
    for (tr_s, _), (tr_l, _) in zip(
        CombinatorialPurgedCV(5, 2, t1=short).split(np.zeros(50)),
        CombinatorialPurgedCV(5, 2, t1=long).split(np.zeros(50)),
        strict=True,
    ):
        assert set(tr_l) <= set(tr_s)


# ---------------------------------------------------------------- index types


def test_datetime_index_matches_integer_index() -> None:
    n = 40
    t1_int = _random_spans(n, max_len=3, seed=3)
    days = pd.date_range("2024-01-01", periods=n + 10, freq="D", tz="UTC")
    t1_dt = pd.Series(days[t1_int.to_numpy()], index=days[:n])
    x = pd.DataFrame({"f": np.arange(n)}, index=days[:n])
    a = _as_lists(CombinatorialPurgedCV(5, 2, t1=t1_int, embargo=0.05), np.zeros(n))
    b = _as_lists(CombinatorialPurgedCV(5, 2, t1=t1_dt, embargo=0.05), x)
    assert a == b


# ---------------------------------------------------------------- scikit-learn


def test_cross_val_score_integration() -> None:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    n = 240
    x = rng.normal(size=(n, 3))
    y = x @ np.array([1.0, -0.5, 0.2]) + 0.1 * rng.normal(size=n)
    t1 = pd.Series(np.minimum(np.arange(n) + 5, n - 1), index=pd.RangeIndex(n))
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, t1=t1, embargo=0.01)
    scores = sklearn_ms.cross_val_score(linear.LinearRegression(), x, y, cv=cv)
    assert scores.shape == (15,)
    assert np.all(scores > 0.9)
    grid = sklearn_ms.GridSearchCV(linear.Ridge(), {"alpha": [0.1, 1.0]}, cv=cv).fit(x, y)
    assert grid.n_splits_ == 15


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_groups": 1, "n_test_groups": 1}, "n_groups"),
        ({"n_groups": 6.0}, "n_groups"),
        ({"n_groups": True}, "n_groups"),
        ({"n_test_groups": 0}, "n_test_groups"),
        ({"n_test_groups": 2.0}, "n_test_groups"),
        ({"n_groups": 4, "n_test_groups": 4}, "smaller"),
        ({"n_groups": 4, "n_test_groups": 5}, "smaller"),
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
        CombinatorialPurgedCV(**kwargs)


def _first_split(cv: CombinatorialPurgedCV, x: Any) -> None:
    next(iter(cv.split(x)))


def test_invalid_t1_is_rejected() -> None:
    # t1 validation is shared with PurgedKFold (tested there in detail); spot-check it here.
    with pytest.raises(ValueError, match="sorted"):
        _first_split(
            CombinatorialPurgedCV(3, 1, t1=pd.Series(range(9), index=range(9)[::-1])), range(9)
        )
    with pytest.raises(ValueError, match="entries"):
        _first_split(CombinatorialPurgedCV(3, 1, t1=pd.Series(range(5))), range(9))


def test_x_index_must_match_t1_index() -> None:
    t1 = pd.Series(np.arange(10) + 1, index=range(10))
    x = pd.DataFrame({"f": np.zeros(10)}, index=range(1, 11))
    with pytest.raises(ValueError, match=r"x\.index"):
        _first_split(CombinatorialPurgedCV(3, 1, t1=t1), x)


def test_too_few_observations() -> None:
    with pytest.raises(ValueError, match="n_groups=6"):
        _first_split(CombinatorialPurgedCV(6, 2), np.zeros(5))


def test_minimum_size_one_observation_per_group() -> None:
    splits = _as_lists(CombinatorialPurgedCV(3, 2), np.zeros(3))
    assert splits == [([2], [0, 1]), ([1], [0, 2]), ([0], [1, 2])]


def test_repr_and_export() -> None:
    assert repr(CombinatorialPurgedCV(5, 2, embargo=0.01)) == (
        "CombinatorialPurgedCV(n_groups=5, n_test_groups=2, t1=None, embargo=0.01)"
    )
    t1 = pd.Series(np.arange(4), index=range(4))
    assert "Series of 4" in repr(CombinatorialPurgedCV(2, 1, t1=t1))
    assert quantskeptic.CombinatorialPurgedCV is CombinatorialPurgedCV
    assert quantskeptic.cv.CombinatorialPurgedCV is CombinatorialPurgedCV


# ---------------------------------------------------------------- backtest paths (M3.4)


def _test_index_predictions(cv: CombinatorialPurgedCV, n: int) -> list[np.ndarray]:
    """Predictions equal to the test positions themselves: a perfect path is arange(T)."""
    return [test.astype(float) for _, test in cv.split(np.zeros(n))]


def test_afml_figure_12_2_path_assignment() -> None:
    # AFML figure 12.2 (N = 6, k = 2): splits S1..S15 in lexicographic order of the test
    # group pairs; path p takes, for each group, the p-th split that tests it.
    cv = CombinatorialPurgedCV(6, 2)
    expected_1_based = [
        [1, 2, 3, 4, 5],
        [1, 6, 7, 8, 9],
        [2, 6, 10, 11, 12],
        [3, 7, 10, 13, 14],
        [4, 8, 11, 13, 15],
        [5, 9, 12, 14, 15],
    ]
    assert cv.paths().tolist() == [[s - 1 for s in row] for row in expected_1_based]
    assert cv.get_n_paths() == 5


@pytest.mark.parametrize(("n_groups", "k"), [(2, 1), (5, 1), (5, 2), (6, 3), (7, 4), (8, 7)])
def test_paths_use_every_split_group_pair_once(n_groups: int, k: int) -> None:
    cv = CombinatorialPurgedCV(n_groups, k)
    paths = cv.paths()
    n_paths = math.comb(n_groups - 1, k - 1)
    assert paths.shape == (n_groups, n_paths) == (n_groups, cv.get_n_paths())
    combos = list(itertools.combinations(range(n_groups), k))
    used = Counter((g, int(s)) for g in range(n_groups) for s in paths[g])
    expected = Counter((g, s) for s, combo in enumerate(combos) for g in combo)
    assert used == expected


@pytest.mark.parametrize(
    ("n_groups", "k", "n"), [(6, 2, 60), (5, 3, 23), (4, 1, 9), (7, 6, 7), (10, 5, 31)]
)
def test_each_path_covers_every_observation_exactly_once(n_groups: int, k: int, n: int) -> None:
    cv = CombinatorialPurgedCV(n_groups, k)
    assembled = cv.assemble_paths(_test_index_predictions(cv, n))
    assert assembled.shape == (n, math.comb(n_groups - 1, k - 1))
    for p in range(assembled.shape[1]):
        assert assembled[:, p].tolist() == list(range(n))


def test_assembled_values_come_from_the_assigned_split() -> None:
    # Encode the split index in each prediction: entry s predicts 1000 * s + position.
    n, cv = 30, CombinatorialPurgedCV(5, 2)
    preds = [1000 * s + test for s, (_, test) in enumerate(cv.split(np.zeros(n)))]
    assembled = cv.assemble_paths(preds)
    groups = np.array_split(np.arange(n), 5)
    for g, rows in enumerate(groups):
        for p in range(cv.get_n_paths()):
            assert (assembled[rows, p] // 1000 == cv.paths()[g, p]).all()
            assert (assembled[rows, p] % 1000 == rows).all()


def test_paths_are_out_of_sample_with_purging() -> None:
    # Each assembled value comes from a split whose training set excludes that observation.
    n = 50
    t1 = _random_spans(n, max_len=3, seed=1)
    cv = CombinatorialPurgedCV(5, 2, t1=t1, embargo=0.02)
    splits = list(cv.split(np.zeros(n)))
    preds = [np.full(test.size, float(s)) for s, (_, test) in enumerate(splits)]
    assembled = cv.assemble_paths(preds).astype(int)
    for i in range(n):
        for p in range(cv.get_n_paths()):
            train, test = splits[assembled[i, p]]
            assert i in test
            assert i not in train


def test_assemble_paths_keeps_trailing_dimensions_and_dtype() -> None:
    n, cv = 12, CombinatorialPurgedCV(4, 2)
    preds = [np.stack([test, -test], axis=1) for _, test in cv.split(np.zeros(n))]
    assembled = cv.assemble_paths(preds)
    assert assembled.shape == (n, 3, 2)
    assert assembled.dtype == np.intp
    assert (assembled[:, :, 0] == np.arange(n)[:, None]).all()
    assert (assembled[:, :, 1] == -np.arange(n)[:, None]).all()
    lists = cv.assemble_paths([p[:, 0].tolist() for p in preds])
    assert (lists == np.arange(n)[:, None]).all()
    # Mixed dtypes are promoted (int + float -> float).
    mixed = cv.assemble_paths(
        [p[:, 0].astype(float) if s else p[:, 0] for s, p in enumerate(preds)]
    )
    assert mixed.dtype == np.float64


def test_end_to_end_model_predictions() -> None:
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(3)
    n = 120
    x = rng.normal(size=(n, 2))
    y = x @ np.array([2.0, -1.0])
    cv = CombinatorialPurgedCV(6, 2)
    preds = [linear.LinearRegression().fit(x[tr], y[tr]).predict(x[te]) for tr, te in cv.split(x)]
    assembled = cv.assemble_paths(preds)
    assert assembled.shape == (n, 5)
    np.testing.assert_allclose(assembled, np.repeat(y[:, None], 5, axis=1), atol=1e-10)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda p: p[:-1], "one entry per split"),
        (lambda p: [*p, p[0]], "one entry per split"),
        (lambda p: [p[0][:-1], *p[1:]], "in total"),
        (lambda p: [*p[:-1], p[-1][:-1]], "in total"),
        # Right total (36 rows, T = 12) but rows moved from split 0 to split 1.
        (lambda p: [p[0][:-1], np.append(p[1], 0.0), *p[2:]], r"predictions\[0\] has 5 rows"),
        (lambda p: [np.float64(1.0), *p[1:]], "one row"),
        (lambda p: [p[0][:, None], *p[1:]], "trailing shapes"),
        (lambda p: [p[1], p[0], *p[2:]], None),  # same lengths: order cannot be checked
    ],
)
def test_assemble_paths_invalid_input(make: Any, match: str | None) -> None:
    cv = CombinatorialPurgedCV(4, 2)
    preds = _test_index_predictions(cv, 12)
    if match is None:
        assert cv.assemble_paths(make(preds)).shape == (12, 3)
    else:
        with pytest.raises(ValueError, match=match):
            cv.assemble_paths(make(preds))


def test_assemble_paths_rejects_too_few_rows_and_strings() -> None:
    cv = CombinatorialPurgedCV(3, 1)
    with pytest.raises(ValueError, match="at least 3"):
        cv.assemble_paths([[], [], []])
    with pytest.raises(ValueError, match="at least 3"):
        cv.assemble_paths([[0.0], [], []])
    with pytest.raises(ValueError, match="one entry per split"):
        cv.assemble_paths("abc")


# ---------------------------------------------------------------- combination limit (M7.5, D31)


@pytest.mark.parametrize(
    ("n_groups", "n_test_groups"),
    [
        (1_000_000, 1),  # C = 1 000 000 exactly: at the limit
        (1_000_000, 999_999),  # same count by symmetry
        (1414, 2),  # C = 998 991, just below
        (21, 10),  # C = 352 716
    ],
)
def test_split_count_at_or_below_the_limit_is_accepted(n_groups: int, n_test_groups: int) -> None:
    cv = CombinatorialPurgedCV(n_groups=n_groups, n_test_groups=n_test_groups)
    assert cv.get_n_splits() == math.comb(n_groups, n_test_groups) <= 1_000_000


@pytest.mark.parametrize(
    ("n_groups", "n_test_groups", "count"),
    [
        (1_000_001, 1, "1,000,001"),  # just above
        (1415, 2, "1,000,405"),  # just above with k = 2
        (24, 12, "2,704,156"),
        (40, 20, "137,846,528,820"),  # the fuzzing case of D26
    ],
)
def test_split_count_above_the_limit_raises_at_construction(
    n_groups: int, n_test_groups: int, count: str
) -> None:
    # Raised by the constructor, before split() / paths() enumerate anything.
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=rf"= {count} combinations, more than the limit"):
            CombinatorialPurgedCV(n_groups=n_groups, n_test_groups=n_test_groups)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000
