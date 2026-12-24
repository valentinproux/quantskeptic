"""Hypothesis-based fuzzing of the public API for input validation.

Contract (ARCHITECTURE.md, "Errors"): for *any* input, a public function either raises a
``ValueError`` with a message, or returns a well-formed result (finite numbers, probabilities
in [0, 1], arrays of the documented shape). No other exception type, no NumPy warning
(``filterwarnings = error`` in pyproject turns warnings into failures) and no NaN output.

The strategies deliberately mix ordinary values with the hostile ones of the deterministic
catalog in ``test_input_validation.py`` (NaN, +-inf, subnormals, values near the float64
limit, empty and wrongly shaped arrays, non-numbers). The profile is derandomized so that CI
is reproducible (VISION principle 4); a regression found by a wider local run is added to
the deterministic catalog or as an explicit ``@example``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import quantskeptic as qs

# Derandomized: the same examples on every run and every Python version. 60 examples per
# test keeps the whole module at a few seconds; deadline disabled because the first call of
# some scipy routines is slow on cold caches.
_FUZZ = settings(
    max_examples=60,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)

_SPECIAL = [0.0, -0.0, 1.0, -1.0, 5e-324, 1e-300, 1e300, 1e308, -1e308, math.nan, math.inf]
_SPECIAL.append(-math.inf)

# Floats: mostly ordinary return-sized values, sometimes anything float64 can hold.
any_float = st.one_of(
    st.floats(-0.1, 0.1),
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from(_SPECIAL),
)
finite_float = st.floats(-0.1, 0.1, allow_subnormal=True)
# Arbitrary objects passed where a number is expected.
not_a_number = st.sampled_from([None, "0.1", True, False, 1 + 2j, [0.1], b"1"])
scalar = st.one_of(any_float, st.integers(-(2**70), 2**70), not_a_number)
# Counts: small values plus integers beyond int64. Values that are valid but merely huge
# (an array of 2**40 rows, C(40, 20) PBO combinations) are excluded: they exhaust memory
# instead of being invalid input.
small_int = st.one_of(st.integers(-3, 40), st.sampled_from([2**63, -(2**63), 2**70, True]))


def vectors(max_len: int = 40, elements: st.SearchStrategy[float] = any_float) -> Any:
    return hnp.arrays(np.float64, st.integers(0, max_len), elements=elements)


def matrices(max_rows: int = 40, max_cols: int = 6, elements: Any = any_float) -> Any:
    shape = st.tuples(st.integers(0, max_rows), st.integers(0, max_cols))
    return hnp.arrays(np.float64, shape, elements=elements)


# 1-D returns: clean arrays (to reach the numerical code), hostile arrays, 2-D arrays and
# non-array objects.
returns_like = st.one_of(
    vectors(elements=finite_float),
    vectors(),
    matrices(max_rows=6, max_cols=3, elements=finite_float),
    vectors(elements=finite_float).map(pd.Series),
    vectors(elements=finite_float).map(list),
    not_a_number,
)
matrix_like = st.one_of(
    matrices(elements=finite_float),
    matrices(),
    vectors(elements=finite_float),
    matrices(elements=finite_float).map(pd.DataFrame),
    not_a_number,
)


def _check(call: Callable[[], Any], valid: Callable[[Any], None]) -> None:
    """Run ``call``; a ValueError with a message is fine, otherwise check the result."""
    try:
        out = call()
    except ValueError as exc:
        message = str(exc)
    else:
        valid(out)
        return
    assert message.strip(), "ValueError without a message"


def _finite(x: float) -> None:
    assert isinstance(x, float), type(x)
    assert math.isfinite(x), x


def _probability(x: float) -> None:
    assert isinstance(x, float), type(x)
    assert 0.0 <= x <= 1.0, x


def _finite_array(a: npt.NDArray[Any]) -> None:
    assert isinstance(a, np.ndarray)
    assert np.all(np.isfinite(a)), a


# PBO blocks and CPCV groups: C(S, S/2) combinations, so values above ~16 are valid but
# exhaust memory (C(40, 20) ~ 1.4e11); hostile values are still drawn.
block_count = st.one_of(st.integers(-3, 16), st.sampled_from([2**63, -(2**63), True]), not_a_number)


# ---------------------------------------------------------------- stats: Sharpe statistics


std_error_method = st.one_of(st.sampled_from(["mertens", "hac"]), scalar)


@_FUZZ
@given(returns_like)
def test_sharpe_ratio(r: Any) -> None:
    _check(lambda: qs.sharpe_ratio(r), _finite)


@_FUZZ
@given(returns_like, std_error_method)
def test_sharpe_std_error(r: Any, method: Any) -> None:
    def valid(se: float) -> None:
        _finite(se)
        assert se > 0.0

    _check(lambda: qs.sharpe_std_error(r, method), valid)


block_length_like = st.one_of(st.none(), st.floats(1.0, 50.0), scalar)
# Bootstrap counts without valid-but-huge integers (an n_bootstrap of 4e8 is valid input
# that needs ~10 GB, as C(40, 20) PBO combinations above).
bootstrap_count = st.one_of(st.integers(1, 40), small_int, any_float, not_a_number)


@_FUZZ
@given(
    returns_like,
    st.one_of(st.floats(0.01, 0.99), scalar),
    block_length_like,
    bootstrap_count,
    st.integers(0, 2**32),
)
def test_sharpe_ratio_confidence_interval(
    r: Any, confidence: Any, mean_block_length: Any, n_bootstrap: Any, seed: int
) -> None:
    def valid(ci: qs.SharpeConfidenceInterval) -> None:
        for value in (ci.sharpe_ratio, ci.lower, ci.upper, ci.std_error):
            _finite(value)
        assert ci.lower <= ci.upper
        assert ci.std_error >= 0.0

    _check(
        lambda: qs.sharpe_ratio_confidence_interval(
            r, confidence, mean_block_length, n_bootstrap, seed
        ),
        valid,
    )


@_FUZZ
@given(small_int, st.one_of(st.floats(1.0, 50.0), scalar), small_int, st.integers(0, 2**32))
def test_stationary_bootstrap(
    n_obs: Any, mean_block_length: Any, n_bootstrap: Any, seed: int
) -> None:
    def valid(idx: npt.NDArray[np.intp]) -> None:
        assert idx.shape == (n_bootstrap, n_obs)
        assert np.all((idx >= 0) & (idx < n_obs))

    _check(lambda: qs.stationary_bootstrap(n_obs, mean_block_length, n_bootstrap, seed), valid)


@_FUZZ
@given(
    matrix_like,
    st.one_of(st.none(), returns_like),
    block_length_like,
    bootstrap_count,
    st.integers(0, 2**32),
)
def test_reality_check(
    r: Any, benchmark: Any, mean_block_length: Any, n_bootstrap: Any, seed: int
) -> None:
    def valid(res: qs.RealityCheckResult) -> None:
        _finite(res.statistic)
        _probability(res.pvalue)
        assert 0 <= res.best_index < np.shape(r)[1]

    _check(lambda: qs.reality_check(r, benchmark, mean_block_length, n_bootstrap, seed), valid)


@_FUZZ
@given(
    matrix_like,
    st.one_of(st.none(), returns_like),
    block_length_like,
    bootstrap_count,
    st.integers(0, 2**32),
)
def test_superior_predictive_ability(
    r: Any, benchmark: Any, mean_block_length: Any, n_bootstrap: Any, seed: int
) -> None:
    def valid(res: qs.SPAResult) -> None:
        _finite(res.statistic)
        assert res.statistic >= 0.0
        for pvalue in (res.pvalue_lower, res.pvalue, res.pvalue_upper):
            _probability(pvalue)
        assert res.pvalue_lower <= res.pvalue <= res.pvalue_upper
        assert 0 <= res.best_index < np.shape(r)[1]

    _check(
        lambda: qs.superior_predictive_ability(r, benchmark, mean_block_length, n_bootstrap, seed),
        valid,
    )


@_FUZZ
@given(
    matrix_like,
    st.one_of(st.none(), returns_like),
    st.one_of(st.floats(0.01, 0.99), scalar),
    st.one_of(st.booleans(), not_a_number),
    block_length_like,
    bootstrap_count,
    st.integers(0, 2**32),
)
def test_stepm(
    r: Any,
    benchmark: Any,
    alpha: Any,
    studentize: Any,
    mean_block_length: Any,
    n_bootstrap: Any,
    seed: int,
) -> None:
    def valid(res: qs.StepMResult) -> None:
        n_cols = np.shape(r)[1]
        assert res.rejected.shape == res.statistics.shape == (n_cols,)
        assert res.rejected.dtype == bool
        _finite_array(res.statistics)
        # Constant resamples (very short samples) make the first critical value infinite;
        # nothing is then rejected and there is no second step.
        if np.isposinf(res.critical_values[0]):
            assert res.restudentize
            assert res.critical_values.shape == (1,)
            assert not res.rejected.any()
        else:
            _finite_array(res.critical_values)
        assert 1 <= res.critical_values.shape[0] <= n_cols + 1
        assert np.all(np.diff(res.critical_values) <= 0)
        assert np.all(res.statistics[res.rejected] > 0)
        assert np.all((res.adjusted_pvalues >= 0) & (res.adjusted_pvalues <= 1))
        np.testing.assert_array_equal(res.rejected, res.adjusted_pvalues <= res.alpha)

    _check(
        lambda: qs.stepm(r, benchmark, alpha, studentize, mean_block_length, n_bootstrap, seed),
        valid,
    )


def _same_length_pair(elements: Any) -> Any:
    return st.integers(0, 40).flatmap(
        lambda n: st.tuples(
            hnp.arrays(np.float64, n, elements=elements),
            hnp.arrays(np.float64, n, elements=elements),
        )
    )


@_FUZZ
@given(
    st.one_of(
        _same_length_pair(finite_float),
        _same_length_pair(any_float),
        st.tuples(returns_like, returns_like),
    ),
    st.one_of(st.sampled_from(["hac", "memmel"]), scalar),
)
def test_sharpe_ratio_difference_test(pair: tuple[Any, Any], method: Any) -> None:
    def valid(res: qs.SharpeDifferenceResult) -> None:
        for field in ("sharpe_ratio_a", "sharpe_ratio_b", "difference", "zstat"):
            _finite(getattr(res, field))
        _finite(res.std_error)
        assert res.std_error > 0.0
        _probability(res.pvalue)
        assert res.bandwidth is None or (math.isfinite(res.bandwidth) and res.bandwidth >= 0)

    _check(lambda: qs.sharpe_ratio_difference_test(pair[0], pair[1], method), valid)


@_FUZZ
@given(returns_like, scalar, std_error_method)
def test_probabilistic_sharpe_ratio(r: Any, sr_benchmark: Any, method: Any) -> None:
    _check(lambda: qs.probabilistic_sharpe_ratio(r, sr_benchmark, method), _probability)


@_FUZZ
@given(returns_like, scalar, st.one_of(st.floats(0.0, 1.0), scalar), std_error_method)
def test_minimum_track_record_length(r: Any, sr_benchmark: Any, alpha: Any, method: Any) -> None:
    def valid(t: float) -> None:
        # inf when SR <= SR*; otherwise at least one observation.
        assert isinstance(t, float)
        assert t == math.inf or (math.isfinite(t) and t >= 1.0), t

    _check(lambda: qs.minimum_track_record_length(r, sr_benchmark, alpha, method), valid)


@_FUZZ
@given(scalar, st.one_of(st.floats(0.0, 1e4), scalar))
def test_annualize_sharpe(sharpe: Any, periods_per_year: Any) -> None:
    _check(lambda: qs.annualize_sharpe(sharpe, periods_per_year), _finite)


@_FUZZ
@given(returns_like, small_int, st.one_of(st.none(), small_int))
def test_annualize_sharpe_lo(r: Any, periods_per_year: Any, max_lag: Any) -> None:
    _check(lambda: qs.annualize_sharpe_lo(r, periods_per_year, max_lag), _finite)


@_FUZZ
@given(small_int, st.one_of(st.floats(0.0, 1.0), scalar))
def test_expected_max_sharpe(n_trials: Any, sr_variance: Any) -> None:
    def valid(x: float) -> None:
        _finite(x)
        assert x >= 0.0

    _check(lambda: qs.expected_max_sharpe(n_trials, sr_variance), valid)


@_FUZZ
@given(small_int, st.one_of(st.floats(0.01, 5.0), scalar))
def test_minimum_backtest_length(n_trials: Any, sharpe_ratio: Any) -> None:
    def valid(x: float) -> None:
        _finite(x)
        assert x >= 0.0

    _check(lambda: qs.minimum_backtest_length(n_trials, sharpe_ratio), valid)


@_FUZZ
@given(returns_like)
def test_optimal_block_length(r: Any) -> None:
    def valid(b: float) -> None:
        _finite(b)
        n_obs = len(np.asarray(r))
        assert 1.0 <= b <= np.ceil(min(3.0 * np.sqrt(n_obs), n_obs / 3.0))

    _check(lambda: qs.optimal_block_length(r), valid)


@_FUZZ
@given(returns_like, small_int, st.one_of(st.floats(0.0, 1.0), scalar), std_error_method)
def test_deflated_sharpe_ratio(r: Any, n_trials: Any, sr_variance: Any, method: Any) -> None:
    _check(lambda: qs.deflated_sharpe_ratio(r, n_trials, sr_variance, method), _probability)


@_FUZZ
@given(matrix_like, st.one_of(st.sampled_from(["galwey", "li_ji", "nyholt", "onc"]), scalar))
def test_effective_number_of_trials(m: Any, method: Any) -> None:
    def valid(n_eff: float) -> None:
        _finite(n_eff)
        assert 1.0 <= n_eff <= np.shape(m)[1]

    _check(lambda: qs.effective_number_of_trials(m, method, seed=0), valid)


@_FUZZ
@given(matrix_like, std_error_method)
def test_deflated_sharpe_ratio_from_trials(m: Any, method: Any) -> None:
    def valid(res: qs.DeflatedSharpeResult) -> None:
        _probability(res.deflated_sharpe_ratio)
        _finite(res.sharpe_ratio)
        _finite(res.expected_max_sharpe)
        _finite(res.sr_variance)
        assert 0 <= res.best_index < res.n_trials

    _check(lambda: qs.deflated_sharpe_ratio_from_trials(m, method), valid)


# ---------------------------------------------------------------- stats: multiple testing

_METHODS = st.one_of(
    st.sampled_from(["bonferroni", "sidak", "holm", "bh", "bhy"]), scalar, st.text()
)


@_FUZZ
@given(
    st.one_of(vectors(elements=st.floats(0.0, 1.0)), vectors(), matrices(4, 3), not_a_number),
    _METHODS,
)
def test_adjust_pvalues(p: Any, method: Any) -> None:
    def valid(adj: npt.NDArray[np.float64]) -> None:
        _finite_array(adj)
        assert adj.shape == np.shape(p)
        assert np.all((adj >= 0.0) & (adj <= 1.0))
        # An adjusted p-value is never smaller than the raw one.
        assert np.all(adj >= np.asarray(p, dtype=float))

    _check(lambda: qs.adjust_pvalues(p, method), valid)


@_FUZZ
@given(scalar, st.one_of(st.floats(0.0, 1e4), scalar))
def test_sharpe_to_tstat(sharpe_ratio: Any, n_periods: Any) -> None:
    _check(lambda: qs.sharpe_to_tstat(sharpe_ratio, n_periods), _finite)


@_FUZZ
@given(scalar, st.one_of(st.booleans(), scalar))
def test_tstat_to_pvalue(tstat: Any, two_sided: Any) -> None:
    _check(lambda: qs.tstat_to_pvalue(tstat, two_sided), _probability)


@_FUZZ
@given(
    st.one_of(st.floats(-5.0, 5.0), scalar),
    st.one_of(st.floats(0.0, 50.0), scalar),
    small_int,
    _METHODS,
    st.one_of(st.none(), vectors(10, st.floats(0.0, 1.0)), vectors(10), not_a_number),
)
def test_haircut_sharpe(sr: Any, years: Any, n_tests: Any, method: Any, others: Any) -> None:
    def valid(res: qs.HaircutSharpeResult) -> None:
        for field in ("sharpe_ratio", "haircut_sharpe_ratio", "tstat", "adjusted_tstat"):
            _finite(getattr(res, field))
        _probability(res.pvalue)
        _probability(res.adjusted_pvalue)
        assert res.adjusted_pvalue >= res.pvalue
        assert res.n_tests >= 1

    _check(lambda: qs.haircut_sharpe(sr, years, n_tests, method, other_pvalues=others), valid)


# ---------------------------------------------------------------- backtest


@_FUZZ
@given(
    st.one_of(
        matrices(20, 3, st.floats(-2.0, 2.0)), vectors(20, st.floats(-2.0, 2.0)), matrices(20, 3)
    ),
    st.one_of(matrices(20, 3, finite_float), vectors(20, finite_float), matrices(20, 3)),
    st.one_of(st.floats(0.0, 100.0), scalar),
)
def test_vectorized_backtest(positions: Any, asset_returns: Any, cost_bps: Any) -> None:
    def valid(res: qs.BacktestResult) -> None:
        for a in (res.gross_returns, res.net_returns, res.turnover, res.costs):
            _finite_array(a)
            assert a.shape == res.gross_returns.shape
        assert np.all(res.turnover >= 0.0)
        assert np.all(res.costs >= 0.0)

    _check(lambda: qs.vectorized_backtest(positions, asset_returns, cost_bps), valid)


# ---------------------------------------------------------------- overfitting


@_FUZZ
@given(
    matrix_like,
    block_count,
    st.one_of(st.sampled_from(["sharpe", "mean"]), scalar),
)
def test_probability_of_backtest_overfitting(m: Any, n_blocks: Any, metric: Any) -> None:
    def valid(res: qs.PBOResult) -> None:
        _probability(res.pbo)
        _probability(res.prob_loss)
        _finite_array(res.logits)
        _finite_array(res.is_performance)
        _finite_array(res.oos_performance)
        assert np.all((res.relative_ranks > 0.0) & (res.relative_ranks < 1.0))
        # The degradation regression is either undefined (ValueError) or finite.
        _check(lambda: qs.degradation_regression(res), _check_degradation)

    _check(lambda: qs.probability_of_backtest_overfitting(m, n_blocks, metric), valid)


def _check_degradation(res: qs.DegradationResult) -> None:
    _finite(res.slope)
    _finite(res.intercept)
    _probability(res.r_squared)


# ---------------------------------------------------------------- cross-validation


def _check_splits(splits: list[tuple[Any, Any]], n_obs: int) -> None:
    for train, test in splits:
        assert train.dtype.kind == "i"
        assert test.dtype.kind == "i"
        assert len(test) > 0
        assert np.intersect1d(train, test).size == 0
        for idx in (train, test):
            assert np.all((idx >= 0) & (idx < n_obs))
            assert np.all(np.diff(idx) > 0)


t1_offsets = st.one_of(st.none(), st.lists(st.integers(-2, 5), min_size=0, max_size=30))


def _make_t1(n_obs: int, offsets: list[int] | None) -> pd.Series | None:
    """Label end times on a RangeIndex; negative offsets and wrong lengths are hostile."""
    if offsets is None:
        return None
    ends = [i + offsets[i % len(offsets)] if offsets else i for i in range(n_obs)]
    return pd.Series(ends, index=pd.RangeIndex(n_obs))


@_FUZZ
@given(st.integers(0, 30), small_int, st.one_of(st.floats(0.0, 0.5), scalar), t1_offsets)
def test_purged_kfold(n_obs: int, n_splits: Any, embargo: Any, offsets: list[int] | None) -> None:
    x = np.zeros((n_obs, 1))

    def run() -> list[tuple[Any, Any]]:
        cv = qs.PurgedKFold(n_splits=n_splits, t1=_make_t1(n_obs, offsets), embargo=embargo)
        splits = list(cv.split(x))
        assert len(splits) == cv.get_n_splits()
        return splits

    _check(run, lambda s: _check_splits(s, n_obs))


@_FUZZ
@given(
    st.integers(0, 30),
    block_count,
    small_int,
    st.one_of(st.floats(0.0, 0.5), scalar),
    t1_offsets,
)
def test_combinatorial_purged_cv(
    n_obs: int, n_groups: Any, n_test_groups: Any, embargo: Any, offsets: list[int] | None
) -> None:
    x = np.zeros((n_obs, 1))

    def run() -> list[tuple[Any, Any]]:
        cv = qs.CombinatorialPurgedCV(
            n_groups=n_groups,
            n_test_groups=n_test_groups,
            t1=_make_t1(n_obs, offsets),
            embargo=embargo,
        )
        splits = list(cv.split(x))
        assert len(splits) == cv.get_n_splits()
        paths = cv.paths()
        assert paths.shape == (n_groups, cv.get_n_paths())
        return splits

    _check(run, lambda s: _check_splits(s, n_obs))


@_FUZZ
@given(
    st.integers(0, 30),
    small_int,
    st.one_of(st.none(), small_int),
    st.one_of(st.none(), small_int),
    small_int,
    st.one_of(st.booleans(), scalar),
    t1_offsets,
)
def test_walk_forward_split(
    n_obs: int,
    n_splits: Any,
    train_size: Any,
    test_size: Any,
    gap: Any,
    expanding: Any,
    offsets: list[int] | None,
) -> None:
    x = np.zeros((n_obs, 1))

    def run() -> list[tuple[Any, Any]]:
        cv = qs.WalkForwardSplit(
            n_splits=n_splits,
            train_size=train_size,
            test_size=test_size,
            gap=gap,
            expanding=expanding,
            t1=_make_t1(n_obs, offsets),
        )
        splits = list(cv.split(x))
        assert len(splits) == cv.get_n_splits()
        for train, test in splits:
            # Walk-forward: training data strictly precede the test window.
            assert len(train) == 0 or train.max() < test.min()
        return splits

    _check(run, lambda s: _check_splits(s, n_obs))


@_FUZZ
@given(
    st.integers(0, 30),
    t1_offsets,
    st.one_of(st.none(), st.integers(-3, 40).map(range), vectors(max_len=40), scalar),
    st.one_of(st.none(), small_int, scalar),
    st.integers(0, 2**32),
)
def test_label_uniqueness(
    n_obs: int, offsets: list[int] | None, bar_index: Any, n_samples: Any, seed: int
) -> None:
    t1: Any = _make_t1(n_obs, offsets)  # None (not a Series) is hostile input too

    def check_uniqueness(u: npt.NDArray[np.float64]) -> None:
        assert u.shape == (n_obs,)
        assert np.all((u > 0.0) & (u <= 1.0))

    def check_counts(c: npt.NDArray[np.int64]) -> None:
        assert c.dtype == np.int64
        assert np.all(c >= 0)

    def check_draws(d: npt.NDArray[np.intp]) -> None:
        assert d.ndim == 1
        assert np.all((d >= 0) & (d < n_obs))

    _check(lambda: qs.average_uniqueness(t1, bar_index), check_uniqueness)
    _check(lambda: qs.num_concurrent_events(t1, bar_index), check_counts)
    _check(lambda: qs.sequential_bootstrap(t1, n_samples, bar_index, seed), check_draws)


# ---------------------------------------------------------------- synthetic data

seeds = st.one_of(st.integers(0, 2**32), st.none(), scalar)
n_obs_like = st.one_of(
    st.integers(-2, 50), st.sampled_from([2**63, -(2**63), 2**70]), any_float, not_a_number
)


def _generated(shape: tuple[int, ...]) -> Callable[[npt.NDArray[np.float64]], None]:
    def valid(a: npt.NDArray[np.float64]) -> None:
        _finite_array(a)
        assert a.dtype == np.float64
        assert a.shape == shape

    return valid


@_FUZZ
@given(n_obs_like, st.one_of(finite_float, scalar), st.one_of(st.floats(0.0, 1.0), scalar), seeds)
def test_gaussian_returns(n_obs: Any, mean: Any, vol: Any, seed: Any) -> None:
    _check(lambda: qs.gaussian_returns(n_obs, mean, vol, seed), _generated((_as_int(n_obs),)))


@_FUZZ
@given(n_obs_like, n_obs_like, st.one_of(st.floats(0.0, 1.0), scalar), seeds)
def test_noise_strategies(n_obs: Any, n_strategies: Any, vol: Any, seed: Any) -> None:
    shape = (_as_int(n_obs), _as_int(n_strategies))
    _check(lambda: qs.noise_strategies(n_obs, n_strategies, vol, seed), _generated(shape))


@_FUZZ
@given(
    n_obs_like,
    st.one_of(st.floats(0.0, 50.0), scalar),
    st.one_of(finite_float, scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    seeds,
)
def test_student_t_returns(n_obs: Any, df: Any, mean: Any, vol: Any, seed: Any) -> None:
    _check(lambda: qs.student_t_returns(n_obs, df, mean, vol, seed), _generated((_as_int(n_obs),)))


@_FUZZ
@given(
    n_obs_like,
    st.one_of(st.floats(-1.5, 1.5), scalar),
    st.one_of(finite_float, scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    seeds,
)
def test_ar1_returns(n_obs: Any, rho: Any, mean: Any, vol: Any, seed: Any) -> None:
    _check(lambda: qs.ar1_returns(n_obs, rho, mean, vol, seed), _generated((_as_int(n_obs),)))


@_FUZZ
@given(
    n_obs_like,
    st.one_of(st.floats(-5.0, 5.0), scalar),
    st.one_of(finite_float, scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    seeds,
)
def test_skewed_returns(
    n_obs: Any, skew: Any, mean: Any, vol: Any, jump_prob: Any, seed: Any
) -> None:
    _check(
        lambda: qs.skewed_returns(n_obs, skew, mean, vol, jump_prob, seed),
        _generated((_as_int(n_obs),)),
    )


@_FUZZ
@given(
    n_obs_like,
    st.one_of(st.floats(-0.2, 1.2), scalar),
    st.one_of(st.floats(-0.2, 1.2), scalar),
    st.one_of(finite_float, scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    small_int,
    seeds,
)
def test_garch_returns(
    n_obs: Any, alpha: Any, beta: Any, mean: Any, vol: Any, burn_in: Any, seed: Any
) -> None:
    _check(
        lambda: qs.garch_returns(n_obs, alpha, beta, mean, vol, burn_in, seed),
        _generated((_as_int(n_obs),)),
    )


@_FUZZ
@given(
    n_obs_like,
    n_obs_like,
    st.one_of(st.floats(-1.5, 1.5), scalar),
    st.one_of(st.floats(0.0, 1.0), scalar),
    seeds,
)
def test_correlated_strategies(
    n_obs: Any, n_strategies: Any, correlation: Any, vol: Any, seed: Any
) -> None:
    shape = (_as_int(n_obs), _as_int(n_strategies))
    _check(
        lambda: qs.correlated_strategies(n_obs, n_strategies, correlation, vol, seed),
        _generated(shape),
    )


@_FUZZ
@given(
    st.one_of(vectors(80, finite_float), returns_like),
    small_int,
    small_int,
    small_int,
    st.one_of(st.floats(0.0, 100.0), scalar),
    seeds,
)
def test_random_signal_strategies(
    r: Any, n_strategies: Any, min_window: Any, max_window: Any, cost_bps: Any, seed: Any
) -> None:
    def valid(a: npt.NDArray[np.float64]) -> None:
        _finite_array(a)
        assert a.shape == (len(r), n_strategies)

    _check(
        lambda: qs.random_signal_strategies(
            r, n_strategies, min_window, max_window, cost_bps, seed
        ),
        valid,
    )


def _as_int(n: Any) -> int:
    """Expected length when the call succeeds (only plain non-negative ints can succeed)."""
    return int(n) if isinstance(n, int | np.integer) and not isinstance(n, bool) else -1
