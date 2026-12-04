from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pandas as pd
import pytest

import quantskeptic
from quantskeptic import BacktestResult, vectorized_backtest

# ------------------------------------------------------------------ known values


def test_hand_computed_single_asset_example() -> None:
    # w = (1, 1, -1, 0), r = (1 %, 2 %, -3 %, 4 %), 10 bp.
    # gross: t0 flat -> 0; t1 = w0 r1 = 0.02; t2 = w1 r2 = -0.03; t3 = w2 r3 = -0.04.
    # turnover: |1 - 0| = 1, 0, |-1 - 1| = 2, |0 + 1| = 1; costs = 0.001 * turnover.
    res = vectorized_backtest([1.0, 1.0, -1.0, 0.0], [0.01, 0.02, -0.03, 0.04], cost_bps=10)
    np.testing.assert_allclose(res.gross_returns, [0.0, 0.02, -0.03, -0.04], atol=1e-15)
    np.testing.assert_allclose(res.turnover, [1.0, 0.0, 2.0, 1.0])
    np.testing.assert_allclose(res.costs, [0.001, 0.0, 0.002, 0.001], atol=1e-15)
    np.testing.assert_allclose(res.net_returns, [-0.001, 0.02, -0.032, -0.041], atol=1e-15)


def test_hand_computed_two_asset_example() -> None:
    # A: 0.5 then 0.5 then 0; B: 0 then -0.5 then 0.5. Costs 20 bp.
    w = np.array([[0.5, 0.0], [0.5, -0.5], [0.0, 0.5]])
    r = np.array([[0.10, 0.10], [0.02, -0.04], [-0.01, 0.03]])
    # gross: t0 = 0; t1 = 0.5*0.02 + 0*(-0.04) = 0.01; t2 = 0.5*(-0.01) + (-0.5)*0.03 = -0.02.
    # turnover: t0 = 0.5; t1 = 0 + 0.5 = 0.5; t2 = 0.5 + 1.0 = 1.5.
    res = vectorized_backtest(w, r, cost_bps=20)
    np.testing.assert_allclose(res.gross_returns, [0.0, 0.01, -0.02], atol=1e-15)
    np.testing.assert_allclose(res.turnover, [0.5, 0.5, 1.5])
    np.testing.assert_allclose(res.costs, [0.001, 0.001, 0.003], atol=1e-15)
    np.testing.assert_allclose(res.net_returns, [-0.001, 0.009, -0.023], atol=1e-15)


def test_matches_independent_pandas_formulation() -> None:
    # Reference built with pandas shift/diff, not with the implementation's array algebra.
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=250, freq="B")
    r = pd.DataFrame(rng.normal(0.0, 0.01, (250, 4)), index=idx, columns=list("abcd"))
    w = pd.DataFrame(rng.normal(0.0, 0.5, (250, 4)), index=idx, columns=list("abcd"))
    res = vectorized_backtest(w, r, cost_bps=7.5)
    gross = (w.shift(1).fillna(0.0) * r).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    np.testing.assert_allclose(res.gross_returns, gross.to_numpy(), rtol=1e-12, atol=1e-17)
    np.testing.assert_allclose(res.turnover, turnover.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        res.net_returns, (gross - 7.5e-4 * turnover).to_numpy(), rtol=1e-12, atol=1e-17
    )


def test_constant_unit_long_position_earns_the_asset_returns_after_the_first_period() -> None:
    r = np.array([0.03, -0.01, 0.02, 0.005])
    res = vectorized_backtest(np.ones(4), r, cost_bps=5)
    np.testing.assert_allclose(res.gross_returns, [0.0, *r[1:]])
    np.testing.assert_allclose(res.turnover, [1.0, 0.0, 0.0, 0.0])  # only the initial trade


# ---------------------------------------------------------------- properties


def test_zero_positions_give_zero_returns_and_costs() -> None:
    r = np.random.default_rng(1).normal(0.0, 0.02, (50, 3))
    res = vectorized_backtest(np.zeros((50, 3)), r, cost_bps=25)
    for field in ("gross_returns", "net_returns", "turnover", "costs"):
        np.testing.assert_array_equal(getattr(res, field), np.zeros(50))


def test_costs_are_proportional_to_turnover_and_cost_rate() -> None:
    rng = np.random.default_rng(2)
    w, r = rng.normal(0.0, 1.0, (80, 2)), rng.normal(0.0, 0.01, (80, 2))
    free = vectorized_backtest(w, r)
    np.testing.assert_array_equal(free.net_returns, free.gross_returns)
    np.testing.assert_array_equal(free.costs, np.zeros(80))
    for bps in (1.0, 10.0, 33.3):
        res = vectorized_backtest(w, r, cost_bps=bps)
        np.testing.assert_array_equal(res.gross_returns, free.gross_returns)
        np.testing.assert_allclose(res.costs, bps * 1e-4 * free.turnover, rtol=1e-15)
        np.testing.assert_allclose(res.net_returns, free.gross_returns - res.costs, rtol=1e-15)


def test_no_look_ahead_future_returns_do_not_change_past_pnl() -> None:
    # Backlog M5.1 acceptance: shuffling (or replacing) returns after t leaves P&L up to t.
    rng = np.random.default_rng(3)
    w, r = rng.normal(0.0, 1.0, (60, 3)), rng.normal(0.0, 0.01, (60, 3))
    base = vectorized_backtest(w, r, cost_bps=10)
    for t in (0, 1, 17, 58):
        future = r.copy()
        future[t + 1 :] = rng.permutation(future[t + 1 :])
        future[t + 1 :] += rng.normal(0.0, 0.05, future[t + 1 :].shape)
        res = vectorized_backtest(w, future, cost_bps=10)
        np.testing.assert_array_equal(res.net_returns[: t + 1], base.net_returns[: t + 1])
        np.testing.assert_array_equal(res.gross_returns[: t + 1], base.gross_returns[: t + 1])


def test_no_look_ahead_a_position_only_earns_later_returns() -> None:
    # Changing the position decided at t changes the gross return from t + 1 only (its cost
    # is paid at t and t + 1, the trades into and out of it).
    rng = np.random.default_rng(4)
    w, r = rng.normal(0.0, 1.0, (30, 2)), rng.normal(0.0, 0.01, (30, 2))
    base = vectorized_backtest(w, r, cost_bps=10)
    t = 12
    moved = w.copy()
    moved[t] += 3.0
    res = vectorized_backtest(moved, r, cost_bps=10)
    np.testing.assert_array_equal(res.gross_returns[: t + 1], base.gross_returns[: t + 1])
    assert res.gross_returns[t + 1] != base.gross_returns[t + 1]
    np.testing.assert_array_equal(res.gross_returns[t + 2 :], base.gross_returns[t + 2 :])
    changed_turnover = np.flatnonzero(res.turnover != base.turnover)
    np.testing.assert_array_equal(changed_turnover, [t, t + 1])


def test_portfolio_is_the_sum_of_single_asset_backtests() -> None:
    rng = np.random.default_rng(5)
    w, r = rng.normal(0.0, 1.0, (40, 3)), rng.normal(0.0, 0.01, (40, 3))
    whole = vectorized_backtest(w, r, cost_bps=4)
    parts = [vectorized_backtest(w[:, k], r[:, k], cost_bps=4) for k in range(3)]
    for field in ("gross_returns", "net_returns", "turnover", "costs"):
        total = np.sum([getattr(p, field) for p in parts], axis=0)
        np.testing.assert_allclose(getattr(whole, field), total, rtol=1e-12, atol=1e-16)


def test_scaling_positions_scales_every_output() -> None:
    rng = np.random.default_rng(6)
    w, r = rng.normal(0.0, 1.0, (40, 2)), rng.normal(0.0, 0.01, (40, 2))
    base = vectorized_backtest(w, r, cost_bps=10)
    doubled = vectorized_backtest(2.0 * w, r, cost_bps=10)
    for field in ("gross_returns", "net_returns", "turnover", "costs"):
        np.testing.assert_allclose(getattr(doubled, field), 2.0 * getattr(base, field))


def test_one_dimensional_input_equals_single_column() -> None:
    rng = np.random.default_rng(7)
    w, r = rng.normal(0.0, 1.0, 30), rng.normal(0.0, 0.01, 30)
    a = vectorized_backtest(w, r, cost_bps=3)
    b = vectorized_backtest(w[:, None], r[:, None], cost_bps=3)
    assert a.gross_returns.shape == (30,)
    for field in ("gross_returns", "net_returns", "turnover", "costs"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_pandas_inputs_equal_array_inputs_and_are_not_modified() -> None:
    rng = np.random.default_rng(8)
    w = pd.DataFrame(rng.normal(0.0, 1.0, (20, 2)), columns=["x", "y"])
    r = pd.DataFrame(rng.normal(0.0, 0.01, (20, 2)), columns=["x", "y"])
    w_before, r_before = w.copy(), r.copy()
    a = vectorized_backtest(w, r, cost_bps=2)
    b = vectorized_backtest(w.to_numpy(), r.to_numpy(), cost_bps=2)
    np.testing.assert_array_equal(a.net_returns, b.net_returns)
    pd.testing.assert_frame_equal(w, w_before)
    pd.testing.assert_frame_equal(r, r_before)
    s = vectorized_backtest(w["x"], r["x"], cost_bps=2)
    np.testing.assert_array_equal(
        s.net_returns, vectorized_backtest(w[["x"]], r[["x"]], 2).net_returns
    )


def test_integer_cost_and_numpy_scalar_cost_are_accepted() -> None:
    a = vectorized_backtest([1.0, 0.0], [0.0, 0.0], cost_bps=10)
    b = vectorized_backtest([1.0, 0.0], [0.0, 0.0], cost_bps=np.float64(10.0))
    np.testing.assert_array_equal(a.costs, b.costs)
    np.testing.assert_allclose(a.costs, [0.001, 0.001])


def test_result_is_frozen_and_exported() -> None:
    res = vectorized_backtest([1.0, 1.0], [0.01, 0.02])
    assert isinstance(res, BacktestResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.turnover = np.zeros(2)
    assert quantskeptic.vectorized_backtest is vectorized_backtest
    # The function does not shadow the `quantskeptic.backtest` sub-package (D18).
    assert inspect.ismodule(quantskeptic.backtest)


# ---------------------------------------------------------------- edge cases


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same shape"):
        vectorized_backtest(np.ones((10, 2)), np.ones((10, 3)))
    with pytest.raises(ValueError, match="same shape"):
        vectorized_backtest(np.ones(10), np.ones(11))
    with pytest.raises(ValueError, match="same shape"):
        vectorized_backtest(np.ones(10), np.ones((10, 2)))


def test_three_dimensional_input_raises() -> None:
    with pytest.raises(ValueError, match="1-D or 2-D"):
        vectorized_backtest(np.ones((4, 2, 2)), np.ones((4, 2, 2)))


@pytest.mark.parametrize("n_periods", [0, 1])
def test_fewer_than_two_periods_raises(n_periods: int) -> None:
    with pytest.raises(ValueError, match="at least 2 periods"):
        vectorized_backtest(np.ones(n_periods), np.ones(n_periods))


def test_no_asset_column_raises() -> None:
    with pytest.raises(ValueError, match="at least one asset"):
        vectorized_backtest(np.ones((5, 0)), np.ones((5, 0)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("which", ["positions", "asset_returns"])
def test_non_finite_values_raise(bad: float, which: str) -> None:
    w, r = np.ones(5), np.full(5, 0.01)
    if which == "positions":
        w[2] = bad
    else:
        r[2] = bad
    with pytest.raises(ValueError, match=f"{which} contain NaN or infinite"):
        vectorized_backtest(w, r)


@pytest.mark.parametrize("cost", [-1.0, np.nan, np.inf])
def test_invalid_cost_value_raises(cost: float) -> None:
    with pytest.raises(ValueError, match="finite and >= 0"):
        vectorized_backtest([1.0, 1.0], [0.0, 0.0], cost_bps=cost)


@pytest.mark.parametrize("cost", [True, "10", None])
def test_non_numeric_cost_raises(cost: object) -> None:
    with pytest.raises(ValueError, match="real number"):
        vectorized_backtest([1.0, 1.0], [0.0, 0.0], cost_bps=cost)


def test_misaligned_pandas_index_raises() -> None:
    idx = pd.date_range("2021-01-01", periods=5, freq="D")
    w = pd.Series(1.0, index=idx)
    r = pd.Series(0.01, index=idx + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="different index"):
        vectorized_backtest(w, r)


def test_misaligned_pandas_columns_raise() -> None:
    w = pd.DataFrame(np.ones((5, 2)), columns=["a", "b"])
    r = pd.DataFrame(np.ones((5, 2)), columns=["b", "a"])
    with pytest.raises(ValueError, match="different columns"):
        vectorized_backtest(w, r)


def test_pandas_and_array_mix_is_used_by_position() -> None:
    w = pd.Series([1.0, -1.0, 0.0], index=[10, 20, 30])
    res = vectorized_backtest(w, np.array([0.01, 0.02, 0.03]))
    np.testing.assert_allclose(res.gross_returns, [0.0, 0.02, -0.03])
