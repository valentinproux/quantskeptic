"""Minimal vectorized backtester: positions -> gross and net returns, turnover, costs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

from quantskeptic._validation import as_float_array

__all__ = ["BacktestResult", "vectorized_backtest"]

#: Positions or asset returns: 1-D (one asset) or 2-D ``(n_periods, n_assets)``.
PanelLike: TypeAlias = "npt.ArrayLike | pd.Series[float] | pd.DataFrame"

_BPS = 1e-4


@dataclass(frozen=True)
class BacktestResult:
    """Result of :func:`vectorized_backtest`. All arrays have shape ``(n_periods,)``.

    Attributes
    ----------
    gross_returns : numpy.ndarray
        Portfolio return before costs, ``sum_k w[t-1, k] * r[t, k]``; 0 in the first period
        (no position is held yet).
    net_returns : numpy.ndarray
        ``gross_returns - costs``.
    turnover : numpy.ndarray
        Traded fraction of capital, ``sum_k |w[t, k] - w[t-1, k]|`` with ``w[-1] = 0``: the
        first period counts the initial position, there is no final liquidation.
    costs : numpy.ndarray
        Transaction costs, ``cost_bps * 1e-4 * turnover``, charged in the period of the trade.

    """

    gross_returns: npt.NDArray[np.float64]
    net_returns: npt.NDArray[np.float64]
    turnover: npt.NDArray[np.float64]
    costs: npt.NDArray[np.float64]


def vectorized_backtest(
    positions: PanelLike, asset_returns: PanelLike, cost_bps: float = 0.0
) -> BacktestResult:
    """Backtest target positions with a one-period lag and proportional transaction costs.

    ``positions[t]`` is the target weight (fraction of capital, negative for short, any
    leverage) of each asset decided at the **end** of period ``t``, using information up to
    and including ``t``. It is traded at the end of period ``t`` and earns the returns of
    period ``t + 1``:

    ``gross[t] = sum_k positions[t - 1, k] * asset_returns[t, k]``

    so the return of period ``t`` never depends on a position decided with that period's
    information (no look-ahead). The weights are rebalanced to target every period: drift of
    the weights between periods is ignored and turnover only counts changes of the targets,
    ``turnover[t] = sum_k |positions[t, k] - positions[t - 1, k]|`` with a flat book before
    the first period. Costs are ``cost_bps`` basis points of the traded capital, charged in
    the period of the trade: ``net[t] = gross[t] - cost_bps * 1e-4 * turnover[t]``.

    Parameters
    ----------
    positions : array-like of shape (n_periods,) or (n_periods, n_assets)
        Target weights decided at the end of each period. Same shape as ``asset_returns``.
    asset_returns : array-like of shape (n_periods,) or (n_periods, n_assets)
        Simple per-period returns of each asset over each period.
    cost_bps : float, default 0.0
        Proportional cost per unit of turnover, in basis points (10 means 0.1 % of the
        traded notional). Finite and ``>= 0``.

    Returns
    -------
    BacktestResult
        Gross and net portfolio returns, turnover and costs per period.

    Raises
    ------
    ValueError
        If the inputs have different shapes, are not 1-D or 2-D, have fewer than 2 periods
        or no asset, contain NaN or infinite values, are pandas objects with different
        indexes (or columns), ``cost_bps`` is negative or not finite, or the P&L, turnover
        or costs overflow float64.

    Notes
    -----
    pandas inputs are used by position, after checking that their index (and columns) are
    equal; the outputs are NumPy arrays aligned with the input rows.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley.
    Chapter 11, "The Dangers of Backtesting" (look-ahead bias, transaction costs).

    Examples
    --------
    Long one asset, then short it, then flat, with 10 bp costs:

    >>> res = vectorized_backtest([1.0, 1.0, -1.0, 0.0], [0.01, 0.02, -0.03, 0.04], cost_bps=10)
    >>> res.gross_returns.tolist()
    [0.0, 0.02, -0.03, -0.04]
    >>> res.turnover.tolist()
    [1.0, 0.0, 2.0, 1.0]
    >>> res.net_returns.round(6).tolist()
    [-0.001, 0.02, -0.032, -0.041]

    """
    _check_same_labels(positions, asset_returns)
    weights = _as_panel(positions, "positions")
    returns = _as_panel(asset_returns, "asset_returns")
    if weights.shape != returns.shape:
        raise ValueError(
            f"positions and asset_returns must have the same shape, got {weights.shape} "
            f"and {returns.shape}."
        )
    cost = _check_cost(cost_bps)

    # Flat book before the first period: w[-1] = 0.
    previous = np.vstack([np.zeros((1, weights.shape[1])), weights[:-1]])
    # One-period lag: the return of period t is earned by the position decided at t - 1.
    with np.errstate(over="ignore", invalid="ignore"):  # overflow is checked just below
        gross = (previous * returns).sum(axis=1)
        turnover = np.abs(weights - previous).sum(axis=1)
        costs = cost * _BPS * turnover
        net = gross - costs
    # Finite inputs near the float64 limit can overflow in the products or sums (D25):
    # refuse them rather than return inf / NaN P&L.
    if not all(np.all(np.isfinite(a)) for a in (gross, turnover, costs, net)):
        raise ValueError(
            "the backtest P&L, turnover or costs overflow float64; positions or "
            "asset_returns are far too large."
        )
    return BacktestResult(
        gross_returns=gross,
        net_returns=net,
        turnover=turnover,
        costs=costs,
    )


def _as_panel(values: PanelLike, name: str) -> npt.NDArray[np.float64]:
    """Convert to a validated float64 ``(n_periods, n_assets)`` array (1-D: one column)."""
    arr = as_float_array(values, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got an array with shape {arr.shape}.")
    n_periods, n_assets = arr.shape
    if n_periods < 2:
        raise ValueError(f"{name} must have at least 2 periods, got {n_periods}.")
    if n_assets < 1:
        raise ValueError(f"{name} must have at least one asset column.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contain NaN or infinite values; clean them first.")
    return arr.copy()


def _check_same_labels(positions: object, asset_returns: object) -> None:
    """Refuse pandas inputs whose labels differ: they would be paired by position silently."""
    for attr in ("index", "columns"):
        a = getattr(positions, attr, None)
        b = getattr(asset_returns, attr, None)
        if isinstance(a, pd.Index) and isinstance(b, pd.Index) and not a.equals(b):
            raise ValueError(
                f"positions and asset_returns have different {attr}; align them first "
                "(e.g. with DataFrame.align or reindex)."
            )


def _check_cost(cost_bps: float) -> float:
    if isinstance(cost_bps, bool) or not isinstance(cost_bps, int | float | np.number):
        raise ValueError(f"cost_bps must be a real number, got {type(cost_bps).__name__}.")
    cost = float(cost_bps)
    if not math.isfinite(cost) or cost < 0.0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps}.")
    return cost
