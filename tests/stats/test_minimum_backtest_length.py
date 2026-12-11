"""Tests of the Minimum Backtest Length (P4; Bailey, Borwein, López de Prado & Zhu 2014)."""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from scipy import integrate, stats

import quantskeptic
from quantskeptic import expected_max_sharpe, minimum_backtest_length

_GAMMA = 0.5772156649015329


def _min_btl_reference(n: int, sharpe: float) -> float:
    """MinBTL written from the paper with the standard library's quantile (no scipy)."""
    q = NormalDist().inv_cdf
    z = (1 - _GAMMA) * q(1 - 1 / n) + _GAMMA * q(1 - 1 / (n * math.e))
    return (z / sharpe) ** 2


# ---------------------------------------------------------------- published values


def test_paper_example_45_configurations_need_5_years() -> None:
    # Bailey et al. (2014): with 5 years of daily data, no more than 45 independent
    # configurations should be tried before one shows an annualized SR of 1 by luck.
    assert minimum_backtest_length(45, 1.0) == pytest.approx(5.0, abs=0.01)
    assert minimum_backtest_length(46, 1.0) > 5.0


@pytest.mark.parametrize(("n", "sharpe"), [(2, 1.0), (10, 0.5), (45, 1.0), (1000, 2.0)])
def test_matches_formula_written_independently(n: int, sharpe: float) -> None:
    assert minimum_backtest_length(n, sharpe) == pytest.approx(
        _min_btl_reference(n, sharpe), rel=1e-9
    )


@pytest.mark.parametrize("n", [2, 3, 10, 45, 1000, 10**6, 2**60])
def test_below_the_papers_upper_bound(n: int) -> None:
    # MinBTL < 2 ln(N) / E[max_N]^2 (the paper's simple bound).
    for sharpe in (0.5, 1.0, 3.0):
        assert minimum_backtest_length(n, sharpe) < 2.0 * math.log(n) / sharpe**2


# ---------------------------------------------------------------- Monte Carlo


def test_monte_carlo_best_of_n_noise_strategies_reaches_the_target() -> None:
    # N = 45 no-skill strategies, IID normal weekly returns over MinBTL years
    # (T = round(52 * 4.998) = 260). The mean best annualized Sharpe ratio should be the
    # target, up to the known error of the expected-maximum approximation: the exact
    # E[max of 45 normals] is 1.25 % below the approximation (computed below), so the
    # Monte Carlo mean must match ``sharpe * exact / approx``. 2 000 replications:
    # standard error 0.0047, tolerance 0.015 (~3 SE).
    n, sharpe, periods = 45, 1.0, 52
    years = minimum_backtest_length(n, sharpe)
    n_obs = round(periods * years)
    rng = np.random.default_rng(2014)
    best = []
    for _ in range(4):
        r = rng.standard_normal((500, n_obs, n))
        srs = math.sqrt(periods) * r.mean(axis=1) / r.std(axis=1, ddof=1)
        best.append(srs.max(axis=1))
    mean_best = float(np.concatenate(best).mean())

    exact, _ = integrate.quad(
        lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1), -12.0, 12.0, limit=400
    )
    expected = sharpe * exact / expected_max_sharpe(n, 1.0)
    assert expected == pytest.approx(0.9875, abs=5e-4)
    assert mean_best == pytest.approx(expected, abs=0.015)


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("n", [2, 10, 45, 1000])
def test_inverse_of_expected_max_sharpe(n: int) -> None:
    # Over MinBTL years the annualized SR variance is 1 / MinBTL, and the expected best
    # Sharpe ratio is then exactly the target.
    years = minimum_backtest_length(n, 1.5)
    assert expected_max_sharpe(n, 1.0 / years) == pytest.approx(1.5, rel=1e-12)


def test_scales_with_inverse_square_of_sharpe_ratio() -> None:
    assert minimum_backtest_length(100, 2.0) == pytest.approx(
        minimum_backtest_length(100, 1.0) / 4.0, rel=1e-12
    )


def test_increases_with_n_trials() -> None:
    values = [minimum_backtest_length(n, 1.0) for n in [1, 2, 3, 10, 45, 1000, 10**9]]
    assert all(b > a for a, b in itertools.pairwise(values))


def test_single_trial_needs_no_minimum_length() -> None:
    assert minimum_backtest_length(1, 1.0) == 0.0
    assert minimum_backtest_length(np.int64(1), 0.3) == 0.0


def test_accepts_numpy_scalars_and_is_exported() -> None:
    assert minimum_backtest_length(np.int64(45), np.float32(1.0)) == minimum_backtest_length(
        45, 1.0
    )
    assert "minimum_backtest_length" in quantskeptic.__all__
    assert "minimum_backtest_length" in quantskeptic.stats.__all__


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize("n_trials", [0, -3, 2.5, 10.0, True, "10", None])
def test_rejects_invalid_n_trials(n_trials: Any) -> None:
    with pytest.raises(ValueError, match="n_trials"):
        minimum_backtest_length(n_trials, 1.0)


@pytest.mark.parametrize("sharpe", [0.0, -1.0, float("nan"), float("inf"), "1", None, True])
def test_rejects_invalid_sharpe_ratio(sharpe: Any) -> None:
    with pytest.raises(ValueError, match="sharpe_ratio"):
        minimum_backtest_length(10, sharpe)


def test_rejects_a_target_so_small_that_the_length_overflows() -> None:
    # (Z / SR)^2 overflows float64 for SR below ~1e-153; a finite tiny SR still works.
    assert math.isfinite(minimum_backtest_length(10, 1e-100))
    with pytest.raises(ValueError, match="overflows"):
        minimum_backtest_length(10, 1e-300)
