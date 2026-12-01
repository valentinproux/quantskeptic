from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from scipy import integrate, stats

import quantskeptic
from quantskeptic import expected_max_sharpe
from quantskeptic.data import noise_strategies


def _exact_expected_max_of_normals(n: int) -> float:
    """E[max of n IID N(0, 1)] = integral of x * n * phi(x) * Phi(x)^(n - 1)."""
    value, _ = integrate.quad(
        lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1), -12.0, 12.0, limit=400
    )
    return float(value)


# ---------------------------------------------------------------- exact references


def test_exact_reference_matches_known_closed_forms() -> None:
    # Guards the reference integral: E[max of 2] = 1 / sqrt(pi), E[max of 3] = 3 / (2 sqrt(pi)).
    assert _exact_expected_max_of_normals(2) == pytest.approx(1.0 / math.sqrt(math.pi), rel=1e-10)
    assert _exact_expected_max_of_normals(3) == pytest.approx(1.5 / math.sqrt(math.pi), rel=1e-10)


# Measured relative error of the Bailey & López de Prado approximation vs the exact value:
# +2.33 % (N = 10), +0.92 % (N = 100), +0.42 % (N = 1000). The backlog's 2 % target cannot
# hold at N = 10 (DECISIONS.md D7); tolerances below are the measured error plus ~0.3 %.
@pytest.mark.parametrize(("n", "rel_tol"), [(10, 0.026), (100, 0.012), (1000, 0.007)])
def test_expected_max_sharpe_vs_exact_expected_maximum(n: int, rel_tol: float) -> None:
    approx = expected_max_sharpe(n, 1.0)
    exact = _exact_expected_max_of_normals(n)
    assert approx == pytest.approx(exact, rel=rel_tol)
    assert approx > exact  # the approximation overestimates for N >= 3


def test_expected_max_sharpe_hand_computed_value() -> None:
    # N = 100 with the standard library's quantile (independent of scipy):
    # Phi^-1(0.99) = 2.326348, Phi^-1(1 - 1/(100 e)) = 2.680210,
    # (1 - 0.5772157) * 2.326348 + 0.5772157 * 2.680210 = 2.530603.
    q = NormalDist().inv_cdf
    gamma = 0.5772156649015329
    reference = (1 - gamma) * q(0.99) + gamma * q(1 - 1 / (100 * math.e))
    assert reference == pytest.approx(2.530603, abs=1e-6)
    assert expected_max_sharpe(100, 1.0) == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_expected_max_sharpe_monte_carlo(n: int) -> None:
    # Max of N standard normals over 4 000 replications: MC standard error of the mean
    # is < 0.5 % of the value for these N; tolerances add that (x3) to the known
    # approximation error above.
    rng = np.random.default_rng(12345)
    maxima = rng.standard_normal((4_000, n)).max(axis=1)
    rel_tol = {10: 0.04, 100: 0.025, 1000: 0.015}[n]
    assert expected_max_sharpe(n, 1.0) == pytest.approx(maxima.mean(), rel=rel_tol)


def test_expected_max_sharpe_on_sharpe_ratios_of_noise_strategies() -> None:
    # End-to-end use: best Sharpe ratio among 50 no-skill strategies, with V estimated as
    # the variance of the trial Sharpe ratios. 300 replications; SE of the mean max ~1 %.
    rng = np.random.default_rng(7)
    best, variances = [], []
    for _ in range(300):
        m = noise_strategies(250, 50, seed=rng)
        srs = m.mean(axis=0) / m.std(axis=0, ddof=1)
        best.append(srs.max())
        variances.append(srs.var(ddof=1))
    predicted = expected_max_sharpe(50, float(np.mean(variances)))
    assert predicted == pytest.approx(float(np.mean(best)), rel=0.05)


# ---------------------------------------------------------------- properties


def test_expected_max_sharpe_scales_with_sqrt_variance() -> None:
    assert expected_max_sharpe(100, 0.04) == pytest.approx(0.2 * expected_max_sharpe(100, 1.0))
    assert expected_max_sharpe(100, 0.0) == 0.0


def test_expected_max_sharpe_increases_with_n_trials() -> None:
    values = [expected_max_sharpe(n, 1.0) for n in [1, 2, 3, 5, 10, 100, 1000, 10**6]]
    assert all(b > a for a, b in itertools.pairwise(values))


def test_expected_max_sharpe_single_trial_is_zero() -> None:
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(np.int64(1), 0.5) == 0.0


def test_expected_max_sharpe_accepts_numpy_integers_and_is_exported() -> None:
    assert expected_max_sharpe(np.int64(10), 1.0) == expected_max_sharpe(10, 1.0)
    assert "expected_max_sharpe" in quantskeptic.__all__
    assert "expected_max_sharpe" in quantskeptic.stats.__all__


@pytest.mark.parametrize("n_trials", [0, -3, 2.5, 10.0, True, "10", None])
def test_expected_max_sharpe_rejects_invalid_n_trials(n_trials: Any) -> None:
    with pytest.raises(ValueError, match="n_trials"):
        expected_max_sharpe(n_trials, 1.0)


@pytest.mark.parametrize("variance", [-0.01, float("nan"), float("inf")])
def test_expected_max_sharpe_rejects_invalid_variance(variance: float) -> None:
    with pytest.raises(ValueError, match="sr_variance"):
        expected_max_sharpe(10, variance)
