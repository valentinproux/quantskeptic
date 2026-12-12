"""Tests of the Politis & White (2004) automatic block length (P5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import quantskeptic
from quantskeptic import optimal_block_length, stationary_bootstrap
from quantskeptic.data import ar1_returns, gaussian_returns


def _ma1(n_obs: int, theta: float, seed: int) -> npt.NDArray[np.float64]:
    e = np.random.default_rng(seed).standard_normal(n_obs + 1)
    return e[1:] + theta * e[:-1]


def _reference(x: npt.NDArray[np.float64]) -> float:
    """Direct transcription of Politis & White (2004) / PPW (2009), two-sided sums."""
    n = len(x)
    e = x - x.mean()

    def acov(k: int) -> float:
        k = abs(k)
        return float(sum(e[t] * e[t + k] for t in range(n - k)) / n)

    def window(t: float) -> float:
        if abs(t) <= 0.5:
            return 1.0
        return 2.0 * (1.0 - abs(t)) if abs(t) <= 1.0 else 0.0

    k_n = max(5, math.ceil(math.sqrt(math.log10(n))))
    m_max = min(math.ceil(math.sqrt(n)) + k_n, n - 1)
    threshold = 2.0 * math.sqrt(math.log10(n) / n)
    rho = [acov(k) / acov(0) for k in range(m_max + 1)]
    big_m = m_max
    for m in range(1, m_max - k_n + 1):
        if all(abs(rho[m + j]) < threshold for j in range(1, k_n + 1)):
            big_m = min(2 * m, m_max)
            break
    g0 = sum(window(k / big_m) * acov(k) for k in range(-big_m, big_m + 1))
    big_g = sum(window(k / big_m) * abs(k) * acov(k) for k in range(-big_m, big_m + 1))
    d_sb = 2.0 * g0**2
    b = (2.0 * big_g**2 / d_sb) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    return min(max(b, 1.0), b_max)


# ---------------------------------------------------------------- closed forms


@pytest.mark.parametrize("theta", [0.5, 0.9])
def test_ma1_converges_to_population_block_length(theta: float) -> None:
    # MA(1) x_t = e_t + theta e_{t-1}: R(0) = 1 + theta^2, R(1) = theta, R(k > 1) = 0, so
    # g(0) = (1 + theta)^2, G = 2 theta and b_opt = (2 theta / (1 + theta)^2)^(2/3) T^(1/3).
    # The flat-top window is exactly 1 at lag 1, so the estimate is nearly unbiased: the
    # mean over 10 series is within 0.2 % (SE 0.04 %); tolerance 1 %.
    n_obs = 200_000
    population = (2 * theta / (1 + theta) ** 2) ** (2 / 3) * n_obs ** (1 / 3)
    estimates = [optimal_block_length(_ma1(n_obs, theta, seed)) for seed in range(10)]
    assert float(np.mean(estimates)) == pytest.approx(population, rel=0.01)


@pytest.mark.parametrize("phi", [0.5, 0.8])
def test_ar1_converges_to_population_block_length(phi: float) -> None:
    # Gaussian AR(1): R(k) = s^2 phi^k, g(0) = s^2 (1 + phi) / (1 - phi),
    # G = 2 s^2 phi / (1 - phi)^2, so b_opt = (2 phi / (1 - phi^2))^(2/3) T^(1/3).
    # Truncating the sums at M biases the estimate down slightly; measured mean over 10
    # series: -1.8 % (phi 0.5, SE 0.7 %) and -1.8 % (phi 0.8, SE 1.4 %); tolerance 5 %.
    n_obs = 200_000
    population = (2 * phi / (1 - phi**2)) ** (2 / 3) * n_obs ** (1 / 3)
    estimates = [optimal_block_length(ar1_returns(n_obs, rho=phi, seed=100 + s)) for s in range(10)]
    assert float(np.mean(estimates)) == pytest.approx(population, rel=0.05)


def test_iid_returns_give_short_blocks() -> None:
    # Population value 0 (G = 0), floored at 1: the IID bootstrap.
    estimates = [optimal_block_length(gaussian_returns(2000, seed=s)) for s in range(20)]
    assert min(estimates) == 1.0
    assert float(np.median(estimates)) < 2.0


def test_matches_direct_transcription_of_the_paper() -> None:
    for x in (
        ar1_returns(400, rho=0.6, seed=1),
        _ma1(300, -0.4, 2),
        gaussian_returns(250, seed=3),
        ar1_returns(60, rho=0.98, seed=4),
    ):
        assert optimal_block_length(x) == pytest.approx(_reference(x), rel=1e-10)


# ---------------------------------------------------------------- properties


def test_capped_at_b_max_for_over_differenced_noise() -> None:
    # x_t = e_t - e_{t-1} (MA(1), theta = -1) has long-run variance g(0) = 0: the formula
    # diverges and the estimate is capped at b_max = ceil(min(3 sqrt(T), T / 3)) = 95.
    n_obs = 1000
    assert optimal_block_length(_ma1(n_obs, -1.0, 0)) == 95.0
    assert math.ceil(min(3 * math.sqrt(n_obs), n_obs / 3)) == 95


def test_within_bounds_on_anti_persistent_data() -> None:
    # Alternating signs: g(0) is close to 0 and negative autocovariances dominate.
    n_obs = 400
    x = np.where(np.arange(n_obs) % 2 == 0, 1.0, -1.0)
    x = x + 0.01 * np.random.default_rng(0).standard_normal(n_obs)
    b = optimal_block_length(x)
    assert 1.0 <= b <= math.ceil(min(3 * math.sqrt(n_obs), n_obs / 3))


def test_invariant_to_scale_and_shift() -> None:
    x = ar1_returns(3000, rho=0.4, seed=3)
    reference = optimal_block_length(x)
    assert optimal_block_length(x * 1e-200) == pytest.approx(reference, rel=1e-12)
    assert optimal_block_length(x * 1e150) == pytest.approx(reference, rel=1e-12)
    assert optimal_block_length(-x + 0.5) == pytest.approx(reference, rel=1e-9)


def test_values_near_the_float64_limit() -> None:
    # The mean of these values overflows float64 unless the series is rescaled first.
    x = ar1_returns(500, rho=0.5, seed=5)
    big = x / np.max(np.abs(x)) * 1.5e308
    assert optimal_block_length(big) == pytest.approx(optimal_block_length(x), rel=1e-9)
    with pytest.raises(ValueError, match="constant"):
        optimal_block_length([1.7e308] * 4)


def test_increases_with_persistence() -> None:
    values = [optimal_block_length(ar1_returns(20_000, rho=phi, seed=7)) for phi in (0.1, 0.5, 0.9)]
    assert values[0] < values[1] < values[2]


def test_usable_as_mean_block_length_and_exported() -> None:
    x = ar1_returns(500, rho=0.5, seed=0)
    idx = stationary_bootstrap(len(x), optimal_block_length(x), n_bootstrap=2, seed=0)
    assert idx.shape == (2, 500)
    assert "optimal_block_length" in quantskeptic.__all__
    assert "optimal_block_length" in quantskeptic.stats.__all__


def test_accepts_pandas_and_lists() -> None:
    pd = pytest.importorskip("pandas")
    x = ar1_returns(300, rho=0.5, seed=2)
    assert optimal_block_length(pd.Series(x)) == optimal_block_length(list(x))


# ---------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    "returns",
    [
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.01, 0.02],
        [0.01, np.nan, 0.02, 0.0],
        [0.01, np.inf, 0.02, 0.0],
        np.zeros((5, 2)),
        [],
    ],
)
def test_rejects_invalid_returns(returns: Any) -> None:
    with pytest.raises(ValueError, match=r"\S"):
        optimal_block_length(returns)
