from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import integrate, stats

from quantskeptic._validation import as_returns_matrix, check_seed
from quantskeptic.data import (
    ar1_returns,
    gaussian_returns,
    noise_strategies,
    skewed_returns,
    student_t_returns,
)
from quantskeptic.data.synthetic import _skew_mixture_parameters


def test_gaussian_returns_moments() -> None:
    r = gaussian_returns(200_000, mean=0.001, vol=0.02, seed=0)
    # Standard errors: mean ~ 4.5e-5, std ~ 3.2e-5 -> tolerances are > 4 sigma.
    assert r.mean() == pytest.approx(0.001, abs=2e-4)
    assert r.std(ddof=1) == pytest.approx(0.02, rel=0.01)


def test_gaussian_returns_is_reproducible() -> None:
    np.testing.assert_array_equal(gaussian_returns(10, seed=1), gaussian_returns(10, seed=1))
    rng = np.random.default_rng(1)
    np.testing.assert_array_equal(gaussian_returns(10, seed=rng), gaussian_returns(10, seed=1))


@pytest.mark.parametrize(("n_obs", "vol"), [(0, 0.01), (10, -0.01)])
def test_gaussian_returns_rejects_invalid(n_obs: int, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        gaussian_returns(n_obs, vol=vol)


def test_noise_strategies_shape_and_independence() -> None:
    m = noise_strategies(5_000, 4, vol=0.01, seed=2)
    assert m.shape == (5_000, 4)
    corr = np.corrcoef(m, rowvar=False)
    off_diagonal = corr[~np.eye(4, dtype=bool)]
    assert np.all(np.abs(off_diagonal) < 0.06)  # ~4 sigma for n = 5000


@pytest.mark.parametrize(
    ("n_obs", "n_strategies", "vol"), [(0, 3, 0.01), (10, 0, 0.01), (10, 3, -1.0)]
)
def test_noise_strategies_rejects_invalid(n_obs: int, n_strategies: int, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        noise_strategies(n_obs, n_strategies, vol=vol)


# ---------------------------------------------------------------- validation helpers


def test_as_returns_matrix_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="2-D"):
        as_returns_matrix(np.zeros(5))
    with pytest.raises(ValueError, match="rows"):
        as_returns_matrix(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="columns"):
        as_returns_matrix(np.zeros((5, 1)), min_cols=2)
    with pytest.raises(ValueError, match="NaN"):
        as_returns_matrix(np.array([[0.0, np.nan], [0.0, 0.0]]))


def test_check_seed_rejects_invalid_type() -> None:
    with pytest.raises(ValueError, match="seed"):
        check_seed("42")  # type: ignore[arg-type]


# ---------------------------------------------------------------- student_t_returns


def test_student_t_returns_moments_match_closed_form() -> None:
    r = student_t_returns(500_000, df=10, mean=0.001, vol=0.02, seed=0)
    assert r.mean() == pytest.approx(0.001, abs=1.5e-4)  # SE of the mean ~ 2.8e-5
    assert r.std(ddof=1) == pytest.approx(0.02, rel=0.01)
    # Independent reference: scipy's excess kurtosis of t(10) is 6 / (10 - 4) = 1. The
    # sample excess kurtosis at n = 500k has a Monte Carlo std of ~0.04 (30 seeds), so
    # 0.2 is a ~5 sigma tolerance.
    expected_excess = float(stats.t.stats(10, moments="k"))
    assert expected_excess == pytest.approx(1.0)
    assert stats.kurtosis(r) == pytest.approx(expected_excess, abs=0.2)
    assert stats.skew(r) == pytest.approx(0.0, abs=0.05)


def test_student_t_returns_is_reproducible_and_scales() -> None:
    a = student_t_returns(50, df=5, seed=3)
    np.testing.assert_array_equal(a, student_t_returns(50, df=5, seed=3))
    b = student_t_returns(50, df=5, mean=0.5, vol=0.03, seed=3)
    np.testing.assert_allclose(b, 0.5 + 3.0 * a, rtol=1e-12)
    np.testing.assert_array_equal(student_t_returns(4, df=3, mean=0.2, vol=0.0, seed=1), 0.2)


@pytest.mark.parametrize(
    ("n_obs", "df", "vol"), [(0, 5.0, 0.01), (10, 2.0, 0.01), (10, 1.5, 0.01), (10, 5.0, -1.0)]
)
def test_student_t_returns_rejects_invalid(n_obs: int, df: float, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        student_t_returns(n_obs, df=df, vol=vol)


# ---------------------------------------------------------------- ar1_returns


def _autocorr(r: np.ndarray, lag: int) -> float:
    return float(np.corrcoef(r[:-lag], r[lag:])[0, 1])


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.3, 0.9])
def test_ar1_returns_moments_and_autocorrelations(rho: float) -> None:
    r = ar1_returns(400_000, rho=rho, mean=0.001, vol=0.02, seed=1)
    # Var of the sample mean of an AR(1) is vol^2 / n * (1 + rho) / (1 - rho): <= 1.4e-4
    # at rho = 0.9, so 7e-4 is a 5 sigma bound for every case.
    assert r.mean() == pytest.approx(0.001, abs=7e-4)
    assert r.std(ddof=1) == pytest.approx(0.02, rel=0.02)
    # SE of a sample autocorrelation ~ 1 / sqrt(n) ~ 1.6e-3 (larger for rho = 0.9).
    assert _autocorr(r, 1) == pytest.approx(rho, abs=0.01)
    assert _autocorr(r, 2) == pytest.approx(rho**2, abs=0.015)


def test_ar1_returns_matches_recursion() -> None:
    # Independent check of the lfilter implementation against the explicit recursion
    # on the same standard normal draws.
    rho, mean, vol = 0.4, 0.002, 0.03
    z = np.random.default_rng(7).standard_normal(200)
    x = np.empty(200)
    x[0] = z[0]
    for t in range(1, 200):
        x[t] = rho * x[t - 1] + np.sqrt(1.0 - rho**2) * z[t]
    np.testing.assert_allclose(
        ar1_returns(200, rho=rho, mean=mean, vol=vol, seed=7), mean + vol * x, rtol=1e-12
    )


def test_ar1_returns_starts_in_the_stationary_distribution() -> None:
    # Across many short paths, the first and second observations already have the
    # unconditional std and lag-1 correlation (no burn-in transient).
    rng = np.random.default_rng(5)
    paths = np.array([ar1_returns(2, rho=0.8, vol=0.01, seed=rng) for _ in range(20_000)])
    assert paths[:, 0].std() == pytest.approx(0.01, rel=0.03)  # SE ~0.5 %
    assert paths[:, 1].std() == pytest.approx(0.01, rel=0.03)
    assert np.corrcoef(paths[:, 0], paths[:, 1])[0, 1] == pytest.approx(0.8, abs=0.02)


def test_ar1_returns_single_observation_and_reproducibility() -> None:
    assert ar1_returns(1, rho=0.5, seed=0).shape == (1,)
    np.testing.assert_array_equal(ar1_returns(30, 0.2, seed=2), ar1_returns(30, 0.2, seed=2))


@pytest.mark.parametrize(
    ("n_obs", "rho", "vol"),
    [(0, 0.1, 0.01), (10, 1.0, 0.01), (10, -1.0, 0.01), (10, float("nan"), 0.01), (10, 0.1, -1)],
)
def test_ar1_returns_rejects_invalid(n_obs: int, rho: float, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        ar1_returns(n_obs, rho=rho, vol=vol)


# ---------------------------------------------------------------- skewed_returns


# Attainable |skew| bound: (1 - 2p) / sqrt(p (1 - p)) = 6.9, 4.13, 1.5 for p = 0.02, 0.05, 0.2.
SKEW_CASES = [
    (skew, p)
    for p in (0.02, 0.05, 0.2)
    for skew in (-3.5, -2.0, -0.5, 0.7, 3.0)
    if abs(skew) < (1 - 2 * p) / np.sqrt(p * (1 - p))
]


@pytest.mark.parametrize(("skew", "jump_prob"), SKEW_CASES)
def test_skew_mixture_parameters_by_numerical_integration(skew: float, jump_prob: float) -> None:
    # Independent check of the closed-form algebra: integrate the mixture density
    # numerically and recover mean, vol and skewness.
    mean, vol = 0.001, 0.02
    base, jump, s = _skew_mixture_parameters(skew, mean, vol, jump_prob)

    def pdf(x: float) -> float:
        return float(
            jump_prob * stats.norm.pdf(x, base + jump, s)
            + (1 - jump_prob) * stats.norm.pdf(x, base, s)
        )

    def moment(k: int, c: float = 0.0) -> float:
        value, _ = integrate.quad(
            lambda x: (x - c) ** k * pdf(x), -1.0, 1.0, points=[base, base + jump], limit=200
        )
        return float(value)

    m = moment(1)
    var = moment(2, m)
    assert m == pytest.approx(mean, rel=1e-8)
    assert np.sqrt(var) == pytest.approx(vol, rel=1e-8)
    assert moment(3, m) / var**1.5 == pytest.approx(skew, rel=1e-6)


@pytest.mark.parametrize("skew", [-2.0, -0.5, 1.0])
def test_skewed_returns_sample_moments(skew: float) -> None:
    r = skewed_returns(1_000_000, skew=skew, mean=0.001, vol=0.02, seed=4)
    assert r.mean() == pytest.approx(0.001, abs=1e-4)  # SE ~ 2e-5
    assert r.std(ddof=1) == pytest.approx(0.02, rel=0.01)
    # Sample skewness SE ~ sqrt(6/n) ~ 2.5e-3 for a Gaussian, a few times more with the
    # fat jump tail at |skew| = 2; 0.05 leaves a wide margin.
    assert stats.skew(r) == pytest.approx(skew, abs=0.05)


def test_skewed_returns_zero_skew_is_gaussian() -> None:
    base, jump, s = _skew_mixture_parameters(0.0, 0.001, 0.02, 0.05)
    assert (base, jump, s) == (pytest.approx(0.001), 0.0, pytest.approx(0.02))
    r = skewed_returns(200_000, skew=0.0, mean=0.001, vol=0.02, seed=8)
    assert stats.kurtosis(r) == pytest.approx(0.0, abs=0.05)  # SE ~ sqrt(24/n) ~ 0.011


def test_skewed_returns_reproducible_and_constant_when_vol_zero() -> None:
    np.testing.assert_array_equal(
        skewed_returns(20, -1.0, seed=1), skewed_returns(20, -1.0, seed=1)
    )
    np.testing.assert_array_equal(skewed_returns(5, -1.0, mean=0.3, vol=0.0, seed=1), 0.3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_obs": 0, "skew": 0.5}, "n_obs"),
        ({"n_obs": 10, "skew": 0.5, "vol": -0.1}, "vol"),
        ({"n_obs": 10, "skew": 0.5, "jump_prob": 0.0}, "jump_prob"),
        ({"n_obs": 10, "skew": 0.5, "jump_prob": 0.5}, "jump_prob"),
        ({"n_obs": 10, "skew": 4.2}, "skew"),
        ({"n_obs": 10, "skew": float("nan")}, "skew"),
        ({"n_obs": 2.5, "skew": 0.5}, "n_obs"),
    ],
)
def test_skewed_returns_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        skewed_returns(**kwargs)
