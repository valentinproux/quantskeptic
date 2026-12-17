from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from quantskeptic._validation import as_returns_matrix, check_seed
from quantskeptic.data import (
    ar1_returns,
    correlated_strategies,
    garch_returns,
    gaussian_returns,
    noise_strategies,
    random_signal_strategies,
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


@pytest.mark.parametrize(
    ("n_observations", "vol"),
    [(0, 0.01), (10, -0.01), (10, float("nan")), (2.5, 0.01), (True, 0.01)],
)
def test_gaussian_returns_rejects_invalid(n_observations: int, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        gaussian_returns(n_observations, vol=vol)


def test_noise_strategies_shape_and_independence() -> None:
    m = noise_strategies(5_000, 4, vol=0.01, seed=2)
    assert m.shape == (5_000, 4)
    corr = np.corrcoef(m, rowvar=False)
    off_diagonal = corr[~np.eye(4, dtype=bool)]
    assert np.all(np.abs(off_diagonal) < 0.06)  # ~4 sigma for n = 5000


@pytest.mark.parametrize(
    ("n_observations", "n_strategies", "vol"),
    [
        (0, 3, 0.01),
        (10, 0, 0.01),
        (10, 3, -1.0),
        (10, 3, float("nan")),
        (10, 2.0, 0.01),
        (10.0, 3, 0.01),
    ],
)
def test_noise_strategies_rejects_invalid(
    n_observations: int, n_strategies: int, vol: float
) -> None:
    with pytest.raises(ValueError, match="must be"):
        noise_strategies(n_observations, n_strategies, vol=vol)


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


@pytest.mark.parametrize("seed", [True, False, np.bool_(True)])
def test_check_seed_rejects_bools(seed: bool) -> None:
    # bool is an int subclass: without the check, seed=True silently meant seed=1.
    with pytest.raises(ValueError, match="seed"):
        check_seed(seed)
    with pytest.raises(ValueError, match="seed"):
        gaussian_returns(10, seed=seed)


def test_check_seed_accepts_numpy_integers_like_ints() -> None:
    a = check_seed(np.int64(7)).normal(size=3)
    b = check_seed(7).normal(size=3)
    np.testing.assert_array_equal(a, b)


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
    ("n_observations", "df", "vol"),
    [(0, 5.0, 0.01), (10, 2.0, 0.01), (10, 1.5, 0.01), (10, 5.0, -1.0)],
)
def test_student_t_returns_rejects_invalid(n_observations: int, df: float, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        student_t_returns(n_observations, df=df, vol=vol)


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
    ("n_observations", "rho", "vol"),
    [(0, 0.1, 0.01), (10, 1.0, 0.01), (10, -1.0, 0.01), (10, float("nan"), 0.01), (10, 0.1, -1)],
)
def test_ar1_returns_rejects_invalid(n_observations: int, rho: float, vol: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        ar1_returns(n_observations, rho=rho, vol=vol)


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
        ({"n_observations": 0, "skew": 0.5}, "n_observations"),
        ({"n_observations": 10, "skew": 0.5, "vol": -0.1}, "vol"),
        ({"n_observations": 10, "skew": 0.5, "jump_prob": 0.0}, "jump_prob"),
        ({"n_observations": 10, "skew": 0.5, "jump_prob": 0.5}, "jump_prob"),
        ({"n_observations": 10, "skew": 4.2}, "skew"),
        ({"n_observations": 10, "skew": float("nan")}, "skew"),
        ({"n_observations": 2.5, "skew": 0.5}, "n_observations"),
    ],
)
def test_skewed_returns_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        skewed_returns(**kwargs)


# ------------------------------------------------------- random_signal_strategies


def test_random_signal_strategies_hand_computed_crossover() -> None:
    # Only the pair (fast, slow) = (2, 3). Prices 1.1, 0.99, 1.188, 1.188, 1.1286, 1.24146.
    # MA2 - MA3 at t = 2..5: 1.089 - 1.09267 < 0, 1.188 - 1.122 > 0, 1.1583 - 1.1682 < 0,
    # 1.18503 - 1.18602 < 0 -> positions (0, 0, -1, 1, -1, -1).
    # Net (lagged): t4 = +1 * -0.05, t5 = -1 * 0.1; turnover (0, 0, 1, 2, 2, 0).
    r = [0.1, -0.1, 0.2, 0.0, -0.05, 0.1]
    out = random_signal_strategies(r, 1, min_window=2, max_window=3, seed=0)
    np.testing.assert_allclose(out[:, 0], [0.0, 0.0, 0.0, 0.0, -0.05, -0.1], atol=1e-15)
    costly = random_signal_strategies(r, 1, min_window=2, max_window=3, cost_bps=10, seed=0)
    np.testing.assert_allclose(costly[:, 0], [0.0, 0.0, -0.001, -0.002, -0.052, -0.1], atol=1e-15)


def test_random_signal_strategies_constant_uptrend_closed_form() -> None:
    # Constant +1 % returns: prices rise geometrically, so the fast MA is above the slow MA
    # as soon as both exist (t = slow - 1) and every rule is long from then on: the strategy
    # earns exactly 1 % from t = slow onwards and 0 before.
    out = random_signal_strategies(np.full(60, 0.01), 40, min_window=2, max_window=30, seed=1)
    leading = []
    for col in out.T:
        start = int(np.flatnonzero(col)[0])
        np.testing.assert_array_equal(col[:start], 0.0)
        np.testing.assert_allclose(col[start:], 0.01, rtol=1e-15)
        leading.append(start)
    assert min(leading) >= 3  # slow >= min_window + 1 = 3
    assert max(leading) <= 30


def test_random_signal_strategies_cover_every_pair_and_match_pandas_rolling() -> None:
    # Independent reference: pandas rolling means of the price, one column per window pair.
    # With n_strategies = all 10 pairs of windows 2..6, the output columns must be exactly
    # the 10 reference strategies (in the random draw order).
    r = gaussian_returns(300, mean=0.0, vol=0.02, seed=7)
    out = random_signal_strategies(r, 10, min_window=2, max_window=6, seed=3)
    price = pd.Series(np.cumprod(1.0 + r))
    references = []
    for fast, slow in itertools.combinations(range(2, 7), 2):
        signal = np.sign(price.rolling(fast).mean() - price.rolling(slow).mean()).fillna(0.0)
        references.append((signal.shift(1).fillna(0.0) * r).to_numpy())
    matched = []
    for col in out.T:
        hits = [k for k, ref in enumerate(references) if np.allclose(col, ref, rtol=0, atol=1e-15)]
        assert len(hits) == 1
        matched.append(hits[0])
    assert sorted(matched) == list(range(10))


def test_random_signal_strategies_no_look_ahead() -> None:
    r = gaussian_returns(200, vol=0.01, seed=8)
    base = random_signal_strategies(r, 30, min_window=2, max_window=40, seed=4)
    rng = np.random.default_rng(9)
    for t in (0, 39, 120, 198):
        future = r.copy()
        future[t + 1 :] = rng.normal(0.0, 0.03, 200 - t - 1)
        res = random_signal_strategies(future, 30, min_window=2, max_window=40, seed=4)
        np.testing.assert_array_equal(res[: t + 1], base[: t + 1])


def test_random_signal_strategies_are_no_skill_on_a_random_walk() -> None:
    # Zero-mean IID market: the position at t - 1 is independent of r[t], so every rule has
    # expected return 0. Average return over the 50 columns on 40 independent markets; the
    # 40 averages are IID, so their t-statistic is ~N(0, 1): |t| < 4 fails with p < 1e-4.
    averages = [
        random_signal_strategies(gaussian_returns(400, vol=0.01, seed=s), 50, seed=s).mean()
        for s in range(40)
    ]
    t_stat = np.mean(averages) / (np.std(averages, ddof=1) / np.sqrt(40))
    assert abs(t_stat) < 4.0


def test_random_signal_strategies_are_reproducible() -> None:
    r = gaussian_returns(250, vol=0.01, seed=10)
    a = random_signal_strategies(r, 100, seed=11)
    b = random_signal_strategies(r, 100, seed=11)
    c = random_signal_strategies(r, 100, seed=12)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == (250, 100)
    # Columns are distinct configurations (draw without replacement, checked exhaustively in
    # the pandas test), but neighbouring windows can trade identically on a short sample:
    # here 80 of the 100 columns are unique, so no uniqueness of the returns is asserted.


def test_random_signal_strategies_costs_only_reduce_returns() -> None:
    r = gaussian_returns(150, vol=0.01, seed=13)
    free = random_signal_strategies(r, 20, max_window=50, seed=14)
    costly = random_signal_strategies(r, 20, max_window=50, cost_bps=5, seed=14)
    assert np.all(costly <= free)
    assert np.all((free - costly).sum(axis=0) > 0)  # every rule trades at least once


def test_random_signal_strategies_accepts_all_pairs_and_list_input() -> None:
    out = random_signal_strategies([0.01, -0.02, 0.03, 0.0], 6, min_window=1, max_window=4)
    assert out.shape == (4, 6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"asset_returns": np.ones((10, 2)) * 0.01}, "1-D"),
        ({"asset_returns": [0.01, np.nan] * 5}, "NaN"),
        ({"asset_returns": [0.01, -1.0] * 5}, "> -1"),
        ({"min_window": 0}, "1 <= min_window"),
        ({"min_window": 5, "max_window": 5}, "min_window < max_window"),
        ({"max_window": 11}, "max_window <= n_observations"),
        ({"min_window": 2.0}, "min_window must be an integer"),
        ({"max_window": True}, "max_window must be an integer"),
        # Windows 2..9: C(8, 2) = 28 pairs.
        ({"n_strategies": 0}, r"n_strategies must be an integer in \[1, 28\]"),
        ({"n_strategies": 29}, r"\[1, 28\]"),
        ({"n_strategies": 2.5}, "n_strategies"),
        ({"n_strategies": True}, "n_strategies"),
        ({"cost_bps": -1.0}, "cost_bps"),
    ],
)
def test_random_signal_strategies_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    args: dict[str, Any] = {
        "asset_returns": gaussian_returns(10, vol=0.01, seed=0),
        "n_strategies": 3,
        "min_window": 2,
        "max_window": 9,
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        random_signal_strategies(**args)


# ---------------------------------------------------------------- garch_returns


def _garch_kurtosis(alpha: float, beta: float) -> float:
    # Closed form of the docstring (Bollerslev 1986, eq. 16).
    s = alpha + beta
    return 3.0 * (1.0 - s**2) / (1.0 - s**2 - 2.0 * alpha**2)


def _garch_squared_acf(alpha: float, beta: float, lag: int) -> float:
    # Closed form of the docstring (Bollerslev 1988).
    rho_1 = alpha * (1.0 - alpha * beta - beta**2) / (1.0 - 2.0 * alpha * beta - beta**2)
    return rho_1 * (alpha + beta) ** (lag - 1)


@pytest.mark.parametrize(("alpha", "beta"), [(0.1, 0.85), (0.05, 0.9), (0.2, 0.5)])
def test_garch_closed_forms_match_an_independent_derivation(alpha: float, beta: float) -> None:
    # Kurtosis from the moment recursion of the unit-variance process: with
    # sigma2_{t+1} = omega + (alpha z^2 + beta) sigma2_t and E[z^4] = 3,
    # E[sigma^4] = (omega^2 + 2 omega (alpha + beta)) / (1 - 3 alpha^2 - 2 alpha beta - beta^2),
    # kurtosis = 3 E[sigma^4] / E[sigma^2]^2 with E[sigma^2] = 1.
    omega = 1.0 - alpha - beta
    e_sigma4 = (omega**2 + 2.0 * omega * (alpha + beta)) / (
        1.0 - 3.0 * alpha**2 - 2.0 * alpha * beta - beta**2
    )
    assert _garch_kurtosis(alpha, beta) == pytest.approx(3.0 * e_sigma4, rel=1e-12)
    # e_t^2 is an ARMA(1,1) with phi = alpha + beta and MA coefficient theta = -beta; its
    # autocorrelations (Box & Jenkins): rho_1 = (1 + phi theta)(phi + theta) /
    # (1 + 2 phi theta + theta^2), rho_k = phi^(k - 1) rho_1.
    phi, theta = alpha + beta, -beta
    rho_1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta**2)
    for lag in (1, 2, 5):
        assert _garch_squared_acf(alpha, beta, lag) == pytest.approx(
            rho_1 * phi ** (lag - 1), rel=1e-12
        )


def test_garch_returns_moments_match_closed_form() -> None:
    alpha, beta = 0.1, 0.85  # finite 8th moment, so the sample kurtosis has a finite SE
    r = garch_returns(1_000_000, alpha=alpha, beta=beta, mean=0.001, vol=0.02, seed=3)
    # Over 10 seeds of 400 000 draws the spreads were: std 0.27 %, kurtosis 0.05, squared
    # autocorrelations 0.005; at 10^6 draws these shrink by sqrt(2.5). The tolerances are
    # > 4 such standard deviations (the kurtosis one also covers the downward small-sample
    # bias of the sample kurtosis of a fat-tailed series).
    assert r.mean() == pytest.approx(0.001, abs=1e-4)  # SE of the mean 2e-5
    assert r.std() == pytest.approx(0.02, rel=0.01)
    assert stats.kurtosis(r, fisher=False) == pytest.approx(_garch_kurtosis(alpha, beta), abs=0.2)
    squared = (r - r.mean()) ** 2
    for lag in (1, 3):
        assert _autocorr(squared, lag) == pytest.approx(
            _garch_squared_acf(alpha, beta, lag), abs=0.015
        )
    # No predictability of the returns themselves (SE of an autocorrelation ~ 1e-3).
    assert abs(_autocorr(r, 1)) < 0.006


def test_garch_returns_matches_recursion() -> None:
    # Independent re-implementation on the same standard normal draws, without burn-in.
    alpha, beta, mean, vol = 0.15, 0.8, 0.001, 0.03
    z = np.random.default_rng(11).standard_normal(300)
    omega = vol**2 * (1 - alpha - beta)
    sigma2 = vol**2
    expected = np.empty(300)
    for t in range(300):
        e = np.sqrt(sigma2) * z[t]
        expected[t] = mean + e
        sigma2 = omega + alpha * e**2 + beta * sigma2
    got = garch_returns(300, alpha, beta, mean=mean, vol=vol, burn_in=0, seed=11)
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    # The burn-in drops the first draws of the same path.
    longer = garch_returns(300, alpha, beta, mean=mean, vol=vol, burn_in=0, seed=12)
    tail = garch_returns(200, alpha, beta, mean=mean, vol=vol, burn_in=100, seed=12)
    np.testing.assert_allclose(tail, longer[100:], rtol=1e-12)


def test_garch_returns_variance_is_unconditional_at_every_date() -> None:
    # Started at sigma^2 = vol^2, E[sigma_t^2] = vol^2 for every t, burn-in or not: across
    # 20 000 short paths the cross-sectional std at t = 0 and t = 4 is vol (SE ~ 0.7 % at
    # kurtosis 3.8 for t = 4, 0.5 % at t = 0).
    rng = np.random.default_rng(4)
    paths = np.array([garch_returns(5, 0.1, 0.85, burn_in=0, seed=rng) for _ in range(20_000)])
    assert paths[:, 0].std() == pytest.approx(0.01, rel=0.03)
    assert paths[:, 4].std() == pytest.approx(0.01, rel=0.04)


def test_garch_returns_without_arch_term_is_gaussian_iid() -> None:
    np.testing.assert_allclose(
        garch_returns(100, alpha=0.0, beta=0.7, mean=0.5, vol=2.0, burn_in=0, seed=5),
        gaussian_returns(100, mean=0.5, vol=2.0, seed=5),
        rtol=1e-12,
    )


def test_garch_returns_reproducible_and_constant_when_vol_zero() -> None:
    np.testing.assert_array_equal(garch_returns(40, seed=1), garch_returns(40, seed=1))
    assert garch_returns(1, seed=0).shape == (1,)
    np.testing.assert_array_equal(garch_returns(10, mean=0.3, vol=0.0, seed=0), np.full(10, 0.3))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_observations": 0}, "n_observations"),
        ({"vol": -0.01}, "vol"),
        ({"alpha": -0.1}, "non-negative"),
        ({"beta": -0.1}, "non-negative"),
        ({"alpha": 0.3, "beta": 0.7}, "alpha \\+ beta"),
        ({"alpha": float("nan")}, "alpha"),
        ({"beta": float("inf")}, "beta"),
        ({"mean": float("nan")}, "mean"),
        ({"burn_in": -1}, "burn_in"),
        ({"burn_in": 2.0}, "burn_in"),
        ({"n_observations": 1000, "vol": 1e308, "seed": 0}, "overflow"),
    ],
)
def test_garch_returns_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    arguments: dict[str, Any] = {"n_observations": 10, **kwargs}
    with pytest.raises(ValueError, match=match):
        garch_returns(**arguments)


# ---------------------------------------------------------------- correlated_strategies


@pytest.mark.parametrize("correlation", [-0.2, 0.0, 0.3, 0.9])
def test_correlated_strategies_sample_correlation_and_vol(correlation: float) -> None:
    x = correlated_strategies(100_000, 5, correlation=correlation, vol=0.02, seed=2)
    corr = np.corrcoef(x, rowvar=False)
    off_diagonal = corr[~np.eye(5, dtype=bool)]
    # SE of a sample correlation (1 - c^2) / sqrt(n) <= 3.2e-3; 0.015 is > 4.5 SE.
    np.testing.assert_allclose(off_diagonal, correlation, atol=0.015)
    np.testing.assert_allclose(x.std(axis=0), 0.02, rtol=0.01)  # SE of a std ~ 0.22 %
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=3e-4)  # SE of a mean 6e-5


def test_correlated_strategies_match_the_target_covariance_exactly() -> None:
    # Independent of the formula for k: the generator is linear in its standard normal
    # draws, x = z L'. Recover L from the same draws by least squares and check that the
    # exact covariance L L' is the equicorrelation matrix, for every N and c in range.
    for n in (1, 2, 7):
        lower = -1.0 if n == 1 else -1.0 / (n - 1)
        for c in (lower, lower / 2, 0.0, 0.4, 1.0):
            x = correlated_strategies(3 * n, n, c, vol=1.0, seed=8)
            z = np.random.default_rng(8).standard_normal((3 * n, n))
            loading = np.linalg.lstsq(z, x, rcond=None)[0].T
            target = (1 - c) * np.eye(n) + c * np.ones((n, n))
            np.testing.assert_allclose(loading @ loading.T, target, atol=1e-10)


def test_correlated_strategies_zero_and_full_correlation() -> None:
    np.testing.assert_allclose(
        correlated_strategies(50, 4, 0.0, seed=3), noise_strategies(50, 4, seed=3), rtol=1e-15
    )
    x = correlated_strategies(50, 4, 1.0, vol=0.02, seed=3)
    np.testing.assert_allclose(x, np.repeat(x[:, :1], 4, axis=1), rtol=1e-12)
    # At the lower bound -1 / (N - 1) every row sums to 0 (singular covariance).
    y = correlated_strategies(50, 4, -1.0 / 3.0, seed=3)
    np.testing.assert_allclose(y.sum(axis=1), 0.0, atol=1e-15)


def test_correlated_strategies_reproducible_and_scaled() -> None:
    np.testing.assert_array_equal(
        correlated_strategies(20, 3, 0.5, seed=1), correlated_strategies(20, 3, 0.5, seed=1)
    )
    np.testing.assert_allclose(
        correlated_strategies(20, 3, 0.5, vol=0.04, seed=1),
        4.0 * correlated_strategies(20, 3, 0.5, vol=0.01, seed=1),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_observations": 0}, "n_observations"),
        ({"n_strategies": 0}, "n_strategies"),
        ({"n_strategies": 2.0}, "n_strategies"),
        ({"vol": -0.01}, "vol"),
        ({"correlation": 1.01}, "correlation"),
        ({"correlation": -0.26}, "correlation"),  # lower bound -1/4 for 5 strategies
        ({"correlation": float("nan")}, "correlation"),
        ({"correlation": True}, "correlation"),
        ({"n_observations": 1000, "vol": 1e308, "seed": 0}, "overflow"),
    ],
)
def test_correlated_strategies_rejects_invalid(kwargs: dict[str, Any], match: str) -> None:
    arguments: dict[str, Any] = {
        "n_observations": 10,
        "n_strategies": 5,
        "correlation": 0.2,
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        correlated_strategies(**arguments)
