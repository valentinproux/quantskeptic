from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import stats

import quantskeptic
from quantskeptic import (
    HaircutSharpeResult,
    adjust_pvalues,
    haircut_sharpe,
    sharpe_ratio,
    sharpe_to_tstat,
    tstat_to_pvalue,
)
from quantskeptic.stats.multiple_testing import AdjustMethod, _pvalue_to_tstat

METHODS = ["bonferroni", "sidak", "holm", "bh", "bhy"]
TYPED_METHODS: list[AdjustMethod] = ["bonferroni", "sidak", "holm", "bh", "bhy"]


def _random_pvalue_vectors(n_vectors: int, seed: int) -> list[npt.NDArray[np.float64]]:
    """Mix of uniform, small, tied and boundary p-values (stand-in for hypothesis)."""
    rng = np.random.default_rng(seed)
    vectors = []
    for _ in range(n_vectors):
        m = int(rng.integers(1, 40))
        kind = rng.integers(0, 4)
        if kind == 0:
            p = rng.uniform(size=m)
        elif kind == 1:
            p = rng.uniform(size=m) ** 4  # many small p-values
        elif kind == 2:
            p = rng.choice([0.0, 0.001, 0.01, 0.05, 0.5, 1.0], size=m)  # ties and bounds
        else:
            p = np.round(rng.uniform(size=m), 2)  # ties
        vectors.append(p)
    return vectors


VECTORS = _random_pvalue_vectors(200, seed=2026)


# ---------------------------------------------------------------- known values


def test_bonferroni_and_holm_hand_computed() -> None:
    # m = 5. Sorted: 0.005, 0.01, 0.02, 0.03, 0.2 (input order shuffled).
    p = [0.02, 0.005, 0.2, 0.01, 0.03]
    # Bonferroni: 5 * p, capped at 1.
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.1, 0.025, 1.0, 0.05, 0.15])
    # Holm: (m - j + 1) * p_(j) = 0.025, 0.04, 0.06, 0.06, 0.2; running max = same.
    assert adjust_pvalues(p, "holm") == pytest.approx([0.06, 0.025, 0.2, 0.04, 0.06])


def test_holm_running_maximum_hand_computed() -> None:
    # Sorted 0.01, 0.011, 0.04: raw factors 0.03, 0.022, 0.04 -> running max 0.03, 0.03, 0.04.
    assert adjust_pvalues([0.04, 0.011, 0.01], "holm") == pytest.approx([0.04, 0.03, 0.03])


def test_bh_and_bhy_hand_computed() -> None:
    # m = 4, sorted 0.01, 0.02, 0.03, 0.5: m / j * p = 0.04, 0.04, 0.04, 0.5.
    p = [0.5, 0.03, 0.01, 0.02]
    assert adjust_pvalues(p, "bh") == pytest.approx([0.5, 0.04, 0.04, 0.04])
    # c(4) = 1 + 1/2 + 1/3 + 1/4 = 25/12.
    c4 = 25.0 / 12.0
    assert adjust_pvalues(p, "bhy") == pytest.approx([min(1.0, 0.5 * c4)] + [0.04 * c4] * 3)


@pytest.mark.parametrize(("method", "scipy_method"), [("bh", "bh"), ("bhy", "by")])
def test_fdr_methods_match_scipy(method: Any, scipy_method: str) -> None:
    # Independent reference: scipy.stats.false_discovery_control (SciPy >= 1.11).
    for p in VECTORS:
        expected = stats.false_discovery_control(p, method=scipy_method)
        np.testing.assert_allclose(adjust_pvalues(p, method), expected, rtol=1e-12, atol=0)


def _holm_rejections(p: npt.NDArray[np.float64], alpha: float) -> set[int]:
    """Holm (1979) as a sequential procedure: stop at the first p_(i) > alpha / (m - i + 1)."""
    m = p.size
    rejected = set()
    for i, idx in enumerate(np.argsort(p, kind="stable")):
        if p[idx] > alpha / (m - i):
            break
        rejected.add(int(idx))
    return rejected


def _bh_rejections(p: npt.NDArray[np.float64], alpha: float, scale: float = 1.0) -> set[int]:
    """BH (1995) step-up: reject the k smallest, k = max{i : p_(i) <= i alpha / (m scale)}."""
    m = p.size
    order = np.argsort(p, kind="stable")
    passing = [i for i in range(1, m + 1) if p[order[i - 1]] <= i * alpha / (m * scale)]
    k = max(passing, default=0)
    # Ties at the cut-off are rejected together with the k smallest.
    threshold = p[order[k - 1]] if k else -1.0
    return {int(j) for j in range(m) if p[j] <= threshold}


@pytest.mark.parametrize("alpha", [0.001, 0.01, 0.05, 0.1, 0.2])
def test_adjusted_pvalues_reproduce_the_rejection_procedures(alpha: float) -> None:
    # Defining property: H_i is rejected by the procedure at level alpha
    # iff adjusted p_i <= alpha. Reference procedures are coded from the papers' steps.
    for p in VECTORS:
        c_m = float(np.sum(1.0 / np.arange(1, p.size + 1)))
        expected = {
            "bonferroni": {int(j) for j in np.flatnonzero(p <= alpha / p.size)},
            "sidak": {int(j) for j in np.flatnonzero(p <= 1 - (1 - alpha) ** (1 / p.size))},
            "holm": _holm_rejections(p, alpha),
            "bh": _bh_rejections(p, alpha),
            "bhy": _bh_rejections(p, alpha, scale=c_m),
        }
        for method in METHODS:
            # Relative slack guards against x * m / m round-off exactly at the threshold.
            got = {int(j) for j in np.flatnonzero(adjust_pvalues(p, method) <= alpha)}
            borderline = {
                int(j)
                for j in range(p.size)
                if abs(adjust_pvalues(p, method)[j] - alpha) <= 1e-12 * alpha
            }
            assert got - borderline == expected[method] - borderline, (method, p)


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("method", METHODS)
def test_adjusted_pvalues_bounds_and_monotonicity(method: Any) -> None:
    for p in VECTORS:
        adj = adjust_pvalues(p, method)
        assert adj.shape == p.shape
        assert np.all((adj >= 0.0) & (adj <= 1.0))
        assert np.all(adj >= p)
        # Order preserving: p_i <= p_j implies adj_i <= adj_j (ties give equal values).
        order = np.argsort(p, kind="stable")
        assert np.all(np.diff(adj[order]) >= 0.0)
        for value in np.unique(p):
            assert np.ptp(adj[p == value]) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_adjusted_pvalues_are_permutation_equivariant(method: Any) -> None:
    rng = np.random.default_rng(3)
    for p in VECTORS[:50]:
        perm = rng.permutation(p.size)
        np.testing.assert_array_equal(
            adjust_pvalues(p[perm], method), adjust_pvalues(p, method)[perm]
        )


def test_methods_are_ordered_by_conservativeness() -> None:
    for p in VECTORS:
        bonferroni, sidak, holm, bh, bhy = (adjust_pvalues(p, m) for m in METHODS)
        assert np.all(bonferroni >= holm)
        # Bernoulli's inequality, (1 - p)^m >= 1 - m p; relative slack for round-off.
        assert np.all(bonferroni * (1 + 1e-12) >= sidak)
        assert np.all(holm >= bh)
        assert np.all(bhy >= bh)


@pytest.mark.parametrize("method", METHODS)
def test_single_pvalue_is_unchanged(method: Any) -> None:
    for value in [0.0, 0.03, 1.0]:
        assert adjust_pvalues([value], method).tolist() == [value]


@pytest.mark.parametrize("method", METHODS)
def test_more_tests_never_decrease_an_adjusted_pvalue(method: Any) -> None:
    # Adding hypotheses with p = 1 can only raise the adjusted p-values of the others.
    rng = np.random.default_rng(4)
    for p in VECTORS[:50]:
        extended = np.concatenate([p, np.ones(int(rng.integers(1, 10)))])
        assert np.all(adjust_pvalues(extended, method)[: p.size] >= adjust_pvalues(p, method))


def test_accepts_lists_series_and_returns_new_array() -> None:
    p = np.array([0.01, 0.2, 0.03])
    expected = adjust_pvalues(p, "bh")
    np.testing.assert_array_equal(adjust_pvalues(p.tolist(), "bh"), expected)
    np.testing.assert_array_equal(adjust_pvalues(pd.Series(p, index=[5, 7, 9]), "bh"), expected)
    assert p.tolist() == [0.01, 0.2, 0.03]  # input not modified


def test_adjust_pvalues_is_exported() -> None:
    assert "adjust_pvalues" in quantskeptic.__all__
    assert "adjust_pvalues" in quantskeptic.stats.__all__


@pytest.mark.parametrize(
    ("pvalues", "method", "match"),
    [
        ([], "holm", "at least one"),
        ([[0.1, 0.2]], "holm", "1-D"),
        (0.05, "holm", "1-D"),
        ([0.1, float("nan")], "holm", "NaN"),
        ([0.1, 1.2], "bh", r"\[0, 1\]"),
        ([-0.01, 0.2], "bonferroni", r"\[0, 1\]"),
        ([0.1, 0.2], "by", "method"),
        ([0.1, 0.2], "BH", "method"),
    ],
)
def test_adjust_pvalues_rejects_invalid_input(pvalues: Any, method: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        adjust_pvalues(pvalues, method)


# ---------------------------------------------------------------- calibration (Monte Carlo)


def test_error_rates_under_the_global_null() -> None:
    # m = 20 independent true nulls (uniform p-values), 4 000 replications, alpha = 5 %.
    # Exact rates: Bonferroni FWER = 1 - (1 - 0.05/20)^20 = 4.88 %; Holm has the same
    # FWER under the global null (its first step is Bonferroni's); BH FDR = FWER =
    # alpha * m0 / m = 5 % exactly; BHY = BH at level alpha / c(20) ~ 1.39 %; no
    # correction gives 1 - 0.95^20 = 64 %. Binomial SE at 5 % is ~0.34 %: tolerance
    # 1.2 % ~ 3.5 SE.
    rng = np.random.default_rng(99)
    p = rng.uniform(size=(4_000, 20))
    alpha = 0.05
    any_rejection = {
        method: float(np.mean([np.any(adjust_pvalues(row, method) <= alpha) for row in p]))
        for method in METHODS
    }
    assert any_rejection["bonferroni"] == pytest.approx(1 - (1 - alpha / 20) ** 20, abs=0.012)
    # Sidak is exact under independence: FWER = 1 - (1 - alpha_s)^20 = alpha = 5 %.
    assert any_rejection["sidak"] == pytest.approx(alpha, abs=0.012)
    assert any_rejection["holm"] == pytest.approx(any_rejection["bonferroni"], abs=1e-12)
    assert any_rejection["bh"] == pytest.approx(alpha, abs=0.012)
    c20 = float(np.sum(1.0 / np.arange(1, 21)))
    assert any_rejection["bhy"] == pytest.approx(alpha / c20, abs=0.008)
    assert float(np.mean(np.any(p <= alpha, axis=1))) == pytest.approx(1 - 0.95**20, abs=0.03)


# ================================================================ Sharpe haircut
# Harvey & Liu (2015), "Backtesting", JPM 42(1). Paper values below are quoted from the
# text of the published PDF (people.duke.edu/~charvey, P120_Backtesting.PDF).

_N01 = NormalDist()


def _hand_haircut(sr: float, years: float, m: int, method: str) -> tuple[float, float]:
    """Independent pipeline with the stdlib normal distribution (no scipy, no log space)."""
    t = sr * math.sqrt(years)
    p = 2.0 * _N01.cdf(-t)  # lower tail: no cancellation in 1 - cdf(t)
    mult = float(m)
    if method == "bhy":
        mult *= sum(1.0 / k for k in range(1, m + 1))
    p_adj = 1.0 - (1.0 - p) ** m if method == "sidak" else min(1.0, mult * p)
    t_adj = -_N01.inv_cdf(p_adj / 2.0)
    return p_adj, t_adj / math.sqrt(years)


def test_harvey_liu_six_pvalue_example() -> None:
    # Paper, section "Multiple testing": M = 6 ordered p-values.
    p = [0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06]
    np.testing.assert_allclose(
        adjust_pvalues(p, method="bonferroni"), [0.03, 0.054, 0.0768, 0.081, 0.270, 0.36]
    )
    np.testing.assert_allclose(
        adjust_pvalues(p, method="holm"), [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09]
    )
    # Paper: BHY = (0.0496, 0.0496, 0.0496, 0.0496, 0.06, 0.06) with c(6) = 2.45. The first
    # four match (to the paper's 4 decimals). The paper leaves the largest p-value
    # unadjusted (p~_(M) = p_(M)), whereas Benjamini & Yekutieli (2001) and scipy's "by"
    # scale it by c(M), so the last two become (6 c / 5) 0.045 = 0.1323 and c 0.06 = 0.147.
    # We follow BY / scipy.
    bhy = adjust_pvalues(p, method="bhy")
    c6 = sum(1 / k for k in range(1, 7))
    np.testing.assert_allclose(bhy[:4], 0.0496, atol=5e-5)
    np.testing.assert_allclose(bhy[4:], [6 * c6 / 5 * 0.045, c6 * 0.06])


def test_harvey_liu_sharpe_example_conversions() -> None:
    # Paper: 20 years of monthly returns, annual SR 0.75 -> p-value 0.0008 (single test);
    # N = 200 independent tests -> p_M = 0.15 -> adjusted annual SR 0.32, haircut ~60 %.
    t = sharpe_to_tstat(0.75, 20)
    assert t == pytest.approx(0.75 * math.sqrt(240 / 12))  # footnote 21, T in months
    p = tstat_to_pvalue(t)
    assert round(p, 4) == 0.0008
    # The paper's p_M uses its Eq. (4) for independent tests, 1 - (1 - p)^N (Sidak).
    p_m = 1.0 - (1.0 - p) ** 200
    assert round(p_m, 2) == 0.15
    hsr = _pvalue_to_tstat(p_m) / math.sqrt(20)
    assert round(hsr, 2) == 0.32
    assert 0.55 < 1.0 - hsr / 0.75 < 0.60  # "approximately 60%" (exactly 56.8 %)


def test_haircut_sharpe_bonferroni_on_paper_example() -> None:
    # Bonferroni (m p = 0.159) is slightly more conservative than the paper's independence
    # formula (0.147): HSR 0.3148 instead of 0.3241. Hand values from the stdlib pipeline.
    res = haircut_sharpe(0.75, years=20, n_tests=200, method="bonferroni")
    p_adj, hsr = _hand_haircut(0.75, 20, 200, "bonferroni")
    assert res.adjusted_pvalue == pytest.approx(p_adj, rel=1e-9)
    assert res.haircut_sharpe_ratio == pytest.approx(hsr, rel=1e-9)
    assert res.haircut_sharpe_ratio == pytest.approx(0.31475, abs=1e-5)
    assert res.haircut == pytest.approx(1.0 - hsr / 0.75, rel=1e-9)
    assert res.tstat == pytest.approx(3.3541019662496847)


def test_haircut_sharpe_sidak_reproduces_the_paper_example() -> None:
    # Harvey & Liu (2015), Eq. (4): SR 0.75, 20 years, 200 independent tests ->
    # p = 0.0008, p_M = 0.15, adjusted SR 0.32.
    res = haircut_sharpe(0.75, years=20, n_tests=200, method="sidak")
    assert round(res.pvalue, 4) == 0.0008
    assert round(res.adjusted_pvalue, 2) == 0.15
    assert round(res.haircut_sharpe_ratio, 2) == 0.32


def test_sidak_hand_computed_and_accurate_for_tiny_pvalues() -> None:
    # m = 3: 1 - 0.9^3 = 0.271, 1 - 0.5^3 = 0.875, 1 - 0^3 = 1.
    assert adjust_pvalues([0.1, 0.5, 1.0], "sidak") == pytest.approx([0.271, 0.875, 1.0])
    # The naive 1 - (1 - p)^m returns 0 for p = 1e-20; the exact value is m p (1 - O(p)).
    assert adjust_pvalues([1e-20, 0.5], "sidak")[0] == pytest.approx(2e-20, rel=1e-12)


def test_sidak_haircut_extreme_arguments() -> None:
    # p ~ 1e-650 underflows: Sidak and Bonferroni coincide to first order in m p.
    sidak = haircut_sharpe(10.0, 30, 1000, "sidak")
    bonferroni = haircut_sharpe(10.0, 30, 1000, "bonferroni")
    assert sidak.adjusted_tstat == pytest.approx(bonferroni.adjusted_tstat, rel=1e-12)
    # More tests than float64 can represent, and p-values rounding to 1.
    assert haircut_sharpe(1.0, 10, 10**400, "sidak").haircut == 1.0
    assert haircut_sharpe(1e-300, 1, 2, "sidak").adjusted_pvalue == 1.0
    # Exact reference: rational arithmetic, across the branches of the log-space formula.
    for t in (0.5, 2.0, 5.0, 8.0, 8.6, 9.0, 12.0):
        for m in (1, 2, 1000):
            res = haircut_sharpe(t, 1, m, "sidak")
            exact = 1 - (1 - Fraction(res.pvalue)) ** m
            assert res.adjusted_pvalue == pytest.approx(float(exact), rel=1e-12)


@pytest.mark.parametrize("method", TYPED_METHODS)
@pytest.mark.parametrize(
    ("sr", "years", "m"),
    [(0.75, 20, 200), (1.0, 10, 100), (0.5, 5, 10), (2.0, 3.5, 1000), (0.3, 40, 7)],
)
def test_haircut_sharpe_matches_independent_pipeline(
    method: AdjustMethod, sr: float, years: float, m: int
) -> None:
    res = haircut_sharpe(sr, years=years, n_tests=m, method=method)
    p_adj, hsr = _hand_haircut(sr, years, m, method)
    assert res.adjusted_pvalue == pytest.approx(p_adj, rel=1e-9)
    assert res.haircut_sharpe_ratio == pytest.approx(hsr, rel=1e-8, abs=1e-12)
    assert res.adjusted_tstat == pytest.approx(res.haircut_sharpe_ratio * math.sqrt(years))
    assert res.n_tests == m
    assert res.method == method


@pytest.mark.parametrize("method", TYPED_METHODS)
def test_haircut_sharpe_other_pvalues_match_joint_adjustment(method: AdjustMethod) -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        m = int(rng.integers(2, 60))
        sr, years = float(rng.uniform(0.2, 2.0)), float(rng.uniform(1.0, 30.0))
        others = rng.uniform(size=m - 1) ** 3
        res = haircut_sharpe(sr, years, m, method, other_pvalues=others)
        p = tstat_to_pvalue(sr * math.sqrt(years))
        expected = adjust_pvalues(np.concatenate(([p], others)), method)[0]
        assert res.adjusted_pvalue == pytest.approx(expected, rel=1e-12)
        if expected < 1.0:
            t_adj = -_N01.inv_cdf(expected / 2.0)
            assert res.haircut_sharpe_ratio == pytest.approx(
                min(sr, t_adj / math.sqrt(years)), rel=1e-8
            )
        bound = haircut_sharpe(sr, years, m, method)
        # Without other_pvalues the result is an upper bound on the adjusted p-value.
        assert res.adjusted_pvalue <= bound.adjusted_pvalue * (1 + 1e-12)
        assert res.haircut <= bound.haircut + 1e-12
        if method in ("bonferroni", "sidak"):  # independent of the other p-values
            assert res.adjusted_pvalue == pytest.approx(bound.adjusted_pvalue, rel=1e-12)


def test_holm_bound_is_exact_when_strategy_is_most_significant() -> None:
    rng = np.random.default_rng(11)
    for _ in range(30):
        m = int(rng.integers(2, 50))
        sr, years = float(rng.uniform(0.8, 2.0)), 10.0
        p = tstat_to_pvalue(sr * math.sqrt(years))
        others = rng.uniform(p, 1.0, size=m - 1)  # all less significant than ours
        exact = haircut_sharpe(sr, years, m, "holm", other_pvalues=others)
        bound = haircut_sharpe(sr, years, m, "holm")
        assert exact.adjusted_pvalue == pytest.approx(bound.adjusted_pvalue, rel=1e-12)


@pytest.mark.parametrize("method", TYPED_METHODS)
def test_haircut_increases_with_n_tests(method: AdjustMethod) -> None:
    for sr, years in [(0.5, 10), (1.0, 10), (2.0, 5), (0.75, 20)]:
        cuts = [
            haircut_sharpe(sr, years, m, method).haircut
            for m in [1, 2, 5, 10, 50, 100, 300, 1000, 10_000]
        ]
        assert np.all(np.diff(cuts) >= 0.0)
        assert cuts[-1] > cuts[0]


@pytest.mark.parametrize("method", TYPED_METHODS)
def test_haircut_decreases_with_sharpe_and_years(method: AdjustMethod) -> None:
    # Harvey & Liu: higher Sharpe ratios (and longer records) get smaller haircuts.
    by_sr = [haircut_sharpe(float(sr), 10, 100, method).haircut for sr in np.linspace(0.2, 3, 15)]
    assert np.all(np.diff(by_sr) <= 0.0)
    by_years = [haircut_sharpe(1.0, y, 100, method).haircut for y in [1, 2, 5, 10, 20, 40]]
    assert np.all(np.diff(by_years) <= 0.0)


def test_method_ordering_for_unknown_other_tests() -> None:
    # Bound: Bonferroni = Holm = BH = m p <= BHY = m c(m) p.
    res = {m: haircut_sharpe(1.2, 15, 50, m) for m in TYPED_METHODS}
    assert res["bonferroni"].haircut == res["holm"].haircut == res["bh"].haircut
    assert res["bhy"].haircut > res["bh"].haircut
    assert res["sidak"].haircut < res["bonferroni"].haircut


@pytest.mark.parametrize("method", TYPED_METHODS)
def test_single_test_has_no_haircut(method: AdjustMethod) -> None:
    res = haircut_sharpe(0.9, 7, 1, method)
    assert res.adjusted_pvalue == pytest.approx(res.pvalue, rel=1e-12)
    assert res.haircut_sharpe_ratio == pytest.approx(0.9, rel=1e-9)
    assert 0.0 <= res.haircut < 1e-9


def test_full_haircut_when_adjusted_pvalue_reaches_one() -> None:
    res = haircut_sharpe(0.2, 2, 1000, "bonferroni")
    assert res.adjusted_pvalue == 1.0
    assert res.adjusted_tstat == 0.0
    assert res.haircut_sharpe_ratio == 0.0
    assert res.haircut == 1.0


def test_huge_tstat_keeps_finite_haircut() -> None:
    # t = 10 * sqrt(30) = 54.8: p ~ 1e-650 underflows in float, the log-space path doesn't.
    res = haircut_sharpe(10.0, 30, 1000, "bhy")
    assert res.pvalue == 0.0
    assert 0.0 < res.haircut < 0.01
    # For small p, t_adj^2 ~ t^2 - 2 ln(m c(m)) (Mills ratio; log t terms nearly cancel).
    c = sum(1 / k for k in range(1, 1001))
    t = 10.0 * math.sqrt(30)
    assert res.adjusted_tstat == pytest.approx(math.sqrt(t * t - 2 * math.log(1000 * c)), rel=1e-3)
    with pytest.raises(ValueError, match="underflows"):
        haircut_sharpe(10.0, 30, 3, "bhy", other_pvalues=[0.5, 0.5])


def test_haircut_calibration_bonferroni_fwer_under_global_null() -> None:
    # 20 no-skill strategies, 5 years of daily returns. Rejecting the best one when its
    # Bonferroni-adjusted p-value is <= 5 % controls the FWER at 5 %. Expected rate:
    # 1 - (1 - 0.05/20)^20 = 4.88 %; binomial SE over 2 000 reps = 0.48 %, so +-1.5 %
    # is about 3 SE.
    rng = np.random.default_rng(20261203)
    reps, m, n_days = 2000, 20, 1260
    rejections = 0
    for _ in range(reps):
        returns = rng.normal(0.0, 0.01, size=(n_days, m))
        sr = returns.mean(axis=0) / returns.std(axis=0, ddof=1) * math.sqrt(252)
        best = float(np.max(np.abs(sr)))  # two-sided test: largest |SR|
        res = haircut_sharpe(best, years=n_days / 252, n_tests=m, method="bonferroni")
        rejections += res.adjusted_pvalue <= 0.05
    assert abs(rejections / reps - 0.0488) < 0.015


def test_sharpe_to_tstat_period_consistency() -> None:
    sr_monthly = sharpe_ratio(np.random.default_rng(3).normal(0.01, 0.04, 120))
    t_monthly = sharpe_to_tstat(sr_monthly, 120)
    t_annual = sharpe_to_tstat(sr_monthly * math.sqrt(12), 10)
    assert t_monthly == pytest.approx(t_annual, rel=1e-12)
    assert sharpe_to_tstat(-0.5, 4) == -1.0
    assert sharpe_to_tstat(0.0, 4) == 0.0


def test_tstat_to_pvalue_known_values_and_symmetry() -> None:
    assert tstat_to_pvalue(0.0) == 1.0
    assert tstat_to_pvalue(0.0, two_sided=False) == 0.5
    assert tstat_to_pvalue(1.959963984540054) == pytest.approx(0.05, rel=1e-12)
    assert tstat_to_pvalue(-1.959963984540054) == pytest.approx(0.05, rel=1e-12)
    assert tstat_to_pvalue(-1.6448536269514722, two_sided=False) == pytest.approx(0.95)
    for t in np.linspace(-6.0, 6.0, 25):
        expected = 2.0 * (1.0 - _N01.cdf(abs(float(t))))
        assert tstat_to_pvalue(float(t)) == pytest.approx(expected, abs=1e-12)
        assert _pvalue_to_tstat(tstat_to_pvalue(float(t))) == pytest.approx(abs(t), abs=1e-9)
    ps = [tstat_to_pvalue(float(t)) for t in np.linspace(0.0, 8.0, 30)]
    assert np.all(np.diff(ps) < 0.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sharpe_ratio": 0.0}, "positive"),
        ({"sharpe_ratio": -0.5}, "positive"),
        ({"sharpe_ratio": float("nan")}, "finite"),
        ({"sharpe_ratio": float("inf")}, "finite"),
        ({"sharpe_ratio": True}, "bool"),
        ({"sharpe_ratio": "1.0x"}, "real number"),
        ({"years": 0.0}, "years must be positive"),
        ({"years": -1.0}, "years must be positive"),
        ({"years": float("nan")}, "finite"),
        ({"n_tests": 0}, "n_tests"),
        ({"n_tests": 2.5}, "n_tests"),
        ({"n_tests": True}, "n_tests"),
        ({"method": "by"}, "method"),
        ({"other_pvalues": [0.1, 0.2]}, "n_tests - 1"),
        ({"other_pvalues": [[0.1, 0.2, 0.3]]}, "n_tests - 1"),
        ({"other_pvalues": [0.1, 0.2, 1.5]}, r"\[0, 1\]"),
        ({"other_pvalues": [0.1, float("nan"), 0.3]}, r"\[0, 1\]"),
    ],
)
def test_haircut_sharpe_invalid_inputs(kwargs: dict[str, Any], match: str) -> None:
    args: dict[str, Any] = {"sharpe_ratio": 1.0, "years": 10.0, "n_tests": 4, "method": "holm"}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        haircut_sharpe(**args)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), None, "a", False])
def test_tstat_and_sharpe_conversion_invalid(bad: Any) -> None:
    with pytest.raises(ValueError, match="tstat"):
        tstat_to_pvalue(bad)
    with pytest.raises(ValueError, match="sharpe_ratio"):
        sharpe_to_tstat(bad, 10)


def test_haircut_result_is_frozen_and_exported() -> None:
    res = haircut_sharpe(1.0, 10, 100, "bhy")
    assert isinstance(res, HaircutSharpeResult)
    field = "haircut"  # attribute assignment via setattr keeps the test type-clean
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(res, field, 0.0)
    assert quantskeptic.haircut_sharpe is haircut_sharpe
    assert 0.0 <= res.haircut_sharpe_ratio <= res.sharpe_ratio
