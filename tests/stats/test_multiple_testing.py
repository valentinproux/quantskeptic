from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import stats

import quantskeptic
from quantskeptic import adjust_pvalues

METHODS = ["bonferroni", "holm", "bh", "bhy"]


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
        bonferroni, holm, bh, bhy = (adjust_pvalues(p, m) for m in METHODS)
        assert np.all(bonferroni >= holm)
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
    assert any_rejection["holm"] == pytest.approx(any_rejection["bonferroni"], abs=1e-12)
    assert any_rejection["bh"] == pytest.approx(alpha, abs=0.012)
    c20 = float(np.sum(1.0 / np.arange(1, 21)))
    assert any_rejection["bhy"] == pytest.approx(alpha / c20, abs=0.008)
    assert float(np.mean(np.any(p <= alpha, axis=1))) == pytest.approx(1 - 0.95**20, abs=0.03)
