"""Tests for White's Reality Check, Hansen's SPA test and StepM."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import quantskeptic as qs
from quantskeptic.stats import data_snooping as ds_module
from quantskeptic.stats.bootstrap import stationary_bootstrap
from quantskeptic.stats.data_snooping import (
    RealityCheckResult,
    SPAResult,
    reality_check,
    superior_predictive_ability,
)

# ---------------------------------------------------------------- independent references


def _hansen_variance(d: np.ndarray, p: float) -> np.ndarray:
    """Hansen (2005) ``omega_hat^2`` with kappa weights on ordinary autocovariances.

    ``omega^2 = gamma(0) + 2 sum_{i=1}^{T-1} kappa(T, i) gamma(i)``,
    ``kappa(T, i) = (1 - i/T)(1 - p)^i + (i/T)(1 - p)^(T - i)``,
    ``gamma(i) = (1/T) sum_{j=1}^{T-i} (d_j - mean)(d_{j+i} - mean)``: a different
    parametrization from the module's circular autocovariances computed by FFT.
    """
    n = d.shape[0]
    c = d - d.mean(axis=0)
    out = (c * c).sum(axis=0) / n
    for i in range(1, n):
        kappa = (1 - i / n) * (1 - p) ** i + (i / n) * (1 - p) ** (n - i)
        out = out + 2 * kappa * (c[: n - i] * c[i:]).sum(axis=0) / n
    return out


def _reference_tests(
    d: np.ndarray, idx: np.ndarray, p: float, restudentize: bool
) -> tuple[float, float, list[float]]:
    """RC and SPA by a direct loop over the resamples ``d[idx[b]]``.

    Written from White (2000) and Hansen (2005) section 2 with Hansen's ``g`` functions
    (``Z*_k = d*_k - g(d̄_k)``), not from the module's recentering terms ``mu``.
    With ``restudentize`` the bootstrap statistics use Hansen's variance of each resample.
    Returns ``(rc_statistic, rc_pvalue, [spa_l, spa_c, spa_u])``.
    """
    n = d.shape[0]
    mean = d.mean(axis=0)
    omega = np.sqrt(_hansen_variance(d, p))
    v = math.sqrt(n) * float(mean.max())
    t_spa = max(0.0, float((math.sqrt(n) * mean / omega).max()))
    bound = -omega * math.sqrt(2 * math.log(math.log(n)) / n)
    g_functions = [np.maximum(mean, 0.0), mean * (mean >= bound), mean]  # l, c, u
    v_star = []
    t_star: list[list[float]] = [[], [], []]
    for row in idx:
        boot_mean = d[row].mean(axis=0)
        v_star.append(math.sqrt(n) * float((boot_mean - mean).max()))
        omega_b = np.sqrt(_hansen_variance(d[row], p)) if restudentize else omega
        for k, g in enumerate(g_functions):
            t_star[k].append(max(0.0, float((math.sqrt(n) * (boot_mean - g) / omega_b).max())))
    rc_p = float(np.mean(np.array(v_star) > v))
    if t_spa == 0.0:
        return v, rc_p, [1.0, 1.0, 1.0]
    return v, rc_p, [float(np.mean(np.array(t) > t_spa)) for t in t_star]


def _ar1(rng: np.random.Generator, n: int, k: int, phi: float) -> np.ndarray:
    e = rng.normal(size=(n, k))
    for t in range(1, n):
        e[t] += phi * e[t - 1]
    return e


# ---------------------------------------------------------------- known values


@pytest.mark.parametrize("restudentize", [True, False])
@pytest.mark.parametrize("mean_block_length", [1.0, 3.0, 7.5])
def test_matches_direct_loop_reference(mean_block_length: float, restudentize: bool) -> None:
    # Same seed, one chunk: the module draws the same indices as stationary_bootstrap.
    rng = np.random.default_rng(5)
    r = _ar1(rng, 80, 6, 0.3) * 0.01
    r[:, 1] += 0.002  # a good strategy
    r[:, 4] -= 0.02  # a clearly poor one (mu^c recenters it)
    b = rng.normal(0.0, 0.005, 80)
    d = r - b[:, None]
    idx = stationary_bootstrap(80, mean_block_length, 400, seed=11)
    v, rc_p, spa = _reference_tests(d, idx, 1.0 / mean_block_length, restudentize)

    rc = reality_check(r, b, mean_block_length, 400, seed=11)
    sp = superior_predictive_ability(r, b, mean_block_length, 400, 11, restudentize)
    assert sp.restudentize == restudentize
    assert rc.statistic == pytest.approx(v, rel=1e-12)
    assert rc.pvalue == rc_p
    assert [sp.pvalue_lower, sp.pvalue, sp.pvalue_upper] == spa
    assert rc.best_index == sp.best_index == 1
    assert 0.0 < rc.pvalue < 1.0  # not a degenerate comparison
    assert sp.pvalue < sp.pvalue_upper  # the poor strategy matters for SPA_u only


def test_reference_case_where_poor_strategy_is_recentered() -> None:
    # Precondition of the previous test, checked: column 4 is below -sqrt(2 log log T).
    rng = np.random.default_rng(5)
    r = _ar1(rng, 80, 6, 0.3) * 0.01
    r[:, 4] -= 0.02
    d = r - rng.normal(0.0, 0.005, 80)[:, None]
    tstat = math.sqrt(80) * d.mean(axis=0) / np.sqrt(_hansen_variance(d, 1 / 3.0))
    assert tstat[4] < -math.sqrt(2 * math.log(math.log(80)))


@pytest.mark.parametrize("p", [1.0, 0.25, 0.05, 1e-3])
def test_bootstrap_variance_equals_hansen_kappa_form(p: float) -> None:
    rng = np.random.default_rng(3)
    d = np.column_stack(
        [rng.normal(size=50), np.cumsum(rng.normal(size=50)), rng.exponential(size=50)]
    )
    np.testing.assert_allclose(
        ds_module._bootstrap_std(d, 1.0 / p) ** 2, _hansen_variance(d, p), rtol=1e-11
    )


def test_bootstrap_variance_matches_monte_carlo() -> None:
    # omega^2 is the exact variance of sqrt(T) * mean(d*) under the stationary bootstrap
    # (Politis & Romano 1994). 200 000 resamples: relative SE of a sample variance
    # ~ sqrt(2 / 200 000) = 0.3 % for near-Gaussian means; tolerance 2 % (~6 SE).
    rng = np.random.default_rng(0)
    d = rng.normal(size=(60, 3))
    d[:, 1] = np.cumsum(d[:, 1]) * 0.3  # strongly persistent column
    idx = stationary_bootstrap(60, 4.0, 200_000, seed=1)
    boot = np.stack([d[idx, k].mean(axis=1) for k in range(3)], axis=1)
    np.testing.assert_allclose(
        60 * boot.var(axis=0), ds_module._bootstrap_std(d, 4.0) ** 2, rtol=0.02
    )


def test_single_strategy_iid_bootstrap_matches_normal_tail() -> None:
    # N = 1, IID bootstrap (L = 1): omega^2 = sigma_hat^2 (ddof 0) exactly, and the bootstrap
    # law of sqrt(T)(mean* - mean) / sigma_hat is ~ N(0, 1) for Gaussian data (T = 400), so
    # every p-value ~ 1 - Phi(t). 20 000 resamples: MC SE ~ 0.002; tolerance 0.01 also
    # covers the O(T^-1/2) skewness term of the bootstrap distribution.
    rng = np.random.default_rng(8)
    r = rng.normal(0.08, 1.0, (400, 1))
    t = math.sqrt(400) * r.mean() / r.std()
    expected = float(stats.norm.sf(t))
    assert 0.01 < expected < 0.2  # a p-value in the interesting range
    rc = reality_check(r, mean_block_length=1.0, n_bootstrap=20_000, seed=2)
    sp = superior_predictive_ability(r, mean_block_length=1.0, n_bootstrap=20_000, seed=2)
    assert rc.statistic == pytest.approx(math.sqrt(400) * r.mean(), rel=1e-12)
    assert sp.statistic == pytest.approx(t, rel=1e-12)
    for pvalue in (rc.pvalue, sp.pvalue, sp.pvalue_lower, sp.pvalue_upper):
        assert pvalue == pytest.approx(expected, abs=0.01)


# ---------------------------------------------------------------- calibration and power


def test_size_at_the_least_favourable_null() -> None:
    # 800 markets of 5 IID N(0, 1) strategies with mean 0 (least favourable configuration),
    # T = 500, B = 199, default block length. Binomial SE of a 5 % rate over 800 markets:
    # 0.0077. Measured over three seeds: RC 0.046-0.061, SPA_c and SPA_u 0.046-0.063.
    # Accept [0.03, 0.075]: about 3 SE on either side. SPA_l is liberal by construction (it
    # treats the sample means as if they were the true ones) and rejects at least as often
    # as SPA_c.
    rng = np.random.default_rng(1)
    rejections = np.zeros(4)
    for _ in range(800):
        r = rng.normal(size=(500, 5))
        rc = reality_check(r, n_bootstrap=199, seed=rng)
        sp = superior_predictive_ability(r, n_bootstrap=199, seed=rng)
        rejections += np.array([rc.pvalue, sp.pvalue, sp.pvalue_upper, sp.pvalue_lower]) <= 0.05
    rc_rate, c_rate, u_rate, l_rate = rejections / 800
    for rate in (rc_rate, c_rate, u_rate):
        assert 0.03 <= rate <= 0.075
    assert l_rate >= c_rate


def test_restudentizing_repairs_the_size_in_short_samples() -> None:
    # 10 IID N(0, 1) strategies with mean 0, T = 100, B = 199, 600 markets; both versions see
    # the same resamples. Dividing every resample by the omega of the original sample ignores
    # the error of that estimate and over-rejects. Measured over three seeds:
    # 0.058-0.073 recomputed, 0.103-0.118 with the original omega.
    # Binomial SE at 5 %: 0.009.
    rng = np.random.default_rng(3)
    fixed = repaired = 0
    for seed in range(600):
        r = rng.normal(size=(100, 10))
        repaired += superior_predictive_ability(r, n_bootstrap=199, seed=seed).pvalue <= 0.05
        fixed += (
            superior_predictive_ability(r, n_bootstrap=199, seed=seed, restudentize=False).pvalue
            <= 0.05
        )
    assert 0.02 <= repaired / 600 <= 0.085
    assert (fixed - repaired) / 600 >= 0.02


def test_constant_resamples_count_against_rejection() -> None:
    # T = 3 IID resamples are constant with probability 3 / 27: their omega* is 0 and their
    # statistic infinite with the sign of the numerator, or 0 for a zero numerator. Row 0
    # and 1 repeated have means below the sample mean, row 2 above it (probability 1 / 27).
    r = np.array([[0.01], [0.02], [0.06]])
    idx = stationary_bootstrap(3, 1.0, 2000, seed=0)
    draws = np.sort(r[idx, 0], axis=1)
    above = np.all(draws == 0.06, axis=1)
    assert 0.02 < above.mean() < 0.06
    # Second recentering: the numerator of the resamples above the mean is exactly 0.
    mu = np.array([[0.0], [-(r - r.mean(axis=0))[2, 0]]])
    boot = ds_module._bootstrap_tstats(r, 1.0, 2000, np.random.default_rng(0), mu)
    np.testing.assert_array_equal(np.isposinf(boot[0, :, 0]), above)
    below = np.all(draws == 0.01, axis=1) | np.all(draws == 0.02, axis=1)
    np.testing.assert_array_equal(np.isneginf(boot[0, :, 0]), below)
    assert np.all(boot[1, above, 0] == 0.0)
    # Below that probability the critical value is infinite and nothing can be rejected.
    res = qs.stepm(r, alpha=0.01, mean_block_length=1.0, n_bootstrap=2000, seed=0)
    assert np.isposinf(res.critical_values).tolist() == [True]
    assert not res.rejected.any()


def test_restudentize_must_be_a_bool() -> None:
    r = np.random.default_rng(16).normal(size=(50, 3))
    for flag in ("yes", 1, None):
        for test in (superior_predictive_ability, qs.stepm):
            with pytest.raises(ValueError, match="restudentize"):
                test(r, restudentize=flag)


def test_power_when_one_strategy_beats_the_benchmark() -> None:
    # One of 5 strategies has mean 0.15 sd (t ~ 3.4 at T = 500): measured power 0.87-0.88
    # for both tests over 150 markets; binomial SE ~ 0.027, so > 0.75 is ~4.5 SE of margin.
    rng = np.random.default_rng(2)
    hits_rc = hits_spa = 0
    for _ in range(150):
        r = rng.normal(size=(500, 5))
        r[:, 2] += 0.15
        rc = reality_check(r, n_bootstrap=199, seed=rng)
        sp = superior_predictive_ability(r, n_bootstrap=199, seed=rng)
        hits_rc += rc.pvalue <= 0.05
        hits_spa += sp.pvalue <= 0.05
    assert hits_rc / 150 > 0.75
    assert hits_spa / 150 > 0.75


def test_poor_strategies_inflate_reality_check_but_not_spa() -> None:
    # Hansen (2005): adding poor alternatives makes the RC p-value larger (they
    # enter its bootstrap maximum as if their mean were 0), while SPA_c recenters them away.
    # 24 markets: 5 strategies (one with mean 0.12 sd) and the same 5 plus 100 strategies
    # with mean -0.3 sd. Measured: mean RC p-value 0.14 -> 0.47; SPA_c unchanged in every
    # market; SPA_u (no recentering) behaves like the RC (mean 0.55).
    rc_before, rc_after, spa_before, spa_after, u_after = [], [], [], [], []
    for seed in range(24):
        rng = np.random.default_rng(seed)
        good = rng.normal(size=(500, 5))
        good[:, 0] += 0.12
        both = np.hstack([good, rng.normal(size=(500, 100)) - 0.3])
        rc_before.append(reality_check(good, n_bootstrap=500, seed=seed).pvalue)
        rc_after.append(reality_check(both, n_bootstrap=500, seed=seed).pvalue)
        spa_before.append(superior_predictive_ability(good, n_bootstrap=500, seed=seed).pvalue)
        sp = superior_predictive_ability(both, n_bootstrap=500, seed=seed)
        spa_after.append(sp.pvalue)
        u_after.append(sp.pvalue_upper)
        assert sp.pvalue <= rc_after[-1]
    assert np.mean(rc_after) - np.mean(rc_before) > 0.2
    assert np.max(np.abs(np.subtract(spa_after, spa_before))) <= 0.01
    assert np.mean(u_after) - np.mean(spa_after) > 0.2


# ---------------------------------------------------------------- properties


@pytest.mark.parametrize("seed", range(8))
def test_pvalue_bounds_are_ordered(seed: int) -> None:
    # mu^l <= mu^c <= mu^u = 0 elementwise, so with common resamples T*_l <= T*_c <= T*_u.
    rng = np.random.default_rng(seed)
    r = _ar1(rng, 120, 8, 0.2) + rng.normal(0.0, 0.25, 8)  # mixed true means
    sp = superior_predictive_ability(r, n_bootstrap=300, seed=seed)
    assert 0.0 <= sp.pvalue_lower <= sp.pvalue <= sp.pvalue_upper <= 1.0


def test_no_strategy_above_benchmark_gives_pvalue_one() -> None:
    # T_SPA = 0: the null cannot be rejected, even when the recentering of the consistent
    # and lower versions pushes every bootstrap maximum below 0.
    rng = np.random.default_rng(4)
    r = rng.normal(-0.5, 1.0, (200, 3))
    assert np.all(r.mean(axis=0) < 0)
    sp = superior_predictive_ability(r, n_bootstrap=200, seed=0)
    assert sp.statistic == 0.0
    assert (sp.pvalue_lower, sp.pvalue, sp.pvalue_upper) == (1.0, 1.0, 1.0)
    assert reality_check(r, n_bootstrap=200, seed=0).pvalue > 0.5


def test_scale_and_benchmark_invariance() -> None:
    rng = np.random.default_rng(6)
    r = _ar1(rng, 150, 4, 0.2) * 0.01 + 0.001
    b = rng.normal(0.0005, 0.01, 150)
    base_rc = reality_check(r, b, n_bootstrap=300, seed=3)
    base_spa = superior_predictive_ability(r, b, n_bootstrap=300, seed=3)
    # Excess returns passed directly are the same test as returns with a benchmark.
    excess = r - b[:, None]
    assert reality_check(excess, n_bootstrap=300, seed=3).pvalue == base_rc.pvalue
    assert superior_predictive_ability(excess, n_bootstrap=300, seed=3) == base_spa
    # Positive rescaling: p-values unchanged, RC statistic in return units scales with it.
    for scale in (8.0, 3.7, 1e-150, 1e150):
        rc = reality_check(r * scale, b * scale, n_bootstrap=300, seed=3)
        sp = superior_predictive_ability(r * scale, b * scale, n_bootstrap=300, seed=3)
        assert rc.pvalue == base_rc.pvalue
        assert rc.statistic == pytest.approx(base_rc.statistic * scale, rel=1e-12)
        assert (sp.pvalue_lower, sp.pvalue, sp.pvalue_upper) == (
            base_spa.pvalue_lower,
            base_spa.pvalue,
            base_spa.pvalue_upper,
        )
        assert sp.statistic == pytest.approx(base_spa.statistic, rel=1e-12)


def test_column_permutation() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 1.0, (200, 5))
    r[:, 1] += 0.2
    perm = [3, 1, 4, 0, 2]
    rc, rc_p = (reality_check(x, n_bootstrap=300, seed=1) for x in (r, r[:, perm]))
    sp, sp_p = (superior_predictive_ability(x, n_bootstrap=300, seed=1) for x in (r, r[:, perm]))
    assert rc_p.pvalue == rc.pvalue
    assert (sp_p.pvalue_lower, sp_p.pvalue, sp_p.pvalue_upper) == (
        sp.pvalue_lower,
        sp.pvalue,
        sp.pvalue_upper,
    )
    assert perm[rc_p.best_index] == rc.best_index == 1
    assert perm[sp_p.best_index] == sp.best_index == 1


def test_seed_reproducibility_and_result_fields() -> None:
    r = pd.DataFrame(np.random.default_rng(9).normal(0.0, 0.01, (100, 3)))
    bench = pd.Series(np.random.default_rng(10).normal(0.0, 0.01, 100))
    rc = reality_check(r, bench, n_bootstrap=50, seed=4)
    assert rc == reality_check(r.to_numpy(), bench.to_numpy(), n_bootstrap=50, seed=4)
    assert isinstance(rc, RealityCheckResult)
    assert rc.n_bootstrap == 50
    assert rc.mean_block_length == pytest.approx(100 ** (1 / 3))
    sp = superior_predictive_ability(r, bench, mean_block_length=2, n_bootstrap=50, seed=4)
    assert isinstance(sp, SPAResult)
    assert isinstance(sp.best_index, int)
    assert isinstance(sp.statistic, float)
    assert sp.mean_block_length == 2.0
    assert sp == superior_predictive_ability(r, bench, 2.0, 50, np.random.default_rng(4))
    assert qs.reality_check is reality_check
    assert qs.superior_predictive_ability is superior_predictive_ability


def test_bootstrap_means_in_several_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Chunking only bounds memory: the chunked means are means of valid resamples, and with
    # one chunk the module reproduces stationary_bootstrap exactly (reference test above).
    rng = np.random.default_rng(12)
    d = rng.normal(size=(30, 2))
    monkeypatch.setattr(ds_module, "_CHUNK_ENTRIES", 70)  # 2 resamples per chunk
    means = ds_module._bootstrap_means(d, 0.5, 7, np.random.default_rng(0))
    assert means.shape == (7, 2)
    assert np.all(means >= d.min(axis=0))
    assert np.all(means <= d.max(axis=0))
    assert len({tuple(row) for row in means}) == 7


# ---------------------------------------------------------------- invalid input


def test_invalid_inputs_raise() -> None:
    rng = np.random.default_rng(13)
    r = rng.normal(size=(50, 3))
    for test in (reality_check, superior_predictive_ability):
        with pytest.raises(ValueError, match="one value per row"):
            test(r, np.zeros(49))
        with pytest.raises(ValueError, match=r"column\(s\) \[1\]"):
            test(r, r[:, 1])  # strategy 1 is the benchmark
        with pytest.raises(ValueError, match="constant"):
            test(np.column_stack([r[:, 0], np.full(50, 0.01)]))
        with pytest.raises(ValueError, match="2-D"):
            test(r[:, 0])
        with pytest.raises(ValueError, match="NaN"):
            test(np.where(r > 2.5, np.nan, r))
        with pytest.raises(ValueError, match="n_bootstrap"):
            test(r, n_bootstrap=0)
        with pytest.raises(ValueError, match="mean_block_length"):
            test(r, mean_block_length=0.5)
        with pytest.raises(ValueError, match="overflow"):
            test(np.column_stack([np.full(4, 1e308), [1e308, 0, 1e308, 0]]), np.full(4, -1e308))
    with pytest.raises(ValueError, match="at least 2 rows"):
        reality_check([[0.1, 0.2]])
    with pytest.raises(ValueError, match="at least 3 rows"):
        superior_predictive_ability([[0.1, 0.2], [0.0, 0.3]])
    with pytest.raises(ValueError, match="too long"):
        superior_predictive_ability(r, mean_block_length=1e300)


def test_reality_check_statistic_overflow() -> None:
    # Finite differentials ~1e308 whose sqrt(T) * mean overflows in return units.
    big = np.column_stack([np.linspace(1.0e308, 1.7e308, 100), np.linspace(1.7e308, 1e308, 100)])
    with pytest.raises(ValueError, match="overflow"):
        reality_check(big, n_bootstrap=10, seed=0)
    # The studentized SPA statistic is unit-free and stays finite.
    assert math.isfinite(superior_predictive_ability(big, n_bootstrap=10, seed=0).statistic)


def test_minimal_valid_sizes() -> None:
    rc = reality_check([[0.1], [-0.2]], n_bootstrap=5, seed=0)
    assert 0.0 <= rc.pvalue <= 1.0
    sp = superior_predictive_ability([[0.1], [-0.2], [0.3]], n_bootstrap=5, seed=0)
    assert 0.0 <= sp.pvalue <= 1.0


# ---------------------------------------------------------------- StepM


def _reference_stepm(
    d: np.ndarray, idx: np.ndarray, p: float, alpha: float, studentize: bool, restud: bool
) -> tuple[np.ndarray, list[float]]:
    """Romano & Wolf (2005) StepM by a direct loop over the resamples ``d[idx[b]]``.

    Critical values are numpy's ``inverted_cdf`` (1 - alpha) quantile of the bootstrap
    maxima over the hypotheses not yet rejected; reject ``H_k`` if ``s_k >= c_j > ...`` and
    ``s_k > 0``, until a step rejects nothing new. With ``restud`` each resample is divided
    by its own standard deviations (Romano & Wolf 2005, section 4).
    """
    n = d.shape[0]
    mean = d.mean(axis=0)
    scale = np.sqrt(_hansen_variance(d, p)) if studentize else np.ones(d.shape[1])
    s = math.sqrt(n) * mean / scale
    scales = [
        np.sqrt(_hansen_variance(d[row], p)) if studentize and restud else scale for row in idx
    ]
    boot = np.array(
        [
            math.sqrt(n) * (d[row].mean(axis=0) - mean) / sc
            for row, sc in zip(idx, scales, strict=True)
        ]
    )
    rejected = np.zeros(d.shape[1], dtype=bool)
    crit = []
    while not rejected.all():
        c = float(np.quantile(boot[:, ~rejected].max(axis=1), 1 - alpha, method="inverted_cdf"))
        crit.append(c)
        new = ~rejected & (s >= c) & (s > 0)
        if not new.any():
            break
        rejected |= new
    return rejected, crit


def _stepping_market() -> np.ndarray:
    # Two good strategies among six; StepM needs three steps here (checked in the test).
    rng = np.random.default_rng(17)
    r = rng.normal(size=(300, 6)) * 0.01
    r[:, 0] += 0.003
    r[:, 1] += 0.0016
    return r


@pytest.mark.parametrize(("studentize", "restud"), [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("mean_block_length", [1.0, 6.0])
def test_stepm_matches_direct_loop_reference(
    studentize: bool, restud: bool, mean_block_length: float
) -> None:
    r = _stepping_market()
    idx = stationary_bootstrap(300, mean_block_length, 400, seed=17)
    rejected, crit = _reference_stepm(r, idx, 1.0 / mean_block_length, 0.05, studentize, restud)
    res = qs.stepm(r, None, 0.05, studentize, mean_block_length, 400, 17, restud)
    assert res.restudentize == (studentize and restud)
    np.testing.assert_array_equal(res.rejected, rejected)
    np.testing.assert_allclose(res.critical_values, crit, rtol=1e-12)
    assert len(crit) >= 2  # at least one step after the first
    assert res.rejected[0]


def test_stepm_steps_down_on_the_stepping_market() -> None:
    res = qs.stepm(_stepping_market(), n_bootstrap=400, seed=17)
    assert len(res.critical_values) >= 3  # two rejection steps, then a final one
    first_step = (res.statistics >= res.critical_values[0]) & (res.statistics > 0)
    assert res.rejected.sum() > first_step.sum()  # stepping down rejected more
    assert np.all(res.rejected[first_step])


@pytest.mark.parametrize("seed", range(30))
def test_stepm_first_step_is_the_single_step_test(seed: int) -> None:
    # Same seed => same resamples: StepM rejects something iff the RC (unstudentized) or
    # SPA_u (studentized) p-value is <= alpha and the best sample mean is positive.
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 1.0, (200, 5)) + rng.normal(0.0, 0.12, 5)
    rc = reality_check(r, n_bootstrap=300, seed=seed)
    sp = superior_predictive_ability(r, n_bootstrap=300, seed=seed)
    basic = qs.stepm(r, studentize=False, n_bootstrap=300, seed=seed)
    stud = qs.stepm(r, studentize=True, n_bootstrap=300, seed=seed)
    assert basic.rejected.any() == (rc.pvalue <= 0.05 and rc.statistic > 0)
    assert stud.rejected.any() == (sp.pvalue_upper <= 0.05)
    if rc.pvalue <= 0.05 and rc.statistic > 0:
        assert basic.rejected[rc.best_index]
    assert np.all(np.diff(basic.critical_values) <= 0)
    assert np.all(np.diff(stud.critical_values) <= 0)


def test_stepm_first_step_cases_both_occur() -> None:
    # Precondition of the parametrized test above: both outcomes are exercised.
    outcomes = set()
    for seed in range(30):
        rng = np.random.default_rng(seed)
        r = rng.normal(0.0, 1.0, (200, 5)) + rng.normal(0.0, 0.12, 5)
        outcomes.add(bool(qs.stepm(r, studentize=False, n_bootstrap=300, seed=seed).rejected.any()))
    assert outcomes == {True, False}


@pytest.mark.parametrize("studentize", [True, False])
def test_stepm_familywise_error_under_a_partial_null(studentize: bool) -> None:
    # 8 strategies: 2 beat the benchmark (0.2 and 0.12 sd), 4 on the boundary (mean 0) and
    # 2 below it; T = 500, B = 199, 600 markets. FWER = P(any of the 6 true nulls rejected).
    # Measured over two seeds: 0.033-0.048 studentized, 0.028-0.035 basic; binomial SE at
    # 0.05 is 0.009, so <= 0.075 allows ~3 SE of Monte Carlo noise. Under the complete
    # null the rejection rate equals that of the single-step test (measured 0.06 at
    # T = 500 and 2 000, same as SPA_u / RC). Power: share of the 2 false nulls rejected,
    # measured 0.78-0.80; > 0.7 leaves ~6 SE of margin.
    mu = np.array([0.2, 0.12, 0.0, 0.0, 0.0, 0.0, -0.1, -0.3])
    rng = np.random.default_rng(1)
    false_rejections = 0
    power = 0.0
    for _ in range(600):
        r = rng.normal(size=(500, 8)) + mu
        res = qs.stepm(r, studentize=studentize, n_bootstrap=199, seed=rng)
        false_rejections += bool(res.rejected[2:].any())
        power += res.rejected[:2].mean()
    assert false_rejections / 600 <= 0.075
    assert power / 600 > 0.7


def test_stepm_no_positive_differential_and_all_rejected() -> None:
    rng = np.random.default_rng(14)
    bad = rng.normal(-0.5, 1.0, (200, 3))
    res = qs.stepm(bad, n_bootstrap=200, seed=0)
    assert not res.rejected.any()
    assert len(res.critical_values) == 1
    good = rng.normal(1.0, 1.0, (200, 3))
    res = qs.stepm(good, n_bootstrap=200, seed=0)
    assert res.rejected.all()
    assert res.rejected.dtype == bool


def test_stepm_units_invariance_and_fields() -> None:
    r = _stepping_market()
    b = np.random.default_rng(15).normal(0.0, 0.002, 300)
    base = qs.stepm(r, b, studentize=False, n_bootstrap=300, seed=2)
    assert base.statistics == pytest.approx(math.sqrt(300) * (r - b[:, None]).mean(axis=0))
    for scale in (4.0, 3.7, 1e-150):
        res = qs.stepm(r * scale, b * scale, studentize=False, n_bootstrap=300, seed=2)
        np.testing.assert_array_equal(res.rejected, base.rejected)
        np.testing.assert_allclose(res.statistics, base.statistics * scale, rtol=1e-12)
        np.testing.assert_allclose(res.critical_values, base.critical_values * scale, rtol=1e-12)
        stud = qs.stepm(r * scale, b * scale, n_bootstrap=300, seed=2)
        ref = qs.stepm(r, b, n_bootstrap=300, seed=2)
        np.testing.assert_array_equal(stud.rejected, ref.rejected)
        np.testing.assert_allclose(stud.statistics, ref.statistics, rtol=1e-12)
    res = qs.stepm(pd.DataFrame(r), pd.Series(b), alpha=0.1, n_bootstrap=50, seed=3)
    assert isinstance(res, qs.StepMResult)
    assert (res.alpha, res.studentize, res.n_bootstrap) == (0.1, True, 50)
    assert res.mean_block_length == pytest.approx(300 ** (1 / 3))
    assert res.statistics.shape == res.rejected.shape == (6,)
    np.testing.assert_array_equal(qs.stepm(r, b, 0.1, True, None, 50, 3).rejected, res.rejected)


def test_stepm_invalid_inputs() -> None:
    r = np.random.default_rng(16).normal(size=(50, 3))
    for alpha in (0.0, 1.0, math.nan, "0.05", True):
        with pytest.raises(ValueError, match="alpha"):
            qs.stepm(r, alpha=alpha)
    for flag in ("yes", 1, None):
        with pytest.raises(ValueError, match="studentize"):
            qs.stepm(r, studentize=flag)
    with pytest.raises(ValueError, match="too long"):
        qs.stepm(r, mean_block_length=1e300)
    with pytest.raises(ValueError, match="constant"):
        qs.stepm(r, r[:, 2])
    big = np.column_stack([np.linspace(1.0e308, 1.7e308, 100), np.linspace(1.7e308, 1e308, 100)])
    with pytest.raises(ValueError, match="overflow"):
        qs.stepm(big, studentize=False, n_bootstrap=10, seed=0)
    assert qs.stepm(big, n_bootstrap=10, seed=0).statistics.shape == (2,)


def test_stepm_ties_follow_the_reality_check_pvalue_convention() -> None:
    # T = 2, IID bootstrap: resample means are 0, 1.5 or 3, so the bootstrap maximum
    # sqrt(T)(mean* - mean) equals the statistic sqrt(T) * 1.5 exactly in ~1/4 of the
    # resamples. RC: #{V* > V} = 0, p = 0 <= alpha, so the step must reject on s >= c.
    r = np.array([[0.0], [3.0]])
    rc = reality_check(r, mean_block_length=1.0, n_bootstrap=400, seed=0)
    res = qs.stepm(r, studentize=False, mean_block_length=1.0, n_bootstrap=400, seed=0)
    assert rc.pvalue == 0.0
    assert res.critical_values[0] == res.statistics[0]  # the tie
    assert res.rejected[0]


def test_stepm_never_rejects_a_negative_sample_mean() -> None:
    # With alpha = 0.95 the critical value of the max of 3 centred statistics is negative
    # (checked), below the statistic of a strategy slightly worse than the benchmark.
    rng = np.random.default_rng(18)
    r = rng.normal(0.0, 1.0, (400, 3))
    r -= r.mean(axis=0) + np.array([0.01, 0.5, 0.5])  # sample means exactly -0.01, -0.5
    res = qs.stepm(r, alpha=0.95, n_bootstrap=400, seed=1)
    assert res.critical_values[0] < res.statistics[0] < 0.0
    assert not res.rejected.any()


# ---------------------------------------------------- StepM adjusted p-values


def _reference_adjusted_pvalues(
    d: np.ndarray, idx: np.ndarray, p: float, studentize: bool
) -> np.ndarray:
    """Smallest level at which the direct-loop StepM rejects each hypothesis.

    Bootstrap p-values are multiples of ``1/B``, and ``p <= (m + 0.5)/B`` iff ``p <= m/B``,
    so the adjusted p-value is the smallest ``m/B`` at which the reference StepM run at
    level ``(m + 0.5)/B`` rejects (1 if it never does). Independent of the sorted
    running-maximum formula of Romano & Wolf (2016) used by the library.
    """
    n_boot = idx.shape[0]
    adjusted = np.ones(d.shape[1])
    for m in range(n_boot - 1, -1, -1):
        rejected, _ = _reference_stepm(d, idx, p, (m + 0.5) / n_boot, studentize, False)
        adjusted[rejected] = m / n_boot
    return adjusted


@pytest.mark.parametrize("studentize", [True, False])
def test_stepm_adjusted_pvalues_match_the_smallest_rejecting_level(studentize: bool) -> None:
    r = _stepping_market()
    idx = stationary_bootstrap(300, 4.0, 100, seed=21)
    expected = _reference_adjusted_pvalues(r, idx, 0.25, studentize)
    # The adjusted p-values only see the matrix of bootstrap statistics, checked in
    # test_stepm_matches_direct_loop_reference; the faster version is enough here.
    res = qs.stepm(
        r,
        studentize=studentize,
        mean_block_length=4.0,
        n_bootstrap=100,
        seed=21,
        restudentize=False,
    )
    np.testing.assert_array_equal(res.adjusted_pvalues, expected)
    assert 0 < np.sum(expected < 1) < 6  # some, not all, hypotheses are ever rejected


@pytest.mark.parametrize("seed", range(20))
def test_stepm_rejected_equals_adjusted_pvalues_below_alpha(seed: int) -> None:
    # The adjusted p-values do not depend on alpha, and StepM at any level rejects exactly
    # the hypotheses with adjusted p-value <= alpha. The best strategy's adjusted p-value
    # is the single-step p-value: RC (basic) or SPA_u (studentized), with the same seed.
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 1.0, (150, 6)) + rng.normal(0.0, 0.15, 6)
    rc = reality_check(r, n_bootstrap=100, seed=seed)
    sp = superior_predictive_ability(r, n_bootstrap=100, seed=seed)
    for studentize, single_step in ((False, rc.pvalue), (True, sp.pvalue_upper)):
        base = qs.stepm(r, studentize=studentize, n_bootstrap=100, seed=seed)
        p_adj = base.adjusted_pvalues
        for alpha in (0.01, 0.05, 0.1, 0.29, 0.5, 0.57, 0.95):
            res = qs.stepm(r, alpha=alpha, studentize=studentize, n_bootstrap=100, seed=seed)
            np.testing.assert_array_equal(res.adjusted_pvalues, p_adj)
            np.testing.assert_array_equal(res.rejected, p_adj <= alpha)
        best = int(np.argmax(base.statistics))
        assert p_adj[best] == (single_step if base.statistics[best] > 0 else 1.0)
        # Larger statistic => smaller or equal adjusted p-value; values on the 1/B grid.
        by_stat = p_adj[np.argsort(-base.statistics, kind="stable")]
        assert np.all(np.diff(by_stat) >= 0)
        np.testing.assert_array_equal(p_adj, np.round(p_adj * 100) / 100)
        assert np.all((p_adj >= 0) & (p_adj <= 1))


def test_stepm_level_uses_the_pvalue_share_not_a_rounded_count() -> None:
    # alpha * B = 0.29 * 100 = 28.999... in floating point: comparing the count of
    # exceedances (29) with it would not reject, although the RC p-value 29/100 <= 0.29.
    rng = np.random.default_rng(88)
    r = rng.normal(0.0, 1.0, (100, 3)) + 0.1
    rc = reality_check(r, n_bootstrap=100, seed=88)
    assert rc.pvalue == 0.29  # precondition, found by search
    res = qs.stepm(r, studentize=False, alpha=0.29, n_bootstrap=100, seed=88)
    assert res.rejected[rc.best_index]
    assert res.adjusted_pvalues[rc.best_index] == 0.29


def test_stepm_adjusted_pvalues_ties_negatives_and_units() -> None:
    # Exact tie (two identical columns): equal adjusted p-values, rejected together.
    r = _stepping_market()
    tied = np.column_stack([r[:, 0], r])
    res = qs.stepm(tied, studentize=False, n_bootstrap=200, seed=4)
    assert res.adjusted_pvalues[0] == res.adjusted_pvalues[1]
    assert res.rejected[0] == res.rejected[1]
    # Bootstrap maxima equal to the statistic do not count (strict ">", as the RC p-value):
    # the T = 2 market of the StepM tie test has RC p-value 0 with ~1/4 exact ties.
    two = np.array([[0.0], [3.0]])
    res = qs.stepm(two, studentize=False, mean_block_length=1.0, n_bootstrap=400, seed=0)
    assert res.critical_values[0] == res.statistics[0]
    assert res.adjusted_pvalues[0] == 0.0
    # Non-positive statistics: adjusted p-value 1 even at alpha = 0.95.
    rng = np.random.default_rng(18)
    bad = rng.normal(0.0, 1.0, (400, 3))
    bad -= bad.mean(axis=0) + np.array([0.01, 0.5, 0.5])
    np.testing.assert_array_equal(
        qs.stepm(bad, alpha=0.95, n_bootstrap=400, seed=1).adjusted_pvalues, np.ones(3)
    )
    # Unchanged by the units of the returns (both versions).
    for studentize in (True, False):
        base = qs.stepm(r, studentize=studentize, n_bootstrap=200, seed=5)
        scaled = qs.stepm(r * 1e-150, studentize=studentize, n_bootstrap=200, seed=5)
        np.testing.assert_array_equal(scaled.adjusted_pvalues, base.adjusted_pvalues)
        assert base.adjusted_pvalues.shape == (6,)
        assert base.adjusted_pvalues.dtype == np.float64


def test_pandas_benchmark_with_another_index_is_refused() -> None:
    # Pairing by position would compare each strategy with the benchmark of another period.
    rng = np.random.default_rng(29)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, (40, 3)), index=pd.RangeIndex(40))
    benchmark = pd.Series(rng.normal(0.0, 0.01, 40), index=pd.RangeIndex(40))
    for test in (reality_check, superior_predictive_ability, qs.stepm):
        with pytest.raises(ValueError, match="different indexes"):
            test(returns, benchmark.iloc[::-1], seed=0)
        with pytest.raises(ValueError, match="different indexes"):
            test(returns, benchmark.set_axis(range(1, 41)), seed=0)
        # Equal indexes, or a plain array on either side, are still paired by position.
        aligned = test(returns, benchmark, n_bootstrap=50, seed=0)
        positional = test(returns.to_numpy(), benchmark, n_bootstrap=50, seed=0)
        field = "statistics" if test is qs.stepm else "statistic"
        assert np.array_equal(getattr(aligned, field), getattr(positional, field))
