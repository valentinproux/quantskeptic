"""Deterministic input-validation sweep over the public API.

Every public function must reject invalid input with a ``ValueError`` (ARCHITECTURE.md,
"Errors"): no ``TypeError`` leaking from NumPy, no silent NaN / inf output, no overflow
warning. Each case below was found by calling every public function with a catalog of bad
values (NaN, +-inf, None, bool, str, complex, empty, wrong shape, values near the float64
limit); the cases marked "regression" returned a value or raised another exception before
the sweep. The hypothesis-based fuzzing pass (``test_fuzz.py``) extended it: its findings
are at the end of the catalog and of this file.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import quantskeptic as qs

_RNG = np.random.default_rng(20261208)
_R = _RNG.normal(0.001, 0.01, 300)
_M = _RNG.normal(0.0, 0.01, (160, 6))
_HUGE = np.array([1e308, -1e308, 1e308, -1e308])  # finite, but the moments overflow
_BIG = np.array([1e100, -1e100, 3e100, 0.0, 2e100])  # finite mean and std, kurtosis overflows

_NON_NUMBERS: list[Any] = [None, "x", True, np.nan, np.inf, -np.inf, 1 + 2j]

# (case id, call); every call must raise ValueError.
_CASES: list[tuple[str, Callable[[], object]]] = [
    # Arrays that are not real numbers (regression: TypeError or silently dropped imaginary
    # part).
    ("sharpe_ratio complex list", lambda: qs.sharpe_ratio([1 + 2j, 1.0, 2.0])),
    ("sharpe_ratio complex array", lambda: qs.sharpe_ratio(np.array([0.1, 0.2, 0.3]) + 1j)),
    ("sharpe_ratio strings", lambda: qs.sharpe_ratio([0.1, 0.2, "a"])),
    ("sharpe_ratio None inside", lambda: qs.sharpe_ratio([0.1, None, 0.2])),
    (
        "deflated_sharpe_ratio_from_trials complex",
        lambda: qs.deflated_sharpe_ratio_from_trials(_M + 1j),
    ),
    (
        "probability_of_backtest_overfitting complex",
        lambda: qs.probability_of_backtest_overfitting(_M + 1j, n_blocks=4),
    ),
    ("adjust_pvalues complex", lambda: qs.adjust_pvalues([0.1 + 0j, 0.2j], "holm")),
    ("adjust_pvalues strings", lambda: qs.adjust_pvalues(["a", "b"], "holm")),
    (
        "haircut_sharpe other_pvalues complex",
        lambda: qs.haircut_sharpe(1.0, 10, 3, "bhy", other_pvalues=[0.1 + 1j, 0.2]),
    ),
    (
        "vectorized_backtest complex positions",
        lambda: qs.vectorized_backtest(np.ones(5) + 1j, np.full(5, 0.01)),
    ),
    (
        "vectorized_backtest string returns",
        lambda: qs.vectorized_backtest(np.ones(3), ["a", "b", "c"]),
    ),
    (
        "probability_of_backtest_overfitting complex metric output",
        lambda: qs.probability_of_backtest_overfitting(
            _M, n_blocks=4, metric=lambda block: block.mean(axis=0) + 1j
        ),
    ),
    # Finite returns whose moments overflow (regression: sharpe_ratio returned 0.0, the
    # moment-based functions blamed "bias-corrected kurtosis nan", with overflow warnings).
    ("sharpe_ratio overflow", lambda: qs.sharpe_ratio(_HUGE)),
    ("sharpe_std_error overflow", lambda: qs.sharpe_std_error(_HUGE)),
    ("probabilistic_sharpe_ratio overflow", lambda: qs.probabilistic_sharpe_ratio(_HUGE)),
    ("sharpe_std_error kurtosis overflow", lambda: qs.sharpe_std_error(_BIG)),
    ("minimum_track_record_length kurtosis overflow", lambda: qs.minimum_track_record_length(_BIG)),
    ("deflated_sharpe_ratio kurtosis overflow", lambda: qs.deflated_sharpe_ratio(_BIG, 10, 0.1)),
    # Scalar results that overflow (regression: returned inf).
    ("annualize_sharpe overflow", lambda: qs.annualize_sharpe(1e308, 252)),
    # Regression: OverflowError (SR ~ 5e-201, so z / SR squared overflows).
    (
        "minimum_track_record_length overflow",
        lambda: qs.minimum_track_record_length([1.0, -1.0, 1e-200, 0.0, 0.0]),
    ),
    ("sharpe_to_tstat overflow", lambda: qs.sharpe_to_tstat(-1e308, 100)),
    ("haircut_sharpe overflow", lambda: qs.haircut_sharpe(1e308, 10, 100, "bhy")),
    # Flags (regression: any truthy value accepted).
    ("tstat_to_pvalue two_sided str", lambda: qs.tstat_to_pvalue(2.0, two_sided="no")),
    ("tstat_to_pvalue two_sided None", lambda: qs.tstat_to_pvalue(2.0, two_sided=None)),
    # Synthetic generators: draws that overflow (regression: inf / NaN output).
    # seed=0 gives 2 overflowing draws out of 10; without a seed no draw overflowed in ~9 %
    # of runs (0.79 ** 10) and the case failed at random.
    (
        "gaussian_returns vol overflow",
        lambda: qs.gaussian_returns(10, vol=1e308, mean=1e308, seed=0),
    ),
    ("noise_strategies vol overflow", lambda: qs.noise_strategies(10, 3, vol=1e308, seed=0)),
    ("student_t_returns vol overflow", lambda: qs.student_t_returns(10, 5.0, vol=1e308, seed=0)),
    ("ar1_returns overflow", lambda: qs.ar1_returns(10, 0.5, mean=1e308, vol=1e308, seed=0)),
    ("skewed_returns vol overflow", lambda: qs.skewed_returns(10, -1.0, vol=1e308, seed=0)),
    ("garch_returns vol overflow", lambda: qs.garch_returns(1000, vol=1e308, seed=0)),
    (
        "correlated_strategies vol overflow",
        lambda: qs.correlated_strategies(10, 3, 0.5, vol=1e308, seed=0),
    ),
    # Found by the hypothesis pass.
    # Regression: adjusted_tstat = inf (log p underflows once t > ~1.9e154).
    ("haircut_sharpe log p underflow", lambda: qs.haircut_sharpe(17631.0, 1e308, 11, "holm")),
    # Regression: overflow RuntimeWarning and inf P&L.
    (
        "vectorized_backtest P&L overflow",
        lambda: qs.vectorized_backtest(np.full((2, 1), 7e107), np.full((2, 1), 2.6e200)),
    ),
    (
        "vectorized_backtest turnover overflow",
        lambda: qs.vectorized_backtest([1e308, -1e308, 1e308], [0.0, 0.0, 0.0]),
    ),
    # Regression: overflow RuntimeWarning in the compounded prices; underflow gave prices 0
    # and flat positions without any error.
    (
        "random_signal_strategies price overflow",
        lambda: qs.random_signal_strategies(np.full(20, 2.6e15), 1, 1, 2),
    ),
    (
        "random_signal_strategies price underflow",
        lambda: qs.random_signal_strategies(np.full(120, -0.999999), 1, 1, 2),
    ),
    # Regression: overflow RuntimeWarning in the sums of squares / sums of the PBO metric.
    (
        "probability_of_backtest_overfitting sharpe overflow",
        lambda: qs.probability_of_backtest_overfitting(
            np.array([[2.7e154, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]), n_blocks=2
        ),
    ),
    (
        "probability_of_backtest_overfitting mean overflow",
        lambda: qs.probability_of_backtest_overfitting(
            np.array([[1e308, 0.0], [1e308, 1.0], [1.0, 0.0], [0.0, 1.0]]),
            n_blocks=2,
            metric="mean",
        ),
    ),
]

# Float parameters that must be finite real numbers (regression where marked in the ids:
# NaN / inf gave NaN or inf output, None / str raised TypeError, True was accepted).
_FLOAT_PARAMS: list[tuple[str, Callable[[Any], object]]] = [
    ("minimum_track_record_length alpha", lambda v: qs.minimum_track_record_length(_R, alpha=v)),
    ("expected_max_sharpe sr_variance", lambda v: qs.expected_max_sharpe(10, v)),
    ("minimum_backtest_length sharpe_ratio", lambda v: qs.minimum_backtest_length(10, v)),
    ("deflated_sharpe_ratio sr_variance", lambda v: qs.deflated_sharpe_ratio(_R, 10, v)),
    ("gaussian_returns mean", lambda v: qs.gaussian_returns(5, mean=v, seed=0)),
    ("gaussian_returns vol", lambda v: qs.gaussian_returns(5, vol=v, seed=0)),
    ("noise_strategies vol", lambda v: qs.noise_strategies(5, 2, vol=v, seed=0)),
    ("student_t_returns df", lambda v: qs.student_t_returns(5, df=v, seed=0)),
    ("student_t_returns mean", lambda v: qs.student_t_returns(5, 5.0, mean=v, seed=0)),
    ("student_t_returns vol", lambda v: qs.student_t_returns(5, 5.0, vol=v, seed=0)),
    ("ar1_returns rho", lambda v: qs.ar1_returns(5, rho=v, seed=0)),
    ("ar1_returns mean", lambda v: qs.ar1_returns(5, 0.5, mean=v, seed=0)),
    ("ar1_returns vol", lambda v: qs.ar1_returns(5, 0.5, vol=v, seed=0)),
    ("skewed_returns skew", lambda v: qs.skewed_returns(5, skew=v, seed=0)),
    ("skewed_returns mean", lambda v: qs.skewed_returns(5, -1.0, mean=v, seed=0)),
    ("skewed_returns vol", lambda v: qs.skewed_returns(5, -1.0, vol=v, seed=0)),
    ("skewed_returns jump_prob", lambda v: qs.skewed_returns(5, -1.0, jump_prob=v, seed=0)),
    ("garch_returns alpha", lambda v: qs.garch_returns(5, alpha=v, seed=0)),
    ("garch_returns beta", lambda v: qs.garch_returns(5, beta=v, seed=0)),
    ("garch_returns mean", lambda v: qs.garch_returns(5, mean=v, seed=0)),
    ("garch_returns vol", lambda v: qs.garch_returns(5, vol=v, seed=0)),
    ("correlated_strategies correlation", lambda v: qs.correlated_strategies(5, 3, v, seed=0)),
    ("correlated_strategies vol", lambda v: qs.correlated_strategies(5, 3, 0.5, vol=v, seed=0)),
    # Already validated before the sweep; kept so that the sweep covers every float parameter.
    ("probabilistic_sharpe_ratio sr_benchmark", lambda v: qs.probabilistic_sharpe_ratio(_R, v)),
    (
        "minimum_track_record_length sr_benchmark",
        lambda v: qs.minimum_track_record_length(_R, sr_benchmark=v),
    ),
    ("annualize_sharpe sharpe_ratio", lambda v: qs.annualize_sharpe(v, 252)),
    ("annualize_sharpe periods_per_year", lambda v: qs.annualize_sharpe(0.1, v)),
    ("sharpe_to_tstat sharpe_ratio", lambda v: qs.sharpe_to_tstat(v, 100)),
    ("sharpe_to_tstat n_periods", lambda v: qs.sharpe_to_tstat(0.1, v)),
    ("tstat_to_pvalue tstat", lambda v: qs.tstat_to_pvalue(v)),
    ("haircut_sharpe sharpe_ratio", lambda v: qs.haircut_sharpe(v, 10, 10, "holm")),
    ("haircut_sharpe years", lambda v: qs.haircut_sharpe(1.0, v, 10, "holm")),
    ("vectorized_backtest cost_bps", lambda v: qs.vectorized_backtest([1.0, 1.0], [0.0, 0.1], v)),
    (
        "random_signal_strategies cost_bps",
        lambda v: qs.random_signal_strategies(_R, 2, max_window=10, cost_bps=v, seed=0),
    ),
    ("PurgedKFold embargo", lambda v: qs.PurgedKFold(embargo=v)),
    ("CombinatorialPurgedCV embargo", lambda v: qs.CombinatorialPurgedCV(embargo=v)),
]


@pytest.mark.parametrize("call", [c for _, c in _CASES], ids=[i for i, _ in _CASES])
def test_invalid_input_raises_value_error(call: Callable[[], object]) -> None:
    # filterwarnings = error (pyproject) also turns any overflow RuntimeWarning into a
    # failure: the overflow must be detected, not reported by NumPy.
    with pytest.raises(ValueError, match=r"\S"):
        call()


@pytest.mark.parametrize("value", _NON_NUMBERS, ids=repr)
@pytest.mark.parametrize("call", [c for _, c in _FLOAT_PARAMS], ids=[i for i, _ in _FLOAT_PARAMS])
def test_float_parameter_rejects_non_finite_and_non_numbers(
    call: Callable[[Any], object], value: Any
) -> None:
    with pytest.raises(ValueError, match=r"\S"):
        call(value)


def test_error_messages_name_the_argument() -> None:
    with pytest.raises(ValueError, match="alpha"):
        qs.minimum_track_record_length(_R, alpha="0.05")
    with pytest.raises(ValueError, match="mean"):
        qs.gaussian_returns(5, mean=np.nan)
    with pytest.raises(ValueError, match="real-valued"):
        qs.sharpe_ratio(np.array([0.1, 0.2, 0.3]) + 0j)
    with pytest.raises(ValueError, match="two_sided"):
        qs.tstat_to_pvalue(1.0, two_sided=1)
    with pytest.raises(ValueError, match="overflow"):
        qs.sharpe_ratio(_HUGE)


# ---------------------------------------------------------------- valid inputs still work


def test_numpy_scalars_and_bools_are_accepted() -> None:
    assert qs.tstat_to_pvalue(2.0, two_sided=np.True_) == qs.tstat_to_pvalue(2.0)
    assert qs.minimum_track_record_length(_R, alpha=np.float32(0.05)) == pytest.approx(
        qs.minimum_track_record_length(_R, alpha=0.05), rel=1e-6
    )
    assert qs.expected_max_sharpe(10, np.int64(1)) == qs.expected_max_sharpe(10, 1.0)
    np.testing.assert_array_equal(
        qs.student_t_returns(5, np.int64(5), mean=np.float64(0.001), seed=3),
        qs.student_t_returns(5, 5.0, mean=0.001, seed=3),
    )


def test_real_valued_object_and_pandas_inputs_are_accepted() -> None:
    obj = np.array([0.01, -0.02, 0.03, 0.0], dtype=object)
    assert qs.sharpe_ratio(obj) == qs.sharpe_ratio(obj.astype(float))
    series = pd.Series([0.01, -0.02, 0.03, 0.0], dtype="Float64")
    assert qs.sharpe_ratio(series) == qs.sharpe_ratio(obj.astype(float))
    # A complex dtype with zero imaginary part is still rejected: the dtype is the contract.
    with pytest.raises(ValueError, match="real-valued"):
        qs.sharpe_ratio(np.array([0.01, -0.02, 0.03]).astype(complex))


def test_nullable_missing_values_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"\S"):
        qs.sharpe_ratio(pd.Series([0.01, None, 0.03, 0.02], dtype="Float64"))


def test_psr_with_extreme_benchmark_returns_the_limit_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert qs.probabilistic_sharpe_ratio(_R, sr_benchmark=1e308) == 0.0
        assert qs.probabilistic_sharpe_ratio(_R, sr_benchmark=-1e308) == 1.0


def test_mintrl_tiny_alpha_is_finite_and_matches_the_normal_quantile() -> None:
    # 1 - 1e-20 rounds to 1.0, so the former ppf(1 - alpha) gave z = inf and MinTRL = inf.
    # On the same returns, (MinTRL - 1) scales with z_alpha^2 (METHODS §5), so the ratio
    # of two MinTRLs is the squared ratio of the one-sided normal quantiles. The quantiles
    # are computed independently of scipy, by Newton's method on log(erfc(z / sqrt 2) / 2).
    def upper_quantile(alpha: float) -> float:
        z = 2.0
        for _ in range(60):
            tail = 0.5 * math.erfc(z / math.sqrt(2.0))
            density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            z += (math.log(tail) - math.log(alpha)) * tail / density
        return z

    base = qs.minimum_track_record_length(_R, alpha=0.05)
    tiny = qs.minimum_track_record_length(_R, alpha=1e-20)
    assert math.isfinite(tiny)
    expected_ratio = (upper_quantile(1e-20) / upper_quantile(0.05)) ** 2
    assert (tiny - 1.0) / (base - 1.0) == pytest.approx(expected_ratio, rel=1e-12)
    assert upper_quantile(1e-20) == pytest.approx(9.2623400897984, rel=1e-13)


def test_generator_streams_are_unchanged_by_the_new_checks() -> None:
    # The checks only read the parameters: the same seed gives the same draws as the
    # direct NumPy recipe documented in each generator.
    rng = np.random.default_rng(11)
    np.testing.assert_array_equal(
        qs.gaussian_returns(6, mean=0.001, vol=0.02, seed=11), rng.normal(0.001, 0.02, 6)
    )
    rng = np.random.default_rng(11)
    np.testing.assert_array_equal(
        qs.noise_strategies(4, 3, vol=0.02, seed=11), rng.normal(0.0, 0.02, (4, 3))
    )


# ---------------------------------------------------------------- found by hypothesis


def _upper_quantile(q: float) -> float:
    """Phi^-1(1 - q) by Newton's method on log(erfc(z / sqrt 2) / 2), independent of scipy."""
    z = 2.0
    for _ in range(80):
        tail = 0.5 * math.erfc(z / math.sqrt(2.0))
        density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        z += (math.log(tail) - math.log(q)) * tail / density
    return z


@pytest.mark.parametrize("n_trials", [2**53 + 1, 2**62, 2**63, 10**30])
def test_expected_max_sharpe_huge_n_trials_is_finite(n_trials: int) -> None:
    # Regression: 1 - 1/N rounds to 1.0 for N > 2**53, so ppf gave inf (and 0 * inf = NaN
    # for sr_variance = 0). Reference: METHODS §6 with independently computed quantiles.
    gamma = 0.5772156649015329
    expected = (1.0 - gamma) * _upper_quantile(1.0 / n_trials) + gamma * _upper_quantile(
        1.0 / (n_trials * math.e)
    )
    assert qs.expected_max_sharpe(n_trials, 1.0) == pytest.approx(expected, rel=1e-12)
    assert qs.expected_max_sharpe(n_trials, 0.0) == 0.0


def test_expected_max_sharpe_unchanged_for_usual_n_trials() -> None:
    # The switch from ppf(1 - 1/N) to isf(1/N) only changes rounding for usual N.
    gamma = 0.5772156649015329
    for n in (2, 10, 100, 1000):
        exact = (1.0 - gamma) * _upper_quantile(1.0 / n) + gamma * _upper_quantile(
            1.0 / (n * math.e)
        )
        assert qs.expected_max_sharpe(n, 1.0) == pytest.approx(exact, rel=1e-13)


def test_bhy_haircut_bound_for_huge_n_tests() -> None:
    # Regression: c(m) summed an m-element array (MemoryError from m ~ 1e9, "math domain
    # error" at 2**63). The bound is min(1, m c(m) p): with c(m) ~ ln m + gamma it reaches 1.
    res = qs.haircut_sharpe(1.0, 10, 2**63, "bhy")
    assert res.adjusted_pvalue == 1.0
    assert res.haircut_sharpe_ratio == 0.0
    # A t-statistic large enough to survive: the adjusted p-value is m c(m) p, with c(m)
    # from the expansion (m > 10**6).
    m = 10**9
    big = qs.haircut_sharpe(3.0, 10, m, "bhy")
    harmonic = math.log(m) + 0.5772156649015329 + 1.0 / (2 * m)
    assert big.adjusted_pvalue == pytest.approx(m * harmonic * big.pvalue, rel=1e-12)
    assert 0.0 < big.haircut_sharpe_ratio < 3.0


def test_harmonic_number_expansion_matches_the_direct_sum() -> None:
    from quantskeptic.stats.multiple_testing import _HARMONIC_SUM_MAX, _harmonic_number

    # Both sides of the switch agree with an exactly rounded sum (math.fsum).
    m = _HARMONIC_SUM_MAX
    direct = math.fsum(1.0 / k for k in range(1, m + 2))
    assert _harmonic_number(m + 1) == pytest.approx(direct, rel=1e-15)
    assert _harmonic_number(m) == pytest.approx(direct - 1.0 / (m + 1), rel=1e-14)
    # Published value: H(10^6) = 14.392726722865723631...
    assert _harmonic_number(10**6) == pytest.approx(14.392726722865723631, rel=1e-14)


def test_tiny_returns_give_the_same_moment_statistics_as_scaled_ones() -> None:
    # Regression: for |r| ~ 1e-81 the fourth moments underflow to 0 and scipy divided by
    # zero (RuntimeWarning). Skewness and kurtosis are scale-invariant and a power-of-two
    # scaling is exact, so the results must be bit-identical.
    scale = 2.0**-280
    for r in (_R, np.array([1.0] + [0.0] * 19), _RNG.standard_t(4, 40)):
        assert qs.sharpe_std_error(r * scale) == qs.sharpe_std_error(r)
        assert qs.probabilistic_sharpe_ratio(r * scale) == qs.probabilistic_sharpe_ratio(r)
        assert qs.deflated_sharpe_ratio(r * scale, 10, 0.01) == qs.deflated_sharpe_ratio(
            r, 10, 0.01
        )
    assert 0.0 < qs.probabilistic_sharpe_ratio(np.array([5.65e-81] + [0.0] * 19)) < 1.0


@pytest.mark.parametrize("exponent", [-520, -600, -1000])
def test_sharpe_statistics_of_subnormal_scale_returns_are_exact(exponent: int) -> None:
    # Regression: squares of |r| ~ 1e-157 lose precision (Sharpe off by 1.5e-7 relative at
    # 2**-520) and underflow to 0 below (false "zero volatility" error); the Lo
    # autocorrelations then divided by zero (ZeroDivisionError).
    scale = 2.0**exponent
    assert qs.sharpe_ratio(_R * scale) == qs.sharpe_ratio(_R)
    assert qs.sharpe_std_error(_R * scale) == qs.sharpe_std_error(_R)
    assert qs.sharpe_std_error(_R * scale, "hac") == qs.sharpe_std_error(_R, "hac")
    assert qs.minimum_track_record_length(_R * scale) == qs.minimum_track_record_length(_R)
    assert qs.annualize_sharpe_lo(_R * scale, 12) == qs.annualize_sharpe_lo(_R, 12)
