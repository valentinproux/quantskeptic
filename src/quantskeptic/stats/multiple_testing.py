"""Multiple-testing corrections of p-values (FWER and FDR) and Sharpe ratio haircuts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy import special, stats

from quantskeptic._validation import as_float_array, check_bool, check_finite_float, check_int

__all__ = [
    "HaircutSharpeResult",
    "adjust_pvalues",
    "haircut_sharpe",
    "sharpe_to_tstat",
    "tstat_to_pvalue",
]

AdjustMethod: TypeAlias = Literal["bonferroni", "sidak", "holm", "bh", "bhy"]

_METHODS: tuple[str, ...] = ("bonferroni", "sidak", "holm", "bh", "bhy")


def adjust_pvalues(pvalues: npt.ArrayLike, method: AdjustMethod) -> npt.NDArray[np.float64]:
    """Adjust p-values for multiple testing.

    With ``m`` p-values sorted increasingly, ``p_(1) <= ... <= p_(m)``, the adjusted
    p-values are:

    - ``"bonferroni"`` (family-wise error rate): ``min(1, m * p_i)``.
    - ``"sidak"`` (FWER, single-step): ``1 - (1 - p_i)^m``, the probability that the
      smallest of ``m`` independent null p-values is at most ``p_i``. Exact for independent
      tests and slightly less strict than Bonferroni; under an arbitrary dependence it can
      fail to control the FWER, unlike Bonferroni and Holm.
    - ``"holm"`` (FWER, step-down): ``p~_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))``.
    - ``"bh"`` (Benjamini–Hochberg, false discovery rate under independence or positive
      dependence, step-up): ``p~_(i) = min_{j >= i} min(1, m / j * p_(j))``.
    - ``"bhy"`` (Benjamini–Hochberg–Yekutieli, FDR under arbitrary dependence):
      as ``"bh"`` with ``m`` replaced by ``m * c(m)``, ``c(m) = sum_{k=1}^{m} 1 / k``.

    Rejecting every hypothesis whose adjusted p-value is ``<= alpha`` controls the FWER
    (Bonferroni, Holm, and Sidak for independent tests) or the FDR (BH, BHY) at
    level ``alpha``. Harvey & Liu (2015) use these corrections to haircut Sharpe ratios
    found by searching over many strategies.

    Parameters
    ----------
    pvalues : array-like of shape (m,)
        Raw p-values in [0, 1], one per hypothesis (at least one, no NaN).
    method : {"bonferroni", "sidak", "holm", "bh", "bhy"}
        Correction to apply. There is no default: FWER and FDR control answer different
        questions, so the choice is left explicit.

    Returns
    -------
    numpy.ndarray of shape (m,)
        Adjusted p-values in [0, 1], in the order of the input. They are never smaller
        than the raw p-values, and tied raw p-values get tied adjusted p-values.

    Raises
    ------
    ValueError
        If ``pvalues`` is not real-valued or not 1-D, is empty, contains NaN or values
        outside [0, 1], or if ``method`` is unknown.

    References
    ----------
    Sidak, Z. (1967). Rectangular Confidence Regions for the Means of Multivariate Normal
    Distributions. JASA 62(318).
    Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure.
    Scandinavian Journal of Statistics 6(2).
    Benjamini, Y. & Hochberg, Y. (1995). Controlling the False Discovery Rate: A
    Practical and Powerful Approach to Multiple Testing. JRSS B 57(1).
    Benjamini, Y. & Yekutieli, D. (2001). The Control of the False Discovery Rate in
    Multiple Testing under Dependency. Annals of Statistics 29(4), Theorem 1.3.
    Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of Portfolio Management 42(1),
    Eq. (4) for ``"sidak"``.

    Examples
    --------
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="bonferroni").round(4).tolist()
    [0.03, 0.12, 0.09]
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="sidak").round(4).tolist()
    [0.0297, 0.1153, 0.0873]
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="holm").round(4).tolist()
    [0.03, 0.06, 0.06]
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="bh").round(4).tolist()
    [0.03, 0.04, 0.04]

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
    p = as_float_array(pvalues, "pvalues")
    if p.ndim != 1:
        raise ValueError(f"pvalues must be 1-D, got an array with shape {p.shape}.")
    m = p.shape[0]
    if m == 0:
        raise ValueError("pvalues must contain at least one p-value.")
    if not np.all((p >= 0.0) & (p <= 1.0)):  # also rejects NaN
        raise ValueError("pvalues must be in [0, 1] and contain no NaN.")

    if method == "bonferroni":
        bonferroni: npt.NDArray[np.float64] = np.minimum(1.0, m * p)
        return bonferroni
    if method == "sidak":
        if m == 1:
            return p.copy()  # exact, without the log1p / expm1 round trip
        with np.errstate(divide="ignore"):  # p = 1 gives log(0) = -inf, hence exactly 1
            sidak: npt.NDArray[np.float64] = -np.expm1(m * np.log1p(-p))
        return sidak

    # Stable sort so that the mapping back to input order is deterministic.
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    rank = np.arange(1, m + 1, dtype=np.float64)
    if method == "holm":
        # Step-down: running maximum from the smallest p-value upwards.
        adjusted_sorted = np.maximum.accumulate(np.minimum(1.0, (m - rank + 1.0) * sorted_p))
    else:
        scale = float(m)
        if method == "bhy":
            scale *= float(np.sum(1.0 / rank))  # c(m), Benjamini & Yekutieli (2001)
        # Step-up: running minimum from the largest p-value downwards.
        raw = np.minimum(1.0, scale / rank * sorted_p)
        adjusted_sorted = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


# Above this size c(m) comes from its asymptotic expansion instead of an m-element sum.
_HARMONIC_SUM_MAX = 10**6


def _harmonic_number(m: int) -> float:
    """Return ``c(m) = sum_{k=1}^{m} 1 / k`` without allocating ``m`` floats for large ``m``.

    Up to ``10**6`` terms the sum is computed directly. Beyond, the Euler–Maclaurin
    expansion ``ln m + gamma + 1/(2m) - 1/(12 m^2) + 1/(120 m^4)`` is used: its error is
    below ``1/(252 m^6) < 1e-38`` there, far under float64 resolution, and it stays finite
    for any ``m`` (the direct sum needs ``8 m`` bytes, i.e. fails from ``m`` ~ 1e9).
    """
    if m <= _HARMONIC_SUM_MAX:
        return float(np.sum(1.0 / np.arange(1, m + 1)))
    x = float(m)
    return (
        math.log(x)
        + float(np.euler_gamma)
        + 1.0 / (2.0 * x)
        - 1.0 / (12.0 * x**2)
        + 1.0 / (120.0 * x**4)
    )


def _log_sidak(log_p: float, m: int) -> float:
    """Return ``log(1 - (1 - p)^m)`` from ``log p``, for any ``p`` in (0, 1] and ``m >= 1``.

    With ``lam = -m log(1 - p)`` the result is ``log(1 - exp(-lam))``. Working with
    ``log lam`` keeps it finite when ``p`` underflows or ``m`` exceeds the float range.
    """
    p = math.exp(log_p)
    if p >= 1.0:
        return 0.0
    # Below 1e-17, -log(1 - p) = p to float64 precision (and p itself may underflow).
    log_lam = math.log(m) + (log_p if p < 1e-17 else math.log(-math.log1p(-p)))
    if log_lam < -40.0:
        return log_lam  # 1 - exp(-lam) = lam to float64 precision
    if log_lam > 40.0:
        return 0.0  # exp(-lam) underflows
    return math.log(-math.expm1(-math.exp(log_lam)))


def sharpe_to_tstat(sharpe_ratio: float, n_periods: float) -> float:
    """Convert a Sharpe ratio into the t-statistic of a zero-mean test.

    ``t = SR * sqrt(n)`` where ``SR`` and ``n`` use the same period: an annualized
    Sharpe ratio with a track record in years, or a monthly Sharpe ratio with a number of
    months. The conversion assumes IID returns; under serial correlation annualize with
    :func:`annualize_sharpe_lo` first.

    Parameters
    ----------
    sharpe_ratio : float
        Sharpe ratio (any sign) measured per period of the unit of ``n_periods``.
    n_periods : float
        Length of the track record in that unit (``> 0``, may be fractional).

    Returns
    -------
    float
        The t-statistic.

    Raises
    ------
    ValueError
        If ``sharpe_ratio`` is not finite, ``n_periods`` is not a finite positive number,
        or the t-statistic overflows float64.

    References
    ----------
    Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of Portfolio Management 42(1),
    Eq. (1)-(2) and footnote 21.

    Examples
    --------
    >>> round(sharpe_to_tstat(0.75, 20), 4)  # annual SR 0.75 over 20 years
    3.3541

    """
    sr = check_finite_float(sharpe_ratio, "sharpe_ratio")
    n = check_finite_float(n_periods, "n_periods")
    if n <= 0.0:
        raise ValueError(f"n_periods must be positive, got {n_periods!r}.")
    tstat = sr * math.sqrt(n)
    if not math.isfinite(tstat):
        raise ValueError(
            f"the t-statistic overflows float64 (sharpe_ratio={sharpe_ratio!r}, "
            f"n_periods={n_periods!r})."
        )
    return tstat


def tstat_to_pvalue(tstat: float, two_sided: bool = True) -> float:
    """P-value of a t-statistic under the standard normal null distribution.

    Two-sided: ``p = 2 * (1 - Phi(|t|))``; one-sided (alternative ``mean > 0``):
    ``p = 1 - Phi(t)``. Harvey & Liu (2015) use the two-sided test because a long-short
    strategy can always be reversed. The normal distribution (rather than Student-t with
    ``T - 1`` degrees of freedom) is the large-sample approximation; it reproduces the
    paper's worked examples.

    Parameters
    ----------
    tstat : float
        The t-statistic (finite).
    two_sided : bool, default True
        Two-sided (default) or one-sided upper-tail p-value.

    Returns
    -------
    float
        The p-value in [0, 1].

    Raises
    ------
    ValueError
        If ``tstat`` is not finite or ``two_sided`` is not a bool.

    References
    ----------
    Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of Portfolio Management 42(1),
    Eq. (3).

    Examples
    --------
    >>> round(tstat_to_pvalue(1.959963984540054), 6)
    0.05
    >>> round(tstat_to_pvalue(1.6448536269514722, two_sided=False), 6)
    0.05

    """
    t = check_finite_float(tstat, "tstat")
    if check_bool(two_sided, "two_sided"):
        return min(1.0, 2.0 * float(stats.norm.sf(abs(t))))
    return float(stats.norm.sf(t))


def _pvalue_to_tstat(pvalue: float) -> float:
    """Inverse of the two-sided :func:`tstat_to_pvalue` (non-negative t)."""
    return float(stats.norm.isf(pvalue / 2.0))


@dataclass(frozen=True)
class HaircutSharpeResult:
    """Result of :func:`haircut_sharpe`.

    Attributes
    ----------
    sharpe_ratio : float
        Observed annualized Sharpe ratio.
    haircut_sharpe_ratio : float
        Multiple-testing-adjusted annualized Sharpe ratio, in [0, ``sharpe_ratio``].
    haircut : float
        Relative haircut ``1 - haircut_sharpe_ratio / sharpe_ratio``, in [0, 1].
    tstat : float
        t-statistic of the observed Sharpe ratio, ``SR * sqrt(years)``.
    pvalue : float
        Two-sided single-test p-value of ``tstat``.
    adjusted_pvalue : float
        p-value adjusted for ``n_tests`` tests with ``method``.
    adjusted_tstat : float
        t-statistic whose two-sided p-value is ``adjusted_pvalue``.
    n_tests : int
        Number of tests ``m`` (including this strategy).
    method : str
        Multiple-testing correction used.

    """

    sharpe_ratio: float
    haircut_sharpe_ratio: float
    haircut: float
    tstat: float
    pvalue: float
    adjusted_pvalue: float
    adjusted_tstat: float
    n_tests: int
    method: str


def haircut_sharpe(
    sharpe_ratio: float,
    years: float,
    n_tests: int,
    method: AdjustMethod,
    other_pvalues: npt.ArrayLike | None = None,
) -> HaircutSharpeResult:
    """Haircut a Sharpe ratio for multiple testing (Harvey & Liu 2015).

    The annualized Sharpe ratio is converted into a t-statistic ``t = SR * sqrt(years)``
    and a two-sided p-value ``p``; ``p`` is adjusted for ``m = n_tests`` tests with
    :func:`adjust_pvalues`; the adjusted p-value is converted back into a t-statistic
    ``t_adj`` and a haircut Sharpe ratio ``HSR = t_adj / sqrt(years)``. The haircut is
    ``1 - HSR / SR``.

    The adjusted p-value of one strategy depends on the p-values of the other ``m - 1``
    tests (except for Bonferroni and Sidak). If ``other_pvalues`` is given, the ``m`` p-values are
    adjusted jointly, as in the paper. If not, the other tests are treated as unknown and
    the largest possible adjusted p-value is used (all other p-values equal to 1), which
    gives ``min(1, m p)`` for Bonferroni, Holm and BH and ``min(1, m c(m) p)`` for BHY:
    an upper bound on the adjusted p-value, so a conservative (largest) haircut. For
    Bonferroni it is exact, as is ``1 - (1 - p)^m`` for Sidak, and for Holm it
    is exact when this strategy has the smallest p-value of the family (the usual case: the best
    backtest is the one reported).
    ``"sidak"`` is the paper's formula for independent tests (its headline example); variants
    of one strategy are rarely independent, and Holm or Bonferroni does not need that.
    Harvey & Liu instead simulate the other tests from the Harvey, Liu & Zhu (2016)
    model; that simulation is not implemented. Because the HLZ
    model assumes that many of the other strategies are genuine discoveries (small
    p-values), the paper's BH/BHY haircuts are much smaller than this bound: pass the
    other tests' p-values whenever they are available.

    The conversion assumes IID returns and uses the normal approximation of
    :func:`tstat_to_pvalue`; under serial correlation pass the Sharpe ratio annualized by
    :func:`annualize_sharpe_lo`.

    Parameters
    ----------
    sharpe_ratio : float
        Observed annualized Sharpe ratio (``> 0``: the haircut is only defined for a
        positive Sharpe ratio).
    years : float
        Length of the track record in years (``> 0``, may be fractional).
    n_tests : int
        Number of strategies tested, including this one (``>= 1``).
    method : {"bonferroni", "sidak", "holm", "bh", "bhy"}
        Multiple-testing correction, see :func:`adjust_pvalues`. Harvey & Liu recommend
        BHY or Holm over Bonferroni.
    other_pvalues : array-like of shape (n_tests - 1,), optional
        Two-sided p-values of the other tests, if known.

    Returns
    -------
    HaircutSharpeResult
        Haircut Sharpe ratio, haircut and the intermediate statistics.

    Raises
    ------
    ValueError
        If an argument is out of range or not finite, if ``other_pvalues`` does not have
        ``n_tests - 1`` entries in [0, 1], if the t-statistic is so large that its
        p-value underflows while ``other_pvalues`` is given, or so large (> ~1.9e154)
        that even its log p-value underflows.

    References
    ----------
    Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of Portfolio Management 42(1),
    Eq. (4)-(5) and Appendix.
    Harvey, C. R., Liu, Y. & Zhu, H. (2016). ... and the Cross-Section of Expected
    Returns. Review of Financial Studies 29(1).

    Examples
    --------
    >>> res = haircut_sharpe(0.75, years=20, n_tests=200, method="bonferroni")
    >>> round(res.pvalue, 6), round(res.haircut_sharpe_ratio, 4), round(res.haircut, 4)
    (0.000796, 0.3148, 0.5803)
    >>> res = haircut_sharpe(0.75, years=20, n_tests=200, method="sidak")  # paper: 0.15, 0.32
    >>> round(res.adjusted_pvalue, 4), round(res.haircut_sharpe_ratio, 4)
    (0.1473, 0.3241)

    """
    sr = check_finite_float(sharpe_ratio, "sharpe_ratio")
    if sr <= 0.0:
        raise ValueError(
            f"sharpe_ratio must be positive to define a haircut, got {sharpe_ratio!r}."
        )
    n_years = check_finite_float(years, "years")
    if n_years <= 0.0:
        raise ValueError(f"years must be positive, got {years!r}.")
    t = sharpe_to_tstat(sr, n_years)  # Harvey & Liu (2015) footnote 21; overflow raises
    m = check_int(n_tests, "n_tests", 1, maximum=None)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")

    # Work with log p-values so that very large t-statistics keep a finite haircut
    # instead of underflowing to p = 0 (and t_adj = inf).
    log_p = math.log(2.0) + float(stats.norm.logsf(t))
    if not math.isfinite(log_p):
        # Even log p underflows (t > ~1.9e154, where t^2 / 2 overflows): the adjusted
        # t-statistic would be returned as inf (overflow raises).
        raise ValueError(
            f"t-statistic {t:.3g} is too large: even its log p-value underflows; "
            "check sharpe_ratio and years."
        )
    if other_pvalues is None:
        # Upper bound over the unknown p-values of the other tests (all set to 1).
        # Bonferroni and Sidak do not depend on them.
        if method == "sidak":
            log_adj = _log_sidak(log_p, m)
        else:
            log_mult = math.log(m)
            if method == "bhy":
                log_mult += math.log(_harmonic_number(m))
            log_adj = min(0.0, log_p + log_mult)
        adjusted_p = math.exp(log_adj)
    else:
        others = as_float_array(other_pvalues, "other_pvalues")
        if others.ndim != 1 or others.shape[0] != m - 1:
            raise ValueError(
                f"other_pvalues must be 1-D with n_tests - 1 = {m - 1} entries, "
                f"got shape {others.shape}."
            )
        p = math.exp(log_p)
        if p == 0.0:
            raise ValueError(
                f"t-statistic {t:.1f} is too large: its p-value underflows to 0. "
                "Omit other_pvalues to use the log-space upper bound."
            )
        adjusted_p = float(adjust_pvalues(np.concatenate(([p], others)), method)[0])
        log_adj = math.log(adjusted_p)
    # Two-sided inverse in log space: t_adj = -Phi^-1(p_adj / 2).
    t_adj = max(0.0, -float(special.ndtri_exp(log_adj - math.log(2.0))))
    hsr = min(sr, t_adj / math.sqrt(n_years))
    return HaircutSharpeResult(
        sharpe_ratio=sr,
        haircut_sharpe_ratio=hsr,
        haircut=1.0 - hsr / sr,
        tstat=t,
        pvalue=math.exp(log_p),
        adjusted_pvalue=adjusted_p,
        adjusted_tstat=t_adj,
        n_tests=m,
        method=method,
    )
