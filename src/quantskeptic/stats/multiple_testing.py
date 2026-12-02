"""Multiple-testing corrections of p-values (family-wise error and false discovery rate)."""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

__all__ = ["adjust_pvalues"]

AdjustMethod: TypeAlias = Literal["bonferroni", "holm", "bh", "bhy"]

_METHODS: tuple[str, ...] = ("bonferroni", "holm", "bh", "bhy")


def adjust_pvalues(pvalues: npt.ArrayLike, method: AdjustMethod) -> npt.NDArray[np.float64]:
    """Adjust p-values for multiple testing.

    With ``m`` p-values sorted increasingly, ``p_(1) <= ... <= p_(m)``, the adjusted
    p-values are:

    - ``"bonferroni"`` (family-wise error rate): ``min(1, m * p_i)``.
    - ``"holm"`` (FWER, step-down): ``p~_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))``.
    - ``"bh"`` (Benjamini–Hochberg, false discovery rate under independence or positive
      dependence, step-up): ``p~_(i) = min_{j >= i} min(1, m / j * p_(j))``.
    - ``"bhy"`` (Benjamini–Hochberg–Yekutieli, FDR under arbitrary dependence):
      as ``"bh"`` with ``m`` replaced by ``m * c(m)``, ``c(m) = sum_{k=1}^{m} 1 / k``.

    Rejecting every hypothesis whose adjusted p-value is ``<= alpha`` controls the FWER
    (Bonferroni, Holm) or the FDR (BH, BHY) at level ``alpha``. Harvey & Liu (2015) use
    these corrections to haircut Sharpe ratios found by searching over many strategies.

    Parameters
    ----------
    pvalues : array-like of shape (m,)
        Raw p-values in [0, 1], one per hypothesis (at least one, no NaN).
    method : {"bonferroni", "holm", "bh", "bhy"}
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
        If ``pvalues`` is not 1-D, is empty, contains NaN or values outside [0, 1], or if
        ``method`` is unknown.

    References
    ----------
    Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure.
    Scandinavian Journal of Statistics 6(2).
    Benjamini, Y. & Hochberg, Y. (1995). Controlling the False Discovery Rate: A
    Practical and Powerful Approach to Multiple Testing. JRSS B 57(1).
    Benjamini, Y. & Yekutieli, D. (2001). The Control of the False Discovery Rate in
    Multiple Testing under Dependency. Annals of Statistics 29(4), Theorem 1.3.
    Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of Portfolio Management 42(1).

    Examples
    --------
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="bonferroni").round(4).tolist()
    [0.03, 0.12, 0.09]
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="holm").round(4).tolist()
    [0.03, 0.06, 0.06]
    >>> adjust_pvalues([0.01, 0.04, 0.03], method="bh").round(4).tolist()
    [0.03, 0.04, 0.04]

    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}.")
    p = np.asarray(pvalues, dtype=np.float64)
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
