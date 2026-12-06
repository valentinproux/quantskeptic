"""Purging helpers shared by the leakage-free splitters (López de Prado 2018, ch. 7)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

IntArray = npt.NDArray[np.intp]


def _label_times(t1: pd.Series | None, n_samples: int) -> tuple[npt.NDArray[Any], ...]:
    """Return ``(t0, t1)`` as comparable 1-D arrays (int64 ns for datetimes).

    Without ``t1`` every label starts and ends at its own position (``t1 = t0``).
    """
    if t1 is None:
        pos = np.arange(n_samples, dtype=np.int64)
        return pos, pos
    if len(t1) != n_samples:
        raise ValueError(f"t1 has {len(t1)} entries but x has {n_samples} observations.")
    if t1.isna().any() or t1.index.isna().any():
        raise ValueError("t1 and its index (t0) must not contain NaN / NaT.")
    index = t1.index
    if isinstance(index, pd.DatetimeIndex):
        # Check the dtype first: DatetimeIndex() would silently read integers as nanoseconds.
        if not pd.api.types.is_datetime64_any_dtype(t1):
            raise ValueError("t1 values must be datetimes when its index is a DatetimeIndex.")
        values = pd.DatetimeIndex(t1)
        if (index.tz is None) != (values.tz is None):
            raise ValueError("t1 values and index must be both timezone-aware or both naive.")
        # asi8 is in each array's own unit (s, ms, us or ns; pandas 3 defaults to us), so
        # both sides are converted to ns before their integers are compared.
        t0_arr, t1_arr = index.as_unit("ns").asi8, values.as_unit("ns").asi8
    elif pd.api.types.is_numeric_dtype(index) and pd.api.types.is_numeric_dtype(t1):
        # Keep integers exact: float64 merges neighbouring int64 times above 2**53
        # (e.g. epoch nanoseconds), which would purge spans that do not overlap.
        both_int = pd.api.types.is_integer_dtype(index) and pd.api.types.is_integer_dtype(t1)
        dtype = np.int64 if both_int else np.float64
        t0_arr = index.to_numpy(dtype=dtype)
        t1_arr = t1.to_numpy(dtype=dtype)
        if not (np.all(np.isfinite(t0_arr)) and np.all(np.isfinite(t1_arr))):
            raise ValueError("t1 and its index (t0) must be finite.")
    else:
        raise ValueError(
            "t1 must have a DatetimeIndex with datetime values, or a numeric index "
            f"(e.g. RangeIndex) with numeric values; got index {index.dtype}, values {t1.dtype}."
        )
    if np.any(np.diff(t0_arr) < 0):
        raise ValueError("t1.index (label start times t0) must be sorted in increasing order.")
    if np.any(t1_arr < t0_arr):
        raise ValueError("Every label must end at or after it starts: t1 >= t1.index.")
    return t0_arr, t1_arr


def _purged_train_indices(
    t0: npt.NDArray[Any],
    t1: npt.NDArray[Any],
    test_idx: IntArray,
    n_embargo: int,
) -> IntArray:
    """Training indices for one contiguous test block, after purging and embargo.

    Purging (AFML snippet 7.1): drop every ``i`` whose span ``[t0_i, t1_i]`` overlaps the
    test span ``[T0, T1]``, with ``T0`` the first test start and ``T1`` the latest test
    label end. Embargo (snippet 7.2): also drop the ``n_embargo`` observations that
    start right after ``T1``.
    """
    n = t0.shape[0]
    test_start_time = t0[test_idx[0]]
    test_end_time = t1[test_idx].max()
    keep = ~((t0 <= test_end_time) & (t1 >= test_start_time))
    keep[test_idx] = False
    first_after = int(np.searchsorted(t0, test_end_time, side="right"))
    keep[first_after : min(n, first_after + n_embargo)] = False
    return np.flatnonzero(keep).astype(np.intp)


def _check_x_matches_t1(x: Any, t1: pd.Series | None) -> None:
    """With ``t1`` and a pandas ``x``, require one label span per row (AFML snippet 7.3)."""
    if t1 is not None and isinstance(x, (pd.DataFrame, pd.Series)) and not x.index.equals(t1.index):
        raise ValueError("x.index must equal t1.index (one label span per row of x).")
