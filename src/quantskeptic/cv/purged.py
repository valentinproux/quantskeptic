"""Purged K-fold cross-validation with embargo (López de Prado 2018, ch. 7)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = ["PurgedKFold"]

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
        t0_arr, t1_arr = index.asi8, values.asi8
    elif pd.api.types.is_numeric_dtype(index) and pd.api.types.is_numeric_dtype(t1):
        t0_arr = index.to_numpy(dtype=np.float64)
        t1_arr = t1.to_numpy(dtype=np.float64)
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


class PurgedKFold:
    """K-fold cross-validation for labels that span time, with purging and embargo.

    Observations are split into ``n_splits`` contiguous test folds, in order and without
    shuffling (fold sizes as in scikit-learn's ``KFold(shuffle=False)``). Each label ``i``
    is known over a span ``[t0_i, t1_i]``. For a test fold with span ``[T0, T1]``
    (``T0`` = first test start, ``T1`` = latest test label end):

    - **purging** removes from the training set every observation whose span overlaps
      ``[T0, T1]``, so no training label shares information with a test label;
    - **embargo** also removes the ``h = ceil(embargo * T)`` observations that start
      right after ``T1``, to guard against serial correlation leaking from the test
      fold into the training observations that follow it.

    Without ``t1`` every label is instantaneous (``t1 = t0``): with ``embargo = 0`` the
    splits equal ``KFold(n_splits, shuffle=False)``.

    The splitter follows the scikit-learn protocol (``split`` / ``get_n_splits``), so it
    can be passed as ``cv=`` to ``cross_val_score`` or ``GridSearchCV``.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds (``>= 2``).
    t1 : pandas.Series, optional
        Label end times ``t1``, indexed by the label start times ``t0`` (sorted
        increasingly), one entry per row of ``x`` in the same order. Either a
        ``DatetimeIndex`` with datetime values, or a numeric index (e.g. ``RangeIndex`` of
        bar numbers) with numeric values. When ``x`` is a pandas object its index must
        equal ``t1.index``.
    embargo : float, default 0.0
        Fraction of the number of observations ``T`` to embargo after each test fold,
        in ``[0, 1)``. The number of embargoed observations is ``ceil(embargo * T)``
        (López de Prado's snippet 7.2 truncates instead; rounding up never embargoes
        less than requested).

    Attributes
    ----------
    n_splits : int
        Number of folds.
    t1 : pandas.Series or None
        Label end times as given.
    embargo : float
        Embargo fraction as given.

    Raises
    ------
    ValueError
        On invalid parameters, or from :meth:`split` if ``t1`` does not match ``x`` or
        a fold has no training observation left after purging and embargo.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
    ch. 7, sections 7.4.1-7.4.3 and snippets 7.1-7.3.

    Examples
    --------
    >>> import pandas as pd
    >>> t1 = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 9], index=range(10))  # 2-bar labels
    >>> cv = PurgedKFold(n_splits=5, t1=t1, embargo=0.1)
    >>> train, test = next(iter(cv.split(range(10))))
    >>> test.tolist(), train.tolist()
    ([0, 1], [4, 5, 6, 7, 8, 9])

    """

    def __init__(self, n_splits: int = 5, t1: pd.Series | None = None, embargo: float = 0.0):
        if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        if n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        if isinstance(embargo, bool) or not isinstance(embargo, (int, float, np.floating)):
            raise ValueError(f"embargo must be a float in [0, 1), got {embargo!r}.")
        if not 0.0 <= float(embargo) < 1.0:  # also rejects NaN
            raise ValueError(f"embargo must be a float in [0, 1), got {embargo!r}.")
        if t1 is not None and not isinstance(t1, pd.Series):
            raise ValueError(f"t1 must be a pandas Series indexed by t0, got {type(t1).__name__}.")
        self.n_splits = int(n_splits)
        self.t1 = t1
        self.embargo = float(embargo)

    def __repr__(self) -> str:
        t1 = "None" if self.t1 is None else f"<Series of {len(self.t1)}>"
        return f"PurgedKFold(n_splits={self.n_splits}, t1={t1}, embargo={self.embargo})"

    def get_n_splits(self, x: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of folds.

        Parameters
        ----------
        x, y, groups : object, optional
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        int
            ``n_splits``.

        References
        ----------
        scikit-learn splitter protocol (``BaseCrossValidator.get_n_splits``).

        Examples
        --------
        >>> PurgedKFold(n_splits=4).get_n_splits()
        4

        """
        return self.n_splits

    def split(
        self, x: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[IntArray, IntArray]]:
        """Generate purged and embargoed ``(train, test)`` index arrays.

        Parameters
        ----------
        x : array-like of shape (n_samples, ...)
            Features (scikit-learn's ``X``, passed positionally by scikit-learn); only its
            length (and its index, if it is a pandas object) is used.
        y, groups : object, optional
            Ignored; present for scikit-learn compatibility.

        Yields
        ------
        train : numpy.ndarray of int
            Positions of the training observations (sorted).
        test : numpy.ndarray of int
            Positions of the test observations (a contiguous block, sorted).

        Raises
        ------
        ValueError
            If ``x`` has fewer rows than ``n_splits``, if ``t1`` does not match ``x``, or if
            a fold has no training observation left after purging and embargo.

        References
        ----------
        López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
        snippet 7.3 (``PurgedKFold.split``).

        Examples
        --------
        >>> [test.tolist() for _, test in PurgedKFold(n_splits=3).split(range(7))]
        [[0, 1, 2], [3, 4], [5, 6]]

        """
        n_samples = len(x)
        if n_samples < self.n_splits:
            raise ValueError(
                f"Cannot have n_splits={self.n_splits} greater than the number of "
                f"observations {n_samples}."
            )
        if (
            self.t1 is not None
            and isinstance(x, (pd.DataFrame, pd.Series))
            and not x.index.equals(self.t1.index)
        ):
            raise ValueError("x.index must equal t1.index (one label span per row of x).")
        t0_arr, t1_arr = _label_times(self.t1, n_samples)
        # round() guards ceil against products like 0.07 * 100 = 7.000000000000001.
        n_embargo = math.ceil(round(self.embargo * n_samples, 9))
        positions = np.arange(n_samples, dtype=np.intp)
        for fold, test_idx in enumerate(np.array_split(positions, self.n_splits)):
            train_idx = _purged_train_indices(t0_arr, t1_arr, test_idx, n_embargo)
            if train_idx.size == 0:
                raise ValueError(
                    f"Fold {fold} has no training observation left after purging and "
                    "embargo; use fewer splits, shorter label spans or a smaller embargo."
                )
            yield train_idx, test_idx
