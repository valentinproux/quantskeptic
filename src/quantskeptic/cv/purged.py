"""Purged K-fold cross-validation with embargo (López de Prado 2018, ch. 7)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from quantskeptic.cv._purging import (
    IntArray,
    _check_x_matches_t1,
    _label_times,
    _purged_train_indices,
)

__all__ = ["PurgedKFold"]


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
        _check_x_matches_t1(x, self.t1)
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
