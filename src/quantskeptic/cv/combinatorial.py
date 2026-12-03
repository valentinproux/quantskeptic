"""Combinatorial Purged Cross-Validation (López de Prado 2018, ch. 12)."""

from __future__ import annotations

import itertools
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

__all__ = ["CombinatorialPurgedCV"]


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (CPCV) splitter.

    The ``T`` observations are split into ``N = n_groups`` contiguous groups, in order and
    without shuffling (group sizes as in scikit-learn's ``KFold(shuffle=False)``). Every
    combination of ``k = n_test_groups`` groups is used once as the test set, which gives
    ``C(N, k)`` splits; the remaining groups form the training set, after **purging** and
    **embargo** around each test group exactly as in :class:`PurgedKFold`:

    - purging removes every training observation whose label span ``[t0_i, t1_i]``
      overlaps the span ``[T0, T1]`` of a test group (``T0`` = first test start, ``T1`` =
      latest test label end in that group);
    - embargo also removes the ``h = ceil(embargo * T)`` observations that start right
      after ``T1`` of each test group.

    Each group is tested in ``C(N - 1, k - 1)`` splits, so the out-of-sample predictions
    can be assembled into ``φ = C(N - 1, k - 1)`` full-length backtest paths. With
    ``n_test_groups=1`` the splits equal ``PurgedKFold(n_splits=n_groups)``.

    The splitter follows the scikit-learn protocol (``split`` / ``get_n_splits``), so it
    can be passed as ``cv=`` to ``cross_val_score`` or ``GridSearchCV``. Splits are
    yielded in the lexicographic order of the test-group combinations.

    Parameters
    ----------
    n_groups : int, default 6
        Number of contiguous groups ``N`` (``>= 2``).
    n_test_groups : int, default 2
        Number of test groups per split ``k`` (``1 <= k < N``).
    t1 : pandas.Series, optional
        Label end times ``t1``, indexed by the label start times ``t0`` (sorted
        increasingly), one entry per row of ``x`` in the same order. Either a
        ``DatetimeIndex`` with datetime values, or a numeric index (e.g. ``RangeIndex`` of
        bar numbers) with numeric values. When ``x`` is a pandas object its index must
        equal ``t1.index``. Without ``t1`` every label is instantaneous (``t1 = t0``).
    embargo : float, default 0.0
        Fraction of the number of observations ``T`` to embargo after each test group, in
        ``[0, 1)``; the number of embargoed observations is ``ceil(embargo * T)``.

    Attributes
    ----------
    n_groups : int
        Number of groups ``N``.
    n_test_groups : int
        Number of test groups per split ``k``.
    t1 : pandas.Series or None
        Label end times as given.
    embargo : float
        Embargo fraction as given.

    Raises
    ------
    ValueError
        On invalid parameters, or from :meth:`split` if ``t1`` does not match ``x`` or a
        split has no training observation left after purging and embargo.

    See Also
    --------
    PurgedKFold : the special case ``n_test_groups=1``.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
    ch. 12, section 12.4 (combinatorial purged cross-validation), and ch. 7,
    snippets 7.1-7.2 (purging and embargo).

    Examples
    --------
    >>> cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    >>> cv.get_n_splits()
    15
    >>> train, test = next(iter(cv.split(range(12))))
    >>> test.tolist(), train.tolist()
    ([0, 1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11])

    """

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        t1: pd.Series | None = None,
        embargo: float = 0.0,
    ):
        n_groups = _check_int("n_groups", n_groups, 2)
        n_test_groups = _check_int("n_test_groups", n_test_groups, 1)
        if n_test_groups >= n_groups:
            raise ValueError(
                f"n_test_groups must be smaller than n_groups={n_groups}, got {n_test_groups}."
            )
        if isinstance(embargo, bool) or not isinstance(embargo, (int, float, np.floating)):
            raise ValueError(f"embargo must be a float in [0, 1), got {embargo!r}.")
        if not 0.0 <= float(embargo) < 1.0:  # also rejects NaN
            raise ValueError(f"embargo must be a float in [0, 1), got {embargo!r}.")
        if t1 is not None and not isinstance(t1, pd.Series):
            raise ValueError(f"t1 must be a pandas Series indexed by t0, got {type(t1).__name__}.")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.t1 = t1
        self.embargo = float(embargo)

    def __repr__(self) -> str:
        t1 = "None" if self.t1 is None else f"<Series of {len(self.t1)}>"
        return (
            f"CombinatorialPurgedCV(n_groups={self.n_groups}, "
            f"n_test_groups={self.n_test_groups}, t1={t1}, embargo={self.embargo})"
        )

    def get_n_splits(self, x: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splits ``C(N, k)``.

        Parameters
        ----------
        x, y, groups : object, optional
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        int
            ``math.comb(n_groups, n_test_groups)``.

        References
        ----------
        López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
        section 12.4.1 (combinatorial splits).

        Examples
        --------
        >>> CombinatorialPurgedCV(n_groups=6, n_test_groups=2).get_n_splits()
        15

        """
        return math.comb(self.n_groups, self.n_test_groups)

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
            Positions of the observations of the ``k`` test groups (sorted).

        Raises
        ------
        ValueError
            If ``x`` has fewer rows than ``n_groups``, if ``t1`` does not match ``x``, or if
            a split has no training observation left after purging and embargo.

        References
        ----------
        López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
        section 12.4 and snippets 7.1-7.2.

        Examples
        --------
        >>> cv = CombinatorialPurgedCV(n_groups=3, n_test_groups=2)
        >>> [test.tolist() for _, test in cv.split(range(6))]
        [[0, 1, 2, 3], [0, 1, 4, 5], [2, 3, 4, 5]]

        """
        n_samples = len(x)
        if n_samples < self.n_groups:
            raise ValueError(
                f"Cannot have n_groups={self.n_groups} greater than the number of "
                f"observations {n_samples}."
            )
        _check_x_matches_t1(x, self.t1)
        t0_arr, t1_arr = _label_times(self.t1, n_samples)
        # round() guards ceil against products like 0.07 * 100 = 7.000000000000001.
        n_embargo = math.ceil(round(self.embargo * n_samples, 9))
        group_idx = np.array_split(np.arange(n_samples, dtype=np.intp), self.n_groups)
        # Training mask left by each group when tested alone (purging + embargo around it).
        # Purging and embargo act per test group (AFML ch. 12 applies snippets 7.1-7.2 to
        # each group), so a split keeps the observations every one of its groups keeps.
        keep_masks = []
        for test_idx in group_idx:
            mask = np.zeros(n_samples, dtype=bool)
            mask[_purged_train_indices(t0_arr, t1_arr, test_idx, n_embargo)] = True
            keep_masks.append(mask)
        for combo in itertools.combinations(range(self.n_groups), self.n_test_groups):
            keep = np.logical_and.reduce([keep_masks[g] for g in combo])
            train_idx = np.flatnonzero(keep).astype(np.intp)
            if train_idx.size == 0:
                raise ValueError(
                    f"Split with test groups {list(combo)} has no training observation left "
                    "after purging and embargo; use fewer test groups, shorter label spans "
                    "or a smaller embargo."
                )
            test_idx = np.concatenate([group_idx[g] for g in combo])
            yield train_idx, test_idx
