"""Walk-forward (expanding or rolling window) splits with purging of overlapping labels."""

from __future__ import annotations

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

__all__ = ["WalkForwardSplit"]


def _check_optional_int(value: Any, name: str, minimum: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be None or an integer >= {minimum}, got {value!r}.")
    return int(value)


class WalkForwardSplit:
    """Walk-forward cross-validation: train on the past, test on the next block.

    The last ``n_splits * test_size`` observations are cut into ``n_splits`` consecutive
    test blocks of ``test_size`` observations. Each test block is trained on observations
    that end ``gap`` observations before it starts:

    - ``expanding=True`` (default): all earlier observations (anchored window);
    - ``expanding=False``: the ``train_size`` observations just before the gap
      (rolling window of constant length).

    With ``expanding=True`` the splits are those of scikit-learn's
    ``TimeSeriesSplit(n_splits, test_size=test_size, gap=gap)``; with
    ``expanding=False`` they are those of ``TimeSeriesSplit(..., max_train_size=train_size)``
    when every fold has at least ``train_size`` past observations, which is required here.

    When labels span time (``t1``), training observations whose label span overlaps the
    test span ``[T0, T1]`` are also purged, as in :class:`PurgedKFold`. An embargo is not
    needed: training data always precede the test block (use ``gap`` for a safety margin).

    Parameters
    ----------
    n_splits : int, default 5
        Number of train/test splits (``>= 2``).
    train_size : int, optional
        Rolling-window length, only with ``expanding=False``. Default: the largest size
        available to the first fold, so all folds use the same length.
    test_size : int, optional
        Length of each test block. Default: ``n_samples // (n_splits + 1)``, as in
        ``TimeSeriesSplit``.
    gap : int, default 0
        Number of observations dropped between the end of the training window and the
        start of the test block.
    expanding : bool, default True
        Expanding (anchored) training window if True, rolling window if False.
    t1 : pandas.Series, optional
        Label end times indexed by label start times, as in :class:`PurgedKFold`.

    Attributes
    ----------
    n_splits : int
        Number of splits.
    train_size : int or None
        Rolling-window length as given.
    test_size : int or None
        Test block length as given.
    gap : int
        Gap between training window and test block.
    expanding : bool
        Whether the training window is expanding.
    t1 : pandas.Series or None
        Label end times as given.

    Raises
    ------
    ValueError
        On invalid parameters (including ``train_size`` with ``expanding=True``), or from
        :meth:`split` if there are too few observations, ``t1`` does not match ``x``, or a
        fold has no training observation left after purging.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley, ch. 7
    (purging) and ch. 11-12 (walk-forward backtesting and its limitations).
    Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12
    (``TimeSeriesSplit`` semantics).

    Examples
    --------
    >>> cv = WalkForwardSplit(n_splits=3, test_size=2, gap=1)
    >>> [(tr.tolist(), te.tolist()) for tr, te in cv.split(range(10))]
    [([0, 1, 2], [4, 5]), ([0, 1, 2, 3, 4], [6, 7]), ([0, 1, 2, 3, 4, 5, 6], [8, 9])]
    >>> cv = WalkForwardSplit(n_splits=3, test_size=2, expanding=False, train_size=3)
    >>> [tr.tolist() for tr, _ in cv.split(range(10))]
    [[1, 2, 3], [3, 4, 5], [5, 6, 7]]

    """

    def __init__(
        self,
        n_splits: int = 5,
        train_size: int | None = None,
        test_size: int | None = None,
        gap: int = 0,
        expanding: bool = True,
        t1: pd.Series | None = None,
    ):
        if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        if n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
        if not isinstance(expanding, (bool, np.bool_)):
            raise ValueError(f"expanding must be a bool, got {expanding!r}.")
        train = _check_optional_int(train_size, "train_size", 1)
        if train is not None and expanding:
            raise ValueError(
                "train_size sets a rolling window; it requires expanding=False "
                "(an expanding window always uses all past observations)."
            )
        gap_ = _check_optional_int(gap, "gap", 0)
        if gap_ is None:
            raise ValueError("gap must be an integer >= 0, got None.")
        if t1 is not None and not isinstance(t1, pd.Series):
            raise ValueError(f"t1 must be a pandas Series indexed by t0, got {type(t1).__name__}.")
        self.n_splits = int(n_splits)
        self.train_size = train
        self.test_size = _check_optional_int(test_size, "test_size", 1)
        self.gap = gap_
        self.expanding = bool(expanding)
        self.t1 = t1

    def __repr__(self) -> str:
        t1 = "None" if self.t1 is None else f"<Series of {len(self.t1)}>"
        return (
            f"WalkForwardSplit(n_splits={self.n_splits}, train_size={self.train_size}, "
            f"test_size={self.test_size}, gap={self.gap}, expanding={self.expanding}, t1={t1})"
        )

    def get_n_splits(self, x: Any = None, y: Any = None, groups: Any = None) -> int:
        """Return the number of splits.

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
        >>> WalkForwardSplit(n_splits=4).get_n_splits()
        4

        """
        return self.n_splits

    def split(
        self, x: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[IntArray, IntArray]]:
        """Generate walk-forward ``(train, test)`` index arrays, oldest test block first.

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
            Positions of the training observations (sorted, all before the test block).
        test : numpy.ndarray of int
            Positions of the test observations (a contiguous block).

        Raises
        ------
        ValueError
            If the observations cannot hold ``n_splits`` test blocks, the gap and a
            training window of at least one observation (``train_size`` for a rolling
            window), if ``t1`` does not match ``x``, or if purging empties a training set.

        References
        ----------
        López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley,
        snippet 7.1 (purging of training observations).

        Examples
        --------
        >>> [te.tolist() for _, te in WalkForwardSplit(n_splits=2).split(range(7))]
        [[3, 4], [5, 6]]

        """
        n_samples = len(x)
        test_size = (
            self.test_size if self.test_size is not None else n_samples // (self.n_splits + 1)
        )
        if test_size < 1:
            raise ValueError(
                f"Too few observations ({n_samples}) for n_splits={self.n_splits}: the "
                "default test_size n_samples // (n_splits + 1) is 0."
            )
        first_test = n_samples - self.n_splits * test_size
        available = first_test - self.gap  # training observations of the first fold
        if available < 1:
            raise ValueError(
                f"Too few observations ({n_samples}) for n_splits={self.n_splits}, "
                f"test_size={test_size} and gap={self.gap}: no training observation left "
                "for the first fold."
            )
        train_size = available if self.train_size is None else self.train_size
        if not self.expanding and train_size > available:
            raise ValueError(
                f"train_size={train_size} exceeds the {available} observations available "
                "before the first test block; lower train_size or n_splits."
            )
        _check_x_matches_t1(x, self.t1)
        t0_arr, t1_arr = _label_times(self.t1, n_samples)
        for fold in range(self.n_splits):
            test_start = first_test + fold * test_size
            test_idx = np.arange(test_start, test_start + test_size, dtype=np.intp)
            train_end = test_start - self.gap
            train_start = 0 if self.expanding else train_end - train_size
            # Purging reuses the K-fold helper; observations after the test block are
            # excluded by the window, so no embargo is needed.
            purged = _purged_train_indices(t0_arr, t1_arr, test_idx, n_embargo=0)
            train_idx = purged[(purged >= train_start) & (purged < train_end)]
            if train_idx.size == 0:
                raise ValueError(
                    f"Fold {fold} has no training observation left after purging; use a "
                    "larger training window, fewer splits or shorter label spans."
                )
            yield train_idx, test_idx
