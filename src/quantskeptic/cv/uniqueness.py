"""Label concurrency, average uniqueness and the sequential bootstrap (López de Prado 2018, ch. 4).

Labels that span time overlap: a return realised on one bar feeds every label whose span
covers that bar. These labels are not IID, so averaging over them or bootstrapping them as
if they were over-counts the redundant information. Chapter 4 of *Advances in Financial
Machine Learning* measures the redundancy with the number of concurrent labels per bar and
the average uniqueness of each label, and draws bootstrap samples that favour unique labels
(the sequential bootstrap).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from quantskeptic._validation import SeedLike, check_seed
from quantskeptic.cv._purging import IntArray, _label_times

__all__ = ["average_uniqueness", "num_concurrent_events", "sequential_bootstrap"]


def _bar_spans(t1: pd.Series, bar_index: Any | None) -> tuple[IntArray, IntArray, int]:
    """Map every label span ``[t0_i, t1_i]`` to the contiguous bar range ``[s_i, e_i]``.

    Bars are sorted, so the bars covered by a closed span are contiguous (AFML snippet
    4.1 counts ``closeIdx`` entries in ``[tIn, tOut]``). Returns ``(s, e, n_bars)``.
    """
    if not isinstance(t1, pd.Series):
        raise ValueError(f"t1 must be a pandas Series indexed by t0, got {type(t1).__name__}.")
    if len(t1) == 0:
        raise ValueError("t1 must contain at least one label.")
    t0_arr, t1_arr = _label_times(t1, len(t1))
    if bar_index is None:
        # Default grid: the label start times (one bar per observation, ties merged).
        bars: npt.NDArray[Any] = np.unique(t0_arr)
    else:
        bars, t0_arr, t1_arr = _bar_times(bar_index, t1, t0_arr, t1_arr)
    start = np.searchsorted(bars, t0_arr, side="left").astype(np.intp)
    end = (np.searchsorted(bars, t1_arr, side="right") - 1).astype(np.intp)
    empty = np.flatnonzero(end < start)
    if empty.size:
        raise ValueError(
            f"{empty.size} label span(s) cover no bar of bar_index (first at position "
            f"{int(empty[0])}); uniqueness is undefined for them."
        )
    return start, end, int(bars.shape[0])


def _bar_times(
    bar_index: Any,
    t1: pd.Series,
    t0_arr: npt.NDArray[Any],
    t1_arr: npt.NDArray[Any],
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Return the bar times, and the label times, as mutually comparable arrays."""
    try:
        n_dim = np.ndim(bar_index)
    except ValueError as exc:  # ragged nested sequences
        raise ValueError("bar_index must be a 1-D sequence of times.") from exc
    if n_dim != 1:
        raise ValueError(f"bar_index must be a 1-D sequence of times, got {n_dim} dimensions.")
    index = pd.Index(bar_index)
    if index.size == 0:
        raise ValueError("bar_index must contain at least one bar.")
    if index.isna().any():
        raise ValueError("bar_index must not contain NaN / NaT.")
    if isinstance(t1.index, pd.DatetimeIndex):
        # Check the dtype first: DatetimeIndex() would silently read integers as nanoseconds.
        if not pd.api.types.is_datetime64_any_dtype(index):
            raise ValueError("bar_index must hold datetimes when t1 has a DatetimeIndex.")
        dt_index = pd.DatetimeIndex(index)
        if (dt_index.tz is None) != (t1.index.tz is None):
            raise ValueError("bar_index and t1 must be both timezone-aware or both naive.")
        bars: npt.NDArray[Any] = dt_index.as_unit("ns").asi8
    else:
        if not pd.api.types.is_numeric_dtype(index) or pd.api.types.is_bool_dtype(index):
            raise ValueError(f"bar_index must be numeric when t1 is numeric, got {index.dtype}.")
        if pd.api.types.is_integer_dtype(index) and t0_arr.dtype == np.int64:
            bars = index.to_numpy(dtype=np.int64)
        else:
            bars = index.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(bars)):
                raise ValueError("bar_index must be finite.")
            t0_arr, t1_arr = t0_arr.astype(np.float64), t1_arr.astype(np.float64)
    if np.any(np.diff(bars) <= 0):
        raise ValueError("bar_index must be sorted in strictly increasing order.")
    return bars, t0_arr, t1_arr


def _concurrency(start: IntArray, end: IntArray, n_bars: int) -> npt.NDArray[np.int64]:
    """Count the label spans covering each bar, ``c_t`` (difference-array count)."""
    delta = np.zeros(n_bars + 1, dtype=np.int64)
    np.add.at(delta, start, 1)
    np.add.at(delta, end + 1, -1)
    return np.cumsum(delta[:-1])


def _mean_over_spans(
    values: npt.NDArray[np.float64], start: IntArray, end: IntArray
) -> npt.NDArray[np.float64]:
    """Mean of ``values[s_i..e_i]`` for every span, by prefix sums."""
    prefix = np.concatenate(([0.0], np.cumsum(values)))
    means = (prefix[end + 1] - prefix[start]) / (end - start + 1)
    return np.asarray(means, dtype=np.float64)


def num_concurrent_events(t1: pd.Series, bar_index: Any | None = None) -> npt.NDArray[np.int64]:
    """Count the labels whose span covers each bar, ``c_t``.

    Label ``i`` spans the closed interval ``[t0_i, t1_i]`` and covers every bar ``t`` with
    ``t0_i <= t <= t1_i`` (indicator ``1_{t,i}``); ``c_t = sum_i 1_{t,i}``. Overlapping
    labels share the information of the bars they have in common.

    Parameters
    ----------
    t1 : pandas.Series
        Label end times ``t1``, indexed by the label start times ``t0`` (sorted
        increasingly, ``t1 >= t0``): a ``DatetimeIndex`` with datetime values, or a numeric
        index with numeric values (same convention as :class:`PurgedKFold`).
    bar_index : array-like, optional
        The bar times ``t`` at which concurrency is measured (e.g. the index of the price
        series), strictly increasing, of the same kind as ``t1``. Default: the distinct
        label start times ``t1.index``, i.e. one bar per observation.

    Returns
    -------
    numpy.ndarray
        ``c_t`` for each bar, in the order of ``bar_index`` (or of the distinct ``t0``),
        as int64. Bars covered by no label have ``c_t = 0``.

    Raises
    ------
    ValueError
        If ``t1`` is not a valid label-span Series, if ``bar_index`` is empty, unsorted
        or of another kind than ``t1``, or if a label span covers no bar.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley, ch. 4,
    section 4.3 and snippet 4.1.

    Examples
    --------
    >>> import pandas as pd
    >>> t1 = pd.Series([2, 3, 5], index=[0, 2, 4])  # AFML section 4.5.3
    >>> num_concurrent_events(t1, bar_index=range(6)).tolist()
    [1, 1, 2, 1, 1, 1]

    """
    start, end, n_bars = _bar_spans(t1, bar_index)
    return _concurrency(start, end, n_bars)


def average_uniqueness(t1: pd.Series, bar_index: Any | None = None) -> npt.NDArray[np.float64]:
    """Average uniqueness of each label over its lifespan, ``ū_i``.

    The uniqueness of label ``i`` at bar ``t`` is ``u_{t,i} = 1_{t,i} / c_t`` (see
    :func:`num_concurrent_events`); its average uniqueness is
    ``ū_i = (sum_t u_{t,i}) / (sum_t 1_{t,i})``, the mean of ``1 / c_t`` over the bars
    the label covers. ``ū_i = 1`` for a label that overlaps no other, ``1 / n`` for ``n``
    identical spans. AFML uses ``ū_i`` as a sample weight and ``mean(ū)`` as the effective
    fraction of independent labels (e.g. ``max_samples`` of a bagging classifier).

    Parameters
    ----------
    t1 : pandas.Series
        Label end times indexed by label start times, as in :func:`num_concurrent_events`.
    bar_index : array-like, optional
        Bar times; default the distinct label start times. See
        :func:`num_concurrent_events`.

    Returns
    -------
    numpy.ndarray
        ``ū_i`` in ``(0, 1]`` for each label, in the order of ``t1``.

    Raises
    ------
    ValueError
        As :func:`num_concurrent_events`.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley, ch. 4,
    section 4.4 and snippet 4.2.

    Examples
    --------
    >>> import pandas as pd
    >>> t1 = pd.Series([2, 3, 5], index=[0, 2, 4])  # AFML section 4.5.3
    >>> average_uniqueness(t1, bar_index=range(6)).round(4).tolist()  # 5/6, 3/4, 1
    [0.8333, 0.75, 1.0]

    """
    start, end, n_bars = _bar_spans(t1, bar_index)
    count = _concurrency(start, end, n_bars).astype(np.float64)
    # Bars covered by no label (c_t = 0) lie outside every span, so their value never
    # enters a span mean; 0 keeps the prefix sums finite without a division by zero.
    inverse = np.divide(1.0, count, out=np.zeros(n_bars), where=count > 0)
    return _mean_over_spans(inverse, start, end)


def _sequential_draw_probabilities(
    start: IntArray, end: IntArray, drawn_count: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """Draw probabilities ``δ_j`` given how many drawn labels cover each bar.

    ``u_{t,j} = 1_{t,j} / (1 + sum_{k in φ} 1_{t,k})`` (repeats in ``φ`` count), ``ū_j``
    its mean over the bars of ``j``, ``δ_j = ū_j / sum_k ū_k`` (AFML section 4.5.2).
    """
    avg = _mean_over_spans((1.0 / (1.0 + drawn_count)).astype(np.float64), start, end)
    # asarray: numpy 2.4's stubs (the last numpy for Python 3.11) type this division as Any.
    return np.asarray(avg / avg.sum(), dtype=np.float64)


def sequential_bootstrap(
    t1: pd.Series,
    n_samples: int | None = None,
    bar_index: Any | None = None,
    seed: SeedLike = None,
) -> IntArray:
    """Draw a bootstrap sample of labels that favours labels overlapping the sample least.

    Labels are drawn one at a time with replacement. Given the labels ``φ`` already drawn
    (repeats included), label ``j`` has uniqueness ``u_{t,j} = 1_{t,j} / (1 + sum_{k in φ}
    1_{t,k})`` at bar ``t``, average uniqueness ``ū_j`` over its span, and is drawn next
    with probability ``δ_j = ū_j / sum_k ū_k``. The first draw is uniform. Compared with
    the standard bootstrap, the sample is closer to IID: its average uniqueness is higher.
    A label already drawn ``m`` times has ``ū = 1 / (1 + m)`` even when no other label
    overlaps it, so repeats are penalised too: this is not the standard bootstrap even
    for non-overlapping labels.

    Each draw costs ``O(n_bars + n_labels)`` (prefix sums over the bars), so the whole
    sample costs ``O(n_samples * (n_bars + n_labels))`` time and no indicator matrix is
    built.

    Parameters
    ----------
    t1 : pandas.Series
        Label end times indexed by label start times, as in :func:`num_concurrent_events`.
    n_samples : int, optional
        Number of draws (``>= 1``). Default: the number of labels.
    bar_index : array-like, optional
        Bar times; default the distinct label start times. See
        :func:`num_concurrent_events`.
    seed : int, numpy.random.Generator or None
        Source of randomness.

    Returns
    -------
    numpy.ndarray
        Positions (``0 .. len(t1) - 1``) of the drawn labels, in draw order, shape
        ``(n_samples,)``.

    Raises
    ------
    ValueError
        As :func:`num_concurrent_events`, or if ``n_samples`` is not an integer ``>= 1``.

    References
    ----------
    López de Prado, M. (2018). Advances in Financial Machine Learning. Wiley, ch. 4,
    sections 4.5.1-4.5.3 and snippets 4.3-4.5.

    Examples
    --------
    >>> import pandas as pd
    >>> t1 = pd.Series([2, 3, 5], index=[0, 2, 4])  # AFML section 4.5.3
    >>> draws = sequential_bootstrap(t1, n_samples=5, bar_index=range(6), seed=0)
    >>> draws.shape, bool(((draws >= 0) & (draws <= 2)).all())
    ((5,), True)

    """
    start, end, n_bars = _bar_spans(t1, bar_index)
    n_labels = start.shape[0]
    if n_samples is None:
        n_samples = n_labels
    if isinstance(n_samples, bool) or not isinstance(n_samples, int | np.integer):
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    max_samples = int(np.iinfo(np.intp).max)
    if not 1 <= n_samples <= max_samples:
        raise ValueError(f"n_samples must be an integer in [1, {max_samples}], got {n_samples!r}.")
    rng = check_seed(seed)
    drawn_count = np.zeros(n_bars, dtype=np.int64)
    draws = np.empty(int(n_samples), dtype=np.intp)
    for k in range(int(n_samples)):
        probabilities = _sequential_draw_probabilities(start, end, drawn_count)
        j = int(rng.choice(n_labels, p=probabilities))
        draws[k] = j
        drawn_count[start[j] : end[j] + 1] += 1
    return draws
