"""Shared input validation helpers (private)."""

from __future__ import annotations

import math
from typing import TypeAlias, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

# String aliases so that pandas-stubs generics are only evaluated by the type checker.
ReturnsLike: TypeAlias = "npt.ArrayLike | pd.Series[float]"
ReturnsMatrixLike: TypeAlias = "npt.ArrayLike | pd.DataFrame"
SeedLike: TypeAlias = int | np.random.Generator | None
FloatArrayLike: TypeAlias = "npt.ArrayLike | pd.Series[float] | pd.DataFrame"

__all__ = [
    "MAX_COMBINATIONS",
    "ReturnsLike",
    "ReturnsMatrixLike",
    "SeedLike",
    "as_float_array",
    "as_returns_array",
    "as_returns_matrix",
    "check_bool",
    "check_finite_float",
    "check_int",
    "check_mean_block_length",
    "check_n_combinations",
    "check_same_index",
    "check_seed",
]


def as_float_array(values: FloatArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Convert ``values`` to a float64 array, raising ``ValueError`` if it is not real-valued.

    ``np.asarray(..., dtype=np.float64)`` raises ``TypeError`` on complex scalars and
    unconvertible objects, and silently drops the imaginary part of a complex array (with
    only a warning); both become a ``ValueError`` here, the library's error convention.
    No shape or finiteness check is done.

    Examples
    --------
    >>> as_float_array([1, 2.5], "x")
    array([1. , 2.5])

    """
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued, got complex values.")
    try:
        return raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to an array of floats: {exc}") from exc


def as_returns_array(returns: ReturnsLike, *, min_obs: int = 2) -> npt.NDArray[np.float64]:
    """Convert a 1-D returns input to a validated float64 NumPy array.

    Parameters
    ----------
    returns : array-like of shape (n_observations,)
        Per-period returns.
    min_obs : int, default 2
        Minimum number of observations required.

    Returns
    -------
    numpy.ndarray of shape (n_observations,)
        A float64 copy of the input.

    Raises
    ------
    ValueError
        If the input is not real-valued or not 1-D, has fewer than ``min_obs``
        observations, or contains NaN or infinite values.

    Examples
    --------
    >>> as_returns_array([0.01, -0.02, 0.005])
    array([ 0.01 , -0.02 ,  0.005])

    """
    arr = as_float_array(returns, "returns")
    if arr.ndim != 1:
        raise ValueError(f"returns must be 1-D, got an array with shape {arr.shape}.")
    if arr.shape[0] < min_obs:
        raise ValueError(
            f"returns must contain at least {min_obs} observations, got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or infinite values; clean them first.")
    return arr.copy()


def as_returns_matrix(
    returns: ReturnsMatrixLike, *, min_obs: int = 2, min_cols: int = 1
) -> npt.NDArray[np.float64]:
    """Convert a 2-D returns input of shape (n_observations, n_strategies) to float64.

    Parameters
    ----------
    returns : array-like of shape (n_observations, n_strategies)
        Per-period returns, one column per strategy or trial.
    min_obs : int, default 2
        Minimum number of rows.
    min_cols : int, default 1
        Minimum number of columns.

    Returns
    -------
    numpy.ndarray of shape (n_observations, n_strategies)

    Raises
    ------
    ValueError
        If the input is not real-valued or not 2-D, is too small, or contains NaN or
        infinite values.

    Examples
    --------
    >>> as_returns_matrix([[0.01, 0.02], [0.0, -0.01]]).shape
    (2, 2)

    """
    arr = as_float_array(returns, "returns")
    if arr.ndim != 2:
        raise ValueError(f"returns must be 2-D, got an array with shape {arr.shape}.")
    n_obs, n_cols = arr.shape
    if n_obs < min_obs:
        raise ValueError(f"returns must have at least {min_obs} rows, got {n_obs}.")
    if n_cols < min_cols:
        raise ValueError(f"returns must have at least {min_cols} columns, got {n_cols}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or infinite values; clean them first.")
    return arr.copy()


def check_seed(seed: SeedLike) -> np.random.Generator:
    """Return a NumPy ``Generator`` from a seed, a generator, or ``None``.

    Booleans are rejected: ``bool`` is a subclass of ``int``, so ``seed=True`` would
    otherwise silently mean ``seed=1`` (same rule as ``check_finite_float``).

    Examples
    --------
    >>> rng = check_seed(42)
    >>> isinstance(rng, np.random.Generator)
    True

    """
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None or (isinstance(seed, int | np.integer) and not isinstance(seed, bool)):
        return np.random.default_rng(seed)
    raise ValueError(f"seed must be an int, a numpy Generator or None, got {type(seed)!r}.")


def check_bool(value: bool, name: str) -> bool:
    """Return ``value`` as a ``bool``; reject anything but ``bool`` and ``numpy.bool_``.

    A flag such as ``two_sided="no"`` would otherwise be silently truthy.

    Examples
    --------
    >>> check_bool(np.True_, "two_sided")
    True

    """
    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be a bool, got {value!r}.")
    return bool(value)


def check_finite_float(value: float, name: str) -> float:
    """Return ``value`` as a finite ``float``; reject bools, strings, NaN, inf and non-numbers.

    Examples
    --------
    >>> check_finite_float(2, "n_periods")
    2.0

    """
    if isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be a real number, got a bool.")
    if isinstance(cast(object, value), str | bytes):  # callers may ignore the hint
        # float("0.05") would parse; a string is a caller bug, not a number.
        raise ValueError(f"{name} must be a real number, got a string {value!r}.")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real number, got {value!r}.") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return x


#: Largest value of a count that indexes or sizes a NumPy array (the platform's ``intp``).
INTP_MAX = int(np.iinfo(np.intp).max)


def check_int(
    value: object, name: str, minimum: int | None = None, maximum: int | None = INTP_MAX
) -> int:
    """Return ``value`` as an ``int`` in ``[minimum, maximum]``; reject bools and floats.

    ``None`` for a bound means no bound on that side. The default upper bound,
    ``INTP_MAX``, suits counts that size an array; pass ``maximum=None`` for an argument
    that only enters arithmetic (Python integers are unbounded). Callers whose valid range
    depends on other arguments check the type here and the range themselves, with a
    message that explains the rule.

    Examples
    --------
    >>> check_int(3, "n_splits", 2)
    3
    >>> check_int(True, "n_splits", 2)
    Traceback (most recent call last):
    ...
    ValueError: n_splits must be an integer >= 2, got True.

    """
    lower = "" if minimum is None else f" >= {minimum}"
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer{lower}, got {value!r}.")
    n = int(value)
    if maximum is not None and minimum is not None:
        if not minimum <= n <= maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}], got {value!r}.")
    elif minimum is not None and n < minimum:
        raise ValueError(f"{name} must be an integer{lower}, got {value!r}.")
    elif maximum is not None and n > maximum:
        raise ValueError(f"{name} must be an integer <= {maximum}, got {value!r}.")
    return n


def check_mean_block_length(mean_block_length: float) -> float:
    """Return a stationary-bootstrap mean block length as a finite ``float >= 1``.

    Examples
    --------
    >>> check_mean_block_length(2)
    2.0

    """
    length = check_finite_float(mean_block_length, "mean_block_length")
    if length < 1.0:
        raise ValueError(f"mean_block_length must be >= 1, got {mean_block_length!r}.")
    return length


#: Largest number of combinations ``C(n, k)`` that a combinatorial method enumerates (D31).
#: 78 times the papers' default (CSCV with S = 16 blocks: 12 870); PBO reaches it at S = 22
#: (705 432 combinations, about 0.4 GB and 5 s for 10 configurations), while S = 24
#: (2 704 156) already takes 1.3 GB and S = 40 (~1.4e11) would need terabytes.
MAX_COMBINATIONS = 1_000_000


def check_n_combinations(n: int, k: int, what: str, remedy: str) -> int:
    """Return ``C(n, k)``; raise ``ValueError`` if it exceeds :data:`MAX_COMBINATIONS`.

    ``math.comb`` is exact integer arithmetic, so the check itself allocates nothing that
    grows with the count; callers run it before enumerating any combination.

    Examples
    --------
    >>> check_n_combinations(16, 8, "CSCV", "use fewer blocks")
    12870

    """
    count = math.comb(n, k)
    if count > MAX_COMBINATIONS:
        raise ValueError(
            f"{what} needs C({n}, {k}) = {count:,} combinations, more than the limit of "
            f"{MAX_COMBINATIONS:,} (memory and run time grow with this count); {remedy}."
        )
    return count


def check_same_index(a: object, b: object, name_a: str, name_b: str) -> None:
    """Refuse two pandas inputs whose indexes differ: they would be paired by position.

    Functions that combine two series period by period (a strategy and a benchmark, two
    strategies) work on positions. Two pandas objects with different indexes are almost
    always misaligned, so the pairing would be silently wrong. Non-pandas inputs and a
    single pandas input pass (they carry no index to compare).

    Examples
    --------
    >>> import pandas as pd
    >>> check_same_index(pd.Series([1.0, 2.0]), [3.0, 4.0], "a", "b")
    >>> check_same_index(pd.Series([1.0], index=[0]), pd.Series([2.0], index=[1]), "a", "b")
    Traceback (most recent call last):
    ...
    ValueError: a and b have different indexes; align them first (e.g. with Series.align).

    """
    index_a = getattr(a, "index", None)
    index_b = getattr(b, "index", None)
    if (
        isinstance(index_a, pd.Index)
        and isinstance(index_b, pd.Index)
        and not index_a.equals(index_b)
    ):
        raise ValueError(
            f"{name_a} and {name_b} have different indexes; align them first "
            "(e.g. with Series.align)."
        )
