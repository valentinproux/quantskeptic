"""Tests of the shared integer and block-length validators (R2026-50.2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from quantskeptic._validation import INTP_MAX, check_int, check_mean_block_length


@pytest.mark.parametrize("value", [3, np.int64(3), np.int32(3), np.uint8(3)])
def test_check_int_accepts_python_and_numpy_integers(value: Any) -> None:
    result = check_int(value, "n", 1)
    assert result == 3
    assert type(result) is int


@pytest.mark.parametrize("value", [True, False, np.bool_(True), 3.0, np.float64(3.0), "3", None])
def test_check_int_rejects_non_integers(value: Any) -> None:
    with pytest.raises(ValueError, match="n must be an integer >= 1, got"):
        check_int(value, "n", 1)


def test_check_int_type_only_message_has_no_bound() -> None:
    with pytest.raises(ValueError, match=r"^max_lag must be an integer, got 1\.5\.$"):
        check_int(1.5, "max_lag", maximum=None)


def test_check_int_bounds_are_inclusive() -> None:
    assert check_int(2, "n", 2, 5) == 2
    assert check_int(5, "n", 2, 5) == 5
    with pytest.raises(ValueError, match=r"n must be an integer in \[2, 5\], got 1\."):
        check_int(1, "n", 2, 5)
    with pytest.raises(ValueError, match=r"n must be an integer in \[2, 5\], got 6\."):
        check_int(6, "n", 2, 5)


def test_check_int_default_upper_bound_is_intp_max() -> None:
    assert np.iinfo(np.intp).max == INTP_MAX
    assert check_int(INTP_MAX, "n", 1) == INTP_MAX
    with pytest.raises(ValueError, match="must be an integer in"):
        check_int(INTP_MAX + 1, "n", 1)


def test_check_int_without_upper_bound_keeps_python_integers() -> None:
    # Arguments that only enter arithmetic (e.g. a number of trials) are not capped.
    assert check_int(2**70, "n_trials", 1, maximum=None) == 2**70
    with pytest.raises(ValueError, match=r"^n_trials must be an integer >= 1, got 0\.$"):
        check_int(0, "n_trials", 1, maximum=None)


def test_check_int_with_only_an_upper_bound() -> None:
    assert check_int(-7, "k", maximum=3) == -7
    with pytest.raises(ValueError, match=r"^k must be an integer <= 3, got 4\.$"):
        check_int(4, "k", maximum=3)


def test_check_mean_block_length() -> None:
    assert check_mean_block_length(1) == 1.0
    assert check_mean_block_length(np.float32(2.5)) == 2.5
    for bad in (0.999, 0, -1.0):
        with pytest.raises(ValueError, match="mean_block_length must be >= 1"):
            check_mean_block_length(bad)
    invalid: list[Any] = [float("nan"), float("inf"), True, "2"]
    for bad_value in invalid:
        with pytest.raises(ValueError, match="mean_block_length"):
            check_mean_block_length(bad_value)
