"""Sharpe-ratio statistics: PSR, DSR, standard errors, multiple-testing control."""

from __future__ import annotations

from quantskeptic.stats.deflated import expected_max_sharpe
from quantskeptic.stats.sharpe import (
    annualize_sharpe,
    annualize_sharpe_lo,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)

__all__ = [
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "expected_max_sharpe",
    "minimum_track_record_length",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "sharpe_std_error",
]
