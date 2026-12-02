"""quantskeptic: statistical validation toolkit for systematic trading strategies."""

from __future__ import annotations

from quantskeptic.data import (
    ar1_returns,
    gaussian_returns,
    noise_strategies,
    skewed_returns,
    student_t_returns,
)
from quantskeptic.stats import (
    DeflatedSharpeResult,
    adjust_pvalues,
    annualize_sharpe,
    annualize_sharpe_lo,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)

__version__ = "0.0.1"

__all__ = [
    "DeflatedSharpeResult",
    "__version__",
    "adjust_pvalues",
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "ar1_returns",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "expected_max_sharpe",
    "gaussian_returns",
    "minimum_track_record_length",
    "noise_strategies",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "sharpe_std_error",
    "skewed_returns",
    "student_t_returns",
]
