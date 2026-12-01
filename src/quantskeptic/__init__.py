"""quantskeptic: statistical validation toolkit for systematic trading strategies."""

from __future__ import annotations

from quantskeptic.data import gaussian_returns, noise_strategies
from quantskeptic.stats import (
    annualize_sharpe,
    annualize_sharpe_lo,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)

__version__ = "0.0.1"

__all__ = [
    "__version__",
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "gaussian_returns",
    "minimum_track_record_length",
    "noise_strategies",
    "probabilistic_sharpe_ratio",
    "sharpe_ratio",
    "sharpe_std_error",
]
