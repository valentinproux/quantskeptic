"""Synthetic data generators for tests, examples and Monte Carlo studies."""

from __future__ import annotations

from quantskeptic.data.synthetic import (
    ar1_returns,
    correlated_strategies,
    garch_returns,
    gaussian_returns,
    noise_strategies,
    random_signal_strategies,
    skewed_returns,
    student_t_returns,
)

__all__ = [
    "ar1_returns",
    "correlated_strategies",
    "garch_returns",
    "gaussian_returns",
    "noise_strategies",
    "random_signal_strategies",
    "skewed_returns",
    "student_t_returns",
]
