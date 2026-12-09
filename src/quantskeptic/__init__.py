"""quantskeptic: statistical validation toolkit for systematic trading strategies."""

from __future__ import annotations

from quantskeptic.backtest import BacktestResult, vectorized_backtest
from quantskeptic.cv import (
    CombinatorialPurgedCV,
    PurgedKFold,
    WalkForwardSplit,
    average_uniqueness,
    num_concurrent_events,
    sequential_bootstrap,
)
from quantskeptic.data import (
    ar1_returns,
    gaussian_returns,
    noise_strategies,
    random_signal_strategies,
    skewed_returns,
    student_t_returns,
)
from quantskeptic.overfitting import (
    DegradationResult,
    PBOResult,
    degradation_regression,
    probability_of_backtest_overfitting,
)
from quantskeptic.stats import (
    DeflatedSharpeResult,
    HaircutSharpeResult,
    SharpeConfidenceInterval,
    SharpeDifferenceResult,
    adjust_pvalues,
    annualize_sharpe,
    annualize_sharpe_lo,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    expected_max_sharpe,
    haircut_sharpe,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_ratio_confidence_interval,
    sharpe_ratio_difference_test,
    sharpe_std_error,
    sharpe_to_tstat,
    stationary_bootstrap,
    tstat_to_pvalue,
)

__version__ = "0.0.1"

__all__ = [
    "BacktestResult",
    "CombinatorialPurgedCV",
    "DeflatedSharpeResult",
    "DegradationResult",
    "HaircutSharpeResult",
    "PBOResult",
    "PurgedKFold",
    "SharpeConfidenceInterval",
    "SharpeDifferenceResult",
    "WalkForwardSplit",
    "__version__",
    "adjust_pvalues",
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "ar1_returns",
    "average_uniqueness",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "degradation_regression",
    "expected_max_sharpe",
    "gaussian_returns",
    "haircut_sharpe",
    "minimum_track_record_length",
    "noise_strategies",
    "num_concurrent_events",
    "probabilistic_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "random_signal_strategies",
    "sequential_bootstrap",
    "sharpe_ratio",
    "sharpe_ratio_confidence_interval",
    "sharpe_ratio_difference_test",
    "sharpe_std_error",
    "sharpe_to_tstat",
    "skewed_returns",
    "stationary_bootstrap",
    "student_t_returns",
    "tstat_to_pvalue",
    "vectorized_backtest",
]
