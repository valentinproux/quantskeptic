"""Sharpe-ratio statistics: PSR, DSR, standard errors, bootstrap intervals, multiple testing."""

from __future__ import annotations

from quantskeptic.stats.bootstrap import (
    SharpeConfidenceInterval,
    optimal_block_length,
    sharpe_ratio_confidence_interval,
    stationary_bootstrap,
)
from quantskeptic.stats.data_snooping import (
    RealityCheckResult,
    SPAResult,
    StepMResult,
    reality_check,
    stepm,
    superior_predictive_ability,
)
from quantskeptic.stats.deflated import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
    expected_max_sharpe,
    minimum_backtest_length,
)
from quantskeptic.stats.multiple_testing import (
    HaircutSharpeResult,
    adjust_pvalues,
    haircut_sharpe,
    sharpe_to_tstat,
    tstat_to_pvalue,
)
from quantskeptic.stats.sharpe import (
    annualize_sharpe,
    annualize_sharpe_lo,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)
from quantskeptic.stats.sharpe_difference import (
    SharpeDifferenceResult,
    sharpe_ratio_difference_test,
)

__all__ = [
    "DeflatedSharpeResult",
    "HaircutSharpeResult",
    "RealityCheckResult",
    "SPAResult",
    "SharpeConfidenceInterval",
    "SharpeDifferenceResult",
    "StepMResult",
    "adjust_pvalues",
    "annualize_sharpe",
    "annualize_sharpe_lo",
    "deflated_sharpe_ratio",
    "deflated_sharpe_ratio_from_trials",
    "effective_number_of_trials",
    "expected_max_sharpe",
    "haircut_sharpe",
    "minimum_backtest_length",
    "minimum_track_record_length",
    "optimal_block_length",
    "probabilistic_sharpe_ratio",
    "reality_check",
    "sharpe_ratio",
    "sharpe_ratio_confidence_interval",
    "sharpe_ratio_difference_test",
    "sharpe_std_error",
    "sharpe_to_tstat",
    "stationary_bootstrap",
    "stepm",
    "superior_predictive_ability",
    "tstat_to_pvalue",
]
