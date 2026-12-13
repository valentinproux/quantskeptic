"""Is the best of many backtests real? Sharpe ratio statistics and selection bias.

A researcher tries 100 strategy variants on 3 years of daily data and keeps the best one.
None of them has any edge. This script shows how the standard and the deflated statistics
judge the winner, next to a single strategy with a genuine edge of the same size.

Run: python examples/deflated_sharpe.py
"""

from __future__ import annotations

from quantskeptic import (
    annualize_sharpe,
    deflated_sharpe_ratio_from_trials,
    gaussian_returns,
    haircut_sharpe,
    minimum_track_record_length,
    noise_strategies,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
)

N_OBS, N_TRIALS, PERIODS = 756, 100, 252  # 3 years of daily returns, 100 variants


def show(label: str, value: float, fmt: str = ".3f") -> None:
    print(f"  {label:<42}{value:>8{fmt}}")


# 1. The search: 100 variants with a true Sharpe ratio of 0; keep the best in-sample.
trials = noise_strategies(N_OBS, N_TRIALS, vol=0.01, seed=7)
best = deflated_sharpe_ratio_from_trials(trials)
winner = trials[:, best.best_index]
sharpe_annual = annualize_sharpe(best.sharpe_ratio, PERIODS)

print(f"Best of {N_TRIALS} no-skill variants")
show("annualized Sharpe ratio", sharpe_annual, ".2f")
show("PSR vs 0 (ignores the search)", probabilistic_sharpe_ratio(winner))
show(
    f"expected max SR of {N_TRIALS} null trials",
    annualize_sharpe(best.expected_max_sharpe, PERIODS),
    ".2f",
)
show("Deflated Sharpe Ratio", best.deflated_sharpe_ratio)

# 2. Multiple testing (Harvey & Liu 2015): haircut the Sharpe ratio for 100 tests. Without
#    the other tests' p-values the haircut is a conservative bound (DECISIONS D9).
haircut = haircut_sharpe(sharpe_annual, years=N_OBS / PERIODS, n_tests=N_TRIALS, method="bhy")
show("BHY-haircut Sharpe ratio", haircut.haircut_sharpe_ratio, ".2f")

# 3. One strategy with a real edge (true annualized SR about 1.6), tested on its own.
skilled = gaussian_returns(N_OBS, mean=0.001, vol=0.01, seed=8)
print("\nA single strategy with a genuine edge")
show("annualized Sharpe ratio", annualize_sharpe(sharpe_ratio(skilled), PERIODS), ".2f")
show("PSR vs 0 (no search: nothing to deflate)", probabilistic_sharpe_ratio(skilled))
show("minimum track record for 95 % (days)", minimum_track_record_length(skilled), ".0f")

print("\nSame Sharpe ratio, same PSR: only the number of trials tells them apart.")
