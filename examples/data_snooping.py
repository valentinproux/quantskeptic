"""Does any of these strategies beat the benchmark? Data-snooping tests and Sharpe intervals.

A researcher backtests 50 strategy variants on 4 years of daily data against a buy-and-hold
benchmark. Forty-nine of them only add noise around the benchmark; one (column 0) adds a
genuine edge. The script asks, in order: does the best variant beat the benchmark once the
search is accounted for (White's Reality Check, Hansen's SPA)? Which variants do (Romano-Wolf
StepM, with step-down adjusted p-values)? How precise is the winner's Sharpe ratio (stationary
bootstrap interval, Politis-White block length)? Is it really better than the runner-up
(Ledoit-Wolf test of equal Sharpe ratios)?

Run: python examples/data_snooping.py
"""

from __future__ import annotations

import numpy as np

from quantskeptic import (
    gaussian_returns,
    noise_strategies,
    optimal_block_length,
    reality_check,
    sharpe_ratio,
    sharpe_ratio_confidence_interval,
    sharpe_ratio_difference_test,
    stepm,
    superior_predictive_ability,
)

N_OBS, N_STRATEGIES, PERIODS = 1008, 50, 252  # 4 years of daily returns, 50 variants


def show(label: str, value: float, fmt: str = ".3f") -> None:
    print(f"  {label:<42}{value:>8{fmt}}")


# The benchmark, and 50 variants = benchmark + tracking noise; column 0 also has an edge
# of 8 bp a day over the benchmark (an annualized information ratio of about 2.5).
benchmark = gaussian_returns(N_OBS, mean=0.0003, vol=0.01, seed=1)
variants = benchmark[:, None] + noise_strategies(N_OBS, N_STRATEGIES, vol=0.005, seed=2)
variants[:, 0] += 0.0008

for label, returns in (("noise only", variants[:, 1:]), ("one edge", variants)):
    print(f"Market with {label} ({returns.shape[1]} variants)")
    rc = reality_check(returns, benchmark, n_bootstrap=1000, seed=3)
    spa = superior_predictive_ability(returns, benchmark, n_bootstrap=1000, seed=3)
    show("Reality Check p-value (best vs benchmark)", rc.pvalue)
    show("SPA consistent p-value", spa.pvalue)
    step = stepm(returns, benchmark, alpha=0.05, n_bootstrap=1000, seed=3)
    show("StepM: variants beating the benchmark", int(step.rejected.sum()), "d")
    show("StepM: smallest adjusted p-value", float(step.adjusted_pvalues.min()))

# The winner's Sharpe ratio, with a bootstrap interval whose block length is chosen from
# the data (Politis & White 2004, with the Patton et al. 2009 correction).
sharpes = np.array([sharpe_ratio(variants[:, j]) for j in range(N_STRATEGIES)])
first, second = np.argsort(sharpes)[::-1][:2]
winner = variants[:, first]
block = optimal_block_length(winner)
ci = sharpe_ratio_confidence_interval(winner, mean_block_length=block, seed=4)
scale = np.sqrt(PERIODS)
print(f"\nThe winner (variant {first}) and the runner-up (variant {second})")
show("annualized Sharpe ratio of the winner", ci.sharpe_ratio * scale, ".2f")
show("Politis-White block length (days)", block, ".1f")
show("95 % interval, lower (annualized)", ci.lower * scale, ".2f")
show("95 % interval, upper (annualized)", ci.upper * scale, ".2f")
diff = sharpe_ratio_difference_test(winner, variants[:, second])
show("annualized Sharpe ratio of the runner-up", diff.sharpe_ratio_b * scale, ".2f")
show("equal-Sharpe test p-value (HAC)", diff.pvalue)

print("\nThe search tests tell the noise market from the real edge; the Sharpe interval")
print("and the difference test show how much less a single backtest can tell apart.")
