"""A full audit of one selected strategy: is its backtest evidence of skill?

A researcher tried 40 variants of a daily strategy over 4 years and kept the best one. The
variants are correlated (they share most of their positions) and their returns are mildly
autocorrelated (rho = 0.2, as for a slow strategy). Variant 0 has a genuine edge; the others
have none. The script runs, on the same data, every check of the library that bears on the
question and ends with a one-line verdict per check:

- PSR against 0 with the IID and the HAC standard error (Bailey & López de Prado 2012;
  Lo 2002), and the minimum track record length;
- effective number of trials (Galwey 2009) and Deflated Sharpe Ratio with HAC errors
  (Bailey & López de Prado 2014);
- Probability of Backtest Overfitting over the 40 variants (Bailey et al. 2017);
- Romano-Wolf StepM against a zero benchmark (Romano & Wolf 2005);
- Harvey-Liu haircut of the annualized Sharpe ratio (Harvey & Liu 2015);
- stationary-bootstrap interval of the Sharpe ratio (Politis & Romano 1994) with the
  Politis-White block length.

Run: python examples/strategy_audit.py
"""

from __future__ import annotations

import math

import numpy as np

from quantskeptic import (
    correlated_strategies,
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
    haircut_sharpe,
    minimum_track_record_length,
    optimal_block_length,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    sharpe_ratio_confidence_interval,
    stepm,
)

N_OBS, N_VARIANTS, PERIODS, RHO = 1008, 40, 252, 0.2
EDGE = 0.0012  # daily mean of variant 0: an annualized Sharpe ratio of about 1.9


def show(label: str, value: float, fmt: str = ".3f") -> None:
    print(f"  {label:<48}{value:>8{fmt}}")


# Correlated no-skill variants, made autocorrelated by an AR(1) filter that keeps their
# volatility (x_t = rho x_{t-1} + sqrt(1 - rho^2) e_t), plus an edge in variant 0.
shocks = correlated_strategies(N_OBS, N_VARIANTS, correlation=0.5, vol=0.01, seed=11)
trials = np.empty_like(shocks)
trials[0] = shocks[0]
for t in range(1, N_OBS):
    trials[t] = RHO * trials[t - 1] + math.sqrt(1.0 - RHO**2) * shocks[t]
trials[:, 0] += EDGE

# The DSR deflates by the raw number of trials: its variance of the Sharpe ratios is measured
# across the same correlated trials, which already removes their common part (METHODS §17).
dsr = deflated_sharpe_ratio_from_trials(trials, method="hac")
best = trials[:, dsr.best_index]
scale = math.sqrt(PERIODS)
years = N_OBS / PERIODS
print(f"Selected variant {dsr.best_index} of {N_VARIANTS} ({years:.0f} years of daily returns)")
show("annualized Sharpe ratio", dsr.sharpe_ratio * scale, ".2f")

print("\nSingle-strategy tests (they ignore the search)")
psr_iid = probabilistic_sharpe_ratio(best, 0.0)
psr_hac = probabilistic_sharpe_ratio(best, 0.0, method="hac")
show("PSR vs 0, IID standard error", psr_iid)
show("PSR vs 0, HAC standard error", psr_hac)
show("minimum track record (years, IID)", minimum_track_record_length(best) / PERIODS, ".1f")
mintrl_hac = minimum_track_record_length(best, method="hac") / PERIODS
show("minimum track record (years, HAC)", mintrl_hac, ".1f")

print("\nThe search")
n_eff = effective_number_of_trials(trials)
show("effective number of trials (Galwey)", n_eff, ".1f")
show("expected best Sharpe of no-skill trials (ann.)", dsr.expected_max_sharpe * scale, ".2f")
show("Deflated Sharpe Ratio (HAC)", dsr.deflated_sharpe_ratio)
pbo = probability_of_backtest_overfitting(trials, n_blocks=8)
show("Probability of Backtest Overfitting", pbo.pbo)
step = stepm(trials, alpha=0.05, n_bootstrap=1000, seed=12)
show("StepM: variants beating zero", int(step.rejected.sum()), "d")
show(
    "StepM: adjusted p-value of the selected variant", float(step.adjusted_pvalues[dsr.best_index])
)
# The haircut corrects individual p-values, which ignore the correlation of the trials: use
# the effective number of trials. Its t-statistic SR * sqrt(years) assumes IID returns.
haircut = haircut_sharpe(dsr.sharpe_ratio * scale, years, math.ceil(n_eff), "holm")
show("haircut Sharpe ratio (Holm, effective trials)", haircut.haircut_sharpe_ratio, ".2f")
show("haircut", haircut.haircut, ".0%")

print("\nPrecision of the Sharpe ratio")
block = optimal_block_length(best)
ci = sharpe_ratio_confidence_interval(best, mean_block_length=block, seed=13)
show("Politis-White block length (days)", block, ".1f")
show("95 % bootstrap interval, lower (annualized)", ci.lower * scale, ".2f")
show("95 % bootstrap interval, upper (annualized)", ci.upper * scale, ".2f")

checks = [
    ("PSR vs 0 > 0.95 (HAC)", psr_hac > 0.95),
    ("track record longer than the HAC minimum", years > mintrl_hac),
    ("DSR > 0.95 (HAC)", dsr.deflated_sharpe_ratio > 0.95),
    ("PBO < 0.5", pbo.pbo < 0.5),
    ("StepM rejects the selected variant", bool(step.rejected[dsr.best_index])),
    ("haircut Sharpe ratio > 0.5", haircut.haircut_sharpe_ratio > 0.5),
    ("bootstrap interval excludes 0", ci.lower > 0.0),
]
print("\nSummary")
for label, passed in checks:
    print(f"  {label:<48}{'pass' if passed else 'FAIL':>8}")
print(f"  {'checks passed':<48}{sum(p for _, p in checks):>6d}/{len(checks)}")
print("\nThe DSR asks the hardest question (better than the luckiest of the trials?); the")
print("other checks agree that the selected variant is more than the luck of the search.")
