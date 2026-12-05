"""Probability of Backtest Overfitting of a strategy search, with the vectorized backtester.

We search over 100 moving-average crossover rules (windows 2 to 30) on two simulated
markets built from the same random shocks: one with no predictability (IID returns) and
one with momentum (AR(1) returns, rho = 0.2), where short trend-following rules have a
genuine edge. Combinatorially symmetric
cross-validation (CSCV) measures how often the in-sample winner falls below the median
out of sample.

Run: python examples/pbo.py
"""

from __future__ import annotations

import numpy as np

from quantskeptic import (
    annualize_sharpe,
    ar1_returns,
    degradation_regression,
    probability_of_backtest_overfitting,
    random_signal_strategies,
    sharpe_ratio,
    vectorized_backtest,
)

# The backtester: target weights decided at the end of period t earn the returns of
# period t + 1; costs (bps of traded notional) are charged when the weights change.
bt = vectorized_backtest([0, 1, 1, -1, 0], [0.0, 0.01, 0.02, -0.01, 0.03], cost_bps=10)
print("toy backtest: turnover", bt.turnover, "net returns", bt.net_returns)

N_OBS, N_RULES, MAX_WINDOW, COST_BPS = 2000, 100, 30, 1.0
markets = {
    "no predictability (rho = 0)": ar1_returns(N_OBS, rho=0.0, vol=0.01, seed=1),
    "momentum (rho = 0.2)": ar1_returns(N_OBS, rho=0.2, vol=0.01, seed=1),
}
for name, market in markets.items():
    # (T, N_RULES) net returns of rules with random windows, run through the backtester;
    # the first MAX_WINDOW - 1 rows (every rule still flat) are dropped.
    search = random_signal_strategies(
        market, N_RULES, max_window=MAX_WINDOW, cost_bps=COST_BPS, seed=5
    )[MAX_WINDOW - 1 :]
    sharpes = np.array([sharpe_ratio(search[:, j]) for j in range(N_RULES)])
    result = probability_of_backtest_overfitting(search, n_blocks=16)
    degradation = degradation_regression(result)
    # The OOS-on-IS slope is negative in both markets: IS and OOS halves of one sample are
    # mechanically anti-correlated (METHODS §8). PBO and the loss probability discriminate.
    print(f"\nMarket with {name}")
    rows = {
        "best full-sample SR (annualized)": f"{annualize_sharpe(sharpes.max(), 252):.2f}",
        "share of rules with SR > 0": f"{np.mean(sharpes > 0):.0%}",
        f"PBO ({result.n_combinations} CSCV splits)": f"{result.pbo:.2f}",
        "P(OOS loss of the IS winner)": f"{result.prob_loss:.2f}",
        "OOS-on-IS slope": f"{degradation.slope:.2f}",
    }
    for label, value in rows.items():
        print(f"  {label:<36}{value:>6}")
