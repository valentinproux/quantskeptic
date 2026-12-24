# quantskeptic

[![CI](https://github.com/valentinproux/quantskeptic/actions/workflows/ci.yml/badge.svg)](https://github.com/valentinproux/quantskeptic/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-alpha-orange)

**Is your backtest real, or did you just find the luckiest of a thousand noise strategies?**

`quantskeptic` is a small, rigorous, fully tested Python library for the statistical
validation of systematic trading strategies and machine-learning signals on financial
time series. It implements the tools quant researchers use to detect backtest
overfitting, selection bias and look-ahead leakage, each one traceable to its paper and
validated against closed forms, published values or Monte Carlo experiments.

## Why quantskeptic

Search long enough and noise will hand you a great backtest. In the
[mining-noise experiment](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/mining_noise.md), every market is pure noise
and every moving-average rule has a true Sharpe ratio of 0. Yet the best of 1 000 rules
shows an annualized in-sample Sharpe ratio of about 1.0, and a naive significance test
(PSR against 0) calls it real in 66 % of the markets. Out of sample, the same rule earns
nothing. The Deflated Sharpe Ratio, which accounts for the 1 000 trials, flags none of
them:

![Best in-sample vs out-of-sample Sharpe ratio of the best of N noise rules](https://raw.githubusercontent.com/valentinproux/quantskeptic/main/experiments/results/mining_noise_sharpe.png)

quantskeptic gives you the tools to tell the two apart before capital is at risk.

## Features

| Area | Tools | Status |
|------|-------|--------|
| Sharpe statistics | Sharpe ratio, IID annualization, **Probabilistic Sharpe Ratio** (IID or autocorrelation-robust) | ✅ |
| | Standard error under non-normality and under autocorrelation (HAC), Minimum Track Record Length (same two variants), Lo (2002) annualization | ✅ |
| | Stationary block bootstrap confidence interval for the Sharpe ratio; automatic block length (Politis–White) | ✅ |
| | Test of equal Sharpe ratios of two strategies (Jobson–Korkie/Memmel, Ledoit–Wolf HAC) | ✅ |
| Selection bias | Expected maximum Sharpe over N trials, Minimum Backtest Length, **Deflated Sharpe Ratio**, effective number of independent trials (eigenvalue rules or ONC clustering) | ✅ |
| Multiple testing | Bonferroni, Šidák, Holm, BH, BHY adjusted p-values; Harvey–Liu Sharpe haircut; White Reality Check and Hansen SPA test of the best of N strategies, Romano–Wolf StepM with step-down adjusted p-values (which strategies beat the benchmark) | ✅ |
| Cross-validation | **Purged K-fold with embargo**, Combinatorial Purged CV with path reconstruction, walk-forward (scikit-learn compatible); label uniqueness and sequential bootstrap for overlapping labels | ✅ |
| Overfitting | **Probability of Backtest Overfitting** (CSCV), performance degradation | ✅ |
| Backtesting | Minimal vectorized backtester (one-period lag, turnover, proportional costs) | ✅ |
| Synthetic data | IID Gaussian, Student-t, skewed, AR(1) and GARCH(1,1) returns; independent, equicorrelated or moving-average-rule no-skill strategies | ✅ |
| Experiments | Audit of trend rules on real US market data; "Mining noise", DSR calibration, Sharpe interval coverage, data-snooping power, effective number of trials, CV leakage Monte Carlo studies (`experiments/`) | ✅ |

See [`docs/METHODS.md`](https://github.com/valentinproux/quantskeptic/blob/main/docs/METHODS.md) for the mathematical specification of every method.

## Documentation

The methods, the studies and the report are readable on GitHub (links below). The
documentation site adds a searchable API reference: `pip install -e ".[docs]"`, then
`mkdocs serve`.

## Installation

```bash
pip install git+https://github.com/valentinproux/quantskeptic.git
# optional extras: scikit-learn integration and plotting for experiments
pip install "quantskeptic[sklearn,plot] @ git+https://github.com/valentinproux/quantskeptic.git"
```

## Quickstart

All statistics take **per-period excess returns**; annualization is explicit.

```python
import numpy as np
from quantskeptic import (
    annualize_sharpe,
    deflated_sharpe_ratio_from_trials,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sharpe_std_error,
)
from quantskeptic.data import noise_strategies

returns = np.random.default_rng(0).normal(0.0005, 0.01, 756)  # 3 years of daily returns

sr = sharpe_ratio(returns)  # per-period Sharpe ratio
print(f"annualized SR: {annualize_sharpe(sr, periods_per_year=252):.2f}")  # IID rule
print(f"SR std error:  {sharpe_std_error(returns):.4f}")  # per period, non-normal returns
print(f"PSR(SR* = 0):  {probabilistic_sharpe_ratio(returns):.3f}")  # P(true SR > 0)
print(f"MinTRL:        {minimum_track_record_length(returns):.0f} obs")  # to reach 95 %

# Selection bias: the best of 200 strategies with no edge at all looks great in-sample...
trials = noise_strategies(756, 200, seed=1)
best = deflated_sharpe_ratio_from_trials(trials)
print(f"best SR: {annualize_sharpe(best.sharpe_ratio, 252):.2f} (annualized)")
print(f"PSR of the best: {probabilistic_sharpe_ratio(trials[:, best.best_index]):.3f}")
# ...but the Deflated Sharpe Ratio accounts for the 200 trials.
print(f"DSR of the best: {best.deflated_sharpe_ratio:.3f}")
```

Output:

```text
annualized SR: 0.38
SR std error:  0.0365
PSR(SR* = 0):  0.742
MinTRL:        4830 obs
best SR: 1.26 (annualized)
PSR of the best: 0.984
DSR of the best: 0.301
```

A PSR of 0.98 for the best noise strategy is pure selection bias; the DSR (0.30) is not
fooled. See [`docs/METHODS.md`](https://github.com/valentinproux/quantskeptic/blob/main/docs/METHODS.md) §4–7 for the formulas.

### Leakage-free cross-validation

With overlapping labels (here: the sign of a 20-bar forward return), shuffled K-fold
leaks the test labels into the training set. The splitters purge overlapping labels and
plug into scikit-learn (requires the `sklearn` extra):

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from quantskeptic import CombinatorialPurgedCV, PurgedKFold, ar1_returns

rng = np.random.default_rng(0)
x = np.column_stack([ar1_returns(2000, rho=0.99, vol=1.0, seed=rng) for _ in range(3)])
noise = ar1_returns(2020, rho=0.0, seed=rng)  # independent of x: nothing to predict
y = np.array([noise[t + 1 : t + 21].sum() > 0 for t in range(2000)]).astype(int)
t1 = pd.Series(np.arange(2000) + 20)  # label t is known at bar t + 20

model = KNeighborsClassifier(n_neighbors=1)
for name, cv in [
    ("PurgedKFold", PurgedKFold(n_splits=5, t1=t1, embargo=0.01)),
    ("CombinatorialPurgedCV", CombinatorialPurgedCV(n_groups=6, n_test_groups=2, t1=t1)),
]:
    print(f"{name:22s} accuracy: {cross_val_score(model, x, y, cv=cv).mean():.2f}")
shuffled = KFold(5, shuffle=True, random_state=0)
print(f"{'shuffled KFold':22s} accuracy: {cross_val_score(model, x, y, cv=shuffled).mean():.2f}")
```

```text
PurgedKFold            accuracy: 0.48
CombinatorialPurgedCV  accuracy: 0.51
shuffled KFold         accuracy: 0.75
```

The true accuracy is 0.50; shuffled K-fold reports 0.75.

### Backtest overfitting

Backtest a search space of strategies with the vectorized backtester, then measure how
often the in-sample winner underperforms out of sample (CSCV, Bailey et al. 2017):

```python
from quantskeptic import (
    degradation_regression,
    gaussian_returns,
    probability_of_backtest_overfitting,
    random_signal_strategies,
    vectorized_backtest,
)

market = gaussian_returns(1500, vol=0.01, seed=0)  # a market with no edge to find
search = random_signal_strategies(market, n_strategies=200, seed=1)  # (T, 200) returns
pbo = probability_of_backtest_overfitting(search, n_blocks=16)
print(f"PBO: {pbo.pbo:.2f} over {pbo.n_combinations} CSCV splits")
print(f"OOS-on-IS slope: {degradation_regression(pbo).slope:.2f}")

# The backtester behind it: weights decided at t earn the returns of t + 1, minus costs.
bt = vectorized_backtest([0, 1, 1, -1, 0], [0.0, 0.01, 0.02, -0.01, 0.03], cost_bps=10)
print(bt.net_returns)
```

```text
PBO: 0.79 over 12870 CSCV splits
OOS-on-IS slope: -0.96
[ 0.    -0.001  0.02  -0.012 -0.031]
```

On this market the in-sample winner ranks below the out-of-sample median in 79 % of the
splits. The degradation slope is negative, as it is even for a genuine edge (the two halves
of one sample are mechanically anti-correlated), so read it as a diagnostic, not a test. Across 50 noise markets the PBO averages about 0.5 (see the experiments below).

## Experiments

Reproducible studies, one on real data and six by Monte Carlo, in [`experiments/`](https://github.com/valentinproux/quantskeptic/blob/main/experiments/) (run with
`python experiments/<name>.py`; a few minutes each, about 15 for the data-snooping study; the study on
real data needs a data file, see its docstring):

| Study | Question | Headline |
|-------|----------|----------|
| [Market timing on real data](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/market_timing.md) | Did trend rules time the US market, 1928–2018? | The best of 48 rules in sample has a higher Sharpe ratio than the market in and out of sample (0.51 vs 0.38, 0.73 vs 0.53), but neither difference is significant and no rule had a higher mean return in sample |
| [Mining noise](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/mining_noise.md) | What does searching over N strategies do to the best backtest? | Best IS Sharpe ≈ 1.0 for N = 1 000, OOS ≈ 0; naive PSR fooled in 66 % of markets, DSR in 0 % |
| [DSR calibration](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/dsr_calibration.md) | Are PSR and DSR false positive rates right under fat tails, skew, autocorrelation and GARCH volatility? | PSR size ≈ 5 % under IID and GARCH returns; under AR(1) ρ = 0.2, ≈ 8–10 % with the IID standard error and ≈ 5–6 % with `method="hac"`; DSR conservative |
| [Sharpe interval coverage](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/sharpe_interval_coverage.md) | Do 95 % Sharpe ratio intervals cover the true value? | Yes under IID returns; under AR(1) ρ = 0.5 the IID interval covers 74 %, the bootstrap 87–92 %, HAC 93–95 % |
| [Data-snooping power](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/snooping_power.md) | Which multiple-testing procedure to use among correlated strategies? | Bonferroni-type size falls from 5.8 % to 0.8 % at correlation 0.9, Reality Check, SPA and StepM stay ≈ 4–7 %; StepM finds the most true edges; DSR rarely wrong but low power |
| [Effective number of trials](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/effective_trials.md) | Should the DSR count correlated trials as fewer? | Not when V is measured across the same trials: N = M matches the expected best Sharpe ratio of equicorrelated trials; for clustered trials Galwey is closest; ONC finds clusters in pure noise |
| [CV leakage](https://github.com/valentinproux/quantskeptic/blob/main/experiments/results/cv_leakage.md) | How biased is cross-validated accuracy with overlapping labels? | Shuffled K-fold +0.13 to +0.23; purged K-fold, CPCV and walk-forward ≈ 0 |

Short runnable walkthroughs of each module are in [`examples/`](https://github.com/valentinproux/quantskeptic/blob/main/examples/)
(`python examples/deflated_sharpe.py`, `purged_cv_sklearn.py`, `pbo.py`,
[`data_snooping.py`](https://github.com/valentinproux/quantskeptic/blob/main/examples/data_snooping.py),
[`label_uniqueness.py`](https://github.com/valentinproux/quantskeptic/blob/main/examples/label_uniqueness.py)), and
[`strategy_audit.py`](https://github.com/valentinproux/quantskeptic/blob/main/examples/strategy_audit.py) runs every check of the library on one
selected strategy (PSR and DSR with HAC errors, effective trials, PBO, StepM, haircut,
bootstrap interval) and ends with a pass/fail summary. The methods and
all the studies (market timing, mining noise, calibration, leakage, interval coverage, data-snooping power,
effective trials) are written up in the [technical report](https://github.com/valentinproux/quantskeptic/blob/main/docs/report/report.md).

## Design principles

1. **Correctness first** — every statistic has known-value, property and calibration tests.
2. **Traceability** — every function cites its paper and equation.
3. **Small typed API** — NumPy / pandas in, floats / arrays / dataclasses out; no hidden state.
4. **Reproducible** — explicit seeds everywhere, no network access in tests or examples.

## Development

The scope is set in [`docs/VISION.md`](https://github.com/valentinproux/quantskeptic/blob/main/docs/VISION.md) and the layout and conventions in
[`docs/ARCHITECTURE.md`](https://github.com/valentinproux/quantskeptic/blob/main/docs/ARCHITECTURE.md). Every change passes `bash scripts/check.sh`
(ruff, strict mypy, ≥ 90 % test coverage, statistical calibration tests), which CI runs on
Python 3.11, 3.12 and 3.13.

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2).
- Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.

## License

MIT
