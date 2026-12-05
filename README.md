# quantskeptic

[![CI](https://github.com/vqlentinn/quantskeptic/actions/workflows/ci.yml/badge.svg)](https://github.com/vqlentinn/quantskeptic/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

**Is your backtest real, or did you just find the luckiest of a thousand noise strategies?**

`quantskeptic` is a small, rigorous, fully tested Python library for the statistical
validation of systematic trading strategies and machine-learning signals on financial
time series. It implements the tools quant researchers use to detect backtest
overfitting, selection bias and look-ahead leakage, each one traceable to its paper and
validated against closed forms, published values or Monte Carlo experiments.

## Features

| Area | Tools | Status |
|------|-------|--------|
| Sharpe statistics | Sharpe ratio, IID annualization, **Probabilistic Sharpe Ratio** | ✅ |
| | Standard error under non-normality, Minimum Track Record Length, Lo (2002) annualization | ✅ |
| Selection bias | Expected maximum Sharpe over N trials, **Deflated Sharpe Ratio** | ✅ |
| Multiple testing | Bonferroni, Holm, BH, BHY adjusted p-values; Harvey–Liu Sharpe haircut | ✅ |
| Cross-validation | **Purged K-fold with embargo**, Combinatorial Purged CV with path reconstruction, walk-forward (scikit-learn compatible) | ✅ |
| Overfitting | **Probability of Backtest Overfitting** (CSCV), performance degradation | ✅ |
| Backtesting | Minimal vectorized backtester (one-period lag, turnover, proportional costs) | ✅ |
| Experiments | "Mining noise", DSR calibration, CV leakage Monte Carlo studies (`experiments/`) | ✅ |

See [`BACKLOG.md`](BACKLOG.md) for the roadmap and [`docs/METHODS.md`](docs/METHODS.md)
for the mathematical specification of every method.

## Installation

```bash
pip install git+https://github.com/vqlentinn/quantskeptic.git
# optional extras: scikit-learn integration and plotting for experiments
pip install "quantskeptic[sklearn,plot] @ git+https://github.com/vqlentinn/quantskeptic.git"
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
fooled. See [`docs/METHODS.md`](docs/METHODS.md) §4–7 for the formulas.

## Design principles

1. **Correctness first** — every statistic has known-value, property and calibration tests.
2. **Traceability** — every function cites its paper and equation.
3. **Small typed API** — NumPy / pandas in, floats / arrays / dataclasses out; no hidden state.
4. **Reproducible** — explicit seeds everywhere, no network access in tests or examples.

## How this project is built

This repository is developed by **autonomous AI coding agents** (Claude Code) running in
scheduled sessions, under a written specification ([`docs/VISION.md`](docs/VISION.md),
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`CLAUDE.md`](CLAUDE.md)) and a strict
quality gate (ruff, mypy strict, ≥ 90 % test coverage, statistical calibration tests).
The maintainer sets direction and reviews weekly; the session log is in
[`PROGRESS.md`](PROGRESS.md) and design decisions in [`DECISIONS.md`](DECISIONS.md).

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2).
- Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5).
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.

## License

MIT
