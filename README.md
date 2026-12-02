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
| Multiple testing | Bonferroni, Holm, BHY; Harvey–Liu Sharpe haircut | 🚧 |
| Cross-validation | **Purged K-fold with embargo**, Combinatorial Purged CV with path reconstruction, walk-forward (scikit-learn compatible) | 🚧 |
| Overfitting | **Probability of Backtest Overfitting** (CSCV), performance degradation | 🚧 |
| Experiments | "Mining noise", DSR calibration, CV leakage Monte Carlo studies | 🚧 |

See [`BACKLOG.md`](BACKLOG.md) for the roadmap and [`docs/METHODS.md`](docs/METHODS.md)
for the mathematical specification of every method.

## Installation

```bash
pip install git+https://github.com/vqlentinn/quantskeptic.git
# optional extras: scikit-learn integration and plotting for experiments
pip install "quantskeptic[sklearn,plot] @ git+https://github.com/vqlentinn/quantskeptic.git"
```

## Quickstart

```python
import numpy as np
from quantskeptic import sharpe_ratio, annualize_sharpe, probabilistic_sharpe_ratio

returns = np.random.default_rng(0).normal(0.0005, 0.01, 756)  # 3 years of daily returns

sr = sharpe_ratio(returns)  # per-period Sharpe
print(annualize_sharpe(sr, periods_per_year=252))  # annualized (IID)
print(probabilistic_sharpe_ratio(returns))  # P(true Sharpe > 0)
```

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
