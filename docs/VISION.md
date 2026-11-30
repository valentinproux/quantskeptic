# Vision

> This file is owned by the human maintainer. Agents must not edit it.

## One-sentence pitch

**quantskeptic** is a small, rigorous, well-tested Python library that answers the
question every systematic fund asks before allocating capital to a strategy:

> *"Is this backtest real, or is it the product of overfitting, leakage and multiple testing?"*

## Why this project exists

Backtest overfitting is the main reason systematic strategies fail out of sample.
The statistical tools to detect it are well known in the literature
(Bailey & López de Prado; Harvey, Liu & Zhu; Lo), but open-source implementations
are scattered, partially maintained, closed-source, or untested. quantskeptic
aims to be the **reference, readable, tested implementation** of these tools.

## Target users

- Quant researchers validating a signal or a strategy before production.
- ML practitioners applying scikit-learn / PyTorch models to financial time series
  who need leakage-free cross-validation.
- Students and reviewers who want to reproduce results from the papers.

## Principles (in priority order)

1. **Correctness first.** Every statistic is validated against a closed-form result,
   a value published in the original paper, or a Monte Carlo experiment.
   A wrong p-value is worse than no p-value.
2. **Traceability.** Every public function cites its source (paper, equation number)
   in its docstring and in `docs/METHODS.md`.
3. **Small, composable, typed API.** Plain NumPy / pandas inputs, no hidden state,
   no framework lock-in. scikit-learn compatible where it makes sense (CV splitters).
4. **Reproducibility.** All randomness takes a `seed` / `np.random.Generator`.
   Tests and examples never depend on network access.
5. **Readable code over clever code.** A reviewer should be able to check a function
   against the paper in five minutes.

## In scope

- Sharpe ratio statistics: standard errors under non-normality and autocorrelation,
  Probabilistic Sharpe Ratio, Deflated Sharpe Ratio, Minimum Track Record Length,
  expected maximum Sharpe under multiple trials.
- Leakage-free cross-validation for time series: purged K-fold with embargo,
  Combinatorial Purged CV (CPCV) with backtest path reconstruction, walk-forward.
- Backtest overfitting diagnostics: Probability of Backtest Overfitting (CSCV),
  performance degradation, multiple-testing corrections and Sharpe haircuts.
- A minimal vectorized backtester (signals -> positions -> net returns with costs),
  only as much as needed to run the experiments.
- Synthetic data generators used for tests and Monte Carlo studies.
- Reproducible experiments demonstrating each tool (e.g. "mining noise" demo).
- A short technical report summarizing the Monte Carlo validation studies.

## Out of scope (non-goals)

- A full-featured backtesting engine, order book simulation, live trading, brokers.
- Data vendors, scraping, databases, paid data.
- Web apps, dashboards, GUIs, REST APIs.
- Portfolio optimization libraries (beyond what an experiment strictly needs).
- Deep learning model zoos. Models are the user's business; we validate them.
- Rewriting the project in another language or framework.

## What "done" looks like for v0.1.0

- Milestones M1–M4 of `BACKLOG.md` complete, test coverage >= 90 %.
- Every public function documented, cited, and validated.
- The "mining noise" experiment runs end-to-end from a single command and produces
  the figures used in the README.
- `pip install .` works on Python 3.11–3.13; CI green.
