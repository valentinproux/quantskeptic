# Architecture

> Agents may extend this file when they add a module, but must not change the
> layout, the dependency policy or the API conventions without a human decision
> recorded in `DECISIONS.md`.

## Package layout

```
src/quantskeptic/
├── __init__.py          # version + curated top-level re-exports
├── py.typed
├── _validation.py       # shared input checks (as_returns_array, check_seed, ...)
├── stats/               # Sharpe-ratio statistics
│   ├── sharpe.py        # sharpe_ratio, annualize, sharpe_std_error, PSR, minTRL
│   ├── deflated.py      # expected_max_sharpe, MinBTL, deflated_sharpe_ratio, effective trials
│   ├── _clustering.py   # ONC clustering (k-means, silhouette) for the effective trials
│   ├── bootstrap.py     # stationary bootstrap, Politis–White block length, Sharpe CI
│   ├── data_snooping.py # White Reality Check, Hansen SPA, Romano–Wolf StepM
│   ├── sharpe_difference.py  # test of equal Sharpe ratios (Memmel, Ledoit–Wolf HAC)
│   ├── _hac.py          # prewhitened QS-kernel long-run covariance (Sharpe SE, difference test)
│   └── multiple_testing.py  # Bonferroni, Holm, BHY, Sharpe haircuts
├── cv/                  # leakage-free cross-validation (sklearn-compatible splitters)
│   ├── _purging.py      # shared label-span validation and purging helpers
│   ├── purged.py        # PurgedKFold (purging + embargo)
│   ├── combinatorial.py # CombinatorialPurgedCV + path reconstruction
│   ├── walk_forward.py  # WalkForwardSplit (expanding / rolling)
│   └── uniqueness.py    # label concurrency, average uniqueness, sequential bootstrap
├── overfitting/         # backtest overfitting diagnostics
│   └── pbo.py           # CSCV, probability of backtest overfitting, degradation
├── backtest/            # minimal vectorized backtester
│   └── vectorized.py    # positions -> gross/net returns, turnover, costs
└── data/                # synthetic data for tests and experiments
    └── synthetic.py     # gaussian / student-t / AR(1) returns, noise strategies
tests/                   # mirrors src/ one-to-one: tests/stats/test_sharpe.py, ...
examples/                # runnable scripts: python examples/<name>.py
experiments/             # Monte Carlo studies (outputs go to experiments/results/)
docs/                    # VISION, ARCHITECTURE, METHODS, report/
```

New sub-packages require a `DECISIONS.md` entry.

## Dependency policy

- **Runtime:** `numpy`, `scipy`, `pandas`. Nothing else.
- **Optional extras:** `scikit-learn` (`[sklearn]`, CV splitters integration tests),
  `matplotlib` (`[plot]`, examples and experiments only).
- **Dev:** `pytest`, `pytest-cov`, `hypothesis`, `ruff`, `mypy`.
- Adding any other dependency requires a human decision. Agents: write a question in
  `QUESTIONS.md` instead.
- Library code must never import matplotlib or scikit-learn at module import time.

## API conventions

- Inputs: 1-D returns accept `np.ndarray | pd.Series | list[float]`; 2-D accept
  `np.ndarray | pd.DataFrame` with shape `(n_observations, n_strategies)`.
  Normalize with helpers from `_validation.py`.
- Returns are **simple, per-period, non-annualized** unless a function name says
  otherwise. Annualization is always explicit (`periods_per_year` argument).
- Sharpe ratios are per-period unless stated. Risk-free rate is assumed already
  subtracted (excess returns) unless a `risk_free` argument exists.
- Kurtosis convention: functions take **non-excess (Pearson) kurtosis** where the
  paper does, and the docstring states it explicitly.
- Randomness: functions accept `seed: int | np.random.Generator | None` and use
  `np.random.default_rng(seed)`. Never use the global NumPy RNG.
- Errors: raise `ValueError` with an actionable message on invalid input
  (NaNs, too few observations, wrong shape). No silent NaN propagation.
- Scalars out: return Python `float`; vectors out: `np.ndarray`; named results with
  several fields: a frozen `@dataclass` (e.g. `PBOResult`).
- CV splitters follow the scikit-learn splitter protocol
  (`split(X, y=None, groups=None)` yielding `(train_idx, test_idx)` and
  `get_n_splits`) without inheriting from scikit-learn classes.

## Docstring template (NumPy style)

```python
def probabilistic_sharpe_ratio(...) -> float:
    """One-line summary.

    Longer explanation in plain words.

    Parameters
    ----------
    ...

    Returns
    -------
    ...

    References
    ----------
    Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
    Journal of Risk, 15(2). Eq. (9).

    Examples
    --------
    >>> ...
    """
```

## Testing strategy

Each public function needs, at minimum:

1. **Known-value test** — against a closed form or a number published in the paper
   (cite the table / equation in the test name or comment).
2. **Property tests** — invariances (scale, sign, monotonicity) with `hypothesis`
   where natural.
3. **Edge-case tests** — invalid inputs raise `ValueError`.
4. **Statistical calibration test** where applicable — Monte Carlo check that a
   p-value / probability is calibrated under the null. Keep each such test < 5 s,
   fix the seed, and use tolerances justified in a comment.

Tests never touch the network or the filesystem outside `tmp_path`.

## Quality gate

`bash scripts/check.sh` runs ruff (lint + format check), mypy (strict on `src/`),
and pytest with coverage (`--cov-fail-under=90`).
CI runs the same script. A commit to `main` is only allowed if it passes.
