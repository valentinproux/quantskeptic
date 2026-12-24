# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning: SemVer.

## [Unreleased]

## [0.2.0] - 2026-12-24

First tagged release.

### Added
- Documentation site (MkDocs) with an API reference, built in CI; `docs` extra. The README
  uses absolute links, so that it also works on PyPI.
- Manual `Publish` workflow: builds a tagged version and uploads it to PyPI with trusted
  publishing.
- Case study on real data, `experiments/market_timing.py` (results in
  `experiments/results/market_timing.md`): audit of 48 trend rules on the US stock market,
  1928–2018. The selected rule has a higher Sharpe ratio than the market in and out of
  sample, but neither difference is significant and no rule had a higher mean return in
  sample. The data file is not included; the script documents where to find it.
- `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio` and
  `deflated_sharpe_ratio_from_trials`: `method="hac"` uses the autocorrelation-robust standard
  error of the Sharpe ratio (Lo 2002). On AR(1) returns with ρ = 0.2 and no skill, the false
  positive rate of the PSR at 5 % drops from 9.0 % to 5.1 % (T = 250). The default
  `"mertens"` is unchanged.
- `minimum_track_record_length`: `method="hac"`, the number of observations needed when the
  returns are autocorrelated, consistent with the HAC version of the PSR (about 1.5 times the
  IID length for an AR(1) with ρ = 0.2).
- Experiment `experiments/sharpe_interval_coverage.py` (results in
  `experiments/results/sharpe_interval_coverage.md`): coverage and width of 95 % Sharpe ratio
  intervals. Under AR(1) returns with ρ = 0.5 the IID interval covers the true value in 74 %
  of cases, the HAC interval in 93–95 % and the stationary-bootstrap intervals in 87–92 %; all
  are close to nominal on IID returns.
- Synthetic data: `garch_returns`, Gaussian GARCH(1,1) returns with a target mean and
  unconditional volatility (Bollerslev 1986; documented burn-in, default 1 000 periods), and
  `correlated_strategies`, equicorrelated no-skill strategies with a given `correlation`.
- Experiment `experiments/snooping_power.py` (results in
  `experiments/results/snooping_power.md`): size and power of Bonferroni, Holm, Šidák, BHY,
  Reality Check, SPA, StepM and the DSR among 20 equicorrelated strategies. The corrections
  of individual p-values become conservative as the correlation grows (size 5.8 % → 0.8 % at
  correlation 0.9) while the Reality Check, the SPA and StepM stay at 4–7 %; StepM finds the
  most true edges;
  the DSR rarely makes a false claim but finds one true edge (t ≈ 2.7) in only 8–40 % of
  the samples.
- Experiment `experiments/effective_trials.py` (results in
  `experiments/results/effective_trials.md`): the DSR of the best of M correlated no-skill
  trials with N = M or each `effective_number_of_trials` rule. With the variance of the Sharpe
  ratios taken across the same trials, N = M already gives the right benchmark for
  equicorrelated trials and the eigenvalue rules make the DSR less conservative; with
  clustered trials Galwey is the closest rule. ONC finds clusters in independent trials.
- Experiment `experiments/dsr_calibration.py` now also runs the PSR and the DSR with
  `method="hac"` and under a GARCH(1,1) null. Under AR(1) returns with ρ = 0.2 the size of the
  PSR at 5 % is 4.7–5.7 % with HAC against 8.0–10.1 % with the default; GARCH volatility
  clustering leaves it near 5 % with either.
- `adjust_pvalues` and `haircut_sharpe`: `method="sidak"`, `1 − (1 − p)^m`, the
  independent-tests formula of Harvey & Liu (2015); reproduces their worked example
  (Sharpe ratio 0.75 over 20 years and 200 tests → 0.32).
- Examples: `examples/strategy_audit.py`, a full audit of one selected strategy among 40
  correlated, autocorrelated variants ending in a pass/fail summary, and
  `examples/label_uniqueness.py`, label concurrency, average uniqueness and the sequential
  against the standard bootstrap.

### Changed
- **`stepm` and `superior_predictive_ability` give different (larger) p-values.** The
  bootstrap statistics are now divided by standard deviations recomputed on each resample, as
  Romano & Wolf (2005) prescribe for the studentized StepM, instead of those of the original
  sample. The old version rejected too often on short samples: for 20 strategies without edge
  and a nominal 5 %, 13.0 % at T = 100 and 7.3 % at T = 500, now 5.8 % and 5.5 %.
  `restudentize=False` restores it (for the SPA it is Hansen's original test); the results
  have a new `restudentize` field. The new default is about five times slower.
- Technical report (`docs/report/report.md`): covers the HAC standard error, the HAC MinTRL,
  stationary-bootstrap intervals and the automatic block length, the effective number of
  trials, Šidák, the data-snooping tests and the synthetic GARCH and equicorrelated nulls,
  with the results of the interval coverage, data-snooping, effective-trials and extended
  calibration studies; the limitations section is updated accordingly.
- Docstrings of `deflated_sharpe_ratio_from_trials` and `effective_number_of_trials`: the
  advice on when to replace the number of columns by an effective number of trials now
  follows the effective-trials study (keep `N = M` for uncorrelated or equicorrelated trials,
  use an effective count for distinct groups of near-copies).

### Fixed
- `minimum_track_record_length` raises `ValueError` instead of `OverflowError` when the Sharpe
  ratio exceeds the benchmark by so little that the result overflows float64.

## [0.1.0] - 2026-12-14

First release. The `Changed` and `Fixed` entries below record changes made during
development, before any release; each describes the behavior as released.

### Added
- `sharpe_ratio`, `annualize_sharpe`, `probabilistic_sharpe_ratio`.
- Synthetic data: `gaussian_returns`, `noise_strategies`.
- `sharpe_std_error`: standard error of the Sharpe ratio under non-normal returns
  (Mertens 2002 / Opdyke 2007); `probabilistic_sharpe_ratio` now builds on it.
- `minimum_track_record_length` (Bailey & López de Prado 2012); returns `inf` when the
  observed Sharpe ratio does not beat the benchmark.
- `annualize_sharpe_lo`: annualization of the Sharpe ratio under serial correlation
  (Lo 2002), with optional truncation of the autocorrelation sum (`max_lag`).
- Synthetic data: `student_t_returns` (fat tails), `ar1_returns` (stationary AR(1)) and
  `skewed_returns` (two-Gaussian jump mixture with exact target skewness), all with target
  mean and volatility.
- `expected_max_sharpe`: expected maximum Sharpe ratio over N no-skill trials
  (Bailey & López de Prado 2014), the benchmark of the Deflated Sharpe Ratio.
- `deflated_sharpe_ratio` (Bailey & López de Prado 2014) and
  `deflated_sharpe_ratio_from_trials`, which selects the best column of a `(T, N)` trial
  matrix and returns a `DeflatedSharpeResult` (DSR, selected index, Sharpe ratio, `SR_0`,
  `N`, `V`).
- `adjust_pvalues(pvalues, method)`: Bonferroni, Holm, Benjamini–Hochberg and
  Benjamini–Hochberg–Yekutieli adjusted p-values.
- `haircut_sharpe(sharpe_ratio, years, n_tests, method, other_pvalues=None)` →
  `HaircutSharpeResult`: Harvey & Liu (2015) multiple-testing haircut of an annualized
  Sharpe ratio (conservative bound when the other tests' p-values are unknown);
  helpers `sharpe_to_tstat` and `tstat_to_pvalue`.
- `PurgedKFold(n_splits, t1=None, embargo=0.0)`: scikit-learn-compatible K-fold splitter
  with purging of overlapping label spans and embargo (López de Prado 2018, ch. 7);
  integer or datetime (naive or tz-aware) label times.
- `WalkForwardSplit(n_splits, train_size=None, test_size=None, gap=0, expanding=True,
  t1=None)`: expanding or rolling walk-forward splits with `TimeSeriesSplit` semantics and
  purging of overlapping labels.
- `CombinatorialPurgedCV(n_groups=6, n_test_groups=2, t1=None, embargo=0.0)`:
  scikit-learn-compatible Combinatorial Purged Cross-Validation splitter, `C(N, k)` splits
  with purging and embargo around every test group (López de Prado 2018, ch. 12).
- `CombinatorialPurgedCV.get_n_paths()`, `.paths()` and `.assemble_paths(predictions)`:
  stitch the out-of-sample predictions of all CPCV splits into `φ = C(N−1, k−1)`
  full-length backtest paths, returned as a `(T, φ)` array.
- `probability_of_backtest_overfitting(perf_matrix, n_blocks=16, metric="sharpe")` →
  `PBOResult`: Probability of Backtest Overfitting by Combinatorially Symmetric
  Cross-Validation (Bailey, Borwein, López de Prado & Zhu 2017), with the logits, relative
  OOS ranks, selected configuration and its IS/OOS performance per combination, and the
  probability of loss.
- `degradation_regression(result)` → `DegradationResult`: OLS slope, intercept and `R²` of
  the out-of-sample on the in-sample performance of the CSCV-selected configurations
  (performance degradation, Bailey et al. 2017).
- `probability_of_backtest_overfitting(..., metric=callable)`: custom performance metric
  that scores all columns of an in-sample or out-of-sample block in one call
  (`(n_rows, N)` array → `N` finite scores, higher is better).
- `vectorized_backtest(positions, asset_returns, cost_bps=0.0)` → `BacktestResult`: minimal
  vectorized backtester with a one-period lag between the target weights and the returns
  they earn, turnover and proportional transaction costs (gross and net returns).
- Synthetic data: `random_signal_strategies(asset_returns, n_strategies, min_window=2,
  max_window=100, cost_bps=0.0, seed=None)`: returns of randomly parametrized long/short
  moving-average crossover rules on one asset, a realistic search space for
  overfitting experiments.
- Experiment `experiments/mining_noise.py` (results in `experiments/results/mining_noise.md`
  and two figures): on pure-noise markets, the best in-sample Sharpe ratio of a search over
  N ∈ {1, 10, 100, 1000} moving-average rules grows with N while its out-of-sample Sharpe
  ratio stays ≈ 0; the naive PSR flags up to 66 % of these winners, the DSR none; PBO ≈ 0.5.
- Experiment `experiments/dsr_calibration.py` (results in
  `experiments/results/dsr_calibration.md`): false positive rates of the PSR and of the DSR
  under Gaussian, fat-tailed, skewed and AR(1) null returns. The PSR keeps its 5 % size under
  IID non-normal returns but not under positive autocorrelation (≈ 9–10 % for ρ = 0.2); the
  DSR of the best of 10 or 100 strategies exceeds 0.95 in well under 1 % of cases.
- Experiment `experiments/cv_leakage.py` (results in `experiments/results/cv_leakage.md`):
  bias of cross-validated accuracy on unpredictable overlapping labels — shuffled K-fold
  overstates a no-skill model's accuracy by 0.13 (5-bar labels) to 0.23 (20-bar labels),
  while purged K-fold, CPCV and walk-forward stay at 0.50.
- README: "Why quantskeptic" section with the mining-noise figure, quickstarts for
  leakage-free cross-validation and backtest overfitting (PBO, vectorized backtester), and
  a table of the experiments with their headline results.
- `examples/`: runnable scripts `deflated_sharpe.py` (selection bias: PSR vs DSR vs
  haircut), `purged_cv_sklearn.py` (leakage-free CV and CPCV backtest paths) and `pbo.py`
  (vectorized backtester and PBO on a noise vs a momentum market).
- Technical report draft `docs/report/report.md`: the problem and the methods with their
  equations and references, and the Monte Carlo validation section (mining noise,
  PSR/DSR calibration, CV leakage), limitations and conclusion; linked from the README.
- `docs/RELEASE.md`: release checklist for v0.1.0 and readiness against the VISION
  criteria; a test checks that `quantskeptic.__version__` matches the package metadata.
- `num_concurrent_events(t1, bar_index=None)`, `average_uniqueness(t1, bar_index=None)` and
  `sequential_bootstrap(t1, n_samples=None, bar_index=None, seed=None)`: label concurrency,
  average uniqueness and the sequential bootstrap for overlapping labels (López de Prado
  2018, ch. 4), with the same `t1` convention as the CV splitters.
- `stationary_bootstrap(n_observations, mean_block_length, n_bootstrap=1000, seed=None)`
  (Politis & Romano 1994) and `sharpe_ratio_confidence_interval(returns, confidence=0.95,
  mean_block_length=None, n_bootstrap=2000, seed=None)` → `SharpeConfidenceInterval`:
  percentile confidence interval and bootstrap standard error of the Sharpe ratio that
  remain valid under autocorrelation.
- `sharpe_ratio_difference_test(returns_a, returns_b, method="hac")` →
  `SharpeDifferenceResult`: test of equal Sharpe ratios of two strategies over the same
  periods, with the Ledoit & Wolf (2008) HAC standard error (prewhitened Quadratic Spectral
  kernel, Andrews' automatic bandwidth) or the Jobson–Korkie/Memmel (2003) IID normal one.
- `effective_number_of_trials(trial_returns, method="galwey")`: effective number of
  independent trials from the eigenvalues of the trials' correlation matrix (Galwey 2009;
  also Li & Ji 2005 and Nyholt 2004), to use as `N` in the Deflated Sharpe Ratio.
- `effective_number_of_trials(..., method="onc", seed=...)`: number of clusters of the
  trials by the Optimal Number of Clusters algorithm (López de Prado & Lewis 2019), with a
  self-contained seeded k-means (no scikit-learn needed).
- `sharpe_std_error(returns, method="hac")`: standard error of the Sharpe ratio under
  serial correlation and heteroskedasticity (Lo 2002 GMM delta method, with the
  prewhitened QS-kernel estimator of the Ledoit–Wolf test); the default `"mertens"` is
  unchanged.
- `reality_check` (White 2000) and `superior_predictive_ability` (Hansen 2005): data-snooping
  tests of whether the best of N strategies beats a benchmark, by stationary bootstrap;
  results `RealityCheckResult` and `SPAResult` (consistent p-value with lower and upper
  bounds).
- `stepm` (Romano & Wolf 2005) → `StepMResult`: stepwise identification of the strategies
  that beat the benchmark with familywise error control, studentized or basic, on the
  same bootstrap.
- `minimum_backtest_length` (Bailey, Borwein, López de Prado & Zhu 2014): the years of data
  below which the best of N no-skill configurations is expected to reach a given annualized
  Sharpe ratio by luck (MinBTL).
- `optimal_block_length` (Politis & White 2004, with the Patton, Politis & White 2009
  correction): data-driven mean block length for the stationary bootstrap, to pass as
  `mean_block_length`; existing defaults are unchanged.
- `StepMResult.adjusted_pvalues`: Romano & Wolf (2016) step-down adjusted p-values of
  `stepm`, the smallest familywise error rate at which each strategy is declared to beat
  the benchmark (`rejected == adjusted_pvalues <= alpha` for every `alpha`).
- `examples/data_snooping.py`: Reality Check, SPA and StepM on 50 variants against a
  benchmark (noise only vs one genuine edge), then the winner's bootstrap Sharpe interval
  with the Politis–White block length and the equal-Sharpe test against the runner-up.

### Changed
- Integer arguments share one validator: a few error messages changed wording (e.g.
  `n_blocks must be an integer`, `train_size must be an integer >= 1`); the accepted values
  are unchanged.
- Argument names aligned before v0.1.0 (keyword callers must update; positional calls are
  unchanged): `annualize_sharpe(sharpe=…)` and `haircut_sharpe(sr_annual=…)` →
  `sharpe_ratio`, as in `sharpe_to_tstat`; `n_obs` → `n_observations` in
  `gaussian_returns`, `student_t_returns`, `skewed_returns`, `ar1_returns` and
  `noise_strategies`, as in `stationary_bootstrap`.
- `probability_of_backtest_overfitting` and `CombinatorialPurgedCV` refuse requests of more
  than 1 000 000 combinations (`C(S, S/2)`, i.e. `n_blocks > 22`, or `C(n_groups,
  n_test_groups)` splits) with a `ValueError` naming the count and the fix, instead of
  running out of memory. Nothing changes at or below the limit.
- Sharpe SE, PSR, MinTRL and DSR: the bias-corrected skewness/kurtosis estimators are now
  documented (METHODS §3; outputs unchanged) and the "non-positive variance term"
  error states its cause (corrected kurtosis below `1 + skewness²`, very short series only).
- `probability_of_backtest_overfitting` is vectorized for the built-in `"sharpe"` and
  `"mean"` metrics: IS/OOS statistics are combined from per-block statistics instead of
  recomputed from rows, ≈ 60× faster (2 000 × 200 matrix, S = 16: 22 s → 0.4 s). Results
  agree with the previous implementation up to floating-point rounding.
- README feature table: leakage-free cross-validation marked complete; a statistical
  test now demonstrates that shuffled K-fold inflates a no-skill model's accuracy
  (≈ 0.73) while `PurgedKFold` and `CombinatorialPurgedCV` give chance (≈ 0.50).
- README quickstart now covers the Sharpe standard error, PSR, MinTRL and the Deflated
  Sharpe Ratio on a "best of 200 noise strategies" example; `gaussian_returns` and
  `noise_strategies` docstrings now cite their references.
- `degradation_regression` docstring, METHODS §8, the report and the README no longer
  present a negative slope as the signature of overfitting: it is negative even for a
  genuine edge, so it is a diagnostic. Report corrections: exact vs asymptotic expected
  maximum, cost of the vectorized CSCV, PBO range across N, provenance of the 2 × 20 000
  PSR check; README AR(1) PSR size 8–10 %.

### Fixed
- `reality_check`, `superior_predictive_ability` and `stepm` refuse a pandas `benchmark`
  whose index differs from that of pandas `returns`, as `sharpe_ratio_difference_test`
  already did; it used to be paired with the returns by position, silently.
- `stepm` compared the number of bootstrap exceedances with the rounded product `alpha * B`
  (e.g. `0.29 * 100 = 28.999…`); it now compares the share with `alpha`, so it rejects
  exactly when the bootstrap p-value is at most `alpha`, as documented.
- Synthetic data generators reject boolean seeds (`seed=True` silently meant `seed=1`).
- Experiments: `--quick` smoke runs write to a new temporary directory unless `--out-dir`
  is given, so they no longer overwrite the published `experiments/results/`.
- `probability_of_backtest_overfitting`: scores within `1e-9 · max|score|` of each other
  now tie in the in-sample selection and the out-of-sample rank, so built-in and callable
  metrics give the same PBO on rounded (grid-valued) returns.
- `sharpe_ratio` (and every function built on it) now rejects constant series whose value
  is not exactly representable, e.g. `[0.01] * 20`, instead of returning ~1e15: volatility
  below `1000 * eps * max|r|` is treated as zero.
- `PurgedKFold`, `WalkForwardSplit` and `CombinatorialPurgedCV` accept `t1` whose datetime
  unit differs from its index (e.g. pandas 3 `date_range` in µs with ns label ends); they
  previously rejected such inputs with a misleading error. Integer label times are compared
  as int64 instead of float64, so large epoch-nanosecond integers are no longer merged.
- `probabilistic_sharpe_ratio` and `minimum_track_record_length` reject a NaN or infinite
  `sr_benchmark` (previously NaN, or a MinTRL of 1 for `-inf`); `annualize_sharpe` rejects
  a NaN Sharpe ratio and an infinite `periods_per_year`.
- `gaussian_returns` and `noise_strategies` validate their inputs like the other
  generators: a NaN `vol` or a non-integer `n_observations` / `n_strategies` raises `ValueError`
  instead of returning NaNs or a NumPy `TypeError`.
- Input validation sweep over the public API: every invalid input now raises
  `ValueError`. Complex, string or `None`-containing arrays (previously a NumPy `TypeError`,
  or the imaginary part silently dropped); a NaN / infinite `mean`, an infinite `vol` or
  `df`, and non-numeric float arguments in the synthetic generators (previously NaN / inf
  returns or `TypeError`); a non-numeric `alpha` in `minimum_track_record_length` and a
  boolean or non-numeric `sr_variance`; numeric strings such as `"0.05"` for any float
  argument; a non-bool `two_sided` in `tstat_to_pvalue`; finite inputs whose result
  overflows float64 (`sharpe_ratio` of returns of order 1e300 previously returned 0.0;
  `annualize_sharpe`, `sharpe_to_tstat`, `haircut_sharpe` and the generators returned inf).
- `minimum_track_record_length` uses `Phi^-1` of the upper tail (`norm.isf(alpha)`), so it
  stays finite for `alpha < 1.1e-16`, where `1 - alpha` rounds to 1.
- Hypothesis fuzzing of the public API: `expected_max_sharpe` (and the DSR) is
  finite for `n_trials > 2**53` (previously NaN or inf, as `1 - 1/N` rounded to 1);
  `haircut_sharpe` with `method="bhy"` no longer allocates `n_tests` floats (MemoryError
  from ~1e9 tests, "math domain error" at 2**63); `sharpe_ratio`, `sharpe_std_error`, PSR,
  MinTRL, DSR and `annualize_sharpe_lo` are exact for returns of tiny magnitude (previously
  a division-by-zero warning, a slightly wrong Sharpe ratio, a false "zero volatility"
  error or a `ZeroDivisionError`); `vectorized_backtest`, `random_signal_strategies`,
  `probability_of_backtest_overfitting` and `haircut_sharpe` raise `ValueError` instead of
  overflowing to inf (or underflowing to a zero price) on values near the float64 limit.
