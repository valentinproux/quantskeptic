# Decision log

Lightweight architecture/method decision records. Append-only; newest at the bottom.

Template:

```
### D<n> — <title> (YYYY-MM-DD, <agent|maintainer>)
Decision: ...
Why: ...
Alternatives considered: ...
```

---

### D1 — Scope and stack (2026-11-30, maintainer)
Decision: pure-Python library on NumPy/SciPy/pandas; scikit-learn and matplotlib only as
optional extras; src layout; hatchling build; ruff + mypy strict + pytest with 90 % coverage.
Why: small dependency surface, easy to audit, standard tooling for quant teams.
Alternatives considered: polars (less common in quant research codebases), numba (premature).

### D2 — Units convention (2026-11-30, maintainer)
Decision: all statistics work on per-period, non-annualized excess returns; annualization is
always explicit via `periods_per_year`. Kurtosis arguments are non-excess (Pearson).
Why: matches Bailey & López de Prado (2012, 2014) formulas and avoids silent unit bugs.

### D3 — Agent workflow (2026-11-30, maintainer)
Decision: autonomous agent sessions push directly to `main` behind `scripts/check.sh`;
the maintainer reviews weekly via PROGRESS.md / QUESTIONS.md.
Why: maintainer wants a fully autonomous project; the quality gate replaces per-commit review.

### D4 — Self-review, remote CI check and weekly retro (2026-11-30, maintainer)
Decision: every session runs a mandatory self-review checklist before committing and checks
the remote CI status at start; one session per week runs in retro mode (audit of the week's
commits, fixes, `reviews/YYYY-Www.md` report) instead of implementing features.
Why: tests only verify what the agent believed; an explicit skeptical review and a weekly
step back catch wrong formulas, weak tests and drift that the gate cannot.

### D5 — Night sessions, up to 3 tasks each (2026-11-30, maintainer)
Decision: development sessions run at night (00:47 and 05:47 Europe/Paris, Mon–Sat) and may
chain up to 3 tasks, each fully gated, self-reviewed, committed and pushed separately. The
weekly retro runs on Sunday night.
Why: uses the subscription's usage windows while the maintainer is not using them.

### D6 — MinTRL when SR̂ ≤ SR* returns inf (2026-12-01, agent)
Decision: `minimum_track_record_length` returns `math.inf` when the observed Sharpe ratio does
not exceed the benchmark (boundary `SR̂ = SR*` included). Invalid inputs (bad `alpha`, too few
observations, non-positive variance term) still raise `ValueError`.
Why: `SR̂ ≤ SR*` is a legitimate outcome, not an input error: as `SR̂ → SR*⁺` MinTRL → ∞, so
`inf` is the continuous limit ("no track record is long enough"), and it lets loops over many
strategies (experiments, screening) run without try/except. `inf` is not NaN, so it does not
silently propagate as a missing value; it is documented in the docstring.
Alternatives considered: raising `ValueError` (forces callers to special-case a normal
outcome); returning NaN (silent propagation, forbidden by ARCHITECTURE).

### D7 — `expected_max_sharpe` keeps the published approximation (2026-12-02, agent)
Decision: `expected_max_sharpe` returns the Bailey & López de Prado (2014) formula as
published, not the exact `E[max of N normals]`. Its tests compare it with the exact value
(numerical integral, itself checked against the closed forms for N = 2, 3) using per-N
tolerances (2.6 % at N = 10, 1.2 % at 100, 0.7 % at 1000) instead of the backlog's flat 2 %.
`N = 1` returns 0; `n_trials` must be an integer >= 1.
Why: the approximation's own error is +2.33 % at N = 10 (+0.92 % at 100, +0.42 % at 1000),
so the M1.5 acceptance "within 2 % for N ∈ {10, 100, 1000}" is unattainable at N = 10 for
any Monte Carlo size. Keeping the published formula makes DSR values reproduce the paper;
the error (conservative: it overstates SR₀ for N >= 3) is documented in the docstring.
Alternatives considered: exact integral (deviates from the paper; possible future option,
would need a maintainer decision); loosening to a flat 3 % (hides that N = 100, 1000 are far
more accurate).

### D8 — DSR calibration statement corrected; trial-matrix convenience returns a dataclass (2026-12-02, agent)
Decision: (1) METHODS §7's calibration target "on noise, `P(DSR > 0.95)` ≈ 5 %" is replaced
by: N = 1 → ≈ 5 % (DSR = PSR, tested at ±1.5 %); N ≥ 10 → far below 5 % (tested ≤ 2 % at
N = 100), with the DSR of the best noise trial centred near 0.5 (median tested within ±0.1).
(2) `deflated_sharpe_ratio_from_trials` returns a frozen `DeflatedSharpeResult` instead of a
bare float, and estimates `V` with `ddof = 1` (0 for a single trial).
Why: (1) the DSR uses `SR₀ = E[max SR]` as a point benchmark with the single-trial
standard error `σ(SR̂)`; the best of N no-skill trials is centred on `SR₀` but its own
spread is much smaller than `σ(SR̂)` (Gumbel scale ≈ σ / sqrt(2 ln N)), so
`P(SR_max > SR₀ + 1.645 σ)` is tiny. Monte Carlo (2 000 reps for N ≤ 10, 500 for N = 100,
T ∈ {250, 1000}): P(DSR > 0.95) = 5.2–5.9 % (N = 1), 1.6–1.9 % (N = 2, where SR₀ is 7.9 %
low, D7), 0–0.05 % (N = 10), 0 % (N = 100); P(DSR > 0.5) ≈ 46–52 % for N ≥ 10. A test of
"≈ 5 %" would have to fail or be loosened to meaninglessness. The paper presents the DSR as
a probability for the selected strategy, not as an exact-size test, so implementing it as
published and documenting the conservatism is the faithful choice. (2) ARCHITECTURE asks
for a frozen dataclass when a result has several fields; callers need the selected index
and `SR₀`. The paper does not fix the variance estimator; `ddof = 1` is the unbiased one.
Alternatives considered: returning a float (loses which column was selected); calibrating
the threshold on the exact distribution of the maximum (a different statistic than the
paper's DSR — possible future extension, would need a maintainer decision).

### D9 — Sharpe haircut without the HLZ simulation; BHY keeps the Benjamini–Yekutieli definition (2026-12-03, agent)
Decision: (1) `haircut_sharpe` adjusts the strategy's p-value jointly with `other_pvalues`
when given; when they are unknown it uses the largest adjusted p-value over all possible
other p-values (all set to 1): `min(1, m p)` for Bonferroni/Holm/BH, `min(1, m c(m) p)` for
BHY. (2) p-values use the normal distribution, not Student-t with `T − 1` df. (3) Only
`SR > 0` is accepted; `SR_adj` is clipped to `[0, SR]`. (4) `adjust_pvalues("bhy")` keeps the
Benjamini & Yekutieli (2001) / scipy definition.
Why: (1) Harvey & Liu (2015, Appendix) draw the other N tests from the Harvey, Liu & Zhu
(2016) model (parameters ρ, p0, λ from HLZ's Exhibit 7, 5 000 simulations, median adjusted
p-value). That needs HLZ's parameter estimates (not reliably extractable from the PDF) and
a model-based simulation, i.e. a substantive modelling choice; it is asked in Q1. The bound
is honest without that model: every adjusted p-value is ≤ `m p` (resp. `m c(m) p`)
whatever the other p-values (each Holm/BH term uses a p-value ≤ ours or our own with a
multiplier ≤ m), so the haircut is never understated. It is exact for Bonferroni, and for
Holm when the strategy is the most significant of the family. It is much more conservative
than the paper for BH/BHY (paper Exhibit 5: SR 1.0 → 0.912 after Lo, 10 years, 100 tests,
ρ = 0.4 → BHY HSR 0.438; the bound gives ≈ 0.075 for SR 1.0), documented in the docstring.
(2) Haircuts take years, not T; the paper's own example (SR 0.75, 20 years → p = 0.0008,
p_M = 0.15 → HSR 0.32) is reproduced by the normal approximation. (3) The haircut
`1 − HSR/SR` is undefined for SR ≤ 0. (4) The paper's six-p-value BHY example leaves the
largest p-value unadjusted (0.06), which is not the BY step-up; the first four values
(0.0496) match ours, the last two differ (0.1323, 0.147). Changing it would break the
scipy equivalence tested in M2.1.
Alternatives considered: implementing the HLZ simulation with remembered parameter values
(unverifiable); adding the paper's independence formula `1 − (1 − p)^N` as a "sidak" method
(possible extension; not in METHODS §9).

### D10 — `PurgedKFold` conventions (2026-12-03, agent)
Decision: (1) `split(x, y=None, groups=None)` and `get_n_splits(x=None, ...)` name the
features argument `x`, not scikit-learn's `X`. (2) Embargo size `h = ceil(embargo · T)`
(METHODS §10), computed as `ceil(round(embargo · T, 9))`. (3) A fold whose training set is
empty after purging and embargo raises `ValueError` instead of yielding an empty array.
(4) When `x` is a pandas object and `t1` is given, `x.index` must equal `t1.index`
(as in AFML snippet 7.3). (5) Datetime `t1` must have a datetime dtype; integer values with
a DatetimeIndex are rejected.
Why: (1) ruff's N803 (enforced by the gate, which agents may not change) rejects `X`, and
a `noqa` would be needed on two lines; scikit-learn always passes `X` positionally
(`cross_val_score`, `GridSearchCV` are tested), so only explicit `split(X=...)` keyword
calls differ. (2) AFML truncates; METHODS specifies ceil, which never embargoes less than
asked; `round` avoids `0.07 · 100 = 7.000000000000001 → 8`. (3) Estimators fail obscurely on
empty training sets; an actionable message is better. (5) `pd.DatetimeIndex` silently reads
integers as nanoseconds since 1970, which would make every span degenerate.
Alternatives considered: `X` with a justified `# noqa: N803` (only one allowed per file);
silently skipping empty folds (changes `get_n_splits`, breaks scikit-learn's contract).

### D11 — `WalkForwardSplit` conventions (2026-12-03, agent)
Decision: (1) `train_size` is the rolling-window length and is only accepted with
`expanding=False` (`ValueError` otherwise); its default is the first fold's available
length, and a larger value raises instead of shrinking the early folds. (2) Test blocks,
`test_size` default and `gap` follow `TimeSeriesSplit` exactly. (3) Purging by `t1` reuses
`_purged_train_indices` (moved with `_label_times` to `cv/_purging.py`), with no embargo.
(4) A fold emptied by purging raises, as in D10.
Why: (1) an expanding window uses all the past by definition; silently capping it would be
`TimeSeriesSplit.max_train_size`, i.e. a rolling window under another name. Requiring every
fold to have the full window keeps "rolling mode keeps a fixed train size" true (tested),
and then the splits equal `TimeSeriesSplit(max_train_size=train_size)` (tested). (2) Users
switching from scikit-learn get identical splits (tested on 6 configurations). (3) The
embargo guards training data *after* a test fold, which walk-forward never uses; `gap`
covers the margin before it.
Alternatives considered: `train_size` as the initial window of an expanding split
(ambiguous with sklearn's `max_train_size`); allowing short early rolling windows.

### D12 — `CombinatorialPurgedCV` conventions (2026-12-04, agent)
Decision: (1) groups are `np.array_split` blocks, like `PurgedKFold` folds; (2) splits are
yielded in the lexicographic order of `itertools.combinations(range(N), k)`; (3) purging and
embargo are applied around each test group separately (its own `[T0_g, T1_g]` and the `h`
observations after `T1_g`), a training observation must survive all test groups of the split;
(4) a split emptied by purging/embargo raises, as in D10; (5) defaults `n_groups=6`,
`n_test_groups=2` (AFML's worked example: 15 splits, 5 paths).
Why: (1) with `k = 1` the splits are then identical to `PurgedKFold` (tested), so users can
move between the two; (2) deterministic and documented order, needed by M3.4 to map splits
to paths; (3) AFML ch. 12 purges and embargoes "each test group", and for adjacent groups this
is equivalent to treating the merged block as one test span (tested: any observation the
per-group embargo removes beyond the block is already purged); for non-adjacent groups,
merging would wrongly purge every training group lying between them. (4) Same reasoning as
D10: estimators fail obscurely on empty training sets.
Alternatives considered: one span `[min T0, max T1]` over all test groups (purges the
training groups between them — wrong); silently skipping empty splits (breaks
`get_n_splits`).

### D13 — CPCV path reconstruction API (2026-12-04, agent)
Decision: path reconstruction lives on `CombinatorialPurgedCV` as methods `get_n_paths()`,
`paths()` → `(n_groups, φ)` split indices, and `assemble_paths(predictions)` → array of
shape `(T, φ, ...)`; `T` is inferred from the total number of prediction rows
(`Σ rows = φ · T`) and every entry's length is checked against its split's test set.
Path `p` takes, for each group, the `p`-th split that tests it (AFML fig. 12.2).
Why: the assignment depends only on `(N, k)` and the split order, so no new public function
is needed; time along axis 0 and paths along axis 1 follow the library's `(T, N)` matrix
convention (the result can be fed to Sharpe/DSR functions column-wise); inferring `T` keeps
the call to one argument while the per-entry length check still catches missing, extra or
truncated predictions (entries swapped between splits of equal size cannot be detected and
are documented as "in the order of split()").
Alternatives considered: a separate `assemble_paths(cv, predictions, n_samples)` function
(extra argument, redundant); `(φ, T)` output (inconsistent with the rest of the API).

### D14 — `probability_of_backtest_overfitting` conventions (2026-12-04, agent)
Decision: (1) `metric` is `"sharpe"` (default, per-period, `ddof=1`) or `"mean"`; (2) ties:
`n*` is the first maximal IS column (as `best_index` in the DSR), the OOS rank is the
average rank of tied values; (3) `N ≥ 2` and each IS/OOS half must have ≥ 2 rows, else
`ValueError`; (4) a column with zero volatility on any IS/OOS set raises with
`metric="sharpe"` (no silent NaN/inf Sharpe ratios); (5) `PBOResult` also exposes the
relative ranks `ω̄`, the selected column per combination, `n_blocks` and the number of
dropped leading rows, and an `n_combinations` property.
Why: (1) the mean is the natural metric when columns are already risk-scaled and avoids
the zero-volatility failure of sparse strategies; a general callable is M4.3. (2) average
ranks keep `E[ω̄] = ½` under exchangeability and make duplicated configurations neutral.
(3) `N = 1` gives `λ = 0` and PBO = 1 by construction, which is meaningless; a 1-row half
has no Sharpe ratio. (5) the selected column and `ω̄` are needed by M4.2 (degradation) and
to audit a result.
Alternatives considered: ordinal ranks (break ties by column order: biased); returning NaN
logits for degenerate splits (silent NaN propagation is forbidden by ARCHITECTURE).

### D15 — `degradation_regression` input and degenerate cases (2026-12-04, agent)
Decision: `degradation_regression` takes a `PBOResult` (not raw arrays) and returns a frozen
`DegradationResult(slope, intercept, r_squared, n_points)`; it raises `ValueError` when the
IS or OOS performances of the selected configurations are constant (centred root mean
square below `1000 eps · max|value|`, the M1.8 rule) or there are fewer than 2 points.
Why: the regression is only meaningful on CSCV-selected pairs, and taking the result keeps
the API to one argument; a constant IS series makes `β` undefined and a constant OOS series
makes `R²` 0/0, and ARCHITECTURE forbids silent NaN results.
Alternatives considered: accepting `(is_perf, oos_perf)` arrays (users can build a
`PBOResult`, or use `scipy.stats.linregress` directly); returning `R² = NaN`.

### D16 — Custom PBO metric callable contract (2026-12-04, agent)
Decision: `metric` may be a callable `f(block) -> scores` where `block` is a float64
`(n_rows, N)` **copy** of the in-sample (or out-of-sample) rows in time order and `scores`
has shape `(N,)`, all finite, higher meaning better. Any other output shape, or a NaN/inf
score, raises `ValueError` naming the offending columns. `prob_loss` keeps its definition
(`score < 0`) and is documented as a probability of loss only for metrics with break-even 0.
Why: one call per block keeps the metric vectorized over columns (backlog M4.3, and M4.4's
performance target); time order is needed by path-dependent metrics such as drawdowns; the
copy prevents a metric that mutates its input from corrupting other combinations; checking
the shape catches the common `r.mean()` (forgot `axis=0`) mistake that would otherwise
broadcast silently; non-finite scores would make `argmax`/ranks meaningless.
Alternatives considered: a per-column callable `f(1-D) -> float` (N Python calls per block,
too slow for M4.4); passing a read-only view (cheaper, but surprising errors for users whose
metric modifies its input in place).

### D17 — Vectorized CSCV from per-block statistics (2026-12-05, agent)
Decision: for `metric="sharpe" | "mean"`, `probability_of_backtest_overfitting` computes each
IS/OOS statistic from per-block statistics (block sums, two-pass within-block sums of squared
deviations, block max|r|) combined with the parallel variance decomposition
`SS = Σ_b SS_b + m Σ_b (μ_b − μ)²`, over chunks of at most ~2·10⁶ gathered values; ranks are
computed vectorized. The callable path still evaluates the metric on the rows of each set.
Why: backlog M4.4 (2 000 × 200, S = 16 in < 5 s; measured 22 s → 0.36 s locally). The
decomposition is the numerically stable way to merge variances: a one-pass
`Σx² − (Σx)²/n` loses ~4 digits when |mean|/std ~ 1e6 (tested), and a variant centred by the
global column mean failed to give a zero standard deviation on a set that is exactly flat at
a level far from the global mean (e.g. a strategy flat at 0 on one half), which would have
let an infinite-like Sharpe ratio through instead of the M1.8 zero-volatility error (tested
for several levels). Reductions are block-ordered and identical for every column, so
duplicated configurations stay exact ties.
Consequence: built-in results are no longer bit-identical to the row-wise computation
(differences ~1e-18 on means of returns ~1e-3). Two M4.3 tests compared the built-in mean
with a callable mean bit for bit: one now uses `rtol = 1e-12, atol = 1e-15` on the
performances (selection, logits and PBO still exact), the other (mutating callable) now
compares with the same callable without mutation, still exactly. The zero-volatility error
still names the columns of the first offending set in combination order (IS before OOS).
Alternatives considered: global-mean centring + sums of squares (fails the flat-half case);
gathering the rows of each set in a 3-D array (O(T N) per combination, memory-heavy);
cumulative sums over time (sets are not contiguous).

### D18 — Vectorized backtest conventions and name (2026-12-05, agent)
Decision: the M5.1 function is `vectorized_backtest(positions, asset_returns, cost_bps=0.0)`
→ frozen `BacktestResult(gross_returns, net_returns, turnover, costs)` (all `(T,)`). Positions
are target weights decided at the end of period `t` and earn period `t + 1`; `w[−1] = 0`, so
the first period has zero gross return and pays for the initial position; costs are charged
in the period of the trade; no final liquidation; weight drift between rebalances is
ignored. 1-D inputs mean one asset; pandas inputs are used by position after checking that
their index/columns are equal (otherwise `ValueError`).
Why: the backlog's working name `backtest` collides with the `quantskeptic.backtest`
sub-package once re-exported at the top level (`import quantskeptic.backtest as bt` returned
the function — checked); `vectorized_backtest` matches the module name and is tested not to
shadow the package. Charging costs when the trade happens keeps every cost known at the time
it is paid (no look-ahead) and makes `net = gross − c · turnover` hold row by row. Target
rebalancing without drift is the minimal convention needed by the experiments (VISION: "only
as much as needed"); refusing misaligned pandas labels avoids silently pairing different
dates.
Alternatives considered: keeping `backtest` and not re-exporting it at the top level
(breaks the API convention enforced by `tests/test_api.py`); charging costs in the next period
with the lagged position; aligning pandas inputs automatically (hidden NaN handling).

### D19 — `random_signal_strategies` design (2026-12-05, agent)
Decision: `random_signal_strategies(asset_returns, n_strategies, min_window=2,
max_window=100, cost_bps=0.0, seed=None)` returns the `(T, N)` net returns of long/short
moving-average crossovers on the asset's compounded price, window pairs drawn without
replacement among all `fast < slow` pairs (so `N ≤ C(max_window − min_window + 1, 2)`,
otherwise `ValueError`), each run through `vectorized_backtest` (lag and costs of D18). It
returns only the matrix (the backlog contract); the windows are not exposed. Requires
`max_window ≤ T` and returns `> −1`.
Why: crossovers are the canonical "parameter search" of the overfitting literature and
produce realistic, correlated trials, unlike `noise_strategies`; drawing without replacement
avoids duplicated configurations by construction (equal columns can still occur when
neighbouring windows trade identically on a short sample — tested and documented); routing
through the backtester guarantees the same no-look-ahead convention as the rest of M5;
`max_window ≤ T` prevents columns that never trade.
Alternatives considered: returning a dataclass with the windows (useful for audits; can be
added later without breaking the matrix output via a new function); MAs of log prices
(same signs only for `fast = 1`); long-only rules.

### D20 — Mining-noise experiment protocol (2026-12-05, agent)
Decision: `experiments/mining_noise.py` simulates 50 IID Gaussian zero-mean markets (daily
vol 1 %), backtests 1 000 random crossover rules (`random_signal_strategies`, windows 2..100,
no costs) on each, drops the `max_window − 1` warm-up rows (every rule is flat there), uses
the next 1 000 rows in sample and the last 500 out of sample, and for N ∈ {1, 10, 100, 1000}
keeps the best IS Sharpe ratio among the **first N columns** (nested random search spaces,
since pairs are drawn in random order). Reported per N: annualized best IS and OOS Sharpe
ratios, naive PSR against 0, DSR (`deflated_sharpe_ratio_from_trials`, columns as independent
trials), PBO (CSCV on the IS matrix, S = 16; undefined for N = 1) and the share of markets
where PSR / DSR > 0.95. One `SeedSequence` child per market, so a market's result does not
depend on how many markets are run. Runtime ≈ 90 s locally (< 2 min budget).
Why: the warm-up rows would otherwise add zero returns that depend on the windows; nesting
makes the N columns comparable market by market (the best IS Sharpe ratio is monotone in N);
PBO is computed on the IS block only, as a researcher would without the OOS data. The
experiment is tested from `tests/experiments/` by loading the script from its path (tiny
configurations; an independent re-computation of one market with the library calls); this
test directory has no `src/` counterpart because experiments are not part of the package.
Alternatives considered: independent search spaces per N (noisier comparison); PBO on the
full IS+OOS matrix (mixes the held-out period into the selection diagnostic).

### D21 — DSR calibration experiment protocol (2026-12-05, agent)
Decision: `experiments/dsr_calibration.py` measures `P(PSR > 0.95)` of one zero-mean strategy
(4 000 replications per cell) and `P(DSR > 0.95)` of the best of N ∈ {10, 100} (1 000
replications) for T ∈ {250, 1000} under four null models: Gaussian, standardized Student-t
(df = 5), skewed jump mixture (skewness −1, `jump_prob = 0.05`) and AR(1) (ρ = 0.2), all with
vol 1 %. The N strategies of one DSR replication are N consecutive segments of one simulated
path (for the AR(1), segments of a stationary path are stationary, and the dependence across
a boundary, ρ^lag, is negligible). The PSR rows carry a large-T theoretical rate: α for IID
returns, `1 − Φ(z_α √((1 − ρ)/(1 + ρ)))` for the AR(1) (Lo 2002 variance factor at SR = 0).
Intervals are 95 % Wilson score intervals (informative at a rate of 0, unlike the normal
approximation). One `SeedSequence` child per (model, T) cell.
Why: the backlog asks for false positive rates at the 5 % level; at SR = 0 the PSR
denominator is 1, so non-normality should not change the size while autocorrelation should,
which gives two closed-form predictions to check (the Gaussian size is re-checked in the
tests with 2 000 replications, and the AR(1) variance factor by Monte Carlo). The DSR has no
closed-form size (D8), so its rows report the rate, the median and `P(DSR > 0.5)`.
Alternatives considered: N independent `simulate` calls per replication (10–100× more
generator calls for the same distribution); normal-approximation intervals (degenerate at 0).

### D22 — CV leakage experiment protocol (2026-12-05, agent)
Decision: `experiments/cv_leakage.py` reuses the no-skill setting of `tests/cv/test_leakage.py`
(M3.5) at three label horizons H ∈ {1, 5, 20}, 100 replications of T = 2 000, a
1-nearest-neighbour classifier, and six CV schemes: shuffled and contiguous scikit-learn
`KFold(5)`, `PurgedKFold(5)` and `CombinatorialPurgedCV(6, 2)` with a 1 % embargo, and
`WalkForwardSplit(5)` without and with `t1`. Bias = mean CV accuracy − 0.5 (the true accuracy
is known exactly); the report gives its standard error and the per-replication sd. Within a
replication all schemes score the same data set (paired comparison). scikit-learn (optional
`sklearn` extra) is imported inside the functions; the tests use `pytest.importorskip`.
Why: H = 1 is the control (no overlap, so no scheme should be biased), H = 5 and 20 show
the leakage growing with the overlap; contiguous K-fold and unpurged walk-forward isolate the
boundary leak. Result: shuffled K-fold +0.13 (H = 5) and +0.23 (H = 20); every other scheme
within ±0.003 — the boundary leak is real but not measurable at this fold size, which the
report states instead of claiming a bias.
Alternatives considered: several models (1-NN is the model that exploits temporal
neighbours most directly; others would only dilute the demonstration within the runtime
budget); a "true skill" scenario (would need a data-generating process with a known
accuracy, left for the report M6.2 if useful).

### D23 — Tie tolerance in the PBO selection and ranking (2026-12-07, agent, R2026-49.1)
Decision: in `probability_of_backtest_overfitting`, two scores of the same IS or OOS set are
tied when `|a − b| ≤ 10⁻⁹ · max|score|` over that set. `n*` is the first column within this
tolerance of the IS maximum; the OOS rank counts values below `score(n*) − tol` and averages
over values within `tol` (D14 otherwise unchanged).
Why: with exact float comparison, ties of rounded returns were only seen when both sums
happened to round identically. On returns on a 0.001 grid (160 × 6, S = 8), the built-in
mean disagreed with an exact integer reference on 41 of 200 matrices and with the
equivalent callable on 36; after the change, 0 of 200 (mean) and 0 of 100 (Sharpe). Rounding
error of a per-set mean or Sharpe ratio is ~10⁻¹⁵ relative (pairwise summation), while
distinct values on a 0.001 grid are ~10⁻³ apart relative to the set's scale, so 10⁻⁹ leaves
six orders of margin on each side. On continuous data a spurious tie needs two scores
within 10⁻⁹ relative, which changes a rank by ½ at most.
Limitation: the scale is the largest |score| in the set, so if every score of a set is at
rounding-noise level around 0 (e.g. all exact means 0) the noise is not recognized as a tie;
a set of exactly-zero scores does tie. The tolerance is not exposed as a parameter.
Alternatives considered: documenting the limitation only (built-in and callable metrics
would keep giving different PBOs on the same data); an absolute tolerance (not unit-free for
callable metrics); exact rational scores (only possible for the built-in metrics).


### D24 — Bias-corrected moments in the Sharpe SE, PSR, MinTRL and DSR (2026-12-07, agent, R2026-49.2)
Decision: keep the bias-corrected sample skewness and non-excess kurtosis
(`scipy.stats.skew(bias=False)`, `kurtosis(fisher=False, bias=False)`, Joanes & Gill's G1 and
G2 + 3) in `_sharpe_moments`, used by `sharpe_std_error`, `probabilistic_sharpe_ratio`,
`minimum_track_record_length` and the DSR. No numerical output changes. The choice is now
stated in METHODS §3 and the docstrings, and the "non-positive variance term" error names its
cause (corrected kurtosis below `1 + skewness²`).
Study: 20 000 replications per cell (seed 20261207), IID Gaussian, Student t(5) and
standardized negative χ²(4) returns (skew ≈ −1.41), true per-period SR ∈ {0.1, 0.3},
T ∈ {6, 12, 24, 60, 250}. "True SE" = Monte Carlo sd of SR̂; PSR size = share of samples with
PSR(SR* = true SR) > 0.95 (nominal 5 %). Selected cells (corrected / plug-in):

| returns, T, SR | true SE | mean SE | RMSE of SE | PSR size | errors |
|---|---|---|---|---|---|
| Gaussian, 12, 0.3 | 0.329 | 0.314 / 0.311 | 0.047 / 0.042 | 5.7 % / 6.0 % | 0 / 0 |
| t(5), 12, 0.3 | 0.333 | 0.306 / 0.303 | 0.057 / 0.055 | 8.9 % / 9.4 % | 0 / 0 |
| skewed, 6, 0.3 | 0.818 | 0.552 / 0.522 | 0.345 / 0.332 | 11.2 % / 13.2 % | 0.41 % / 0 |
| skewed, 24, 0.3 | 0.282 | 0.253 / 0.250 | 0.051 / 0.051 | 7.4 % / 7.9 % | 0 / 0 |
| any, 250 | — | equal to 3 digits | equal | equal ± 0.02 pt | 0 / 0 |

Both estimators understate the SE at small T; the corrected moments understate it less, so
the PSR size is closer to nominal in all 30 cells (by 0.1–2 points at T ≤ 24). The plug-in
moments have a slightly lower RMSE of the SE (less variance) and never trigger the error, which
with corrected moments occurred only at T = 6 (0.03–0.41 % of samples) and T = 4. Since the
PSR and DSR are tests, size is the criterion; the error at T ≤ 6 is acceptable because no
moment-based SE is meaningful there.
Alternatives considered: plug-in moments (scipy's default estimators; better RMSE, never
fails, but more over-rejection, and it would change every published number for no gain at
T ≥ 60); falling back to plug-in moments
when the corrected term is non-positive (two estimators behind one function, discontinuous
results); an option argument (API growth for a small-sample corner case).

### D25 — Input-validation rules from the deterministic sweep (2026-12-08, agent, M6.3a)
Decision: (1) arrays go through `as_float_array`, which rejects complex dtypes (even with a
zero imaginary part: the dtype is the contract) and wraps NumPy's `TypeError` in a
`ValueError`; object arrays and pandas nullable `Float64` without missing values are accepted.
(2) `check_finite_float` rejects `str` / `bytes`, so `"0.05"` is no longer parsed. (3) A finite
input whose result overflows float64 raises `ValueError` instead of returning `0.0` / `inf`;
the overflow is detected under `np.errstate(over="ignore")` so no NumPy warning leaks.
(4) `probabilistic_sharpe_ratio` with a benchmark near ±1e308 returns its exact limit (0 or
1) without a warning; `minimum_track_record_length` keeps returning `inf` when
`SR <= SR*` (D6) and now uses `norm.isf(alpha)` (within 5e-16 relative of the old value for
usual `alpha`, finite for tiny `alpha`). (5) Flags (`two_sided`) must be `bool` or
`numpy.bool_`, like `expanding` in `WalkForwardSplit`.
Why: ARCHITECTURE "Errors" asks for an actionable `ValueError` on invalid input and no
silent NaN propagation; the sweep (`tests/test_input_validation.py`) found ~60 inputs that
violated it. `hypothesis` is unavailable in the agent sandbox, so the sweep is a fixed
catalog of bad values per argument; M6.3 (hypothesis) stays open to extend it.
Alternatives considered: accepting complex arrays with zero imaginary part (silently
coerces a likely caller bug); clipping or returning `inf` on overflow (a Sharpe ratio of
`inf` from finite returns is not a meaningful answer).

### D26 — Exact rescaling of tiny returns; underflow and size limits from the fuzzing pass (2026-12-09, agent, M6.3)
Decision: (1) the scale-invariant statistics (`sharpe_ratio`, the skewness / kurtosis of
`_sharpe_moments`, the Lo autocorrelations) are computed on `r * 2**-e`, with `e` the
binary exponent of `max|r|`, whenever `max|r| < 0.5`. Multiplying by a power of two is exact
in floating point, so ordinary inputs give bit-identical results (the whole suite passed
unchanged) and tiny ones the same result as their rescaled copy. (2) Large values are not
scaled down: their overflow keeps raising `ValueError` (D25), and the PBO built-in metrics,
`vectorized_backtest`, `random_signal_strategies` (compounded prices, which may also
underflow to 0) and `haircut_sharpe` (log p-value below float64 for t > ~1.9e154) now follow
the same rule. (3) `expected_max_sharpe` uses `norm.isf(1/N)` for `Phi^-1(1 - 1/N)`, finite
for every N (same remedy as MinTRL in D25). (4) The BHY constant `c(m)` is summed directly up
to 10**6 terms and taken from the Euler–Maclaurin expansion `ln m + gamma + 1/(2m) -
1/(12m^2) + 1/(120m^4)` beyond (error < 1e-38 there).
Why: found by `tests/test_fuzz.py` (hypothesis, wide local runs of 1 500–2 500 random
examples per function and seed): squares and fourth powers of |r| ~ 1e-81 to 1e-160
underflow, giving warnings, silently wrong Sharpe ratios (1.5e-7 relative at 2**-520), false
"zero volatility" errors and a `ZeroDivisionError`. The committed profile is derandomized
(60 examples per function) so CI replays the same cases; every defect also has a
deterministic regression test in `tests/test_input_validation.py`.
Not changed: the PBO "sharpe" metric with tiny values may still report a (spurious) zero
volatility, a `ValueError`, not a wrong number. Valid but huge requests (PBO / CPCV with
C(S, S/2) combinations of ~1e11, arrays of 2**40 rows) exhaust memory instead of raising;
M7.5 proposes an explicit limit.
Alternatives considered: scaling every input to max|r| in [0.5, 1) (would also remove the
D25 overflow errors for |r| ~ 1e100, changing tested behavior without need); dividing by
`max|r|` instead of a power of two (rounds, so ordinary results would change in the last
bits); raising `ValueError` on underflow (a defined, exactly computable statistic refused).

### D27 — Label uniqueness and sequential bootstrap in `cv/` (2026-12-09, agent, M7.1)
Decision: (1) `num_concurrent_events`, `average_uniqueness` and `sequential_bootstrap` live in
a new module `cv/uniqueness.py` (no new sub-package): they take the same `t1` Series as the
splitters (validated by the shared `_label_times`) and serve the same purpose, overlapping
labels. (2) Spans are closed, `t0_i ≤ t ≤ t1_i`, as AFML snippet 4.1 (`count.loc[tIn:tOut]`)
and the purging overlap rule of §10. (3) `bar_index` (strictly increasing, same kind as
`t1`: datetimes, or numbers) is the grid on which `c_t` is measured; by default the distinct
label starts, i.e. one bar per observation as in the M3/M5 experiments. AFML uses the full
price-bar index; a denser grid changes the weights, so callers with intraday bars should pass
it. A label covering no bar raises `ValueError` (its uniqueness is 0/0). (4) The sequential
bootstrap counts repeats in `φ` (snippet 4.5, `indM[phi].sum(axis=1)`), and computes `δ` by
prefix sums over contiguous bar ranges instead of the dense `(n_bars, I)` indicator matrix:
same numbers (tested against a transcription of snippets 4.3–4.5 to 1e-12), `O(n_bars + I)`
memory and time per draw instead of `O(n_bars · I)`. (5) Draws use
`Generator.choice(I, p=δ)`. (6) Functions return NumPy arrays (ARCHITECTURE "vectors out"):
`c_t` in bar order, `ū` and the draws in label order (positions `0..I−1`).
Why: AFML ch. 4; VISION "leakage-free cross-validation" (BACKLOG M7.1).
Alternatives considered: a new `labels/` or `weights/` sub-package (needs its own DECISIONS
entry and adds a layer for three functions); returning pandas Series indexed by bar time
(breaks the "vectors out are ndarray" convention); default grid `t0 ∪ t1` (arbitrary, and
gaps between label times would still be missing); the return-attribution weights of AFML
§4.6 and time decay §4.7 (not in the task; possible follow-up).

### D28 — Stationary bootstrap percentile interval for the Sharpe ratio (2026-12-09, agent, M7.2)
Decision: (1) new module `stats/bootstrap.py` with `stationary_bootstrap` (index matrix,
public so that M7.3 and users can reuse it) and `sharpe_ratio_confidence_interval` →
`SharpeConfidenceInterval` (Sharpe ratio, bounds, bootstrap SE, settings). (2) Percentile
interval of the bootstrap Sharpe ratios. (3) Default mean block length `T^{1/3}` (float, not
rounded); `B = 2000`. (4) A resample with zero volatility raises `ValueError` instead of being
dropped. (5) Resamples are processed in chunks of ≤ 10^6 index entries (bounded memory); the
random stream therefore depends on the chunking, which is a private constant.
Why: Politis & Romano (1994) keep serial dependence and give a stationary resample; Monte
Carlo (300 replications, T = 500, ρ = 0.5): coverage 0.93 with the default block length vs
0.72 for the IID bootstrap, 0.96 on IID returns. The percentile interval needs no variance
estimate per resample and is invariant to monotone transformations; `T^{1/3}` is the
asymptotically optimal order of the block length for variance estimation (Hall et al. 1995)
and needs no tuning. For two-sided distribution (interval) estimation the same paper gives the
shorter order `T^{1/5}` (3.5 instead of 7.9 at T = 500); the longer `T^{1/3}` blocks keep more
of the dependence, which is the risk this function addresses (coverage 0.93 above, and lower
with shorter blocks under ρ = 0.5), at the price of slightly wider intervals on IID data. Dropping degenerate resamples would bias the distribution silently.
Alternatives considered: the studentized (bootstrap-t) interval of Ledoit & Wolf (2008)
(better second-order accuracy, but needs a HAC standard error per resample; natural
follow-up with M7.3); BCa (the acceleration has no simple block-bootstrap form); the
automatic block length of Politis & White (2004) / Patton et al. (2009) (more code and
another estimator to validate; can be added as an option later); the circular or moving
block bootstrap (fixed block length, non-stationary resamples).

### D29 — Test of equal Sharpe ratios: Ledoit–Wolf HAC by default, Memmel as option (2026-12-09, agent, M7.3)
Decision: (1) new module `stats/sharpe_difference.py` with `sharpe_ratio_difference_test(
returns_a, returns_b, method="hac" | "memmel")` → `SharpeDifferenceResult` (both Sharpe
ratios, difference, SE, z, two-sided p-value, method, QS bandwidth or `None`, `T`); default
`"hac"`. (2) The difference is that of the library's Sharpe ratios (`T − 1`, §1); the HAC
gradient is Ledoit & Wolf's with `1/T` moments (factor `1 + O(1/T)` on the SE). (3) HAC as in
the paper: VAR(1) prewhitening with singular values capped at 0.97 (Andrews & Monahan 1992),
QS kernel, Andrews (1991) AR(1) bandwidth with unit weights and `|ρ_a| ≤ 0.97`, factor
`T/(T − 4)`, all lags by FFT. (4) **Deviation:** the four columns of
`y = (r_a − μ_a, r_b − μ_b, r_a² − γ_a, r_b² − γ_b)` are standardized before prewhitening and
the bandwidth rule (gradient multiplied by the scales). With raw columns the cap and the
bandwidth weights depend on the units (returns vs squared returns, % vs fraction): the first
draft gave different standard errors for `a` and `a · 2^-20` (test). With a fixed bandwidth
and no binding cap the estimator is equivariant, so the change only affects those two
steps; it amounts to Andrews' weights `w_a ∝ σ_a^-4`. Q5. (5) Each series is rescaled by an
exact power of two to `max|x| ∈ [0.5, 1)` (both directions, unlike D26): every output is
scale-invariant, and fourth moments can neither underflow nor overflow; only
`sharpe_ratio`'s own overflow (|r| ~ 1e300, D25) remains. (6) A variance of the difference
below `1e-12 · (Var(SR_a) + Var(SR_b))` raises `ValueError` (same strategy, e.g. `b = c·a`).
Why: Ledoit & Wolf (2008) show the Jobson–Korkie/Memmel test is invalid under fat tails or
serial correlation. Monte Carlo (400 pairs, T = 500, equal SR, innovation correlation 0.5):
rejection at 5 % — IID normal: HAC 5.8 %, Memmel 5.5 %; AR(1) φ = 0.4: HAC 5.5 %, Memmel
23 %. A lagged copy `b_t = a_{t−1}` has a difference of order 1/T that only the HAC estimate
sees (tested).
Known limitation (of the paper's estimator): Andrews' AR(1) plug-in bandwidth is too short
when the prewhitened residuals have higher-order dependence; long-run variance of an MA(1)
over 20 seeds at T = 20 000: +9 % (θ = 0.8), +25 % (θ = −0.5); computed analytically for
θ = −0.5 (+25.5 %), i.e. estimator bias, not an implementation error. On a VAR(1) the
estimate is within 4.8 % of the closed form (tested at 8 %).
Alternatives considered: Newey–West (Bartlett) with a rule-of-thumb lag (simpler, not the
paper's estimator, worse finite-sample size per Ledoit & Wolf); the paper's studentized
circular block bootstrap (their preferred test for small T; possible follow-up building on
`stationary_bootstrap`); raw-column bandwidth weights (not scale-invariant, see (4)).

### D30 — Effective number of trials by eigenvalue rules, Galwey by default (2026-12-09, agent, M7.4)
Decision: (1) `effective_number_of_trials(trial_returns, method="galwey" | "li_ji" |
"nyholt")` in `stats/deflated.py`, returning an unrounded float in `[1, M]` from the
eigenvalues of the trials' sample correlation matrix; the DSR API is unchanged (users pass
`math.ceil(n_eff)`, the conservative rounding). (2) Default Galwey (2009): continuous in the
eigenvalues, exact (`b`) on `b` equal blocks of identical trials. Over 20 samples of a
6-factor model (T = 4000, M = 90) the relative error against the population value was
< 0.8 % for Galwey and < 0.1 % for Nyholt, but up to 17 % (mean −12 %) for Li & Ji, whose
`f` jumps by ~1 at every integer ≥ 2 so the fractional parts of large sample eigenvalues are
unstable. Nyholt is stable but gives `M − s + 1` on blocks (81 instead of 5 for 5 groups of
20), so it is kept only as an option. (3) Li & Ji: eigenvalues within `10⁻⁹ M` of an integer
count as that integer (found by the tests: the eigenvalue 4 of an all-ones matrix came out as
3.9999999999999996 and counted ~2 instead of 1). (4) Correlations from per-column
power-of-two rescaled data (exact; scale-, sign- and order-invariant, tested down to 2⁻⁹⁰⁰
and up to 1e150).
Why: BACKLOG M7.4 (feed the DSR with the number of independent trials, Bailey & López de
Prado 2014). The rules are closed-form and their formulas were checked against the `poolr`
documentation (`meff`). I did not implement an average-correlation rule `ρ̄ + (1 − ρ̄)M`
that I remembered but could not find in a source.
Alternatives considered: clustering (ONC of López de Prado & Lewis 2019, the finance
reference; heavier and stochastic — follow-up M7.6); Gao et al. (2008) PCA 99.5 % rule
(threshold-dependent, integer-valued); an `n_trials` argument on
`deflated_sharpe_ratio_from_trials` (API change; can be added once Q4 is settled).

### D31 — At most 10⁶ combinations in CSCV and CPCV (2026-12-10, agent, M7.5)
Decision: `probability_of_backtest_overfitting` and `CombinatorialPurgedCV` raise an
actionable `ValueError` when `C(S, S/2)` (resp. `C(N, k)`) exceeds `MAX_COMBINATIONS =
1 000 000` (private, `_validation.py`, shared helper `check_n_combinations`). The count is an
exact `math.comb`, checked before any enumeration: in PBO after the other `n_blocks` checks,
in CPCV in the constructor (so `split`, `paths` and `assemble_paths` are all covered). The
limit is inclusive; nothing changes at or below it.
Why: BACKLOG M7.5 / D26 — `n_blocks` or `n_groups` ~ 40 asked for ~1.4e11 combinations and
died with `MemoryError` or was killed. Measured on PBO (10 configurations, this sandbox):
S = 16 → 12 870 combinations, 0.1 s; S = 20 → 184 756, 1.1 s, 0.25 GB; S = 22 → 705 432,
4.5 s, 0.4 GB; S = 24 → 2 704 156, 19 s, 1.3 GB peak RSS (and linear in N for the time:
17 s at S = 22, N = 100). 10⁶ keeps the largest admissible PBO (S = 22) under half a
gigabyte and is 78 × the papers' S = 16; the backlog's example of 10⁷ would admit S = 24,
whose 1.3 GB already fails on small CI runners. For CPCV every split fits a model, so 10⁶
splits is far beyond any practical use (AFML uses N = 6, k = 2 → 15).
Alternatives considered: 10⁷ (admits S = 24, 1.3 GB); a user-overridable `max_combinations`
argument (API growth for a case nobody needs; can be added later without breaking callers);
streaming the combinations to make memory flat (PBO stores one result per combination
anyway, and the run time stays exponential).

### D32 — ONC as `method="onc"` of `effective_number_of_trials`, NumPy k-means (2026-12-10, agent, M7.6)
Decision: (1) `effective_number_of_trials(..., method="onc", *, seed=None)` returns the
number of clusters found by ONC (López de Prado & Lewis 2019; snippets 4.1–4.2 of López de
Prado 2020); `seed` is keyword-only and validated for every method (additive change to an
unreleased function). (2) Private `stats/_clustering.py` with its own k-means and
silhouette: scikit-learn is an optional extra and library code may not import it. k-means
follows scikit-learn's `KMeans` used by the book: greedy k-means++ seeding (`2 + ⌊ln k⌋`
candidates), Lloyd iterations stopped when labels repeat or the squared centre shift is
≤ `1e-4 ×` mean column variance, empty clusters re-seeded at the farthest point. (3)
Conventions where the book's code divides by zero or fails: `t = mean/std = ±∞` for a
zero spread with nonzero mean (a perfect cluster ranks first), 0 for a zero mean
(singletons); one k-means cluster (all trials perfectly correlated) has silhouettes 0, so
ONC returns 1; two singleton clusters below the mean are not re-clustered (k-means needs
≥ 3 variables for `k ∈ 2..n−1`); `M = 2` raises (cannot choose between 1 and 2); `D² <
1e-12` is set to 0 (rounding of `ρ = 1` would otherwise give 1e-8 distances that k-means
splits). (4) Cost: no limit on `M`; measured 0.6 s (M = 50), 2.5 s (M = 100), 11 s
(M = 200), dominated by `10 × (M − 2)` k-means runs; documented in the docstring.
Why: BACKLOG M7.6. Plain k-means++ (one candidate) merged blocks of a 10 × 10 structure at
`ρ = 0.5` in 1 seed of 5 (7 clusters found while the true partition scores q = 32.8 vs
14.8); with greedy seeding, 35/35 prototype structures (2–10 blocks, M up to 100, unequal
sizes) gave exactly `b`. Without the shift tolerance and the "farthest point already on its
centre" guard, near-duplicate rows made Lloyd cycle to the 300-iteration cap (30× slower).
Verification: silhouette vs scikit-learn and vs a double loop (1e-12); recursion branches
(accept, reject, singleton guard) by stubbing the base clustering, each test asserting its
own t-stat preconditions; public behavior on block factor models. Caveat: the snippets were
implemented from my knowledge of the book; I could not retrieve its text in this session to
compare line by line. Behavior-level checks are independent of that, but a reviewer with
the book should compare `_cluster_top` with snippet 4.2 (in particular: the final
comparison uses the mean t over all new clusters against the mean t of the redone ones).
Alternatives considered: scipy's `kmeans2` (plain k-means++, warns on empty clusters);
requiring scikit-learn for `"onc"` (an optional dependency inside a core statistic);
capping `M` (users choose; the cost is documented); also returning the cluster labels or
the clustered Sharpe variance of López & Lewis (API growth; possible follow-up).


### D33 — HAC standard error of the Sharpe ratio as `method="hac"` of `sharpe_std_error` (2026-12-11, agent, P1)
Decision: (1) `sharpe_std_error(returns, method="mertens" | "hac")`, default `"mertens"`
(unchanged behavior; additive keyword on an unreleased function). Method names follow the
precedent of `sharpe_ratio_difference_test` (`"hac"`, `"memmel"`). (2) `"hac"` is Lo's
(2002) GMM delta method parametrized as Ledoit & Wolf (2008) do, `(μ, γ = E[r²])`, with
`Ψ` estimated by the same prewhitened Quadratic Spectral kernel, Andrews (1991) bandwidth
and column standardization (D29) as the difference test, not by Lo's Newey–West kernel:
one HAC estimator in the library, already validated (VAR(1) closed form, size Monte Carlo),
and prewhitening is what keeps the size close to nominal under strong autocorrelation
(Andrews & Monahan 1992). (3) Small-sample factor `T / (T − 2)`: Ledoit & Wolf use
`T / (T − 4)` for their four moments; here two moments are estimated. Minimum `T = 4`
(same rule as the difference test's 6 for 4 moments). (4) The HAC helpers moved unchanged
from `sharpe_difference.py` to private `stats/_hac.py` (`sharpe_difference` imports
`sharpe`, so `sharpe` could not import from it), and their tests moved unchanged to
`tests/stats/test_hac.py`. (5) PSR, MinTRL and DSR keep the IID variance term: their
papers define them with it; an autocorrelation-robust PSR would be a separate decision.
Why: VISION lists "standard errors under non-normality and autocorrelation"; only the IID
form existed, which understates the standard error by `√3` for AR(1) returns with
`φ = 0.5` (coverage of nominal 95 % intervals 0.74, tested).
Verification: Gaussian AR(1) closed form `(1 + φ)/(1 − φ) + SR²(1 + φ²)/(2(1 − φ²))`
derived independently and itself checked by Monte Carlo of `SR̂`; mean HAC SE within
0.55 % of it over 10 seeds (φ ∈ {−0.3, 0.3, 0.6}, SR = 0.5, T = 1000); within 0.7 % of the
Mertens population value on IID exponential returns (skew 2, kurtosis 9); coverage 0.95 vs
0.74 for the IID formula under AR(0.5); 5 formula mutants killed; 5 000 fuzz examples clean.
Alternatives considered: Newey–West with Lo's fixed lag (a second HAC estimator with a
user-chosen lag); a separate public function `sharpe_std_error_hac` (more API surface for
the same quantity); returning the bandwidth (would change the return type to a dataclass).


### D34 — White's Reality Check and Hansen's SPA test in `stats/data_snooping.py` (2026-12-11, agent, P2)
Decision: (1) Two public functions on one private bootstrap core: `reality_check` →
`RealityCheckResult` and `superior_predictive_ability` → `SPAResult` (acronym as in
`PBOResult`). Inputs: a `(T, N)` returns matrix and an optional benchmark series (default 0,
i.e. excess returns); performance = mean return differential, the measure of both papers
when "loss" is minus the return. (2) Bootstrap: the existing stationary bootstrap (§15) of
whole rows (keeps cross-strategy dependence); resample means computed as `counts @ d / T`
(no `(B, T, N)` array); default `L = T^{1/3}` as in the Sharpe confidence interval; with the
same seed both functions use the same resamples. (3) `ω̂_k²` is the exact stationary-bootstrap
variance of `√T d̄*_k` (Hansen's κ-weighted estimator), computed from circular autocovariances
by FFT, not the empirical variance of the `B` resamples: deterministic and free of Monte
Carlo noise. (4) **`T_SPA = 0` ⇒ all SPA p-values are 1.** Both `T_SPA` and `T*` have a point
mass at 0; the literal share `#{T* > 0}/B` is small when the recentering pushes every
bootstrap maximum below 0, i.e. exactly when every strategy is clearly worse than the
benchmark, which would reject the null on evidence for it (measured: size 0.11 instead of
0.07 for N = 1 at T = 250). `P*(T* ≥ 0) = 1` is the p-value at that atom; elsewhere the
strict inequality of the paper is kept (ties have probability 0). (5) The differentials are
scaled by a power of two (exact) before computing, so p-values are scale-invariant and
squares cannot underflow or overflow; the RC statistic is reported back in return units
(`ValueError` if it overflows). (6) Constant differentials (a strategy equal to the
benchmark) raise `ValueError` instead of producing an undefined studentized statistic; the RC
alone could handle them but the two functions validate inputs the same way.
(7) `best_index` is the argmax of `d̄_k` (RC) and of `t_k` (SPA), first on ties.
Why: VISION "multiple-testing corrections": the DSR and the haircut correct a single Sharpe
ratio for the number of trials; RC/SPA test the best strategy directly, under dependence.
Verification: direct-loop reference written from Hansen's `g` functions (exact equality of
all p-values, 3 block lengths, a strategy recentered by `μ^c`); `ω̂²` vs Hansen's κ form
(1e-11) and vs 200 000 bootstrap resamples (2 %); `N = 1`, `L = 1` vs `1 − Φ(t)` (0.01);
size at the least favourable null over 800 markets (T = 500; RC 0.046–0.061, SPA_c
0.054–0.070 over three seeds, converging to 0.05 as T grows: 0.054 at T = 1000, 0.042 at
T = 2000); power 0.87 for one strategy at 0.15 sd; 100 poor strategies raise the mean RC
p-value from 0.11 to 0.40 while SPA_c is unchanged (Hansen's motivating result); 9 formula
mutants killed; 5 000 local fuzz examples clean.
Caveat: implemented from my knowledge of both papers; I could not retrieve their text this
session, so the published empirical numbers were not reproduced. The statistical behavior
above is checked independently of that.
Alternatives considered: one function returning both tests (mixes a conservative and a
recommended test in one result); generic loss differentials as input (the library works on
returns; users can pass excess differentials directly with no benchmark); the empirical
bootstrap variance for `ω̂²` (Monte Carlo noise in the statistic itself).


### D35 — Romano–Wolf StepM as `stepm` in `stats/data_snooping.py` (2026-12-11, agent, P3)
Decision: (1) `stepm(returns, benchmark=None, alpha=0.05, studentize=True, ...)` →
`StepMResult` (rejected mask, statistics, critical value of each step, settings); name and
result after the paper's "StepM". Same bootstrap core, inputs, validation and seed
semantics as `reality_check` / `superior_predictive_ability` (D34). (2) **Studentization by
the fixed `ω̂_k`** (Hansen's exact stationary-bootstrap standard deviation) rather than
re-estimating a standard error inside every resample: `ω̂_k` is the bootstrap standard
deviation of `√T d̄*_k`, so `s*` is exactly standardized under the bootstrap law, no nested
loop is needed, and studentized StepM step 1 coincides with SPA_u. `studentize=False` gives
Romano & Wolf's basic method, whose step 1 is White's Reality Check. (3) Critical value =
"inverted cdf" (1 − α) quantile and rejection on `s_k ≥ c_j`: this makes the decision
identical to "bootstrap p-value `#{M* > s}/B ≤ α`", the convention of `reality_check`, ties
included (tested on a case with an exact tie), so StepM rejects at least what the single-step
test rejects with the same seed, exactly. (4) Only `s_k > 0` can be rejected: for `α` near 1
the critical value can be negative, and rejecting `E[d_k] ≤ 0` for a strategy with a negative
sample mean would contradict the data (same reasoning as D34 (4)). (5) Return the critical
values of all steps (the last one rejects nothing new, or the last strategy) for
transparency; no adjusted p-values (Romano & Wolf 2005 do not define them; a later paper
does).
Verification: direct-loop reference (2 block lengths × basic/studentized, 3 steps on the test
market); step-1 equivalence with RC and SPA_u on 30 markets (both outcomes occur); FWER under
a partial null (2 false, 6 true nulls of which 4 on the boundary, T = 500, 600 markets):
0.028–0.048 measured, power 0.78–0.80; complete-null rejection rate equal market by market
to SPA_u / RC (0.06 at T = 500 and 2 000); 7 mutants killed (incl. `>` for `≥` via the tie
case and the positivity guard via `α = 0.95`); 9 000 local fuzz examples clean.
Caveat: implemented from my knowledge of the paper, not checked against its text this
session. Alternatives considered: nested-bootstrap studentization (B² cost, the paper's
"operative" variant); returning step-down adjusted p-values (Romano & Wolf 2016; possible
follow-up); `>` with `np.quantile` defaults (disagrees with the RC p-value on ties).


### D36 — Minimum Backtest Length as `minimum_backtest_length` (2026-12-12, agent, P4)
Decision: (1) `minimum_backtest_length(n_trials, sharpe_ratio)` in `stats/deflated.py`,
returning years, computed as `expected_max_sharpe(N, 1)² / SR²`, so it shares one
implementation (and its D7 accuracy notes, `N = 1` → 0, `isf` for huge `N`) with the DSR
benchmark. (2) The argument is `sharpe_ratio` (annualized), the name Q3 recommends for the
rest of the API, rather than the paper's `E[max_N]` or `sr_annual`. (3) No default target:
the paper's figures use 1, but the choice is the user's. (4) A target so small that the
result overflows float64 raises `ValueError` rather than returning `inf` (an `inf` would read
as "never enough data", which is not what the formula says).
Verification: the paper's "45 configurations ↔ 5 years at SR 1" (4.998); a reference written
with `statistics.NormalDist`; the `2 ln N / SR²` bound for `N` up to 2**60; Monte Carlo
(N = 45, weekly IID normal returns over 260 weeks, 2 000 replications): mean best annualized
SR 0.989 vs the predicted `exact/approx = 0.9875`.
Caveat: the paper's example was recalled, not re-read this session; the Monte Carlo and the
bound check the result independently.
Alternatives considered: returning periods instead of years (the paper states MinBTL in
years with annualized SR); exposing the `2 ln N` bound as an option (it is only a bound).


### D37 — Politis–White automatic block length as `optimal_block_length` (2026-12-12, agent, P5)
Decision: (1) `optimal_block_length(returns)` in `stats/bootstrap.py` returns the
stationary-bootstrap block length only (not the circular-block one: the library has no
circular block bootstrap). (2) Opt-in: the `T^{1/3}` defaults of
`sharpe_ratio_confidence_interval` and the data-snooping tests (D28, D34) are unchanged, so
no released behavior moves; users pass the result as `mean_block_length`. (3) `D_SB = 2 ĝ(0)²`
per the 2009 correction. (4) Bandwidth search follows the paper literally (`m̂` the smallest
*positive* lag followed by `K_T` insignificant autocorrelations); the `m_max` and `b_max` caps
follow the authors' published code as I know it. (5) **Floored at 1**: the paper and code
can return values below 1 (IID data, population value 0), which are not valid mean block
lengths for `stationary_bootstrap`; 1 is the IID bootstrap. (6) The series is rescaled by
`max |r|` before centring (the result is scale-invariant), so values near the float64 limit
and subnormal values work; constant input raises `ValueError`. (7) 1-D input only; for the
`(T, N)` data-snooping inputs a user can apply it per column and pick a summary (e.g. the
maximum), a choice the papers do not make for us.
Verification: MA(1) closed form `(2θ/(1+θ)²)^{2/3} T^{1/3}` within 0.2 % (T = 200 000, 10
series); AR(1) `(2φ/(1−φ²))^{2/3} T^{1/3}` within 1.8 % (truncation at `M` biases slightly
down); a direct two-sided transcription of the formulas matches to 1e-10 on 4 series; cap
reached on over-differenced noise (`ĝ(0) = 0` in population); 4 000 local fuzz examples clean
with RuntimeWarnings as errors (this found the overflow of the mean fixed by (6)).
Caveat: implemented from my knowledge of the papers and of the authors' MATLAB code; I could
not compare against a reference implementation (`arch`) in this session. The two closed
forms check the estimator independently of my transcription.
Alternatives considered: making `mean_block_length="auto"` the default (changes results of
existing functions; would need a maintainer decision); the 2004 `D_SB` (known to be wrong).

### D38 — Romano–Wolf step-down adjusted p-values on `StepMResult` (2026-12-12, agent, P7)
Decision: (1) A new field `StepMResult.adjusted_pvalues` rather than a separate function: the
p-values come from the same resamples and statistics as the StepM decision, and the field
makes `rejected == adjusted_pvalues <= alpha` checkable on one result. Additive (no
release yet). (2) Romano & Wolf (2016) formula: raw p-value of the j-th largest statistic
against the bootstrap maximum over the hypotheses with statistics `≤ s_(j)` (the set StepM
still tests when it reaches it), then running maximum in decreasing order of the
statistics. Strict `>` count without `+1`, i.e. the RC p-value convention of D34/D35, so the
best strategy's adjusted p-value is exactly the RC p-value (basic) or SPA `p_u`
(studentized) and the equivalence with StepM holds for every `α`. (3) `p = 1` for a
non-positive statistic, as StepM never rejects it (D35 (4)). (4) Ties need no special set:
the monotone pass gives tied statistics the larger raw p-value of the group. (5) **Bug fix
found while writing the equivalence test:** `_critical_value` compared the exceedance count
with `alpha * B`, which is rounded (`0.29 * 100 = 28.999…`), so StepM at `α = 0.29`, `B = 100`
did not reject a strategy with RC p-value exactly 0.29, contrary to D35 (3). It now compares
the share `count / B ≤ α`, computed exactly as the p-values are; regression test added.
Verification: brute-force reference = smallest level `m/B` at which the direct-loop StepM
(numpy quantile, independent of the sorted formula) rejects, exact equality, basic and
studentized; equivalence over 7 levels × 20 markets × 2 versions; 6 mutants killed (count vs
share, `≥` for `>`, no monotone pass, no running maximum, no positivity guard).
Caveat: formula implemented from my knowledge of Romano & Wolf (2016), not checked against
its text this session; the defining property (smallest rejecting level of StepM) is what the
tests verify, so a divergence from the paper's `+1`/`≥` conventions would be one of
convention, documented here.
Alternatives considered: `(#{…} + 1)/(B + 1)` p-values (never 0, but then
`rejected ≠ p ≤ α` and the best strategy's p-value would differ from `reality_check`);
a standalone function recomputing the bootstrap.

### D39 — API audit of the 17 names added after M6.6 (2026-12-14, agent, R2026-50.1)
Decision: M6.6 checklist (argument names and units, docstring sections, sub-package
re-exports) applied to `num_concurrent_events`, `average_uniqueness`, `sequential_bootstrap`,
`stationary_bootstrap`, `sharpe_ratio_confidence_interval`, `SharpeConfidenceInterval`,
`sharpe_ratio_difference_test`, `SharpeDifferenceResult`, `effective_number_of_trials`,
`reality_check`, `RealityCheckResult`, `superior_predictive_ability`, `SPAResult`, `stepm`,
`StepMResult`, `minimum_backtest_length`, `optimal_block_length`. All have Parameters,
Returns, References and Examples (or Attributes), state their units (per-period Sharpe
ratios; `minimum_backtest_length` annualized, in years) and are re-exported identically.
(1) **One rename, folded into Q3 under its answer:** the generators `gaussian_returns`,
`student_t_returns`, `skewed_returns`, `ar1_returns`, `noise_strategies` take `n_obs`, while
`stationary_bootstrap(n_observations)`, `SharpeDifferenceResult.n_observations` and every
docstring shape (`(n_observations, n_strategies)`, ARCHITECTURE) spell it out. Rename the
five `n_obs` → `n_observations` (no abbreviations elsewhere: `n_bootstrap`, `n_strategies`,
`n_trials`). Call sites: `data/synthetic.py`, `tests/data/test_synthetic.py`, the examples,
experiments and tests that pass `n_obs=` (positional callers are unaffected).
(2) Kept, with reasons: `n_bootstrap` default 2000 for the percentile interval (its bounds
are 2.5 % tail quantiles of the resamples, which need more draws than a p-value; D28) and
1000 for `stationary_bootstrap` and the tests; `confidence` (level of an interval) vs `alpha`
(level of a test: `stepm`, `minimum_track_record_length`), the usual split; result fields
`statistic` (one scalar, RC/SPA), `statistics` (one per hypothesis, StepM) and `zstat`
(named after its distribution, as `tstat` in `HaircutSharpeResult`); `seed` keyword-only in
`effective_number_of_trials` (added to an existing signature and used by one method only,
D32; making every other `seed` keyword-only to match would break positional callers for
no gain); `returns` as a `(T, N)` matrix in
the data-snooping tests (competing strategies, as White's "performance"; `trial_returns`
is reserved for trials of one selection process feeding DSR); `SharpeConfidenceInterval`
without a `Result` suffix (it is the interval); `num_concurrent_events` (AFML's
`numCoEvents`); `sequential_bootstrap(n_samples)` (draws per sample, AFML's `sLength`, not a
number of resamples).
(3) **Test gap fixed:** `tests/test_api.py` listed modules by hand and missed
`stats.data_snooping`, so its exports were never checked for identity across the module,
sub-package and top level. Modules are now discovered with `pkgutil`, with a guard on the
count.
Why: renames are cheapest before v0.1.0 (Q3/Q4); everything else is either consistent or a
deliberate distinction.
Alternatives considered: renaming the two new names to `n_obs` (keeps the abbreviation that
the docstrings and ARCHITECTURE never use); a `Result` suffix on `SharpeConfidenceInterval`.
