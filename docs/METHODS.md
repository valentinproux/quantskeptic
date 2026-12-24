# Methods reference

The mathematical specification of every method implemented in quantskeptic.
**Code must match this file.** Each formula here was checked against the original paper
when the method was implemented.

Notation: `T` number of observations, `SR̂` estimated per-period Sharpe ratio,
`γ3` sample skewness, `γ4` sample **non-excess** kurtosis (= 3 for a Gaussian),
`Φ` standard normal CDF, `z_α = Φ⁻¹(1 − α)`.

| # | Method | Module | Status |
|---|--------|--------|--------|
| 1 | Sharpe ratio, annualization | `stats/sharpe.py` | done |
| 2 | Autocorrelation-adjusted annualization (Lo 2002) | `stats/sharpe.py` | done |
| 3 | Sharpe standard error under non-normality; HAC variant (Lo 2002) | `stats/sharpe.py`, `stats/_hac.py` | done |
| 4 | Probabilistic Sharpe Ratio | `stats/sharpe.py` | done |
| 5 | Minimum Track Record Length | `stats/sharpe.py` | done |
| 6 | Expected maximum Sharpe over N trials; Minimum Backtest Length | `stats/deflated.py` | done |
| 7 | Deflated Sharpe Ratio | `stats/deflated.py` | done |
| 8 | Probability of Backtest Overfitting (CSCV) | `overfitting/pbo.py` | done |
| 9 | Multiple-testing corrections & Sharpe haircut | `stats/multiple_testing.py` | done |
| 10 | Purged K-fold with embargo | `cv/purged.py` | done |
| 11 | Combinatorial Purged CV | `cv/combinatorial.py` | done |
| 12 | Walk-forward splits | `cv/walk_forward.py` | done |
| 13 | Vectorized backtest (lag, turnover, costs) | `backtest/vectorized.py` | done |
| 14 | Label concurrency, average uniqueness, sequential bootstrap | `cv/uniqueness.py` | done |
| 15 | Stationary bootstrap confidence interval for the Sharpe ratio; automatic block length | `stats/bootstrap.py` | done |
| 16 | Test of equal Sharpe ratios (Memmel; Ledoit–Wolf HAC) | `stats/sharpe_difference.py` | done |
| 17 | Effective number of independent trials (eigenvalue rules, ONC) | `stats/deflated.py`, `stats/_clustering.py` | done |
| 18 | Data-snooping tests of the best of N strategies (White Reality Check, Hansen SPA, Romano–Wolf StepM and adjusted p-values) | `stats/data_snooping.py` | done |
| 19 | Synthetic nulls: GARCH(1,1) returns, equicorrelated no-skill strategies | `data/synthetic.py` | done |

---

## 1. Sharpe ratio

`SR̂ = mean(r) / std(r, ddof=1)` on excess returns `r`.
IID annualization: `SR_ann = SR̂ · sqrt(q)` with `q = periods_per_year`.

## 2. Autocorrelation-adjusted annualization

Lo, A. W. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts Journal 58(4).

`SR(q) = η(q) · SR̂` with
`η(q) = q / sqrt( q + 2 Σ_{k=1}^{q−1} (q − k) ρ_k )`,
where `ρ_k` is the lag-k autocorrelation of returns. With all `ρ_k = 0` this reduces to `sqrt(q)`.
Expose `max_lag` so users can truncate the sum (default: `q − 1`; `ρ_k = 0` beyond it).
`ρ_k` is the standard (biased, full-sample denominator) sample autocorrelation, which keeps
the sequence positive semi-definite. `q` must be a positive integer; a non-positive
`q + 2 Σ (q − k) ρ_k` (possible after truncation) raises `ValueError`.
For AR(1) returns (`ρ_k = ρ^k`):
`η(q) = sqrt(q) · [1 + 2ρ/(1 − ρ) · (1 − (1 − ρ^q) / (q(1 − ρ)))]^(−1/2)` (used as a test).

## 3. Standard error of the Sharpe ratio

Mertens (2002), Opdyke (2007); form used by Bailey & López de Prado (2012):

`σ(SR̂) = sqrt( (1 − γ3 · SR̂ + (γ4 − 1)/4 · SR̂²) / (T − 1) )`.

Gaussian special case (γ3 = 0, γ4 = 3): `sqrt((1 + SR̂²/2) / (T − 1))`.

Estimators: `γ3` and `γ4` are the **bias-corrected** sample skewness and non-excess
kurtosis (`scipy.stats.skew(bias=False)`, `kurtosis(fisher=False, bias=False)`), used by §3,
§4, §5 and §7. The variance term equals `(1 − γ3·SR̂/2)² + (γ4 − 1 − γ3²)/4 · SR̂²`, so it is
non-positive only when `γ4 < 1 + γ3²`, which plug-in moments never give and corrected
moments give only at very small `T` (0.03–0.4 % of samples at `T = 6`, ≈ 4 % of Gaussian
samples at `T = 4`, none at `T ≥ 12` in a Monte Carlo study); the functions then raise `ValueError`.

**HAC variant** (`method="hac"`; Lo 2002, "Non-IID returns", GMM delta method).
With `γ = E[r²]` and `σ² = γ − μ²` (`1/T` moments), `SR = f(μ, γ) = μ / √(γ − μ²)`,
`∇f = (γ / σ³, −μ / (2σ³))`, and
`σ(SR̂)² = ∇f' Ψ̂ ∇f / T`, `Ψ̂` the long-run covariance of `y_t = (r_t − μ, r_t² − γ)`,
estimated exactly as in §16 steps 1–4 (columns standardized, prewhitened QS kernel,
Andrews bandwidth) with the small-sample factor `T / (T − 2)` (two estimated moments).
Minimum `T`: 4. For IID returns it tends to the Mertens term above; for Gaussian AR(1)
returns with coefficient `φ`: `T·Var(SR̂) → (1 + φ)/(1 − φ) + SR² (1 + φ²) / (2(1 − φ²))`
(delta method on `(μ, σ²)`, `T·Var(σ̂²) → 2σ⁴(1 + φ²)/(1 − φ²)`, zero covariance); used as
the test target. Lo (2002) uses the Newey–West kernel; the library reuses the §16
estimator. PSR (§4), MinTRL (§5) and DSR (§7) accept the same `method` argument; their
default is the IID (Mertens) variance.

## 4. Probabilistic Sharpe Ratio (PSR)

Bailey, D. H. & López de Prado, M. (2012). *The Sharpe Ratio Efficient Frontier.*
Journal of Risk 15(2).

`PSR(SR*) = Φ( (SR̂ − SR*) · sqrt(T − 1) / sqrt(1 − γ3 · SR̂ + (γ4 − 1)/4 · SR̂²) )`

Probability that the true Sharpe exceeds the benchmark `SR*` (per-period units).
This is `Φ((SR̂ − SR*) / σ(SR̂))` with the IID standard error of §3 (`method="mertens"`,
default). `method="hac"` uses the HAC standard error of §3 instead, so that the PSR remains
asymptotically valid under serial correlation and heteroskedasticity; the paper only treats
the IID case.

Size of the one-sided test `PSR(0) > 0.95` at `SR = 0` (nominal 5 %; 20 000 replications,
standard error ≈ 0.15 %; `mertens` / `hac`):

| returns | T = 30 | T = 60 | T = 120 | T = 250 | T = 1000 |
|---|---|---|---|---|---|
| Gaussian | 4.7 / 5.8 % | 4.8 / 5.2 % | 4.7 / 5.0 % | 5.0 / 5.1 % | 5.0 / 5.0 % |
| Student-t, df = 5 | 6.0 / 6.9 % | 5.8 / 6.2 % | 5.4 / 5.6 % | 5.2 / 5.4 % | 5.1 / 5.2 % |
| Skewness −1 | 6.5 / 7.5 % | 5.7 / 6.1 % | 4.9 / 5.3 % | 5.1 / 5.2 % | 4.9 / 5.0 % |
| AR(1), ρ = −0.2 | 2.2 / 5.5 % | 2.4 / 5.4 % | 2.3 / 5.3 % | 2.2 / 5.2 % | 2.2 / 4.9 % |
| AR(1), ρ = 0.2 | 8.6 / 6.0 % | 8.9 / 5.3 % | 9.0 / 5.4 % | 9.0 / 5.1 % | 8.8 / 4.7 % |
| AR(1), ρ = 0.5 | 17.2 / 7.4 % | 17.3 / 6.0 % | 16.9 / 5.2 % | 17.2 / 5.5 % | 17.1 / 5.1 % |

The HAC version is slightly liberal below about 60 observations (the long-run variance is
estimated, but its normal quantile is not adjusted), more so under strong autocorrelation.

## 5. Minimum Track Record Length (MinTRL)

Same reference.
`MinTRL = 1 + (1 − γ3 · SR̂ + (γ4 − 1)/4 · SR̂²) · ( z_α / (SR̂ − SR*) )²`
Defined only for `SR̂ > SR*`; for `SR̂ ≤ SR*` the function returns `inf`.
The result is a number of observations (periods of the input), not years, and is not rounded.
Validation: with known population moments, simulated track records of length
`T = ⌈MinTRL⌉` have `std(SR̂)` within ~2 % of `(SR − SR*)/z_α`, but the share with `SR̂ ≤ SR*`
is only ≈ α: the normal approximation of `SR̂` carries an O(1/√T) skewness error (4.2–4.4 % for
nominal 5 % at skew −1, T = 301; 10.8–11.4 % for nominal 9.9 % at skew +√2, T = 136), which
shrinks as `T` grows.

**HAC variant** (`method="hac"`, an extension: the paper only treats IID returns). The HAC
variance of §3 is `σ_HAC(SR̂)² = V̂ / T` with `V̂ = ∇f' Ψ̂ ∇f` (small-sample factor included) an
estimate of the long-run variance `V = lim n · Var(SR̂_n)`. `V` is a property of the return
process, not of the sample length, so a track record of `n` observations has
`Var(SR̂_n) = V/n · (1 + O(1/n))`. (For the sample mean of an AR(1) the correction is exactly
`−2ρ(1 − ρⁿ) / (n(1 − ρ²))` in relative terms: 0.4 % at ρ = 0.2, n = 100.) Solving
`(SR̂ − SR*) · sqrt(n / V̂) = z_α` for `n`:

`MinTRL_HAC = max(1, V̂ · (z_α / (SR̂ − SR*))²)`, `V̂ = T · σ_HAC(SR̂)²`.

Consistency with §4 holds by construction: `PSR_HAC ≥ 1 − α` on the sample of length `T` if and
only if `MinTRL_HAC ≤ T`. The `1 +` of the IID formula comes from its `T − 1` divisor, which the
HAC variance does not use; the floor at 1 replaces it (negative autocorrelation, or a very low
`SR*`, can make the product smaller than 1). Under an AR(1) with `SR` near 0 the result is
`(1 + ρ)/(1 − ρ)` times the IID one, e.g. ×1.5 at ρ = 0.2. The result is only meaningful when
long compared with the memory of the returns. Validation: AR(1) with ρ = 0.3 and SR = 0.1:
closed form 504 observations (IID formula 272); simulated track records of 504 observations
have `SR̂ ≤ 0` in ≈ 5 % of cases, of 272 observations in ≈ 11 %.

## 6. Expected maximum Sharpe ratio over N independent trials

Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.*
Journal of Portfolio Management 40(5).

`SR₀ = sqrt(V[SR_n]) · ( (1 − γ) · Φ⁻¹(1 − 1/N) + γ · Φ⁻¹(1 − 1/(N·e)) )`

`γ ≈ 0.5772156649` (Euler–Mascheroni), `V[SR_n]` variance of the Sharpe ratios across
trials, `N` number of (effectively independent) trials. Validate by Monte Carlo:
the mean of the max of N standard normals ≈ formula with V = 1.

Accuracy (measured against the exact `E[max of N normals] = ∫ x N φ(x) Φ(x)^(N−1) dx`):
the approximation is +2.3 % high at N = 10, +0.9 % at N = 100, +0.4 % at N = 1000 and
−7.9 % at N = 2, so a "within 2 % for N = 10" check cannot pass; tests use per-N
tolerances. `N = 1` is undefined in the formula (`Φ⁻¹(0)`) and returns 0.
`N` must be an integer (a fractional effective N from §17 is rounded).

**Minimum Backtest Length** (Bailey, Borwein, López de Prado & Zhu 2014, *Pseudo-Mathematics
and Financial Charlatanism*, Notices of the AMS 61(5)). With `N` no-skill configurations
(true SR 0) and `y` years of IID normal returns, each annualized SR estimate has variance
`≈ 1/y`, so `E[max_N] ≈ sqrt(1/y) · Z(N)` with `Z(N)` the bracket above (`V = 1`). Setting
`E[max_N]` to a target annualized `SR`:
`MinBTL = ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N·e)))² / SR²` years, `< 2 ln N / SR²`.
`N = 1` → 0. Paper example: `N = 45`, `SR = 1` → 5 years. Implemented as
`expected_max_sharpe(N, 1)² / SR²`, so it inherits the approximation error above: the Monte
Carlo mean best SR over MinBTL years is `exact/approx · SR` (0.9875 · SR at `N = 45`).
Checks: paper example, stdlib-only reference, the `2 ln N` bound, Monte Carlo.

## 7. Deflated Sharpe Ratio (DSR)

Same reference. `DSR = PSR(SR*)` evaluated with `SR* = SR₀` from (6), using the
selected strategy's `SR̂, γ3, γ4, T`:

`DSR = Φ( (SR̂ − SR₀) · sqrt(T − 1) / sqrt(1 − γ3 · SR̂ + (γ4 − 1)/4 · SR̂²) )`.

With `method="hac"`, `DSR = Φ((SR̂ − SR₀) / σ_HAC(SR̂))` (§3, §4). `SR₀` does not change:
`V[SR_n]` is measured across trials and so already contains the larger dispersion of Sharpe
ratios under autocorrelation.

`SR̂`, `V[SR_n]` and `SR₀` are all per-period (annualized inputs: divide `V` by
`periods_per_year`). `deflated_sharpe_ratio_from_trials` takes a `(T, N)` matrix, selects
the column with the highest Sharpe ratio (first on ties), and uses `N` = number of columns
and `V` = sample variance (`ddof = 1`) of the column Sharpe ratios (0 when `N = 1`).
Numerical example (paper): N = 100, annualized V = 1/2, annualized SR̂ = 2.5, T = 1250
daily obs, γ3 = −3, γ4 = 10 → DSR ≈ 0.9004 with 250 days/year (0.899672 with 252, the
value printed by an independent public implementation; both are tested).

Calibration (corrected): `SR₀` is the *expected* maximum, so under the
null the DSR of the best of N trials is centred near 0.5, and because the spread of the
maximum is much smaller than `σ(SR̂)`, `P(DSR > 0.95)` is far below 5 % for N ≥ 10
(Monte Carlo: ~0 % for N = 10 and 100, T ∈ {250, 1000}): a conservative test. Only for
N = 1 (DSR = PSR against 0) is `P(DSR > 0.95) ≈ 5 %`. Tests check: N = 1 calibrated at
5 %; N = 100 rate ≤ 2 %, median ≈ 0.5, and the undeflated PSR of the best trial > 0.95 in
most replications (the selection bias the DSR removes).

Calibration study (`experiments/dsr_calibration.py`): rates of `PSR > 0.95`
(N = 1) and `DSR > 0.95` (best of N ∈ {10, 100}) under zero-mean Gaussian, Student-t (df = 5),
skewed (skewness −1), AR(1) (ρ = 0.2) and Gaussian GARCH(1,1) (α = 0.08, β = 0.90, §19)
returns, T ∈ {250, 1000}, each with `method="mertens"` and `method="hac"` on the same samples.
Large-T prediction for the PSR: at `SR = 0` its denominator is 1, so the size of the IID
version is α for any IID distribution and for GARCH returns (serially uncorrelated, so
`Var(mean) ≈ vol²/T`), and `1 − Φ(z_α √((1 − ρ)/(1 + ρ)))` (≈ 9.0 % for ρ = 0.2, α = 5 %) for
an AR(1), whose Sharpe ratio variance is `(1 + ρ)/(1 − ρ)` times the IID one (§2); the HAC
version has size α under all five models. Observed (4 000 replications): AR(1) 8.0 / 10.1 %
with `mertens` and 4.7 / 5.7 % with `hac` (T = 250 / 1000); GARCH 4.2–4.7 % with either.

## 8. Probability of Backtest Overfitting (CSCV)

Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017).
*The Probability of Backtest Overfitting.* Journal of Computational Finance 20(4).

Input: performance matrix `M` of shape `(T, N)` (T periods × N strategy configurations).
1. Split rows into `S` (even) contiguous blocks of equal size (drop remainder rows from the start; document it).
2. For every combination `J` of `S/2` blocks: train set = rows of `J`, test set = the complement.
3. Compute a performance statistic (default: Sharpe ratio) per column on train and test.
4. `n* = argmax` train performance. `ω̄ = rank_test(n*) / (N + 1)` with ranks 1..N ascending.
5. Logit `λ = ln( ω̄ / (1 − ω̄) )`.
6. `PBO = (1/|C|) Σ 1{λ ≤ 0}` over all `C(S, S/2)` combinations.

Also return: the λ distribution, train/test performance of `n*` per split (for the
performance-degradation regression), and the probability of loss
`P(test perf of n* < 0)`. Return a frozen dataclass `PBOResult`.
Sanity tests: pure noise ⇒ PBO ≈ 0.5; one strategy with strong true edge ⇒ PBO ≈ 0.

Implementation details:
- Combinations are enumerated in the lexicographic order of
  `itertools.combinations(range(S), S/2)` (the IS blocks); IS and OOS rows keep time order.
- Performance statistic: per-period Sharpe ratio (`ddof = 1`, same zero-volatility rule as
  §1; a column with zero volatility on an IS or OOS set raises) or the mean return.
- Custom metric: a callable maps the `(rows, N)` IS or OOS block, rows in time order,
  to `N` finite scores (higher is better); it is called twice per combination on a copy.
- Ties: `n*` is the first maximal column; the OOS rank is the average rank of tied values.
  Two scores of one IS or OOS set tie when they differ by at most `10⁻⁹ · max|score|` of
  that set, so that ties of grid-valued returns survive rounding.
  `ω̄ ∈ [1/(N+1), N/(N+1)]`, so `λ` is always finite. `N ≥ 2` is required.
- Validity: `S` even, `2 ≤ S ≤ T`, and each half must have at least 2 rows
  (`(S/2)·⌊T/S⌋ ≥ 2`). At most `10⁶` combinations, hence `S ≤ 22`
  (`C(22, 11) = 705 432`; `C(24, 12) = 2 704 156` needs about 1.3 GB).
- Null expectation: for IID (exchangeable) configurations the OOS rank of `n*` is uniform on
  `1..N`, so `E[PBO] = ⌊(N+1)/2⌋ / N` (½ for even `N`, slightly above ½ for odd `N` because
  `λ = 0` at the median rank counts as overfit). Tested by Monte Carlo.
- Probability of loss: share of combinations with OOS performance of `n*` strictly `< 0`.
- Vectorization: each IS/OOS set is a union of `S/2` blocks of equal size `m`,
  so the built-in metrics are combined from per-block statistics computed once: mean =
  `Σ_b sum_b / (m S/2)`; sum of squared deviations by the parallel decomposition
  `SS = Σ_b SS_b + m Σ_b (μ_b − μ)²` (Chan, Golub & LeVeque 1983) with two-pass `SS_b`, then
  `σ = sqrt(SS / (m S/2 − 1))`. The zero-volatility scale `max|r|` of a set is the max of
  its blocks' `max|r|`. Combinations are processed in chunks (bounded memory) and ranked
  vectorized. Results equal the row-wise computation up to rounding; a callable metric is
  still called on the rows, twice per combination.

Performance degradation: over the combinations `c`, fit by OLS
`R̄_{n*_c} = α + β R_{n*_c} + ε_c` (OOS on IS performance of the selected configuration) and
report `β`, `α` and `R² = corr(R, R̄)²`. Overfitting gives `β < 0`, but so does a genuine
edge, because the IS and OOS halves of one sample are anti-correlated. Closed form used as a
test: with the mean metric and the same column selected everywhere, the IS and OOS halves
have equal size, so `R + R̄ = 2 μ_full` and `β = −1`, `α = 2 μ_full`, `R² = 1` exactly.
Under pure noise `β` is negative on average (Monte Carlo ≈ −0.64 for N = 10, T = 500, S = 8)
but not in every sample, so it is a diagnostic, not a test.

## 9. Multiple-testing corrections and Sharpe haircut

- Bonferroni, Šidák, Holm (step-down), Benjamini–Hochberg–Yekutieli (BHY,
  `c(m) = Σ_{i=1}^{m} 1/i`) adjusted p-values. Validate against
  `scipy.stats.false_discovery_control` where it applies (BH, BY) and hand-computed
  values for Holm/Bonferroni.
  With sorted `p_(1) ≤ … ≤ p_(m)`: Bonferroni `min(1, m p_i)`; Šidák (1967)
  `1 − (1 − p_i)^m`, exact for independent tests, computed as `−expm1(m · log1p(−p_i))`; Holm
  `max_{j ≤ i} min(1, (m − j + 1) p_(j))`; BH `min_{j ≥ i} min(1, m p_(j) / j)`; BHY = BH with
  `m` replaced by `m · c(m)`. `adjust_pvalues(pvalues, method)` has no default method.
- Harvey, C. R. & Liu, Y. (2015). *Backtesting.* Journal of Portfolio Management 42(1).
  Haircut Sharpe: annualized SR → t-stat `t = SR_ann · sqrt(years)` → two-sided p-value →
  adjusted p-value given `m` tests and method → adjusted t → haircut SR. Report
  `haircut = 1 − SR_adj / SR`.
  Details (checked against the paper): `t = SR_ann · sqrt(years)`
  (footnote 21, IID); two-sided p-value `p = 2 (1 − Φ(|t|))` (normal approximation of the
  paper's t(T − 1), which reproduces its examples); `t_adj = Φ⁻¹(1 − p_adj / 2)`,
  `SR_adj = t_adj / sqrt(years)`, so `0 ≤ SR_adj ≤ SR` and `haircut ∈ [0, 1]`; only
  `SR > 0` is accepted. The adjusted p-value of one strategy depends on the other `m − 1`
  p-values: if given (`other_pvalues`) the `m` p-values are adjusted jointly; otherwise the
  largest possible adjusted p-value is used (all others = 1): `min(1, m p)` for Bonferroni,
  Holm, BH and `min(1, m c(m) p)` for BHY — a conservative bound, exact for Bonferroni
  and for Holm when the strategy is the most significant. The paper instead simulates the
  other tests from the Harvey, Liu & Zhu (2016) model and takes the median adjusted
  p-value (not implemented). Šidák's `1 − (1 − p)^m` does not depend on the other p-values.
  Computed in log space so that huge `t` do not underflow.
  Paper example: SR 0.75, 20 years → `p = 0.0008`; with its independence formula
  (`method="sidak"`, its Eq. (4)) `p_M = 1 − (1 − p)^200 = 0.15` → `SR_adj = 0.32`;
  Bonferroni gives 0.315.
  The paper's BHY example leaves the largest p-value unadjusted; we keep Benjamini &
  Yekutieli's (and scipy's) definition, which scales it by `c(m)`.

## 10. Purged K-fold with embargo

López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley, ch. 7.

Each observation `i` has a label span `[t0_i, t1_i]` (`t1` = time when the label is
known; for non-overlapping labels `t1 = t0`). Folds are contiguous in time (no shuffling).
For each test fold with span `[T0, T1]`:
- **Purging:** drop from training any `i` whose span overlaps `[T0, T1]`.
- **Embargo:** additionally drop training observations with `t0_i` in
  `(T1, T1 + h]`, where `h = embargo` (fraction of `T` → number of observations, ceil).
Inputs: `t1: pd.Series` indexed by `t0` (pandas DatetimeIndex or integer index).
Without `t1`, assume `t1 = t0` (degenerates to plain contiguous K-fold + embargo).
Details: fold sizes as `KFold(shuffle=False)` (`np.array_split`); `T0` = start of
the first test observation, `T1 = max t1` over the test fold; overlap of closed spans is
`t0_i ≤ T1 and t1_i ≥ T0`; the embargo drops the `h` observations whose `t0` comes first
after `T1` (AFML snippet 7.2 truncates `h = int(embargo · T)`; we round up as specified
here). `t1.index` must be sorted (ties allowed) and `t1 ≥ t0`. A fold left without
training data raises `ValueError`.

## 11. Combinatorial Purged Cross-Validation (CPCV)

Same reference, ch. 12. Split `T` observations into `N` contiguous groups; each split
uses `k` groups as test → `C(N, k)` splits, purged and embargoed as in (10).
Number of backtest paths: `φ = C(N − 1, k − 1)`. Provide `paths()` mapping every group
to the split that tests it on each path, so out-of-sample predictions can be stitched
into `φ` full-length paths.
Details: groups as `np.array_split` (as the folds of §10); splits in the
lexicographic order of `itertools.combinations(range(N), k)`; purging and embargo are
applied around **each test group separately** (span `[T0_g, T1_g]`, `h` observations after
`T1_g`), and a training observation must survive every test group of the split. For adjacent
test groups this equals purging the merged block (tested). `k = 1` reproduces §10 exactly.
A split left without training data raises `ValueError`. At most `C(N, k) = 10⁶` splits,
checked by the constructor.
Paths: `paths()[g, p]` = the `p`-th split (in split order) that tests group `g`
(AFML fig. 12.2); `assemble_paths(predictions)` takes one entry per split (rows in the order
of its test indices) and returns shape `(T, φ)` (+ trailing dims), one column per path,
with `T = Σ rows / φ`.

## 12. Walk-forward

Expanding or rolling train window, fixed test window, optional `gap` (embargo)
between train and test. Equivalent to scikit-learn `TimeSeriesSplit` semantics plus
rolling windows and purging by `t1`.
Details: the last `n_splits · test_size` observations form the test blocks
(`test_size` default `T // (n_splits + 1)`); fold `k` tests `[s_k, s_k + test_size)` and
trains on `[0, s_k − gap)` (expanding) or `[s_k − gap − train_size, s_k − gap)` (rolling,
`train_size` default = the first fold's available length, and it may not exceed it), then
purges spans overlapping the test span as in (10). No embargo: training data precede the
test block.

Leakage study (`experiments/cv_leakage.py`): 100 replications of T = 2 000
observations with three AR(1) features (ρ = 0.99) and labels `y_t = 1{r_{t+1} + … + r_{t+H} > 0}`
of an independent white noise `r` (true accuracy 0.5, label span `[t, t + H]`), H ∈ {1, 5, 20};
1-nearest-neighbour model; mean `cross_val_score` accuracy of shuffled / contiguous `KFold(5)`,
`PurgedKFold(5)` and `CombinatorialPurgedCV(6, 2)` (embargo 1 %), and `WalkForwardSplit(5)`
without / with `t1`. Every scheme scores the same data sets within a replication.

## 13. Vectorized backtest

López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 11 (look-ahead
bias, transaction costs). Not a published method: the minimal convention used by the
experiments, stated here so that every number they produce can be checked.

Inputs: target weights `w[t, k]` (fraction of capital in asset `k`, decided at the end of
period `t` with information up to `t`; any sign or leverage) and simple asset returns
`r[t, k]` over period `t`, same shape `(T, K)` (1-D means `K = 1`); cost rate `c` in basis
points per unit of traded notional. With `w[−1, ·] = 0` (flat book before the start):

- gross return `g[t] = Σ_k w[t−1, k] · r[t, k]` (one-period lag; `g[0] = 0`);
- turnover `τ[t] = Σ_k |w[t, k] − w[t−1, k]|` (`τ[0]` = initial position, no final
  liquidation);
- costs `κ[t] = c · 10⁻⁴ · τ[t]`, charged in the period of the trade;
- net return `n[t] = g[t] − κ[t]`.

Weights are rebalanced to target every period: drift of the holdings between rebalances is
ignored (turnover counts changes of targets only), there is no compounding inside the
portfolio and no financing cost (returns are excess returns, as everywhere in the library).
No look-ahead: `g[t]` and `n[t]` depend only on `w[≤ t]` and `r[≤ t]`.

Random signal strategies (`data/synthetic.py`): the search space of the
mining-noise experiment. On one asset with returns `r`, price `P[t] = Π_{u≤t}(1 + r[u])`;
for a window pair `fast < slow` drawn without replacement among
`min_window ≤ fast < slow ≤ max_window`, the target weight is
`w[t] = sign(MA_fast(P)[t] − MA_slow(P)[t])` for `t ≥ slow − 1` (0 before; exact ties give 0),
with `MA_n(P)[t]` the mean of `P[t−n+1..t]`, then run through the backtest above. On an IID
zero-mean market `w[t−1]` is independent of `r[t]`, so every rule has zero expected return.

Mining-noise experiment (`experiments/mining_noise.py`): on each IID zero-mean
Gaussian market, 1 000 such rules (windows 2..100) are backtested; the first `max_window − 1`
rows (warm-up) are dropped, the next 1 000 are in sample and the last 500 out of sample. For
N ∈ {1, 10, 100, 1000} the best IS rule among the first N columns is selected; reported:
annualized (`√252`, §1) IS and OOS Sharpe ratios, PSR against 0 (§4), DSR with N columns as
independent trials (§7), PBO on the IS matrix with S = 16 (§8, N ≥ 2).

## 14. Label uniqueness and the sequential bootstrap

López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 4 (sections 4.3–4.5,
snippets 4.1–4.9).

Labels `i = 1..I` with spans `[t0_i, t1_i]` (same `t1` Series as §10) on a sorted grid of
bars `t` (the price-series index; default here: the distinct `t0`). Closed spans:
- indicator `1_{t,i} = 1` if `t0_i ≤ t ≤ t1_i`, else 0;
- number of concurrent events `c_t = Σ_i 1_{t,i}`;
- uniqueness `u_{t,i} = 1_{t,i} / c_t`; average uniqueness
  `ū_i = (Σ_t u_{t,i}) / (Σ_t 1_{t,i})` ∈ `(0, 1]` (every label must cover ≥ 1 bar).

Sequential bootstrap (§4.5.2): draws `φ = (φ_1, φ_2, …)` with replacement. Given the
labels drawn so far (repeats count),
`u_{t,j} = 1_{t,j} / (1 + Σ_{k∈φ} 1_{t,k})`, `ū_j = Σ_t u_{t,j} / Σ_t 1_{t,j}`, and the next
draw is `j` with probability `δ_j = ū_j / Σ_k ū_k` (the first draw is uniform). A label
drawn `m` times has `ū = 1/(1 + m)` even without overlaps, so repeats are penalised: it does
not reduce to the standard bootstrap for non-overlapping labels.
Worked example (§4.5.3): `t1 = {0: 2, 2: 3, 4: 5}`, bars 0..5 → `c = [1, 1, 2, 1, 1, 1]`,
`ū = (5/6, 3/4, 1)`; after drawing the second label `δ = (5/14, 3/14, 6/14)`, after drawing
the third as well `δ = (5/11, 3/11, 3/11)`.
Implementation: spans are contiguous bar ranges `[s_i, e_i]`, so `c_t` is a difference
array and every `ū_j` a prefix-sum difference: `O(n_bars + I)` per draw, no indicator matrix.

## 15. Stationary bootstrap confidence interval for the Sharpe ratio

Politis, D. N. & Romano, J. P. (1994). *The Stationary Bootstrap.* JASA 89(428).
Hall, P., Horowitz, J. L. & Jing, B.-Y. (1995). *On blocking rules for the bootstrap with
dependent data.* Biometrika 82(3). Efron & Tibshirani (1993), ch. 13 (percentile interval).

Stationary bootstrap of `r_0..r_{T−1}` with mean block length `L ≥ 1` (`p = 1/L`): the
resample index `I_0` is uniform on `{0..T−1}`; for `t ≥ 1`, with probability `p` a new block
starts at a uniform index, otherwise `I_t = (I_{t−1} + 1) mod T` (circular). Block lengths
are geometric with mean `L`; the resampled series is stationary and every `r*_t` is a
uniform draw from the sample. `L = 1` is the IID bootstrap.
Exact bootstrap variance of the resampled sum (used as a test):
`Var*(Σ_t r*_t) = T R̃(0) + 2 Σ_{k=1}^{T−1} (T − k)(1 − p)^k R̃(k)`, with
`R̃(k) = (1/T) Σ_t (r_t − r̄)(r_{(t+k) mod T} − r̄)` the circular autocovariance.

Interval: for `b = 1..B` resamples, `SR*_b = mean(r*_b) / std(r*_b, ddof=1)` (§1); the
`(1 − c)/2` and `(1 + c)/2` quantiles of `{SR*_b}` (linear interpolation) for confidence `c`
(percentile method); bootstrap SE = `std(SR*, ddof=1)`. Default `L = T^{1/3}` (Hall et al.
1995: optimal block-length order for variance estimation; their order for two-sided
intervals, `T^{1/5}`, is shorter and keeps less dependence), `B = 2000`. A resample with zero
volatility (same rule as §1) raises `ValueError`.

**Automatic block length** (Politis, D. N. & White, H. (2004), *Automatic Block-Length
Selection for the Dependent Bootstrap*, Econometric Reviews 23(1); Patton, Politis & White
(2009), *Correction*, Econometric Reviews 28(4)). `optimal_block_length(r)`, opt-in (the
defaults above are unchanged). `R̂(k) = (1/T) Σ_{t=1}^{T−k} (r_t − r̄)(r_{t+k} − r̄)`,
`ρ̂(k) = R̂(k)/R̂(0)`. Bandwidth: `m̂` = smallest positive integer with
`|ρ̂(m̂ + j)| < c √(log₁₀T / T)` for `j = 1..K_T`, `c = 2`, `K_T = max(5, ⌈√log₁₀T⌉)`;
`M = 2m̂`, capped at `m_max = min(⌈√T⌉ + K_T, T − 1)` (also used if no `m̂` exists).
Flat-top window `λ(t) = 1` on `|t| ≤ 1/2`, `2(1 − |t|)` on `1/2 < |t| ≤ 1`, else 0;
`ĝ(0) = Σ_{|k|≤M} λ(k/M) R̂(k)`, `Ĝ = Σ_{|k|≤M} λ(k/M) |k| R̂(k)`, `D̂_SB = 2 ĝ(0)²` (the
PPW correction; the 2004 paper's `D_SB` was wrong).
`b̂ = (2Ĝ²/D̂_SB)^{1/3} T^{1/3} = |Ĝ/ĝ(0)|^{2/3} T^{1/3}`, clipped to `[1, b_max]`,
`b_max = ⌈min(3√T, T/3)⌉`. Population values: AR(1) `(2φ/(1−φ²))^{2/3} T^{1/3}`; MA(1)
`(2θ/(1+θ)²)^{2/3} T^{1/3}`; IID 0 (→ 1). `T ≥ 3`, not constant.
Checks: MA(1) and AR(1) closed forms on long series; direct two-sided transcription; IID;
cap on over-differenced noise (`ĝ(0) → 0`); scale and shift invariance.

Coverage study (`experiments/sharpe_interval_coverage.py`): 95 % intervals from the two
standard errors of §3 and from the bootstrap with both block lengths, at `SR = 0.1` and
T ∈ {120, 500}. Predictions: with `V` the true limit of `T·Var(SR̂)` (§3) and `V_iid` the
Mertens term, the ideal width is `2 z √(V/T)` and the IID interval covers
`2Φ(z √(V_iid/V)) − 1` for large `T` (89.1 % for an AR(1) with ρ = 0.2, 74.3 % for ρ = 0.5).
The moments needed by `V_iid` are `γ4 = 3 + 6/(ν − 4)` for the Student-t and, for the jump
mixture with jump probability `p`, `q = 1 − p` and jump share `v` of the variance,
`γ4 = 3 + v² (1 − 6pq)/(pq)`.

## 16. Test of equal Sharpe ratios of two strategies

Jobson, J. D. & Korkie, B. M. (1981). *Performance Hypothesis Testing with the Sharpe and
Treynor Measures.* Journal of Finance 36(4). Memmel, C. (2003). *Performance Hypothesis
Testing with the Sharpe Ratio.* Finance Letters 1(1). Ledoit, O. & Wolf, M. (2008). *Robust
Performance Hypothesis Testing with the Sharpe Ratio.* Journal of Empirical Finance 15(5),
§3.1. Andrews (1991), Econometrica 59(3); Andrews & Monahan (1992), Econometrica 60(4).

Returns `r_a, r_b` over the same `T` periods; `H0: SR_a = SR_b`; `Δ̂ = SR̂_a − SR̂_b` (§1,
`T − 1` in the standard deviation); `z = Δ̂ / se`, two-sided `p = 2(1 − Φ(|z|))`.
- **Memmel (IID normal):** `se² = [2 − 2ρ + ½(SR_a² + SR_b² − 2 SR_a SR_b ρ²)] / T`, with `ρ`
  the sample correlation of `r_a, r_b` and the sample Sharpe ratios plugged in.
- **Ledoit–Wolf HAC:** `u = (μ_a, μ_b, γ_a, γ_b)`, `γ = E[r²]`,
  `f(u) = μ_a / √(γ_a − μ_a²) − μ_b / √(γ_b − μ_b²)`,
  `∇f = (γ_a / σ_a³, −γ_b / σ_b³, −μ_a / (2σ_a³), μ_b / (2σ_b³))` with `σ² = γ − μ²`
  (`1/T` moments); `se² = ∇f' Ψ̂ ∇f / T`, `Ψ̂` the long-run covariance of
  `y_t = (r_a − μ_a, r_b − μ_b, r_a² − γ_a, r_b² − γ_b)`:
  1. prewhitening (Andrews–Monahan): least squares `y_t = A y_{t−1} + e_t`, singular values of
     `A` capped at 0.97;
  2. `Ψ̂_e = Γ̂(0) + Σ_{j=1}^{n−1} k(j / S_T)(Γ̂(j) + Γ̂(j)')`, `Γ̂(j) = (1/n) Σ_t e_t e_{t−j}'`,
     QS kernel `k(x) = 25 / (12π²x²) [sin(6πx/5) / (6πx/5) − cos(6πx/5)]`;
  3. bandwidth `S_T = 1.3221 (α̂(2) n)^{1/5}`, `α̂(2) = Σ_a 4ρ_a²σ_a⁴/(1 − ρ_a)⁸ /
     Σ_a σ_a⁴/(1 − ρ_a)⁴` from AR(1) fits `(ρ_a, σ_a²)` of each column of `e` (Andrews 1991
     eq. 6.4, unit weights, `|ρ_a| ≤ 0.97`);
  4. recoloring `Ψ̂ = (I − Â)^{−1} Ψ̂_e (I − Â)^{−T}`, times `T / (T − 4)`.
Implementation details: the columns of `y` are standardized before steps 1–4 (and the
gradient multiplied by their scales), which makes the test invariant to the units of each
series; `Γ̂(j)` for all `j` by FFT. Minimum `T`: 6 (HAC), 3 (Memmel). Equal series (zero
variance of `Δ̂`) raise `ValueError`.

## 17. Effective number of independent trials

Galwey, N. W. (2009), Genetic Epidemiology 33(7); Li, J. & Ji, L. (2005), Heredity 95(3);
Nyholt, D. R. (2004), Am. J. Hum. Genet. 74(4). Use for `N` in §6–7: Bailey & López de
Prado (2014); López de Prado & Lewis (2019) estimate `N` by clustering instead.

`λ_1..λ_M`: eigenvalues of the sample correlation matrix of the `M` trial columns.
- Galwey (default): `M_eff = (Σ_i √λ_i⁺)² / Σ_i λ_i⁺`, `λ⁺ = max(λ, 0)`;
- Li & Ji: `M_eff = Σ_i f(|λ_i|)`, `f(x) = 1{x ≥ 1} + (x − ⌊x⌋)`;
- Nyholt: `M_eff = 1 + (M − 1)(1 − Var(λ)/M)`, sample variance with `ddof = 1`.
Checks: identity → `M`; all-ones → 1; `b` blocks of `s` identical trials → `b` (Galwey,
Li & Ji), `M − s + 1` (Nyholt); equicorrelation `ρ = 0.5`, `M = 10` → 6 (Li & Ji), 7.75
(Nyholt), `(√5.5 + 9√0.5)²/10 ≈ 7.585` (Galwey). Results clipped to `[1, M]` (rounding only),
not rounded; for the DSR round up. Details: per-column power-of-two scaling before the
correlation; Li & Ji's `⌊·⌋` taken with a `10⁻⁹ M` tolerance (its `f` is discontinuous at
integers ≥ 2); a zero-volatility column raises `ValueError`.

ONC (López de Prado & Lewis 2019; López de Prado 2020, *Machine Learning for
Asset Managers*, snippets 4.1–4.2): `M_eff` = number of clusters of the trials.
- Observations: rows of `D = sqrt((1 − ρ)/2)` (`M × M`), Euclidean distances between rows;
  `D² < 10⁻¹²` (rounding of `ρ = 1`) set to 0.
- Base: for 10 initializations × `k = 2..K`, k-means (greedy k-means++, Lloyd, scikit-learn
  stopping rule); keep the partition maximizing `q = mean(s)/std(s)` of the silhouettes
  `s_i = (b_i − a_i)/max(a_i, b_i)` (Rousseeuw 1987; 0 for singletons; `std` with
  `ddof = 0`). `K = M − 1` at the top level.
- Top: per cluster `t_g = mean/std` of its silhouettes; if at least 2 clusters have
  `t_g < mean_g t_g`, re-run the top level on their trials (`K` = their count − 1) and keep
  the kept clusters + the new ones only if the mean `t` over all of them exceeds the mean
  `t` of the re-clustered ones.
- Conventions: `t = ±∞` for zero spread with nonzero mean, 0 for zero mean; a single
  k-means cluster has silhouettes 0; two singleton clusters below the mean are not
  re-clustered; `M = 1` → 1, `M = 2` raises. Seeded by `seed`.
Checks: recovers `b` on `b` blocks (equal and unequal sizes, within-block `ρ` down to 0.5);
identical trials → 1; silhouette equals scikit-learn's.

Study (`experiments/effective_trials.py`): `M ∈ {10, 30}` zero-mean Gaussian trials,
`T = 500`, equicorrelated (§19, `c ∈ {0, 0.5, 0.9}`) or 5 independent clusters with
within-cluster correlation 0.8. The best trial is deflated (§7) with `V` = variance of the
`M` Sharpe ratios and `N = M` or `N = ⌈M_eff⌉` for each rule; reported: mean `N`, mean
`SR₀`, Monte Carlo mean of the best `SR̂` (what `SR₀` should match), median DSR and
`P(DSR > 0.95)`. Why `N = M` fits equicorrelated trials: `SR̂_j ≈ f + e_j` with a common
`f` and independent `e_j`; `V` estimates `Var(e_j)` only, and
`E[max_j SR̂_j] = E[f] + E[max_j e_j] ≈ SR₀(M, V)`. Observed: ONC returns about 3 and 8
clusters for 10 and 30 independent trials (k-means always splits, and the silhouette
criterion does not reject spurious clusters on noise).

## 18. Data-snooping tests: White's Reality Check, Hansen's SPA, Romano–Wolf StepM

White, H. (2000). *A Reality Check for Data Snooping.* Econometrica 68(5). Hansen, P. R.
(2005). *A Test for Superior Predictive Ability.* Journal of Business & Economic Statistics
23(4). Politis & Romano (1994), stationary bootstrap (§15).

Returns `r_{t,k}` of `N` strategies and a benchmark `b_t` (0 if omitted), `t = 1..T`;
differentials `d_{t,k} = r_{t,k} − b_t` (larger is better), means `d̄_k`.
`H0: max_k E[d_k] ≤ 0` (no strategy beats the benchmark). Stationary-bootstrap resamples of
whole rows of `d` (§15, mean block length `L`, `p = 1/L`, default `L = T^{1/3}`), column means
`d̄*_{b,k}`, `b = 1..B`.
- **Reality Check (White):** `V = max_k √T d̄_k`; `V*_b = max_k √T (d̄*_{b,k} − d̄_k)`;
  `p = #{V*_b > V} / B`. `T ≥ 2`.
- **SPA (Hansen):** `ω̂_k² = R̃_k(0) + 2 Σ_{i=1}^{T−1} (1 − i/T)(1 − p)^i R̃_k(i)` (circular
  autocovariances, §15), the exact bootstrap variance of `√T d̄*_k`; equal to Hansen's
  `γ̂(0) + 2 Σ κ(T, i) γ̂(i)`, `κ(T, i) = (1 − i/T)(1 − p)^i + (i/T)(1 − p)^{T−i}`, on
  ordinary autocovariances. `t_k = √T d̄_k / ω̂_k`, `T_SPA = max(0, max_k t_k)`.
  `T*_b = max(0, max_k √T (d̄*_{b,k} − d̄_k + μ̂_k) / ω̂*_{b,k})` with
  `μ̂^l_k = min(d̄_k, 0)`, `μ̂^c_k = d̄_k · 1{t_k < −√(2 log log T)}`, `μ̂^u_k = 0`
  (Hansen's `Z* = d* − g(d̄)`, `g_l(x) = max(x, 0)`, `g_c(x) = x · 1{x ≥ −ω̂ √(2 log log T / T)}`,
  `g_u(x) = x`). `p_i = #{T*_b > T_SPA} / B`, `p_l ≤ p_c ≤ p_u`; reported `pvalue = p_c`.
  `T_SPA = 0` → all p-values 1. `T ≥ 3` (`log log T > 0`).
- **Re-studentization** (`restudentize=True`, default): `ω̂*_{b,k}` is the estimator `ω̂_k`
  recomputed on resample `b`, as Romano & Wolf (2005, §4.1, eq. 11 of the working paper)
  prescribe for the studentized StepM: the bootstrap then reproduces the sampling error of
  the variance estimate, and its downward bias under autocorrelation. Hansen (2005) keeps
  `ω̂*_{b,k} = ω̂_k` (`restudentize=False`): first-order valid, but too many rejections in short
  samples (13.0 % instead of 5 % at `T = 100`, `N = 20`, against 5.8 % re-studentized; table in
  `experiments/results/snooping_power.md`). `ω̂*_{b,k} = 0` (constant resample, a few
  observations) ⇒ statistic `±∞` with the sign of the numerator, 0 for `0/0`.
- Same seed ⇒ same resamples for both tests. A constant differential (a strategy equal to
  the benchmark) raises `ValueError`; so does a vanishing `ω̂²` (`L` so long that every
  resample is a rotation of the sample).
Checks: direct-loop reference from Hansen's `g` form, with and without re-studentization
(exact p-values); size at `T = 100` with both; `ω̂²` vs Monte Carlo
bootstrap variance and vs the `κ` form; `N = 1` IID bootstrap vs `1 − Φ(t)`; size at the
least favourable null; power; poor strategies inflate the RC p-value but not `p_c`.
- **StepM (Romano & Wolf 2005, Econometrica 73(4)):** which `H_k: E[d_k] ≤ 0` to reject,
  familywise error rate `α`. `s_k = √T d̄_k / σ_k` with `σ_k = ω̂_k` (studentized, default)
  or `σ_k = 1` (basic); `s*_{b,k} = √T (d̄*_{b,k} − d̄_k) / σ*_{b,k}`, `σ*_{b,k} = ω̂*_{b,k}`
  (re-studentized, default), `ω̂_k` (`restudentize=False`) or 1 (basic). Step `j`, active set `A_j`
  (not yet rejected, `A_1` = all): `c_j` = the (1 − α) quantile ("inverted cdf": smallest
  bootstrap value `c` with `#{M*_b > c} ≤ αB`) of `M*_b = max_{k∈A_j} s*_{b,k}`; reject
  `k ∈ A_j` with `s_k ≥ c_j` and `s_k > 0`; stop when a step rejects nothing new (or all are
  rejected). `s ≥ c_j` ⇔ `#{M* > s}/B ≤ α`, so step 1 rejects iff the RC p-value (basic) or
  `p_u` (studentized, same `restudentize`) is `≤ α` with the same seed. `c_j` non-increasing. `T ≥ 2`.
  Checks: direct-loop reference with numpy's `inverted_cdf` quantile; step-1 equivalence
  with RC / SPA_u; FWER under a partial null; exact tie case; large-`α` case.
  The level is applied to the share `#{M* > c}/B ≤ α`, not to the count against `αB`
  (rounded in floating point).
- **Step-down adjusted p-values (Romano & Wolf 2016, Statistics & Probability Letters
  113):** order `s_(1) ≥ … ≥ s_(N)`; raw `p̃_(j) = #{max_{k: s_k ≤ s_(j)} s*_{b,k} > s_(j)} / B`;
  adjusted `p_(j) = max_{i ≤ j} p̃_(i)`; `p_k = 1` if `s_k ≤ 0`. Then StepM at level `α`
  rejects `H_k` iff `p_k ≤ α`, for every `α` (same resamples), and `p` of the best
  strategy is the RC p-value (basic) or `p_u` (studentized).
  Checks: equals the smallest level at which the direct-loop StepM rejects (all levels
  `m/B`); `rejected == p ≤ α` over 7 levels × 20 markets; exact bootstrap tie; ties;
  units invariance.

Power study (`experiments/snooping_power.py`): `N = 20` equicorrelated Gaussian strategies
(§19, `c ∈ {0, 0.5, 0.9}`), `T = 500`, `k ∈ {0, 1, 5}` of them with per-period Sharpe ratio
0.12, `α = 0.05`. Individual p-values `1 − Φ(√T SR̂_k)` adjusted by §9 (Bonferroni, Holm,
Šidák, BHY); Reality Check and SPA (`p_c`) claim the best strategy when `p ≤ α`; StepM
(studentized) claims its rejections; the DSR (§7, `N` raw trials) claims the best strategy
when `DSR > 1 − α`. The three bootstrap tests share one seed per sample (`B = 500`, default
block length). Reported per cell: FWER (≥ 1 false claim), mean false discovery proportion
(0 without claims), share of samples with ≥ 1 true edge claimed, mean share of true edges
claimed; 95 % Wilson intervals for the rates. Second table: size of the RC and of the SPA with
and without re-studentization, independent AR(1) strategies, `T ∈ {100, 250, 500}`,
`ρ ∈ {0, 0.2}`.

## 19. Synthetic nulls: GARCH(1,1) returns and equicorrelated strategies

Two generators of no-skill data closer to real returns than IID noise, for Monte Carlo
studies of the size of the tests above.

**GARCH(1,1)** (`garch_returns`). Bollerslev, T. (1986). Generalized Autoregressive
Conditional Heteroskedasticity. *Journal of Econometrics* 31(3), 307–327; Bollerslev, T.
(1988). On the Correlation Structure for the GARCH Process. *Journal of Time Series
Analysis* 9(2), 121–131.

`r_t = μ + e_t`, `e_t = σ_t z_t`, `z_t ~ N(0, 1)` IID,
`σ_t² = ω + α e_{t−1}² + β σ_{t−1}²`, `α, β ≥ 0`, `s = α + β < 1`, `ω = vol² (1 − s)`.

- Unconditional variance `ω / (1 − s) = vol²`; `e_t` serially uncorrelated.
- Fourth moment finite iff `s² + 2α² < 1`; then non-excess kurtosis
  `3 (1 − s²) / (1 − s² − 2α²)`.
- `e_t²` is an ARMA(1,1) with AR coefficient `s` and MA coefficient `−β`, so its
  autocorrelations are `ρ_1 = α (1 − αβ − β²) / (1 − 2αβ − β²)`, `ρ_k = s^{k−1} ρ_1`.
- Start: the stationary law of `σ_t²` has no closed form, so `σ_0² = vol²` and the first
  `burn_in` draws (default 1 000) are discarded. `E[σ_t² | σ_0²] − vol² = s^t (σ_0² − vol²)`,
  so the mean variance is exact at every date and the other moments converge geometrically.
  The simulation runs the unit-variance process (`ω = 1 − s`) and multiplies by `vol`.

Checks: kurtosis against the moment recursion `E[σ⁴] = (ω² + 2ωs) / (1 − 3α² − 2αβ − β²)`
and the squared-return autocorrelations against the Box–Jenkins ARMA(1,1) formula (both
independent derivations); sample std, kurtosis and lag-1/3 autocorrelations of squares on
10⁶ draws; explicit recursion on the same draws; `α = 0` equals `gaussian_returns`.

**Equicorrelated strategies** (`correlated_strategies`). Each row `~ N(0, vol² C)` with
`C = (1 − c) I + c 11'` (`N` strategies, common correlation `c`), independent over time:
`x_tj = √(1 − c) z_tj + k Σ_i z_ti`, `k = (√(1 + (N − 1)c) − √(1 − c)) / N`, the root of
`N k² + 2√(1 − c) k = c`. `C` is positive semi-definite iff `−1/(N − 1) ≤ c ≤ 1`, the
accepted range. `c = 0` reproduces `noise_strategies` (same seed), `c = 1` gives identical
columns, `c = −1/(N − 1)` rows that sum to 0. Reference for the null: Bailey & López de
Prado (2014) on correlated trials (§17).

Checks: loading matrix recovered by least squares from the same draws gives `L L' = C`
exactly; sample correlations and volatilities on 10⁵ rows.
