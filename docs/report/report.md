# quantskeptic: tested implementations of backtest-overfitting diagnostics

_Technical report, December 2026. Reproduce every number with the scripts in
`experiments/`._

**Abstract.** Searching over many strategy configurations on one historical sample makes
the best backtest look skilful even when no configuration has an edge, and
cross-validating a model on overlapping labels leaks the test set into the training set.
quantskeptic implements the standard statistical answers to both problems — inference on
the Sharpe ratio under non-normal and autocorrelated returns (closed-form, HAC and
stationary-bootstrap), the Deflated Sharpe Ratio with an effective number of trials,
multiple-testing haircuts, the data-snooping tests of White, Hansen and Romano–Wolf, the
Probability of Backtest Overfitting, and purged cross-validation — and validates each one
against closed forms, published values or Monte Carlo experiments. This report states the methods as implemented and the evidence that
they behave as claimed.

## Contents

1. [The problem](#1-the-problem)
2. [Methods](#2-methods)
3. [Validation studies](#3-validation-studies)
4. [Limitations and discussion](#4-limitations-and-discussion)
5. [Conclusion](#5-conclusion) and [references](#references)

## 1. The problem

A systematic strategy is usually chosen by backtesting many variants — lookback windows,
thresholds, universes, model hyper-parameters — on one historical sample and keeping the
best. Three distinct mechanisms then make the chosen backtest look better than the
strategy will be.

**Selection bias.** The maximum of N noisy estimates is biased upwards. If N
configurations with no edge each have an estimated Sharpe ratio $\widehat{SR}_n$ with
standard deviation $\sigma$, the expected value of the best one is not 0 but grows like
$\sigma\sqrt{2 \ln N}$; the exact expected maximum is about $2.5\,\sigma$ for $N = 100$
(the asymptotic $\sqrt{2 \ln N}$ gives $3.0\,\sigma$). A significance test applied to the
winner as if it were the only strategy tried (the "naive" PSR or t-test) ignores this and declares noise
significant. Two families of corrections exist: deflating the winner's Sharpe ratio by the
expected maximum under the null (Bailey & López de Prado 2014), and adjusting its p-value
for the number of tests (Harvey & Liu 2015).

**Overfitting to the sample.** Even without a formal test, the in-sample ranking of
configurations may carry no information about their out-of-sample ranking. The
Probability of Backtest Overfitting (Bailey et al. 2017) estimates how often the
in-sample winner ranks below the median out of sample, using only the sample at hand.

**Leakage in validation.** Financial labels often overlap in time: a label defined by the
return over the next 20 bars shares 19 bars with its neighbour. Shuffled K-fold
cross-validation then trains on the neighbours of every test observation and reports
skill where there is none. Purging overlapping training labels and embargoing the
observations that follow each test fold removes the leak (López de Prado 2018, ch. 7).

Each of these corrections rests on assumptions — IID returns, independent trials,
exchangeable configurations — that real backtests violate. The purpose of quantskeptic is
to implement them as published, document every convention (per-period vs annual units,
$T$ vs $T-1$, non-excess kurtosis), and measure by simulation how they behave when the
assumptions bend.

## 2. Methods

Notation: $r_1, \dots, r_T$ are per-period **excess** returns; $\widehat{SR}$ is the
per-period Sharpe ratio; $\hat\gamma_3$ the sample skewness and $\hat\gamma_4$ the sample
**non-excess** (Pearson) kurtosis, equal to 3 for a Gaussian; $\Phi$ is the standard
normal CDF and $z_\alpha = \Phi^{-1}(1-\alpha)$. All statistics are per period unless a
name says otherwise; annualization is always explicit. The full specification, with every
edge case, is `docs/METHODS.md`; section numbers below refer to it.

### 2.1 Sharpe ratio inference

**Sharpe ratio and annualization** (§1). $\widehat{SR} = \bar r / s$ with the sample
standard deviation $s$ (`ddof = 1`). Under IID returns,
$SR_{\text{ann}} = \widehat{SR}\sqrt{q}$ with $q$ periods per year. A series whose
volatility is zero up to rounding raises an error instead of returning a huge ratio.

**Serial correlation** (§2, Lo 2002). With lag-$k$ autocorrelations $\rho_k$, the
$q$-period Sharpe ratio is $\widehat{SR}\,\eta(q)$ with

$$\eta(q) = \frac{q}{\sqrt{q + 2\sum_{k=1}^{q-1}(q-k)\rho_k}},$$

which reduces to $\sqrt q$ when every $\rho_k = 0$. Positive autocorrelation lowers the
annualized Sharpe ratio relative to the IID rule.

**Standard error** (§3; Mertens 2002, Opdyke 2007). For IID non-normal returns,

$$\sigma(\widehat{SR}) = \sqrt{\frac{1 - \hat\gamma_3\widehat{SR} + \frac{\hat\gamma_4 - 1}{4}\widehat{SR}^2}{T-1}},$$

i.e. $\sqrt{(1 + \widehat{SR}^2/2)/(T-1)}$ for Gaussian returns. Negative skewness and fat
tails widen the interval around a positive Sharpe ratio.

**HAC standard error** (§3; Lo 2002, "non-IID returns"). Writing
$\widehat{SR} = f(\hat\mu, \hat\gamma) = \hat\mu/\sqrt{\hat\gamma - \hat\mu^2}$ with
$\hat\gamma$ the mean of $r_t^2$, the delta method gives

$$\sigma_{\text{HAC}}(\widehat{SR})^2 = \frac{\nabla f^\top \hat\Psi\, \nabla f}{T}, \qquad \nabla f = \left(\frac{\gamma}{\sigma^3}, -\frac{\mu}{2\sigma^3}\right),$$

where $\hat\Psi$ is the long-run covariance matrix of $(r_t - \hat\mu,\ r_t^2 - \hat\gamma)$,
estimated with a prewhitened quadratic-spectral kernel and Andrews' automatic bandwidth
(Andrews 1991; Andrews & Monahan 1992), the estimator of the Ledoit & Wolf (2008) test of
equal Sharpe ratios. It tends to the IID formula for IID returns and, for a Gaussian AR(1)
with coefficient $\phi$, to $T\,\mathrm{Var}(\widehat{SR}) \to (1+\phi)/(1-\phi) +
SR^2 (1+\phi^2)/(2(1-\phi^2))$. The PSR, the MinTRL and the DSR accept
`method="hac"`, which replaces the IID standard error by this one; the IID formula
(`method="mertens"`) stays the default.

**Probabilistic Sharpe Ratio** (§4; Bailey & López de Prado 2012). The probability that
the true Sharpe ratio exceeds a benchmark $SR^*$:

$$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{T-1}}{\sqrt{1 - \hat\gamma_3\widehat{SR} + \frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right).$$

At $\widehat{SR} = 0$ the denominator is 1 whatever the skewness and kurtosis: higher
moments matter for strategies that make money, not for the null of no skill.

**Minimum Track Record Length** (§5, same reference). The number of observations needed
for $PSR(SR^*) \ge 1 - \alpha$:

$$MinTRL = 1 + \left(1 - \hat\gamma_3\widehat{SR} + \tfrac{\hat\gamma_4-1}{4}\widehat{SR}^2\right)\left(\frac{z_\alpha}{\widehat{SR} - SR^*}\right)^2,$$

defined for $\widehat{SR} > SR^*$ (otherwise no track record suffices and the function
returns $+\infty$). With `method="hac"` the long-run variance
$\hat V = T\sigma_{\text{HAC}}(\widehat{SR})^2$ is a property of the return process, not of
the sample length, so $MinTRL_{\text{HAC}} = \max\!\big(1, \hat V\,(z_\alpha/(\widehat{SR} -
SR^*))^2\big)$. By construction $PSR_{\text{HAC}} \ge 1 - \alpha$ on the sample if and only
if $MinTRL_{\text{HAC}} \le T$; for an AR(1) near $SR = 0$ the HAC length is
$(1+\rho)/(1-\rho)$ times the IID one (×1.5 at $\rho = 0.2$). This extension is ours: the
paper treats IID returns only.

**Bootstrap intervals** (§15; Politis & Romano 1994). The stationary bootstrap resamples
blocks of geometric length with mean $L$ and wraps around the end of the sample, so every
resampled series is stationary; the percentile interval takes the quantiles of the
resampled Sharpe ratios. The default $L = T^{1/3}$ is the optimal order for variance
estimation (Hall, Horowitz & Jing 1995); `optimal_block_length` estimates $L$ from the data
with the flat-top spectral rule of Politis & White (2004), with the correction of Patton,
Politis & White (2009).

### 2.2 Selection bias: the Deflated Sharpe Ratio

**Expected maximum Sharpe ratio** (§6; Bailey & López de Prado 2014). For $N$ independent
trials with no skill whose Sharpe ratios have variance $V$,

$$SR_0 = \sqrt{V}\left((1-\gamma)\,\Phi^{-1}\!\left(1 - \tfrac1N\right) + \gamma\,\Phi^{-1}\!\left(1 - \tfrac{1}{Ne}\right)\right),$$

with $\gamma \approx 0.5772$ the Euler–Mascheroni constant. The approximation is within
2.3 % of the exact expectation for $N \ge 10$ (+2.3 % at $N = 10$, +0.4 % at $N = 1000$);
$N = 1$ gives $SR_0 = 0$.

**Deflated Sharpe Ratio** (§7, same reference). The PSR of the selected strategy against
$SR_0$ instead of 0:

$$DSR = \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}{\sqrt{1 - \hat\gamma_3\widehat{SR} + \frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right),$$

with $\widehat{SR}, \hat\gamma_3, \hat\gamma_4, T$ of the selected strategy. The convenience
function takes the $(T, N)$ matrix of trial returns, selects the best column and estimates
$V$ by the sample variance of the column Sharpe ratios. Two properties of this
construction matter in practice: treating correlated trials as independent overstates
the effective $N$, and because $SR_0$ is the *expected* maximum, the DSR of a no-skill
winner is centred near 0.5 rather than uniform — the test is conservative (section 3.2).

**Effective number of trials** (§17). `effective_number_of_trials` estimates the number of
independent trials from the eigenvalues $\lambda_i$ of the correlation matrix of the $M$
trial return series: Galwey (2009), $(\sum_i \sqrt{\lambda_i})^2/\sum_i \lambda_i$ (the
default); Li & Ji (2005), $\sum_i \mathbf 1\{\lambda_i \ge 1\} + (\lambda_i -
\lfloor\lambda_i\rfloor)$; Nyholt (2004), $1 + (M-1)(1 - \mathrm{Var}(\lambda)/M)$; or, as
López de Prado & Lewis (2019) propose, the number of clusters found by the ONC algorithm
(k-means on correlation distances, the number of clusters chosen by silhouette scores).
Section 3.6 shows that which count is appropriate depends on how $V$ is measured.

### 2.3 Multiple testing and the Sharpe haircut

**Adjusted p-values** (§9). For $m$ sorted p-values $p_{(1)} \le \dots \le p_{(m)}$:
Bonferroni $\min(1, m\,p_i)$; Šidák (1967) $1 - (1 - p_i)^m$, exact for independent
tests; Holm $\max_{j \le i}\min(1, (m-j+1)\,p_{(j)})$;
Benjamini–Hochberg $\min_{j \ge i}\min(1, m\,p_{(j)}/j)$; Benjamini–Hochberg–Yekutieli
(BHY), BH with $m$ replaced by $m\,c(m)$, $c(m) = \sum_{i=1}^m 1/i$.

**Haircut Sharpe ratio** (§9; Harvey & Liu 2015). An annualized Sharpe ratio observed
over $Y$ years gives $t = SR_{\text{ann}}\sqrt{Y}$ and a two-sided p-value
$p = 2(1 - \Phi(|t|))$. The p-value is adjusted for $m$ tests, converted back to
$t_{\text{adj}} = \Phi^{-1}(1 - p_{\text{adj}}/2)$ and to
$SR_{\text{adj}} = t_{\text{adj}}/\sqrt{Y}$; the haircut is $1 - SR_{\text{adj}}/SR$.
When the other $m - 1$ p-values are unknown, the implementation uses the largest
possible adjusted p-value (all other p-values equal to 1), a conservative bound; the
paper instead simulates the other tests from the Harvey, Liu & Zhu (2016) model, which
is not implemented. Šidák's adjustment needs no other p-value; with it the haircut
reproduces the worked example of Harvey & Liu (2015): an annualized Sharpe ratio of 0.75
over 20 years among 200 tests is cut to 0.32.

### 2.4 Data-snooping tests

The corrections above treat the tests as independent or use only their marginal
p-values. The bootstrap tests below (§18) resample whole rows of the $(T, N)$ matrix of
return differentials $d_{t,k} = r_{t,k} - b_t$ against a benchmark $b$ with the stationary
bootstrap, so they inherit the correlation between strategies and the serial dependence of
each one.

**Reality Check** (White 2000). The null is that no strategy beats the benchmark,
$\max_k E[d_k] \le 0$. The statistic $\max_k \sqrt T \bar d_k$ is compared with the
bootstrap distribution of $\max_k \sqrt T(\bar d^*_k - \bar d_k)$.

**Superior Predictive Ability** (Hansen 2005). The same null with studentized
differentials $t_k = \sqrt T \bar d_k/\hat\omega_k$, where $\hat\omega_k^2$ is the exact
bootstrap variance of $\sqrt T \bar d^*_k$, and with clearly poor strategies recentred so
that they do not inflate the p-value; the consistent p-value $p_c$ is reported, with the
lower and upper bounds $p_l \le p_c \le p_u$. Hansen divides the bootstrap statistics by
the same $\hat\omega_k$; by default we recompute it on each resample, as Romano & Wolf
(2005) do for StepM, because the original version rejects too often on short samples
(section 3.5).

**StepM** (Romano & Wolf 2005). Which strategies beat the benchmark, at a familywise error
rate $\alpha$: the $(1-\alpha)$ bootstrap quantile of the maximum statistic over the
strategies not yet rejected is recomputed after each round of rejections, a bootstrap
analogue of Holm's procedure that accounts for the dependence. The step-down adjusted
p-values of Romano & Wolf (2016) give the same decisions at every level.

### 2.5 Backtest overfitting: CSCV and PBO

**Combinatorially symmetric cross-validation** (§8; Bailey et al. 2017). The $(T, N)$
matrix of returns of $N$ configurations is cut into $S$ (even) contiguous blocks of equal
size. For each of the $\binom{S}{S/2}$ ways of choosing half of the blocks as the
in-sample (IS) set, the complement is the out-of-sample (OOS) set; the configuration
$n^*$ with the best IS performance (Sharpe ratio by default) is located in the OOS
ranking, $\bar\omega = \text{rank}_{\text{OOS}}(n^*)/(N+1)$, and its logit is
$\lambda = \ln(\bar\omega/(1-\bar\omega))$.

**Probability of Backtest Overfitting**: the share of splits with $\lambda \le 0$, i.e.
where the IS winner ranks at or below the OOS median. For exchangeable no-skill
configurations it equals $\lfloor (N+1)/2 \rfloor / N$ in expectation (½ for even $N$);
with a real edge it tends to 0. The same splits give the probability of an OOS loss of
the IS winner and the **performance degradation** regression of OOS on IS performance
of $n^*$ across splits. Its slope is a diagnostic, not a test: the IS and OOS halves of one
sample are mechanically anti-correlated, so the slope is negative even with a genuine edge
($\beta = -1$ exactly for the mean metric when the same configuration wins every split).
The built-in metrics are computed from per-block statistics (parallel variance
decomposition, Chan, Golub & LeVeque 1983), so each of the 12 870 splits of $S = 16$
combines $S$ block statistics per configuration instead of re-reading the $T$ rows.

### 2.6 Leakage-free cross-validation

Each observation $i$ has a label span $[t_{0,i}, t_{1,i}]$, where $t_1$ is when the label
becomes known.

**Purged K-fold with embargo** (§10; López de Prado 2018, ch. 7). Folds are contiguous.
For a test fold spanning $[T_0, T_1]$, every training observation whose span overlaps it
($t_{0,i} \le T_1$ and $t_{1,i} \ge T_0$) is **purged**, and the $h = \lceil \text{embargo}
\cdot T \rceil$ observations that start right after $T_1$ are **embargoed**.

**Combinatorial Purged CV** (§11; ch. 12). $T$ observations are cut into $N$ contiguous
groups; each of the $\binom{N}{k}$ splits tests $k$ groups and purges/embargoes around each
test group. Every group is tested $\binom{N-1}{k-1}$ times, so the OOS predictions can be
stitched into $\varphi = \binom{N-1}{k-1}$ full-length backtest paths, a distribution of
backtests instead of one.

**Walk-forward** (§12). Expanding or rolling training windows followed by a test window,
with an optional gap, and purging of training labels that overlap the test window. With
an expanding window and no labels it reproduces scikit-learn's `TimeSeriesSplit`.

All splitters follow scikit-learn's splitter protocol and work with `cross_val_score`.

### 2.7 Backtest convention and synthetic nulls

The experiments need a precise, look-ahead-free backtest (§13; López de Prado 2018, ch.
11). Target weights $w_{t,k}$ are decided at the end of period $t$ and earn the returns of
period $t+1$:

$$g_t = \sum_k w_{t-1,k}\, r_{t,k}, \qquad \tau_t = \sum_k |w_{t,k} - w_{t-1,k}|, \qquad n_t = g_t - c \cdot 10^{-4}\, \tau_t,$$

with $w_{-1} = 0$, $c$ the cost in basis points of traded notional, gross return $g$,
turnover $\tau$ and net return $n$. The search space used throughout is a set of long/short
moving-average crossover rules, $w_t = \operatorname{sign}(MA_{\text{fast}}(P)_t -
MA_{\text{slow}}(P)_t)$ on the compounded price $P$, with window pairs drawn at random
without replacement. On an IID zero-mean market every such rule has a true Sharpe ratio of
0, which makes it the natural null for the experiments of section 3.

Two generators provide no-skill data closer to real returns (§19). `garch_returns` draws a
Gaussian GARCH(1,1) (Bollerslev 1986), $\sigma_t^2 = \omega + \alpha e_{t-1}^2 + \beta
\sigma_{t-1}^2$, with $\omega$ set so that the unconditional volatility is the target; its
returns are serially uncorrelated but their squares are not, and their kurtosis is
$3(1-s^2)/(1-s^2-2\alpha^2)$ with $s = \alpha + \beta$. `correlated_strategies` draws $N$
Gaussian strategies with a common pairwise correlation $c$ and no edge.

## 3. Validation studies

Every function has unit tests against closed forms or published values (for example the
DSR example of Bailey & López de Prado 2014, $DSR \approx 0.9004$). This section reports
six larger studies whose purpose is different: to show what the tools do on a realistic
search, how far their nominal behaviour survives non-Gaussian, autocorrelated and
heteroskedastic data, and how the competing answers to the same question compare. Each study is a script in `experiments/` with a fixed seed; the tables below are
copied from its generated report in `experiments/results/`.

### 3.1 Mining noise

**Setup** (`experiments/mining_noise.py`). 50 independent markets of IID Gaussian
returns with zero mean and 1 % daily volatility. On each, 1 000 moving-average crossover
rules with random windows between 2 and 100 days are backtested (no costs); after a
99-day warm-up, 1 000 days are in sample and the next 500 out of sample. For
$N \in \{1, 10, 100, 1000\}$ the best IS rule among the first $N$ is selected (nested
search spaces). Every rule has a true Sharpe ratio of 0.

| N | best IS Sharpe (ann.) | $SR_0$ (ann.) | OOS Sharpe (ann.) | naive PSR > 0.95 | DSR > 0.95 | mean PBO |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | −0.05 | 0.00 | −0.04 | 4 % | 4 % | — |
| 10 | 0.53 | 0.55 | 0.00 | 20 % | 0 % | 0.48 |
| 100 | 0.78 | 0.87 | 0.02 | 46 % | 0 % | 0.53 |
| 1000 | 0.99 | 1.12 | −0.09 | 66 % | 0 % | 0.52 |

![Best in-sample and out-of-sample Sharpe ratio against the number of rules searched](../../experiments/results/mining_noise_sharpe.png)

**Findings.** The best in-sample Sharpe ratio grows with the size of the search, from 0
to about 1.0 per year for 1 000 rules, while the same rule earns nothing out of sample.
A PSR against 0 — the test a researcher would run on "the" strategy — declares the
winner significant in 66 % of the markets at $N = 1000$; for $N = 1$, where there is no
search, it is correctly calibrated (4 % at the 5 % level). The DSR declares no winner
significant for any $N \ge 10$. $SR_0$ assumes independent trials, while the crossover
rules on one market are strongly correlated; it still lands close to, and slightly above,
the realized best Sharpe ratio (0.87 vs 0.78 at $N = 100$, 1.12 vs 0.99 at $N = 1000$):
the smaller cross-sectional variance $V$ of correlated trials partly offsets the
overstated $N$, and the remainder makes the DSR conservative. The PBO of the search is about 0.5, as expected when the IS ranking
carries no information about the OOS ranking.

![Naive PSR, DSR and PBO against the number of rules searched](../../experiments/results/mining_noise_diagnostics.png)

### 3.2 Calibration of the PSR and the DSR

**Setup** (`experiments/dsr_calibration.py`). Strategies with a true Sharpe ratio of 0
under five return models with 1 % volatility: Gaussian; standardized Student-t with 5
degrees of freedom (excess kurtosis 6); a two-Gaussian jump mixture with skewness −1; a
Gaussian AR(1) with $\rho = 0.2$; and a Gaussian GARCH(1,1) with $\alpha = 0.08$,
$\beta = 0.90$. For $T \in \{250, 1000\}$ we record how often $PSR(0) > 0.95$ for one
strategy (4 000 replications) and $DSR > 0.95$ for the best of $N \in \{10, 100\}$
strategies (1 000 replications), each with the IID (`mertens`) and the HAC standard error
computed on the same samples. Intervals are 95 % Wilson score intervals.

The PSR has a closed-form prediction. At $SR = 0$ its denominator is 1, so under IID
returns its size is $\alpha$ whatever the distribution; the same holds for GARCH returns,
which are serially uncorrelated, and for the HAC version under every model. Under an AR(1)
the variance of $\widehat{SR}$ is $(1+\rho)/(1-\rho)$ times the IID one, so the false
positive rate of the IID version becomes $1 - \Phi(z_\alpha\sqrt{(1-\rho)/(1+\rho)})
\approx 9.0\,\%$ for $\rho = 0.2$.

| returns | T | PSR > 0.95, IID | PSR > 0.95, HAC | theory (IID / HAC) | DSR > 0.95, N = 10 (IID / HAC) | DSR > 0.95, N = 100 (IID / HAC) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 250 | 4.3 % [3.7, 5.0] | 4.7 % [4.1, 5.4] | 5.0 / 5.0 % | 0.1 / 0.1 % | 0.1 / 0.1 % |
| Gaussian | 1000 | 4.1 % [3.5, 4.8] | 4.0 % [3.5, 4.7] | 5.0 / 5.0 % | 0.0 / 0.0 % | 0.1 / 0.1 % |
| Student-t, df = 5 | 250 | 5.3 % [4.6, 6.0] | 5.5 % [4.8, 6.2] | 5.0 / 5.0 % | 0.0 / 0.0 % | 0.0 / 0.1 % |
| Student-t, df = 5 | 1000 | 5.0 % [4.4, 5.7] | 5.0 % [4.3, 5.7] | 5.0 / 5.0 % | 0.2 / 0.3 % | 0.1 / 0.1 % |
| Skewed, skewness −1 | 250 | 5.0 % [4.3, 5.7] | 5.0 % [4.4, 5.7] | 5.0 / 5.0 % | 0.4 / 0.3 % | 0.1 / 0.0 % |
| Skewed, skewness −1 | 1000 | 4.7 % [4.1, 5.4] | 4.8 % [4.2, 5.5] | 5.0 / 5.0 % | 0.0 / 0.0 % | 0.1 / 0.1 % |
| AR(1), ρ = 0.2 | 250 | 8.0 % [7.2, 8.9] | 4.7 % [4.1, 5.4] | 9.0 / 5.0 % | 0.2 / 0.1 % | 0.3 / 0.1 % |
| AR(1), ρ = 0.2 | 1000 | 10.1 % [9.2, 11.0] | 5.7 % [5.0, 6.4] | 9.0 / 5.0 % | 0.3 / 0.0 % | 0.3 / 0.0 % |
| GARCH(1,1) | 250 | 4.5 % [3.9, 5.2] | 4.7 % [4.1, 5.4] | 5.0 / 5.0 % | 0.2 / 0.2 % | 0.0 / 0.0 % |
| GARCH(1,1) | 1000 | 4.2 % [3.6, 4.8] | 4.4 % [3.8, 5.1] | 5.0 / 5.0 % | 0.1 / 0.1 % | 0.0 / 0.0 % |

**Findings.** Under IID returns the PSR has its nominal size, including with fat tails
and negative skewness, as the theory predicts, and the HAC version costs nothing there.
The two Gaussian cells of the IID version sit slightly below 5 %; a separate development
check with 2 × 20 000 replications (not one of the scripts in `experiments/`) gave 5.0 %
and 5.4 %, so we read them as sampling noise (with cell-wise 95 % intervals over 20 PSR
cells, a few misses are not unusual). Under positive autocorrelation the IID PSR is
anti-conservative — 8–10 % instead of 5 %, in line with the 9.0 % prediction — because it
uses the IID variance of the Sharpe ratio; the HAC PSR is back at 4.7 % and 5.7 %.
Volatility clustering alone does not distort the size: under the GARCH null both versions
reject 4.2–4.7 % of the time. The DSR exceeds 0.95 in at most 0.4 % of the no-skill
searches under every model and with either standard error: its median is close to 0.5
(0.47–0.53), so as a test at the 5 % level it is very conservative. This is a property of
the construction — the benchmark $SR_0$ is the *expected* maximum, and the best of $N$
null Sharpe ratios is concentrated around it — not of the implementation.

### 3.3 Leakage in cross-validation

**Setup** (`experiments/cv_leakage.py`). 100 replications of $T = 2\,000$ observations
with three AR(1) features ($\rho = 0.99$) and labels equal to the sign of the sum of the
next $H$ returns of an *independent* white noise, so the true accuracy of any model is
exactly 0.50. A 1-nearest-neighbour classifier, which exploits temporal neighbours most
directly, is scored by six CV schemes on the same data sets.

| CV scheme | H = 1 | H = 5 | H = 20 |
|---|---:|---:|---:|
| KFold(5), shuffled | 0.500 | 0.632 | 0.727 |
| KFold(5), contiguous | 0.501 | 0.501 | 0.502 |
| PurgedKFold(5), embargo 1 % | 0.501 | 0.500 | 0.499 |
| CombinatorialPurgedCV(6, 2), embargo 1 % | 0.502 | 0.499 | 0.502 |
| WalkForwardSplit(5), not purged | 0.501 | 0.497 | 0.502 |
| WalkForwardSplit(5), purged | 0.502 | 0.498 | 0.497 |

Mean CV accuracy; standard errors 0.001–0.003.

**Findings.** Without overlapping labels ($H = 1$) every scheme is unbiased: persistent
features alone do not leak. With overlap, shuffled K-fold overstates the accuracy of a
model with no skill by 0.13 ($H = 5$) and 0.23 ($H = 20$), enough to make noise look like
a strong signal. Purged K-fold, CPCV and purged walk-forward are unbiased. Contiguous
K-fold and unpurged walk-forward leak only across the few fold boundaries; at this fold
size (400 observations) the effect is within the standard error. The leak grows with $H$
relative to the fold size, and purging removes it by construction rather than by relying
on it being small.

### 3.4 Coverage of Sharpe ratio intervals

**Setup** (`experiments/sharpe_interval_coverage.py`). True per-period Sharpe ratio 0.1,
1 % volatility, $T \in \{120, 500\}$, 1 500 replications per cell. Four two-sided 95 %
intervals are computed on the same samples: $\widehat{SR} \pm z\,\sigma$ with the IID and
with the HAC standard error, and stationary-bootstrap percentile intervals (1 000
resamples) with the default block length $T^{1/3}$ and with the Politis–White block
length. With $V$ the true limit of $T\,\mathrm{Var}(\widehat{SR})$ and $V_{\text{iid}}$ the
IID term, the IID interval should cover $2\Phi(z\sqrt{V_{\text{iid}}/V}) - 1$ in large
samples: 89.1 % for an AR(1) with $\rho = 0.2$ and 74.3 % for $\rho = 0.5$. The relative
width is the mean width divided by $2z\sqrt{V/T}$.

| returns | T | IID | HAC | bootstrap, $T^{1/3}$ | bootstrap, Politis–White |
|---|---:|---:|---:|---:|---:|
| Gaussian | 120 | 95.5 % | 95.3 % | 93.4 % | 94.1 % |
| Gaussian | 500 | 94.7 % | 94.7 % | 93.6 % | 94.2 % |
| Student-t, df = 5 | 120 | 94.6 % | 93.3 % | 92.5 % | 94.2 % |
| Student-t, df = 5 | 500 | 93.0 % | 93.5 % | 92.7 % | 93.0 % |
| Skewed, skewness −1 | 120 | 95.7 % | 95.5 % | 93.9 % | 95.1 % |
| Skewed, skewness −1 | 500 | 95.9 % | 95.9 % | 95.5 % | 95.8 % |
| AR(1), ρ = 0.2 | 120 | 88.3 % | 94.5 % | 91.0 % | 90.5 % |
| AR(1), ρ = 0.2 | 500 | 90.5 % | 95.7 % | 94.8 % | 93.8 % |
| AR(1), ρ = 0.5 | 120 | 73.8 % | 93.4 % | 87.9 % | 86.7 % |
| AR(1), ρ = 0.5 | 500 | 74.3 % | 95.0 % | 92.2 % | 92.3 % |

Coverage of nominal 95 % intervals; Wilson half-widths about 1.1–2.2 points.

**Findings.** Under IID returns, Gaussian or not, all four intervals are within 2.5 points
of 95 %, and the HAC interval has the width of the IID one (relative width
0.99–1.01). Under autocorrelation the IID interval is too narrow by the factor
$\sqrt{V_{\text{iid}}/V}$ (relative width 0.82 at $\rho = 0.2$, 0.58 at $\rho = 0.5$) and its
coverage stays at the predicted 88–91 % and 74 % whatever the sample length: more data
does not help. The HAC interval has the right width on average (0.99–1.01) and covers
93.4–95.7 %. The bootstrap intervals converge from below — blocks cut the dependence at
their ends — and cover 87–92 % at $\rho = 0.5$; the data-driven block length helps on IID
data, where it is close to 1, but does not clearly beat the default under
autocorrelation.

### 3.5 Size and power of data-snooping procedures

**Setup** (`experiments/snooping_power.py`). $N = 20$ equicorrelated Gaussian strategies,
$T = 500$, correlation $c \in \{0, 0.5, 0.9\}$; $k \in \{0, 1, 5\}$ of them have a
per-period Sharpe ratio of 0.12 (t-statistic 2.68 on average), the others 0. At
$\alpha = 0.05$, individual one-sided p-values are adjusted by Bonferroni, Holm, Šidák and
BHY; the Reality Check and the SPA claim the best strategy when significant; StepM claims
its rejections; the DSR claims the best strategy when $DSR > 0.95$. 1 000 replications per
cell, all methods on the same samples; the familywise error rate (FWER) is the share of
samples in which a strategy without edge is claimed.

| correlation | Bonferroni | Holm | Šidák | BHY | Reality Check | SPA | StepM | DSR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.8 % | 5.8 % | 5.8 % | 1.9 % | 6.2 % | 6.6 % | 6.6 % | 0.0 % |
| 0.5 | 3.4 % | 3.4 % | 3.4 % | 1.5 % | 6.6 % | 5.5 % | 5.5 % | 2.1 % |
| 0.9 | 0.8 % | 0.8 % | 0.8 % | 0.6 % | 4.7 % | 4.2 % | 4.2 % | 3.4 % |

Size (FWER with no true edge); Wilson half-widths 0.4–1.8 points.

| correlation, true edges | Bonferroni | Holm | BHY | Reality Check | SPA | StepM | DSR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0, one | 46.2 % | 46.2 % | 31.4 % | 46.4 % | 45.1 % | 45.4 % | 8.3 % |
| 0.9, one | 45.8 % | 45.8 % | 31.9 % | 70.1 % | 66.9 % | 66.8 % | 40.1 % |
| 0, five (share found) | 45.1 % | 46.5 % | 40.4 % | 19.1 % | 18.7 % | 44.3 % | 1.7 % |
| 0.9, five (share found) | 45.9 % | 47.4 % | 43.2 % | 16.4 % | 16.3 % | 69.6 % | 3.6 % |

Power: share of samples in which the true edge is claimed (one edge), or mean share of the
five true edges claimed (five edges).

**Findings.** Corrections of individual p-values hold their level for independent
strategies and become conservative as the correlation grows (FWER 5.8 % → 0.8 %), because
correlated strategies are not independent chances; their power to find one true edge
stays at 46 %. The bootstrap tests use the joint distribution: the Reality Check keeps a
size of 4.7–6.6 % at every correlation and its power to find one edge rises to 70 % at
$c = 0.9$. The studentized tests (SPA, StepM) have the same size (4.2–6.6 %) and nearly the
same power. The Reality Check and the SPA only tell whether *something* beats the
benchmark: with five edges they claim one (16–19 % of the edges), while StepM finds 44–70 %
of them at a FWER of 4–8 %. The DSR rarely claims a strategy without edge (3.4 % at most)
but has little power here: it claims a true edge in 8 % of the samples with one
independent edge of $t \approx 2.7$, and in no more (8.4 %) with five, because true edges widen the spread of the Sharpe ratios across trials
and so raise its benchmark $SR_0$.

**Short and autocorrelated samples.** Size of the tests of the best strategy for $N = 20$
independent AR(1) strategies without edge, with $\hat\omega_k$ recomputed on each resample
(SPA) or fixed at its value in the original sample (Hansen's version):

| $T$ | $\rho$ | Reality Check | SPA | SPA, fixed $\hat\omega_k$ |
|---:|---:|---:|---:|---:|
| 100 | 0 | 6.1 % | 5.8 % | 13.0 % |
| 250 | 0 | 5.0 % | 6.0 % | 9.6 % |
| 500 | 0 | 5.0 % | 5.5 % | 7.3 % |
| 100 | 0.2 | 8.6 % | 7.2 % | 18.3 % |
| 250 | 0.2 | 7.2 % | 6.1 % | 11.4 % |
| 500 | 0.2 | 6.1 % | 5.8 % | 8.6 % |

With fixed standard deviations the bootstrap ignores that they are estimated, and that a
stationary bootstrap underestimates them under positive autocorrelation. Recomputing them
reproduces both errors in the bootstrap world and restores the size.

### 3.6 Effective number of trials

**Setup** (`experiments/effective_trials.py`). $M \in \{10, 30\}$ no-skill Gaussian trials,
$T = 500$, independent, equicorrelated ($c = 0.5$ or $0.9$) or in five independent
clusters with within-cluster correlation 0.8; 300 replications per cell. The best trial is
deflated with $V$ the variance of the $M$ Sharpe ratios and $N = M$ or $N$ = the rounded-up
estimate of each rule of section 2.2. $SR_0$ should match the Monte Carlo mean of the best
Sharpe ratio.

| trials | M | best SR | $SR_0$, N = M | Galwey | Li & Ji | Nyholt | ONC |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent | 30 | 0.0908 | 0.0917 | 0.0917 | 0.0917 | 0.0917 | 0.0578 |
| equicorrelated, c = 0.5 | 30 | 0.0632 | 0.0652 | 0.0599 | 0.0570 | 0.0619 | 0.0192 |
| equicorrelated, c = 0.9 | 30 | 0.0256 | 0.0294 | 0.0199 | 0.0164 | 0.0197 | 0.0088 |
| 5 clusters, c = 0.8 | 30 | 0.0761 | 0.0839 | 0.0740 | 0.0688 | 0.0821 | 0.0482 |

Mean $SR_0$ (per period) for each count $N$, against the mean best Sharpe ratio.

**Findings.** With $V$ measured across the same trials, $N = M$ already gives the right
benchmark for independent and equicorrelated trials: a common component moves every
Sharpe ratio together, so it is absent from $V$, and the spread around it comes from $M$
independent idiosyncratic parts. The eigenvalue rules then count the correlation a second
time, lower $SR_0$ and raise the false positive rate of the DSR to 2–7 % (Li & Ji and
Nyholt reach 7.3 % at $c = 0.9$, $M = 10$). With distinct clusters the raw count is too high
($SR_0$ 0.0839 against 0.0761) and Galwey is the closest rule (17.0 trials, $SR_0$ 0.0740).
ONC finds clusters in pure noise (3.0 and 8.0 on average for 10 and 30 independent trials)
and with independent or equicorrelated trials its false positive rate is 7–23 %. López de Prado & Lewis (2019) pair the ONC count
with a variance measured across cluster-level strategies, a pairing not studied here.

### 3.7 Real data: trend rules on the US market

**Setup** (`experiments/market_timing.py`). Monthly excess returns of the US stock market
(Kenneth French's data library). 48 rules go long after a positive cumulative return over 1
to 24 months and otherwise stay out or go short, with 10 basis points of cost. The
rule with the best Sharpe ratio before 1990 is audited in sample (738 months), then observed
from 1990 to November 2018 (347 months). The protocol was fixed before any rule was evaluated.

| | Selected rule | Market | p-value, equal Sharpe ratios |
|---|---:|---:|---:|
| Sharpe ratio before 1990 | 0.51 | 0.38 | 0.23 |
| Sharpe ratio from 1990 | 0.73 | 0.53 | 0.32 |

**Findings.** The conclusion depends on the question. Against 0, the selected rule (10
months, long or out) looks excellent: PSR 1.000, StepM adjusted p-value 0.010. But holding
the market also beats 0. Against the market, StepM rejects nothing: no rule had a higher
mean return. The rule's higher Sharpe ratio comes from a lower volatility and the
difference is not significant, in or out of sample. The DSR (0.898) stays below 0.95 and the
PBO is low (0.15). The evidence is compatible with a modest reduction of risk, and with
none.

## 4. Limitations and discussion

**Independent trials and the effective N.** The DSR and the multiple-testing corrections
take the number of trials $N$ as given and treat the trials as independent. Real searches
produce strongly correlated variants (section 3.1), so $N$ overstates the effective number
of trials and the corrections are conservative; conversely, a researcher who reports fewer
trials than were actually run makes them anti-conservative, and no statistic can detect
it. Estimating an effective $N$ from the correlation matrix of the trials
(`effective_number_of_trials`) is not a free improvement: when $V$ is the variance of the
Sharpe ratios across the same trials, the raw count $M$ already gives the right benchmark
for equicorrelated trials and the eigenvalue rules make the DSR less conservative (false
positive rates up to 7.3 %); they help only when the trials form distinct groups, where
Galwey's rule was the closest (section 3.6). ONC finds clusters in independent noise and
should not be paired with that $V$. For the corrections of individual p-values the effect
of correlation goes the other way: they stay valid but lose size (FWER 0.8 % at
correlation 0.9, section 3.5); the bootstrap tests keep their level and gain power.

**The DSR is a probability, not a p-value.** Its benchmark is the expected maximum of the
null Sharpe ratios, so under the null it is centred near 0.5 and exceeds 0.95 far less
often than 5 % of the time (section 3.2). It answers "is the winner better than the
typical luckiest no-skill strategy?", which is the paper's intent; used as a 5 % test it
has low power against small true edges: 8 % against one independent edge with a
t-statistic of 2.7 among 20 strategies, where Holm or the Reality Check find it in 46 % of
the samples (section 3.5). True edges also widen the spread of the Sharpe ratios across
trials and so raise its own benchmark.

**Serial correlation.** By default, the PSR, the MinTRL and the DSR use the IID variance of
the Sharpe ratio. Positive autocorrelation, common in returns of slow strategies or of
smoothed (illiquid, marked-to-model) assets, inflates their false positive rate (8–10 %
instead of 5 % for $\rho = 0.2$, section 3.2) and makes the IID interval cover 74 % instead
of 95 % for $\rho = 0.5$ (section 3.4). With `method="hac"` they use an
autocorrelation-robust standard error instead, which brings the size of the PSR back to
4.7–5.7 % and the coverage of the interval to 93–96 % at no visible cost on IID data. It is
not the default, to keep the published formulas as the reference, and it is slightly
liberal on samples of a few dozen observations (METHODS §4: 7.4 % instead of 5 % at
$T = 30$ under an AR(1) with $\rho = 0.5$), because the long-run variance is estimated but
the normal quantile is not adjusted. The HAC MinTRL is our extension of the paper and is
only meaningful when it is long compared with the memory of the returns. The
stationary-bootstrap intervals are consistent but too narrow on short or strongly
autocorrelated samples (87–92 % coverage at $\rho = 0.5$), whichever block length is used.
Volatility clustering without autocorrelation (GARCH) did not distort the size of the PSR
at $SR = 0$.

**Multiple-testing haircut.** Without the p-values of the other tests, the haircut uses
the most conservative adjusted p-value instead of the Harvey, Liu & Zhu simulation of the
paper. It never understates the haircut but can be much harsher than the published
numbers for BH and BHY. Šidák's formula avoids the problem but assumes independent tests,
which makes it conservative for correlated strategies (section 3.5).

**PBO in practice.** CSCV needs the full return matrix of every configuration tried,
which is rarely kept, and assumes the blocks are exchangeable (no regime change between
them). On a single market the PBO of a no-skill search is itself noisy: across the 50
markets of section 3.1 its 5 %–95 % range was about 0.12–0.88 (N = 10) to 0.17–0.84
(N = 1 000) around a mean of 0.5. A single
PBO value is evidence, not a verdict.

**Purging depends on the label spans.** Purged CV removes leakage only if `t1` truly
records when each label is known; a wrong span silently brings the leak back. The size of
the embargo is a heuristic (1 % of the sample here). The leakage study uses a
nearest-neighbour model and synthetic features designed to expose the leak; other models
and real features leak by different amounts, but the direction of the bias is the same.

**Data-snooping tests.** The Reality Check and the SPA answer whether any strategy beats
the benchmark, not which ones: with five true edges among 20 they claim only the best
(section 3.5). StepM answers the second question. With standard deviations recomputed on each
resample, the size of the SPA stays within 5.5–7.2 % down to $T = 100$ (section 3.5), at the
price of one Fourier transform per strategy and resample; the Reality Check, which is not
studentized, reaches 8.6 % at $T = 100$ under autocorrelation. All three need the full return matrix of the strategies tried, like CSCV.

**Scope of the experiments.** All studies but one use simulated data, by design: the truth is
known, and the project does not depend on data vendors or network access. The study on real
data (section 3.7) covers one market and one family of rules, already studied for decades on
overlapping data; it illustrates the tools and does not validate them. The nulls range
from IID noise to AR(1), GARCH(1,1) and equicorrelated strategies, but no single model
reproduces every feature of real returns at once. The backtester
is deliberately minimal — proportional costs, rebalancing to target every period, no
financing, slippage or capacity — and is meant for these experiments, not for production
strategy evaluation.

## 5. Conclusion

On pure noise, a search over 1 000 trading rules produces a winner with an annualized
in-sample Sharpe ratio near 1 and a naive significance test that calls it real two times
out of three; the Deflated Sharpe Ratio rejects every such winner, and the Probability of
Backtest Overfitting sits at its no-information value of 0.5. On unpredictable labels,
shuffled cross-validation reports 73 % accuracy where the truth is 50 %; purged schemes
report 50 %. The Probabilistic Sharpe Ratio keeps its nominal size under fat tails,
skewness and volatility clustering but not under autocorrelation, where its HAC version
restores it. Among correlated strategies, bootstrap data-snooping tests keep their level
and gain power while p-value corrections become conservative, and StepM is the only one
that finds most of several true edges. Estimating an effective number of trials matters
less than the way the variance of the trials is measured. These results are what the papers predict; the
contribution of quantskeptic is to make them reproducible from small, typed, tested
functions whose every convention is written down (`docs/METHODS.md`) and
whose behaviour has been measured rather than assumed.

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier.
  *Journal of Risk* 15(2).
- Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management*
  40(5).
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2017). The Probability of
  Backtest Overfitting. *Journal of Computational Finance* 20(4).
- Andrews, D. W. K. (1991). Heteroskedasticity and Autocorrelation Consistent Covariance
  Matrix Estimation. *Econometrica* 59(3).
- Andrews, D. W. K. & Monahan, J. C. (1992). An Improved Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix Estimator. *Econometrica* 60(4).
- Benjamini, Y. & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society,
  Series B* 57(1).
- Benjamini, Y. & Yekutieli, D. (2001). The Control of the False Discovery Rate in
  Multiple Testing under Dependency. *Annals of Statistics* 29(4).
- Bollerslev, T. (1986). Generalized Autoregressive Conditional Heteroskedasticity.
  *Journal of Econometrics* 31(3).
- Chan, T. F., Golub, G. H. & LeVeque, R. J. (1983). Algorithms for Computing the Sample
  Variance: Analysis and Recommendations. *The American Statistician* 37(3).
- Galwey, N. W. (2009). A New Measure of the Effective Number of Tests, a Practical Tool for
  Comparing Families of Non-Independent Significance Tests. *Genetic Epidemiology* 33(7).
- Hall, P., Horowitz, J. L. & Jing, B.-Y. (1995). On Blocking Rules for the Bootstrap with
  Dependent Data. *Biometrika* 82(3).
- Hansen, P. R. (2005). A Test for Superior Predictive Ability. *Journal of Business &
  Economic Statistics* 23(4).
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Harvey, C. R., Liu, Y. & Zhu, H. (2016). … and the Cross-Section of Expected Returns.
  *Review of Financial Studies* 29(1).
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian
  Journal of Statistics* 6(2).
- Ledoit, O. & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio.
  *Journal of Empirical Finance* 15(5).
- Li, J. & Ji, L. (2005). Adjusting Multiple Testing in Multilocus Analyses Using the
  Eigenvalues of a Correlation Matrix. *Heredity* 95(3).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- López de Prado, M. & Lewis, M. J. (2019). Detection of False Investment Strategies Using
  Unsupervised Learning Methods. *Quantitative Finance* 19(9).
- Mertens, E. (2002). Comments on Variance of the IID Estimator in Lo (2002). Working
  paper, University of Basel.
- Newcombe, R. G. (1998). Two-Sided Confidence Intervals for the Single Proportion:
  Comparison of Seven Methods. *Statistics in Medicine* 17(8).
- Nyholt, D. R. (2004). A Simple Correction for Multiple Testing for Single-Nucleotide
  Polymorphisms in Linkage Disequilibrium with Each Other. *American Journal of Human
  Genetics* 74(4).
- Opdyke, J. D. (2007). Comparing Sharpe Ratios: So Where Are the p-Values? *Journal of
  Asset Management* 8(5).
- Patton, A., Politis, D. N. & White, H. (2009). Correction to "Automatic Block-Length
  Selection for the Dependent Bootstrap". *Econometric Reviews* 28(4).
- Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. *Journal of the American
  Statistical Association* 89(428).
- Politis, D. N. & White, H. (2004). Automatic Block-Length Selection for the Dependent
  Bootstrap. *Econometric Reviews* 23(1).
- Romano, J. P. & Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data Snooping.
  *Econometrica* 73(4).
- Romano, J. P. & Wolf, M. (2016). Efficient Computation of Adjusted p-Values for
  Resampling-Based Stepdown Multiple Testing. *Statistics & Probability Letters* 113.
- Šidák, Z. (1967). Rectangular Confidence Regions for the Means of Multivariate Normal
  Distributions. *Journal of the American Statistical Association* 62(318).
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica* 68(5).
- Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical
  Inference. *Journal of the American Statistical Association* 22(158).
