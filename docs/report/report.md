# quantskeptic: tested implementations of backtest-overfitting diagnostics

_Technical report, December 2026. Reproduce every number with the scripts in
`experiments/`._

**Abstract.** Searching over many strategy configurations on one historical sample makes
the best backtest look skilful even when no configuration has an edge, and
cross-validating a model on overlapping labels leaks the test set into the training set.
quantskeptic implements the standard statistical answers to both problems — inference on
the Sharpe ratio under non-normal and autocorrelated returns, the Deflated Sharpe Ratio,
multiple-testing haircuts, the Probability of Backtest Overfitting, and purged
cross-validation — and validates each one against closed forms, published values or Monte
Carlo experiments. This report states the methods as implemented and the evidence that
they behave as claimed.

## Contents

1. [The problem](#1-the-problem)
2. [Methods](#2-methods)
3. [Monte Carlo validation](#3-monte-carlo-validation)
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

**Probabilistic Sharpe Ratio** (§4; Bailey & López de Prado 2012). The probability that
the true Sharpe ratio exceeds a benchmark $SR^*$:

$$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{T-1}}{\sqrt{1 - \hat\gamma_3\widehat{SR} + \frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right).$$

At $\widehat{SR} = 0$ the denominator is 1 whatever the skewness and kurtosis: higher
moments matter for strategies that make money, not for the null of no skill.

**Minimum Track Record Length** (§5, same reference). The number of observations needed
for $PSR(SR^*) \ge 1 - \alpha$:

$$MinTRL = 1 + \left(1 - \hat\gamma_3\widehat{SR} + \tfrac{\hat\gamma_4-1}{4}\widehat{SR}^2\right)\left(\frac{z_\alpha}{\widehat{SR} - SR^*}\right)^2,$$

defined for $\widehat{SR} > SR^*$ (otherwise no track record suffices and the function
returns $+\infty$).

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

### 2.3 Multiple testing and the Sharpe haircut

**Adjusted p-values** (§9). For $m$ sorted p-values $p_{(1)} \le \dots \le p_{(m)}$:
Bonferroni $\min(1, m\,p_i)$; Holm $\max_{j \le i}\min(1, (m-j+1)\,p_{(j)})$;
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
is not implemented.

### 2.4 Backtest overfitting: CSCV and PBO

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

### 2.5 Leakage-free cross-validation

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

### 2.6 Backtest convention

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

## 3. Monte Carlo validation

Every function has unit tests against closed forms or published values (for example the
DSR example of Bailey & López de Prado 2014, $DSR \approx 0.9004$). This section reports
three larger studies whose purpose is different: to show what the tools do on a realistic
search, and how far their nominal behaviour survives non-Gaussian and autocorrelated
data. Each study is a script in `experiments/` with a fixed seed; the tables below are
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
under four return models with 1 % volatility: Gaussian; standardized Student-t with 5
degrees of freedom (excess kurtosis 6); a two-Gaussian jump mixture with skewness −1; and
a Gaussian AR(1) with $\rho = 0.2$. For $T \in \{250, 1000\}$ we record how often
$PSR(0) > 0.95$ for one strategy (4 000 replications) and $DSR > 0.95$ for the best of
$N \in \{10, 100\}$ strategies (1 000 replications). Intervals are 95 % Wilson score
intervals.

The PSR has a closed-form prediction. At $SR = 0$ its denominator is 1, so under IID
returns its size is $\alpha$ whatever the distribution. Under an AR(1) the variance of
$\widehat{SR}$ is $(1+\rho)/(1-\rho)$ times the IID one, so the false positive rate
becomes $1 - \Phi(z_\alpha\sqrt{(1-\rho)/(1+\rho)}) \approx 9.0\,\%$ for $\rho = 0.2$.

| returns | T | PSR > 0.95 (N = 1) | theory | DSR > 0.95, N = 10 | DSR > 0.95, N = 100 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 250 | 4.3 % [3.7, 5.0] | 5.0 % | 0.1 % | 0.1 % |
| Gaussian | 1000 | 4.1 % [3.5, 4.8] | 5.0 % | 0.0 % | 0.1 % |
| Student-t, df = 5 | 250 | 5.3 % [4.6, 6.0] | 5.0 % | 0.0 % | 0.0 % |
| Student-t, df = 5 | 1000 | 5.0 % [4.4, 5.7] | 5.0 % | 0.2 % | 0.1 % |
| Skewed, skewness −1 | 250 | 5.0 % [4.3, 5.7] | 5.0 % | 0.4 % | 0.1 % |
| Skewed, skewness −1 | 1000 | 4.7 % [4.1, 5.4] | 5.0 % | 0.0 % | 0.1 % |
| AR(1), ρ = 0.2 | 250 | 8.0 % [7.2, 8.9] | 9.0 % | 0.2 % | 0.3 % |
| AR(1), ρ = 0.2 | 1000 | 10.1 % [9.2, 11.0] | 9.0 % | 0.3 % | 0.3 % |

**Findings.** Under IID returns the PSR has its nominal size, including with fat tails
and negative skewness, as the theory predicts. The two Gaussian cells sit slightly below
5 %; a separate development check with 2 × 20 000 replications (not one of the scripts in
`experiments/`) gave 5.0 % and 5.4 %, so we read them as sampling noise (eight PSR cells
have a theoretical rate, and with cell-wise 95 % intervals a miss among them is not
unusual). Under positive autocorrelation the PSR is anti-conservative — 8–10 % instead of
5 %, in line with the 9.0 % prediction — because it uses the IID variance of the Sharpe
ratio; returns should be tested at a sampling frequency where they are close to
uncorrelated, or the Sharpe ratio adjusted first (§2.1). The DSR exceeds 0.95 in at most
0.4 % of the no-skill searches under every model: its median is close to 0.5 (0.47–0.53),
so as a test at the 5 % level it is very conservative. This is a property of the
construction — the benchmark $SR_0$ is the *expected* maximum, and the best of $N$ null
Sharpe ratios is concentrated around it — not of the implementation.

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

## 4. Limitations and discussion

**Independent trials and the effective N.** The DSR and the multiple-testing corrections
take the number of trials $N$ as given and treat the trials as independent. Real searches
produce strongly correlated variants (section 3.1), so $N$ overstates the effective number
of trials and the corrections are conservative; conversely, a researcher who reports fewer
trials than were actually run makes them anti-conservative, and no statistic can detect
it. Estimating an effective $N$ from the correlation matrix of the trials
(`effective_number_of_trials`) addresses part of this.

**The DSR is a probability, not a p-value.** Its benchmark is the expected maximum of the
null Sharpe ratios, so under the null it is centred near 0.5 and exceeds 0.95 far less
often than 5 % of the time (section 3.2). It answers "is the winner better than the
typical luckiest no-skill strategy?", which is the paper's intent; used as a 5 % test it
has low power against small true edges.

**Serial correlation.** By default, the PSR, the MinTRL and the DSR use the IID variance of the
Sharpe ratio. Positive autocorrelation, common in returns of slow strategies or of
smoothed (illiquid, marked-to-model) assets, inflates their false positive rate (8–10 %
instead of 5 % for $\rho = 0.2$). With `method="hac"` the PSR and the DSR use an
autocorrelation-robust standard error instead; it is not the default and is slightly liberal
on samples of a few dozen observations. The library also offers Lo's annualization, an
autocorrelation-robust (HAC) standard error and stationary-bootstrap intervals.

**Multiple-testing haircut.** Without the p-values of the other tests, the haircut uses
the most conservative adjusted p-value instead of the Harvey, Liu & Zhu simulation of the
paper. It never understates the haircut but can be much harsher than the published
numbers for BH and BHY.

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

**Scope of the experiments.** All studies use simulated data, by design: the truth is
known, and the project does not depend on data vendors or network access. The backtester
is deliberately minimal — proportional costs, rebalancing to target every period, no
financing, slippage or capacity — and is meant for these experiments, not for production
strategy evaluation.

## 5. Conclusion

On pure noise, a search over 1 000 trading rules produces a winner with an annualized
in-sample Sharpe ratio near 1 and a naive significance test that calls it real two times
out of three; the Deflated Sharpe Ratio rejects every such winner, and the Probability of
Backtest Overfitting sits at its no-information value of 0.5. On unpredictable labels,
shuffled cross-validation reports 73 % accuracy where the truth is 50 %; purged schemes
report 50 %. The Probabilistic Sharpe Ratio keeps its nominal size under fat tails and
skewness but not under autocorrelation. These results are what the papers predict; the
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
- Benjamini, Y. & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society,
  Series B* 57(1).
- Benjamini, Y. & Yekutieli, D. (2001). The Control of the False Discovery Rate in
  Multiple Testing under Dependency. *Annals of Statistics* 29(4).
- Chan, T. F., Golub, G. H. & LeVeque, R. J. (1983). Algorithms for Computing the Sample
  Variance: Analysis and Recommendations. *The American Statistician* 37(3).
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Harvey, C. R., Liu, Y. & Zhu, H. (2016). … and the Cross-Section of Expected Returns.
  *Review of Financial Studies* 29(1).
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian
  Journal of Statistics* 6(2).
- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal* 58(4).
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- Mertens, E. (2002). Comments on Variance of the IID Estimator in Lo (2002). Working
  paper, University of Basel.
- Newcombe, R. G. (1998). Two-Sided Confidence Intervals for the Single Proportion:
  Comparison of Seven Methods. *Statistics in Medicine* 17(8).
- Opdyke, J. D. (2007). Comparing Sharpe Ratios: So Where Are the p-Values? *Journal of
  Asset Management* 8(5).
- Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical
  Inference. *Journal of the American Statistical Association* 22(158).
