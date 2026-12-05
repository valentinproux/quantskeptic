# quantskeptic: tested implementations of backtest-overfitting diagnostics

_Technical report — draft. Sections 3–5 are written in tasks M6.2b and M6.2c._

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
3. Monte Carlo validation _(M6.2b)_
4. Limitations and discussion _(M6.2c)_
5. Conclusion and references _(M6.2c)_

## 1. The problem

A systematic strategy is usually chosen by backtesting many variants — lookback windows,
thresholds, universes, model hyper-parameters — on one historical sample and keeping the
best. Three distinct mechanisms then make the chosen backtest look better than the
strategy will be.

**Selection bias.** The maximum of N noisy estimates is biased upwards. If N
configurations with no edge each have an estimated Sharpe ratio $\widehat{SR}_n$ with
standard deviation $\sigma$, the expected value of the best one is not 0 but grows like
$\sigma\sqrt{2 \ln N}$ (about $2.5\,\sigma$ for $N = 100$). A significance test applied to the winner as if it were the
only strategy tried (the "naive" PSR or t-test) ignores this and declares noise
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
winner is centred near 0.5 rather than uniform — the test is conservative (§3 of this
report).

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
paper instead simulates the other tests from the Harvey, Liu & Zhu (2016) model (open
question Q1 in `QUESTIONS.md`).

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
of $n^*$ across splits, whose slope is negative under overfitting. The built-in metrics
are computed from per-block statistics (parallel variance decomposition, Chan, Golub &
LeVeque 1983), so the 12 870 splits of $S = 16$ cost little more than one pass over the
data.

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

_To be written in M6.2b: mining noise, PSR/DSR calibration, CV leakage
(`experiments/results/`)._

## 4. Limitations and discussion

_To be written in M6.2c._

## 5. Conclusion and references

_To be written in M6.2c. References so far: Bailey & López de Prado (2012, 2014); Bailey,
Borwein, López de Prado & Zhu (2017); Chan, Golub & LeVeque (1983); Harvey & Liu (2015);
Harvey, Liu & Zhu (2016); Lo (2002); López de Prado (2018); Mertens (2002); Opdyke (2007)._
