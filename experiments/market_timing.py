"""Market timing on real data: auditing 48 trend rules on the US stock market, 1926-2018.

The other studies use simulated data, where the truth is known. This one applies the same
tools to a real question: does a trend rule time the US market better than holding it?

Protocol, fixed before evaluating any rule:

- **Data.** Monthly excess return of the US stock market (``Mkt-RF``, Kenneth French's data
  library). The data are not part of this repository: the script reads a local file.
- **Search space.** For each lookback of 1 to 24 months, go long when the cumulative excess
  return over the lookback is positive, otherwise stay out (``long/flat``) or go short
  (``long/short``): 48 rules, with 10 basis points of cost per unit of turnover.
- **Selection.** The rule with the largest Sharpe ratio up to December 1989.
- **Audit.** In sample: PSR, DSR, PBO, StepM against 0 and against holding the market,
  equal-Sharpe test against the market. Out of sample, from January 1990: the Sharpe ratios
  of the selected rule and of the market.

The file is a CSV, possibly gzipped, with columns ``Date`` (YYYYMM) and ``Mkt-RF`` (percent).
The open-source package ``arch`` (https://pypi.org/project/arch/) ships one. In any
environment where it is installed, this prints its path::

    python -c "import arch.data.frenchdata as f; print(f.__path__[0] + '/frenchdata.csv.gz')"

Then, from the repository root::

    python experiments/market_timing.py --data PATH/frenchdata.csv.gz

It writes ``experiments/results/market_timing.md`` in a few seconds. Conventions are those of
``docs/METHODS.md`` (§3-§8, §13, §15, §16, §18).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from quantskeptic import (
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    sharpe_ratio,
    sharpe_ratio_confidence_interval,
    sharpe_ratio_difference_test,
    stepm,
    vectorized_backtest,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
MONTHS = 12
# SHA-256 of the file behind the published results (arch 9.0.0); the conclusions printed at
# the end of the report only hold for these data.
PUBLISHED_SHA256 = "f23436727b01d879e1372e3ee277514b0962a23d2b158f1aee6a402a90994f52"


@dataclass(frozen=True)
class TimingConfig:
    """Parameters of the study (defaults: the published run)."""

    max_lookback: int = 24
    cost_bps: float = 10.0
    split: str = "1990-01"  # first out-of-sample month
    n_blocks: int = 10
    n_bootstrap: int = 5000
    alpha: float = 0.05
    seed: int = 20261224


@dataclass(frozen=True)
class TimingResult:
    """Outcome of the audit. Sharpe ratios are annualized."""

    start: str
    end: str
    n_is: int
    n_oos: int
    best_rule: str
    market_is: float
    best_is: float
    best_is_interval: tuple[float, float]
    psr_hac: float
    min_track_record_years: float
    n_effective: float
    dsr: float
    expected_max: float
    pbo: float
    n_beat_zero: int
    best_pvalue_zero: float  # StepM adjusted p-value of the selected rule against 0
    n_beat_market: int
    min_pvalue_market: float
    sharpe_difference_pvalue_is: float
    market_oos: float
    best_oos: float
    best_oos_interval: tuple[float, float]
    sharpe_difference_pvalue_oos: float
    median_rule_oos: float
    share_rules_above_market_oos: float


def load_market(path: Path) -> pd.Series:
    """Monthly market excess returns (decimal), indexed by month."""
    frame = pd.read_csv(path)
    missing = {"Date", "Mkt-RF"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} has no column(s) {sorted(missing)}.")
    index = pd.PeriodIndex(pd.to_datetime(frame["Date"].astype(str), format="%Y%m"), freq="M")
    expected = pd.period_range(index[0], periods=len(index), freq="M")
    if not index.equals(expected):
        raise ValueError(f"{path} must have one row per month, in order and without gaps.")
    return pd.Series(frame["Mkt-RF"].to_numpy(dtype=np.float64) / 100.0, index=index)


def rule_returns(market: pd.Series, config: TimingConfig) -> pd.DataFrame:
    """Net monthly returns of every rule, from the first month at which all rules trade."""
    log_returns = np.log1p(market)
    columns: dict[str, npt.NDArray[np.float64]] = {}
    for lookback in range(1, config.max_lookback + 1):
        # Known at the end of month t; vectorized_backtest applies it to month t + 1.
        up = (log_returns.rolling(lookback).sum() > 0.0).to_numpy()
        for mode, down in (("long/flat", 0.0), ("long/short", -1.0)):
            position = np.where(up, 1.0, down)
            # No position before the longest lookback is available: same periods for all.
            position[: config.max_lookback - 1] = 0.0
            columns[f"{lookback} m, {mode}"] = vectorized_backtest(
                position, market.to_numpy(), cost_bps=config.cost_bps
            ).net_returns
    return pd.DataFrame(columns, index=market.index).iloc[config.max_lookback :]


def run(market: pd.Series, config: TimingConfig) -> TimingResult:
    """Select on the months before ``config.split``, audit, then look at the rest."""
    rules = rule_returns(market, config)
    held = market.loc[rules.index]
    in_sample = rules.index < pd.Period(config.split, freq="M")
    x, y = rules.loc[in_sample], rules.loc[~in_sample]
    market_is, market_oos = held.loc[in_sample], held.loc[~in_sample]
    annual = math.sqrt(MONTHS)

    dsr = deflated_sharpe_ratio_from_trials(x, method="hac")
    best = str(x.columns[dsr.best_index])

    def interval(returns: pd.Series) -> tuple[float, float]:
        ci = sharpe_ratio_confidence_interval(
            returns, n_bootstrap=config.n_bootstrap, seed=config.seed
        )
        return ci.lower * annual, ci.upper * annual

    def step(benchmark: pd.Series | None) -> tuple[int, npt.NDArray[np.float64]]:
        res = stepm(
            x, benchmark, alpha=config.alpha, n_bootstrap=config.n_bootstrap, seed=config.seed
        )
        return int(res.rejected.sum()), res.adjusted_pvalues

    n_zero, p_zero = step(None)
    n_market, p_market = step(market_is)
    oos = np.array([sharpe_ratio(y[c]) for c in y.columns]) * annual
    oos_market = sharpe_ratio(market_oos) * annual
    return TimingResult(
        start=str(x.index[0]),
        end=str(y.index[-1]),
        n_is=len(x),
        n_oos=len(y),
        best_rule=best,
        market_is=sharpe_ratio(market_is) * annual,
        best_is=dsr.sharpe_ratio * annual,
        best_is_interval=interval(x[best]),
        psr_hac=probabilistic_sharpe_ratio(x[best], method="hac"),
        min_track_record_years=minimum_track_record_length(x[best], method="hac") / MONTHS,
        n_effective=effective_number_of_trials(x),
        dsr=dsr.deflated_sharpe_ratio,
        expected_max=dsr.expected_max_sharpe * annual,
        pbo=probability_of_backtest_overfitting(x, n_blocks=config.n_blocks).pbo,
        n_beat_zero=n_zero,
        best_pvalue_zero=float(p_zero[dsr.best_index]),
        n_beat_market=n_market,
        min_pvalue_market=float(p_market.min()),
        sharpe_difference_pvalue_is=sharpe_ratio_difference_test(x[best], market_is).pvalue,
        market_oos=oos_market,
        best_oos=float(oos[dsr.best_index]),
        best_oos_interval=interval(y[best]),
        sharpe_difference_pvalue_oos=sharpe_ratio_difference_test(y[best], market_oos).pvalue,
        median_rule_oos=float(np.median(oos)),
        share_rules_above_market_oos=float(np.mean(oos > oos_market)),
    )


def summarize(res: TimingResult, config: TimingConfig, sha256: str) -> str:
    """Markdown report of the study."""
    n_rules = 2 * config.max_lookback
    lo, hi = res.best_is_interval
    oos_lo, oos_hi = res.best_oos_interval
    lines = [
        "# Market timing on real data: an audit of trend rules on the US market",
        "",
        "_Generated by `experiments/market_timing.py` — do not edit by hand._",
        "",
        "Monthly excess return of the US stock market (`Mkt-RF`), from Kenneth French's "
        "[data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)"
        " (file not included; the script documents where to find it). "
        f"{n_rules} rules: long when the cumulative excess return of the last 1 to "
        f"{config.max_lookback} months is positive, otherwise out of the market or short; "
        f"{config.cost_bps:g} bp of cost per unit of turnover. The rule with the best Sharpe "
        f"ratio before {config.split} is selected, then judged. Protocol fixed before "
        "any rule was evaluated. Sharpe ratios are annualized, on excess returns; bootstrap tests "
        f"and 95 % intervals use {config.n_bootstrap} resamples, seed {config.seed}.",
        "",
        f"## In sample: {res.start} to the month before {config.split} ({res.n_is} months)",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Selected rule | {res.best_rule} |",
        f"| Sharpe ratio of the selected rule | {res.best_is:.2f} [{lo:.2f}, {hi:.2f}] |",
        f"| Sharpe ratio of holding the market | {res.market_is:.2f} |",
        f"| PSR against 0 (HAC) | {res.psr_hac:.3f} |",
        f"| Minimum track record length (HAC) | {res.min_track_record_years:.0f} years |",
        f"| Effective number of trials (Galwey) | {res.n_effective:.1f} of {n_rules} |",
        f"| Expected best Sharpe ratio of no-skill trials | {res.expected_max:.2f} |",
        f"| Deflated Sharpe Ratio (HAC) | {res.dsr:.3f} |",
        f"| Probability of Backtest Overfitting | {res.pbo:.2f} |",
        f"| Rules with a mean return above 0 (StepM, {config.alpha:.0%}) "
        f"| {res.n_beat_zero} of {n_rules} |",
        f"| Adjusted p-value of the selected rule against 0 | {res.best_pvalue_zero:.3f} |",
        f"| Rules with a mean return above the market's (StepM, {config.alpha:.0%}) "
        f"| {res.n_beat_market} of {n_rules} |",
        f"| Smallest adjusted p-value against the market | {res.min_pvalue_market:.3f} |",
        "| Equal Sharpe ratios, selected rule and market (p-value, ignores the search) "
        f"| {res.sharpe_difference_pvalue_is:.3f} |",
        "",
        f"## Out of sample: {config.split} to {res.end} ({res.n_oos} months)",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Sharpe ratio of the selected rule | {res.best_oos:.2f} [{oos_lo:.2f}, {oos_hi:.2f}] |",
        f"| Sharpe ratio of holding the market | {res.market_oos:.2f} |",
        "| Equal Sharpe ratios, selected rule and market (p-value) "
        f"| {res.sharpe_difference_pvalue_oos:.3f} |",
        f"| Median Sharpe ratio of the {n_rules} rules | {res.median_rule_oos:.2f} |",
        "| Share of the rules with a Sharpe ratio above the market's "
        f"| {res.share_rules_above_market_oos:.0%} |",
        "",
        f"Data file SHA-256: `{sha256}`.",
    ]
    if sha256 == PUBLISHED_SHA256 and config == TimingConfig():
        lines += ["", "## Reading the tables", "", *READING]
    return "\n".join(lines) + "\n"


# Conclusions of the published run (default configuration, published data file).
READING = (
    "- Tested alone and against 0, the selected rule looks excellent: PSR 1.000, 62 years of "
    "data for a minimum of 12. That is the wrong question. Holding the market also earns a "
    "premium (Sharpe ratio 0.38), and a rule that is long most of the time inherits it: 14 of "
    "the 48 rules beat 0 even after correction for the search.",
    "- The right benchmark is the market itself. No rule has a higher mean return than "
    "the market (every statistic is negative, hence p-values of 1). The "
    "rule's higher Sharpe ratio, 0.51 against 0.38, comes from a lower volatility, and the "
    "difference is not significant (p = 0.23) even before accounting for the search.",
    "- The Deflated Sharpe Ratio (0.898) stays below 0.95: the best of 48 no-skill rules would "
    "already reach 0.34. The PBO (0.15) is low: the in-sample ranking of the rules is stable, "
    "which says that some rules are consistently better than others, not that they beat "
    "the market.",
    "- Out of sample the selected rule did hold up: 0.73 against 0.53 for the market. The "
    "difference is again not significant (p = 0.32), and about half of the 48 rules ended below "
    "the market. Twenty-nine years of monthly data cannot settle a difference of 0.2 between "
    "Sharpe ratios.",
    "- Verdict: the evidence is compatible with a modest reduction of risk by trend rules, and "
    "with none. It does not show an ability to earn more than the market.",
    "- Limits. One market, one family of rules, costs assumed constant since 1928. Trend rules on "
    "this market have been studied for decades, with data that overlap the out-of-sample "
    "period, so that period is not untouched evidence.",
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data", type=Path, required=True, help="CSV with Date and Mkt-RF")
    parser.add_argument(
        "--out-dir", type=Path, default=RESULTS_DIR, help="default: experiments/results/"
    )
    args = parser.parse_args(argv)
    config = TimingConfig()
    sha256 = hashlib.sha256(args.data.read_bytes()).hexdigest()
    result = run(load_market(args.data), config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / "market_timing.md"
    report.write_text(summarize(result, config, sha256), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
