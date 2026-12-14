"""Mining noise: how searching over many strategies manufactures a great backtest.

Monte Carlo study. Every market is pure noise (IID Gaussian returns with
zero mean), so no trading rule has any edge: the true Sharpe ratio of every strategy is 0.
On each market we backtest a random search space of moving-average crossover rules
(``random_signal_strategies``), keep the best in-sample (IS) rule out of the first ``N``
rules for ``N`` in {1, 10, 100, 1000}, and report

- its annualized IS Sharpe ratio (what a naive researcher would publish),
- its naive Probabilistic Sharpe Ratio against 0 (ignores the search),
- its Deflated Sharpe Ratio (corrects for the ``N`` trials),
- the Probability of Backtest Overfitting of the search (CSCV on the IS matrix),
- its annualized out-of-sample (OOS) Sharpe ratio on fresh data from the same market.

Run from the repository root::

    python experiments/mining_noise.py            # full study, about a minute
    python experiments/mining_noise.py --quick    # smoke run, to a temporary directory

It writes ``experiments/results/mining_noise.md`` and two figures,
``mining_noise_sharpe.png`` and ``mining_noise_diagnostics.png``. Conventions are those of
``docs/METHODS.md`` (§6-§8, §13).
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from quantskeptic import (
    deflated_sharpe_ratio_from_trials,
    gaussian_returns,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    random_signal_strategies,
    sharpe_ratio,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class MiningNoiseConfig:
    """Parameters of the study (defaults: the published run)."""

    n_values: tuple[int, ...] = (1, 10, 100, 1000)
    n_markets: int = 50
    n_is: int = 1000  # in-sample periods (~4 years of daily data)
    n_oos: int = 500  # out-of-sample periods (~2 years)
    vol: float = 0.01  # daily volatility of the noise market
    min_window: int = 2
    max_window: int = 100
    cost_bps: float = 0.0
    n_blocks: int = 16  # CSCV blocks S (Bailey et al. 2017 use S = 16)
    periods_per_year: int = 252
    alpha: float = 0.05  # a PSR / DSR above 1 - alpha is called a "discovery"
    seed: int = 20261205


@dataclass(frozen=True)
class MiningNoiseResults:
    """Per-market outcomes, arrays of shape ``(n_markets, len(n_values))``.

    Sharpe ratios are annualized. ``pbo`` is NaN for ``N = 1`` (undefined).
    """

    config: MiningNoiseConfig
    best_is_sharpe: npt.NDArray[np.float64]
    oos_sharpe: npt.NDArray[np.float64]
    naive_psr: npt.NDArray[np.float64]
    dsr: npt.NDArray[np.float64]
    pbo: npt.NDArray[np.float64]
    expected_max_sharpe: npt.NDArray[np.float64]


def run(config: MiningNoiseConfig) -> MiningNoiseResults:
    """Run the Monte Carlo study."""
    n_strategies = max(config.n_values)
    warmup = config.max_window - 1  # every rule is flat before its slow window is full
    n_obs = warmup + config.n_is + config.n_oos
    ann = math.sqrt(config.periods_per_year)
    shape = (config.n_markets, len(config.n_values))
    out = {name: np.full(shape, np.nan) for name in ("best_is", "oos", "psr", "dsr", "pbo", "sr0")}
    # One independent child seed per market: results do not depend on n_markets order.
    for i, child in enumerate(np.random.SeedSequence(config.seed).spawn(config.n_markets)):
        rng = np.random.default_rng(child)
        market = gaussian_returns(n_obs, mean=0.0, vol=config.vol, seed=rng)
        # Strategies see only past prices (METHODS §13), so computing them on the whole path
        # and splitting afterwards introduces no look-ahead.
        strategies = random_signal_strategies(
            market,
            n_strategies,
            min_window=config.min_window,
            max_window=config.max_window,
            cost_bps=config.cost_bps,
            seed=rng,
        )[warmup:]
        is_returns, oos_returns = strategies[: config.n_is], strategies[config.n_is :]
        for j, n in enumerate(config.n_values):
            # The window pairs are drawn in random order, so the first n columns are a
            # random search space of size n, nested across the values of N.
            trials = is_returns[:, :n]
            deflated = deflated_sharpe_ratio_from_trials(trials)
            best = deflated.best_index
            out["best_is"][i, j] = deflated.sharpe_ratio * ann
            out["oos"][i, j] = sharpe_ratio(oos_returns[:, best]) * ann
            out["psr"][i, j] = probabilistic_sharpe_ratio(trials[:, best], 0.0)
            out["dsr"][i, j] = deflated.deflated_sharpe_ratio
            out["sr0"][i, j] = deflated.expected_max_sharpe * ann
            if n >= 2:
                out["pbo"][i, j] = probability_of_backtest_overfitting(
                    trials, n_blocks=config.n_blocks
                ).pbo
    return MiningNoiseResults(
        config=config,
        best_is_sharpe=out["best_is"],
        oos_sharpe=out["oos"],
        naive_psr=out["psr"],
        dsr=out["dsr"],
        pbo=out["pbo"],
        expected_max_sharpe=out["sr0"],
    )


def _fmt(x: float, digits: int = 2) -> str:
    if math.isnan(x):
        return "—"
    text = f"{x:.{digits}f}"
    # Avoid printing "-0.00" for tiny negative values.
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def summarize(results: MiningNoiseResults, elapsed: float | None = None) -> str:
    """Markdown report of the study."""
    c = results.config
    level = 1.0 - c.alpha
    lines = [
        "# Mining noise",
        "",
        "_Generated by `experiments/mining_noise.py` — do not edit by hand._",
        "",
        f"{c.n_markets} independent pure-noise markets (IID Gaussian, zero mean, daily vol "
        f"{c.vol:.0%}); on each, {max(c.n_values)} random moving-average crossover rules "
        f"(windows {c.min_window}..{c.max_window}, costs {c.cost_bps:g} bps) are backtested "
        f"on {c.n_is} in-sample days and the best of the first N rules is kept. "
        f"Out of sample: the next {c.n_oos} days. True Sharpe ratio of every rule: 0. "
        f"Sharpe ratios annualized with {c.periods_per_year} periods/year; PBO with "
        f"S = {c.n_blocks} blocks; seed {c.seed}.",
        "",
        "Mean over markets (5 % to 95 % range across markets in brackets):",
        "",
        "| N | best IS Sharpe | E[max] SR₀ | OOS Sharpe | naive PSR | DSR | PBO "
        f"| naive PSR > {level:.2f} | DSR > {level:.2f} |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j, n in enumerate(c.n_values):

        def cell(a: npt.NDArray[np.float64], col: int = j) -> str:
            x = a[:, col]
            if np.isnan(x).all():
                return "—"
            lo, hi = np.quantile(x, [0.05, 0.95])
            return f"{_fmt(float(x.mean()))} [{_fmt(float(lo))}, {_fmt(float(hi))}]"

        psr_rate = float(np.mean(results.naive_psr[:, j] > level))
        dsr_rate = float(np.mean(results.dsr[:, j] > level))
        lines.append(
            f"| {n} | {cell(results.best_is_sharpe)} "
            f"| {_fmt(float(results.expected_max_sharpe[:, j].mean()))} "
            f"| {cell(results.oos_sharpe)} | {cell(results.naive_psr)} | {cell(results.dsr)} "
            f"| {cell(results.pbo)} | {psr_rate:.0%} | {dsr_rate:.0%} |"
        )
    lines += [
        "",
        "Reading the table:",
        "",
        "- The best in-sample Sharpe ratio grows with the size of the search although no rule "
        "has any edge, while the out-of-sample Sharpe ratio of the selected rule stays "
        "centred on 0: the in-sample number measures the search, not skill.",
        "- The naive PSR (against 0, ignoring the search) calls more and more of these noise "
        "rules significant as N grows. The DSR benchmarks the best Sharpe ratio against "
        "SR₀, the expected maximum of N no-skill trials, and does not.",
        "- SR₀ treats the N rules as independent. Crossover rules on one market are strongly "
        "correlated, so the effective number of trials is smaller than N (compare the SR₀ "
        "and best IS columns), and SR₀ is the *expected* maximum, so the DSR of a noise "
        "winner is centred near 0.5 rather than uniform: the test is conservative "
        "(METHODS §7; `effective_number_of_trials` estimates the effective N).",
        "- The PBO of a search over noise is around 0.5 (METHODS §8): the IS winner is as "
        "likely as not to rank below the OOS median.",
        "",
        "Figures: `mining_noise_sharpe.png` (best IS vs OOS Sharpe ratio against N) and "
        "`mining_noise_diagnostics.png` (naive PSR, DSR and PBO against N).",
    ]
    if elapsed is not None:
        lines += ["", f"Runtime: {elapsed:.0f} s."]
    return "\n".join(lines) + "\n"


def plot(results: MiningNoiseResults, out_dir: Path) -> list[Path]:
    """Write the two figures and return their paths (needs the ``plot`` extra)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = results.config
    n_values = np.asarray(c.n_values, dtype=float)
    paths = [out_dir / "mining_noise_sharpe.png", out_dir / "mining_noise_diagnostics.png"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    series = [
        (results.best_is_sharpe, "best in-sample", "#1f6feb", "o"),
        (results.oos_sharpe, "same rule, out of sample", "#d1242f", "s"),
    ]
    for data, label, color, marker in series:
        lo, hi = np.quantile(data, [0.05, 0.95], axis=0)
        ax.fill_between(n_values, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(n_values, data.mean(axis=0), marker=marker, color=color, label=label)
    ax.plot(
        n_values,
        results.expected_max_sharpe.mean(axis=0),
        linestyle="--",
        color="#57606a",
        label="SR₀ (expected max, independent trials)",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(n_values, [str(n) for n in c.n_values])
    ax.set_xlabel("number of rules searched (N)")
    ax.set_ylabel("annualized Sharpe ratio")
    ax.set_title("Mining noise: true Sharpe ratio of every rule is 0")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(paths[0], dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    positions = np.arange(len(c.n_values))
    width = 0.35
    for offset, data, label, color in (
        (-width / 2, results.naive_psr, "naive PSR", "#d1242f"),
        (width / 2, results.dsr, "DSR", "#1f6feb"),
    ):
        box = axes[0].boxplot(
            [data[:, j] for j in range(len(c.n_values))],
            positions=positions + offset,
            widths=width * 0.9,
            patch_artist=True,
            showfliers=False,
        )
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        axes[0].plot([], [], color=color, linewidth=6, alpha=0.35, label=label)
    axes[0].axhline(1.0 - c.alpha, color="black", linestyle=":", linewidth=1)
    axes[0].set_xticks(positions, [str(n) for n in c.n_values])
    axes[0].set_xlabel("number of rules searched (N)")
    axes[0].set_ylabel("probability the best rule has skill")
    axes[0].set_ylim(-0.02, 1.15)  # headroom for the legend above the boxes
    axes[0].set_title("Naive PSR vs Deflated Sharpe Ratio")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    with_pbo = [j for j, n in enumerate(c.n_values) if n >= 2]
    axes[1].boxplot(
        [results.pbo[:, j] for j in with_pbo],
        positions=np.arange(len(with_pbo)),
        showfliers=False,
    )
    axes[1].axhline(0.5, color="black", linestyle=":", linewidth=1)
    axes[1].set_xticks(np.arange(len(with_pbo)), [str(c.n_values[j]) for j in with_pbo])
    axes[1].set_xlabel("number of rules searched (N)")
    axes[1].set_ylabel("PBO")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title(f"Probability of Backtest Overfitting (S = {c.n_blocks})")
    fig.tight_layout()
    fig.savefig(paths[1], dpi=120)
    plt.close(fig)
    return paths


def _output_dir(out_dir: Path | None, quick: bool) -> Path:
    """``--out-dir`` if given; else a new temporary directory for ``--quick`` smoke runs, so
    that they never overwrite the published results; else ``RESULTS_DIR``."""
    if out_dir is not None:
        return out_dir
    if quick:
        return Path(tempfile.mkdtemp(prefix="mining_noise-"))
    return RESULTS_DIR


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--quick", action="store_true", help="small smoke run (5 markets)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: experiments/results/, or a temporary one with --quick)",
    )
    args = parser.parse_args(argv)
    config = MiningNoiseConfig(n_markets=5) if args.quick else MiningNoiseConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "mining_noise.md"
    report.write_text(summarize(results, elapsed), encoding="utf-8")
    figures = plot(results, out_dir)
    for path in (report, *figures):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
