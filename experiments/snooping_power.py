"""Snooping power: size and power of multiple-testing procedures among correlated strategies.

Monte Carlo study. A researcher has backtested ``N`` strategies on the same ``T`` periods and
asks which of them have a positive expected return. The strategies are equicorrelated
Gaussian (``correlated_strategies``) with a common correlation ``c``; ``k`` of them have a true
per-period Sharpe ratio ``edge`` and the others none. Each procedure claims some strategies:

- ``Bonferroni``, ``Holm``, ``Sidak``, ``BHY``: one-sided p-values of the individual t-tests
  ``1 - Phi(sqrt(T) * SR_k)`` (``sharpe_to_tstat``, ``tstat_to_pvalue``), adjusted with
  ``adjust_pvalues``; claims those with an adjusted p-value ``<= alpha``. BHY controls the
  false discovery rate, the others the familywise error rate (FWER).
- ``Reality Check`` (White) and ``SPA`` (Hansen, consistent p-value): tests of the best
  strategy; claim the best one when the p-value is ``<= alpha``.
- ``StepM`` (Romano-Wolf, studentized): claims every strategy it rejects.
- ``DSR``: claims the best in-sample strategy when its Deflated Sharpe Ratio, with the ``N``
  columns as trials, exceeds ``1 - alpha``.

The three bootstrap tests use the same resamples in each replication. For each
(correlation, number of true edges) cell we report the FWER (at least one strategy without
edge claimed), the mean false discovery proportion, the probability of claiming at least one
true edge and the mean share of true edges claimed.

A second table gives the size of the Reality Check and of the SPA test on shorter and
autocorrelated samples, with the standard deviations recomputed on each bootstrap resample
(``restudentize=True``, the default) or kept at their value in the original sample
(``restudentize=False``, Hansen 2005).

Run from the repository root::

    python experiments/snooping_power.py           # full study, about 15 minutes
    python experiments/snooping_power.py --quick   # smoke run, to a temporary directory

It writes ``experiments/results/snooping_power.md``. Conventions are those of
``docs/METHODS.md`` (§7, §9, §18, §19).
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from quantskeptic import (
    adjust_pvalues,
    ar1_returns,
    correlated_strategies,
    deflated_sharpe_ratio_from_trials,
    reality_check,
    sharpe_ratio,
    sharpe_to_tstat,
    stepm,
    superior_predictive_ability,
    tstat_to_pvalue,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

BONFERRONI = "Bonferroni"
HOLM = "Holm"
SIDAK = "Sidak"
BHY = "BHY"
REALITY_CHECK = "Reality Check"
SPA = "SPA"
STEPM = "StepM"
DSR = "DSR"
METHODS = (BONFERRONI, HOLM, SIDAK, BHY, REALITY_CHECK, SPA, STEPM, DSR)
_ADJUST: dict[str, Literal["bonferroni", "holm", "sidak", "bhy"]] = {
    BONFERRONI: "bonferroni",
    HOLM: "holm",
    SIDAK: "sidak",
    BHY: "bhy",
}


@dataclass(frozen=True)
class SnoopingConfig:
    """Parameters of the study (defaults: the published run)."""

    n_obs: int = 500
    n_strategies: int = 20
    correlations: tuple[float, ...] = (0.0, 0.5, 0.9)
    n_edges_values: tuple[int, ...] = (0, 1, 5)
    edge: float = 0.12
    vol: float = 0.01
    alpha: float = 0.05
    n_reps: int = 1000
    n_bootstrap: int = 500
    seed: int = 20261218
    size_n_obs: tuple[int, ...] = (100, 250, 500)
    size_rhos: tuple[float, ...] = (0.0, 0.2)


@dataclass(frozen=True)
class SnoopingRow:
    """Outcome of one method in one (correlation, number of true edges) cell."""

    correlation: float
    n_edges: int
    method: str
    n_reps: int
    fwer: float  # share of replications with at least one false claim
    mean_fdp: float  # mean of (false claims / max(claims, 1))
    any_true: float | None  # share with at least one true edge claimed; None without edges
    mean_share_true: float | None  # mean share of the true edges claimed


@dataclass(frozen=True)
class SizeRow:
    """Rejection rates without any true edge, for one (T, rho) cell."""

    n_obs: int
    rho: float
    n_reps: int
    reality_check: float
    spa: float
    spa_fixed: float  # restudentize=False


def simulate(
    config: SnoopingConfig, correlation: float, n_edges: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """``(T, N)`` returns: equicorrelated, the first ``n_edges`` columns with the edge."""
    x = correlated_strategies(
        config.n_obs, config.n_strategies, correlation, vol=config.vol, seed=rng
    )
    x[:, :n_edges] += config.edge * config.vol
    return x


def claims(
    x: npt.NDArray[np.float64], config: SnoopingConfig, rng: np.random.Generator
) -> dict[str, npt.NDArray[np.bool_]]:
    """Strategies claimed by each method on one sample (boolean mask per method)."""
    n_obs, n_strategies = x.shape
    pvalues = np.array(
        [
            tstat_to_pvalue(sharpe_to_tstat(sharpe_ratio(x[:, j]), n_obs), two_sided=False)
            for j in range(n_strategies)
        ]
    )
    out: dict[str, npt.NDArray[np.bool_]] = {
        name: adjust_pvalues(pvalues, method) <= config.alpha for name, method in _ADJUST.items()
    }
    # One bootstrap seed for the three bootstrap tests: they see the same resamples.
    boot_seed = int(rng.integers(2**63))

    def best_only(index: int, significant: bool) -> npt.NDArray[np.bool_]:
        mask = np.zeros(n_strategies, dtype=bool)
        mask[index] = significant
        return mask

    rc = reality_check(x, n_bootstrap=config.n_bootstrap, seed=boot_seed)
    out[REALITY_CHECK] = best_only(rc.best_index, rc.pvalue <= config.alpha)
    spa = superior_predictive_ability(x, n_bootstrap=config.n_bootstrap, seed=boot_seed)
    out[SPA] = best_only(spa.best_index, spa.pvalue <= config.alpha)
    out[STEPM] = stepm(
        x, alpha=config.alpha, n_bootstrap=config.n_bootstrap, seed=boot_seed
    ).rejected.copy()
    dsr = deflated_sharpe_ratio_from_trials(x)
    out[DSR] = best_only(dsr.best_index, dsr.deflated_sharpe_ratio > 1.0 - config.alpha)
    return {name: out[name] for name in METHODS}


def run(config: SnoopingConfig) -> list[SnoopingRow]:
    """Run the study; one row per (correlation, n_edges, method). Methods share samples."""
    cells = [(c, k) for c in config.correlations for k in config.n_edges_values]
    rows: list[SnoopingRow] = []
    # One independent child seed per cell.
    for (correlation, n_edges), child in zip(
        cells, np.random.SeedSequence(config.seed).spawn(len(cells)), strict=True
    ):
        rng = np.random.default_rng(child)
        has_edge = np.arange(config.n_strategies) < n_edges
        masks = [
            claims(simulate(config, correlation, n_edges, rng), config, rng)
            for _ in range(config.n_reps)
        ]
        for method in METHODS:
            claimed = np.array([m[method] for m in masks])  # (n_reps, N)
            false = (claimed & ~has_edge).sum(axis=1)
            true = (claimed & has_edge).sum(axis=1)
            fdp = false / np.maximum(false + true, 1)
            rows.append(
                SnoopingRow(
                    correlation=correlation,
                    n_edges=n_edges,
                    method=method,
                    n_reps=config.n_reps,
                    fwer=float(np.mean(false > 0)),
                    mean_fdp=float(np.mean(fdp)),
                    any_true=float(np.mean(true > 0)) if n_edges else None,
                    mean_share_true=float(np.mean(true / n_edges)) if n_edges else None,
                )
            )
    return rows


def run_size(config: SnoopingConfig) -> list[SizeRow]:
    """Size of the bootstrap tests for independent AR(1) strategies without edge."""
    cells = [(n_obs, rho) for rho in config.size_rhos for n_obs in config.size_n_obs]
    rows: list[SizeRow] = []
    # Seeds independent of those of run(): another entropy, one child per cell.
    children = np.random.SeedSequence([config.seed, 1]).spawn(len(cells))
    for (n_obs, rho), child in zip(cells, children, strict=True):
        rng = np.random.default_rng(child)
        rejections = np.zeros(3)
        for _ in range(config.n_reps):
            x = np.column_stack(
                [
                    ar1_returns(n_obs, rho=rho, vol=config.vol, seed=rng)
                    for _ in range(config.n_strategies)
                ]
            )
            seed = int(rng.integers(2**63))  # the three tests see the same resamples
            n_boot = config.n_bootstrap
            pvalues = [
                reality_check(x, n_bootstrap=n_boot, seed=seed).pvalue,
                superior_predictive_ability(x, n_bootstrap=n_boot, seed=seed).pvalue,
                superior_predictive_ability(
                    x, n_bootstrap=n_boot, seed=seed, restudentize=False
                ).pvalue,
            ]
            rejections += np.array(pvalues) <= config.alpha
        rc, spa, fixed = (rejections / config.n_reps).tolist()
        rows.append(SizeRow(n_obs, rho, config.n_reps, rc, spa, fixed))
    return rows


def wilson_interval(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion ``p`` observed on ``n`` trials."""
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4 * n**2)) / denom
    # The interval always contains p; clamp rounding errors at p = 0 and p = 1.
    return min(max(centre - half, 0.0), p), max(min(centre + half, 1.0), p)


def _rate(p: float, n: int) -> str:
    lo, hi = wilson_interval(p, n)
    return f"{p:.1%} [{lo:.1%}, {hi:.1%}]"


def summarize(
    rows: Sequence[SnoopingRow],
    size_rows: Sequence[SizeRow],
    config: SnoopingConfig,
    elapsed: float | None = None,
) -> str:
    """Markdown report of the study."""
    annual = config.edge * math.sqrt(252)
    lines = [
        "# Size and power of data-snooping procedures among correlated strategies",
        "",
        "_Generated by `experiments/snooping_power.py` — do not edit by hand._",
        "",
        f"N = {config.n_strategies} equicorrelated Gaussian strategies, T = {config.n_obs} "
        f"periods, per-period vol {config.vol:.0%}. The strategies with a true edge have a "
        f"per-period Sharpe ratio of {config.edge:g} (t-statistic "
        f"{config.edge * math.sqrt(config.n_obs):.2f} on average; {annual:.1f} annualized on "
        f"daily data), the others 0. Level alpha = {config.alpha:g}; {config.n_reps} "
        f"replications per cell (all methods see the same samples), {config.n_bootstrap} "
        f"bootstrap resamples, seed {config.seed}. FWER: share of replications in which at "
        "least one strategy without edge is claimed (with no true edge, the size). FDP: false "
        'claims / claims (0 when nothing is claimed). "≥ 1 true": share of replications in which '
        'at least one true edge is claimed; "share true": mean share of the true edges claimed. '
        "Brackets: 95 % Wilson interval.",
        "",
        "| correlation | true edges | method | FWER | mean FDP | ≥ 1 true | share true |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        any_true = "—" if row.any_true is None else _rate(row.any_true, row.n_reps)
        share = "—" if row.mean_share_true is None else f"{row.mean_share_true:.1%}"
        lines.append(
            f"| {row.correlation:g} | {row.n_edges} | {row.method} "
            f"| {_rate(row.fwer, row.n_reps)} | {row.mean_fdp:.1%} | {any_true} | {share} |"
        )
    lines += [
        "",
        "## Size on short and autocorrelated samples",
        "",
        f"N = {config.n_strategies} independent AR(1) Gaussian strategies without edge, "
        f"nominal size {config.alpha:.0%}, {config.n_reps} replications per cell; the tests see "
        "the same samples and resamples. SPA: standard deviations recomputed on each resample "
        "(default). SPA, fixed: `restudentize=False`, the standard deviations of the original "
        "sample (Hansen 2005).",
        "",
        "| T | AR(1) rho | Reality Check | SPA | SPA, fixed |",
        "|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r.n_obs} | {r.rho:g} | {_rate(r.reality_check, r.n_reps)} "
        f"| {_rate(r.spa, r.n_reps)} | {_rate(r.spa_fixed, r.n_reps)} |"
        for r in size_rows
    ]
    lines += ["", "## Reading the tables", "", *READING]
    if elapsed is not None:
        lines += ["", f"Runtime: {elapsed:.0f} s."]
    return "\n".join(lines) + "\n"


# Conclusions of the published run (default configuration).
READING = (
    "- With no true edge (the size), Bonferroni, Holm and Sidak are at their nominal level "
    "for independent strategies (5.8 %) and become conservative as the correlation grows "
    "(3.4 % at 0.5, 0.8 % at 0.9): they ignore the dependence, so correlated strategies count "
    "as many independent chances. BHY controls the false discovery rate and is conservative "
    "here (2 % or less).",
    "- The Reality Check keeps a size close to 5 % at every correlation: its bootstrap "
    "reproduces the joint distribution of the strategies. So do the studentized tests (SPA, "
    "StepM: 4.2-6.6 %).",
    "- Second table: this requires recomputing the standard deviations on each resample. With "
    "those of the original sample the SPA test rejects 13 % of the time at T = 100 and still "
    "7.3 % at T = 500, because the bootstrap then ignores that the standard deviations are "
    "estimated; autocorrelation makes it worse (18 % at T = 100). Recomputed, the size is "
    "5.5-7.2 % in every cell.",
    "- With true edges, the Reality Check and the SPA almost never claim a strategy without "
    "edge, because they only claim the best one, which is then usually a true edge. They "
    'answer "does anything beat the benchmark?", not "which strategies do?": with 5 '
    "true edges they find at most one (share 16-19 %). StepM finds about half of them or "
    "more (44-70 %) at a FWER of 4-8 %; Holm finds 45-47 % at every correlation.",
    "- The advantage of the bootstrap tests grows with the correlation: with one true edge "
    "the chance of finding it stays at 46 % for Bonferroni, Holm and Sidak, and rises from "
    "45-46 % to 67-70 % for the bootstrap tests at correlation 0.9. With 5 correlated true edges "
    "the correction methods find at least one in 96 %, 80 % and 61 % of the samples at "
    "correlation 0, 0.5 and 0.9: the edges succeed or fail together.",
    "- The DSR almost never claims a strategy without edge (3.4 % at most), but it has little "
    "power here: 8 % for one independent true edge with a t-statistic of 2.7. It is a test "
    "of the selected strategy against the expected maximum of N no-skill trials, and true "
    "edges widen the spread of the Sharpe ratios across trials, which raises that benchmark: "
    "with 5 edges its power is no higher than with one. Correlation lowers the benchmark "
    "(the spread of the Sharpe ratios shrinks), so its power rises with it (8 %, 21 %, 40 % "
    "with one edge).",
    "- Brackets are 95 % intervals for each row separately; the methods share the samples, so "
    "their differences within a cell are more precise than the brackets suggest.",
)


def _output_dir(out_dir: Path | None, quick: bool) -> Path:
    """``--out-dir`` if given; else a new temporary directory for ``--quick`` smoke runs, so
    that they never overwrite the published results; else ``RESULTS_DIR``."""
    if out_dir is not None:
        return out_dir
    if quick:
        return Path(tempfile.mkdtemp(prefix="snooping_power-"))
    return RESULTS_DIR


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--quick", action="store_true", help="small smoke run")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: experiments/results/, or a temporary one with --quick)",
    )
    args = parser.parse_args(argv)
    config = SnoopingConfig(n_reps=30, n_bootstrap=100) if args.quick else SnoopingConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run(config)
    size_rows = run_size(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "snooping_power.md"
    report.write_text(summarize(rows, size_rows, config, elapsed), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
