"""Effective trials: the DSR of the best of N correlated no-skill trials, with N raw or effective.

Monte Carlo study. ``M`` trials with no skill (zero mean) are drawn with a known correlation
structure: equicorrelated (``correlated_strategies``) with ``c`` in {0, 0.5, 0.9}, or five
independent clusters of equicorrelated trials (within-cluster correlation 0.8). The best
in-sample trial is selected and deflated with ``deflated_sharpe_ratio``, using the sample
variance ``V`` of the Sharpe ratios across the trials and, as the number of trials, either
the raw ``M`` or ``ceil(effective_number_of_trials(...))`` for each rule (Galwey, Li & Ji,
Nyholt, ONC).

What a good number of trials does: the DSR benchmark ``SR0 = expected_max_sharpe(N, V)`` is
meant to be the expected maximum Sharpe ratio of the trials under the null. The study
reports it next to the Monte Carlo mean of the best Sharpe ratio, the mean effective number
of trials, the median DSR and its false positive rate ``P(DSR > 0.95)``.

Run from the repository root::

    python experiments/effective_trials.py           # full study, a few minutes
    python experiments/effective_trials.py --quick   # smoke run, to a temporary directory

It writes ``experiments/results/effective_trials.md``. Conventions are those of
``docs/METHODS.md`` (§6, §7, §17, §19).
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
    correlated_strategies,
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
    expected_max_sharpe,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

RAW = "raw M"
RULES: dict[str, Literal["galwey", "li_ji", "nyholt", "onc"]] = {
    "Galwey": "galwey",
    "Li & Ji": "li_ji",
    "Nyholt": "nyholt",
    "ONC": "onc",
}
COUNTS = (RAW, *RULES)

# Clustered structure: number of independent clusters and within-cluster correlation.
N_CLUSTERS = 5
CLUSTER_CORRELATION = 0.8


@dataclass(frozen=True)
class Structure:
    """Correlation structure: ``kind`` in {"equicorrelated", "clusters"}.

    ``correlation`` is the common correlation of the equicorrelated trials, or the
    within-cluster correlation (trials of different clusters are independent).
    """

    name: str
    kind: str
    correlation: float


DEFAULT_STRUCTURES = (
    Structure("independent", "equicorrelated", 0.0),
    Structure("equicorrelated, c = 0.5", "equicorrelated", 0.5),
    Structure("equicorrelated, c = 0.9", "equicorrelated", 0.9),
    Structure(
        f"{N_CLUSTERS} clusters, c = {CLUSTER_CORRELATION:g} within",
        "clusters",
        CLUSTER_CORRELATION,
    ),
)


@dataclass(frozen=True)
class TrialsConfig:
    """Parameters of the study (defaults: the published run)."""

    structures: tuple[Structure, ...] = DEFAULT_STRUCTURES
    n_trials_values: tuple[int, ...] = (10, 30)
    n_obs: int = 500
    vol: float = 0.01
    n_reps: int = 300
    seed: int = 20261219


@dataclass(frozen=True)
class TrialsRow:
    """Outcome of one way of counting the trials in one (structure, M) cell."""

    structure: Structure
    n_trials: int  # M, the number of columns
    count: str  # RAW or a rule name
    n_reps: int
    mean_n_eff: float  # mean of the number of trials passed to the DSR
    mean_sr0: float  # mean benchmark SR0 (per period)
    mean_best_sharpe: float  # Monte Carlo mean of the best per-period Sharpe ratio
    median_dsr: float
    false_positive_rate: float  # P(DSR > 0.95)


def simulate(
    structure: Structure, n_trials: int, config: TrialsConfig, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """``(T, M)`` zero-mean trial returns with the given correlation structure."""
    if structure.kind == "equicorrelated":
        return correlated_strategies(
            config.n_obs, n_trials, structure.correlation, vol=config.vol, seed=rng
        )
    if structure.kind == "clusters":
        if n_trials % N_CLUSTERS:
            raise ValueError(f"M must be a multiple of {N_CLUSTERS}, got {n_trials}.")
        size = n_trials // N_CLUSTERS
        blocks = [
            correlated_strategies(config.n_obs, size, structure.correlation, config.vol, rng)
            for _ in range(N_CLUSTERS)
        ]
        return np.hstack(blocks)
    raise ValueError(f"unknown structure kind {structure.kind!r}")


def evaluate(
    x: npt.NDArray[np.float64], rng: np.random.Generator
) -> dict[str, tuple[int, float, float]]:
    """``(number of trials, SR0, DSR)`` of the best trial for each way of counting."""
    best = deflated_sharpe_ratio_from_trials(x)
    selected = x[:, best.best_index]
    out = {RAW: (best.n_trials, best.expected_max_sharpe, best.deflated_sharpe_ratio)}
    for name, rule in RULES.items():
        # METHODS §17: round the effective number up for the DSR.
        n = math.ceil(effective_number_of_trials(x, rule, seed=rng))
        out[name] = (
            n,
            expected_max_sharpe(n, best.sr_variance),
            deflated_sharpe_ratio(selected, n, best.sr_variance),
        )
    return out


def run(config: TrialsConfig) -> list[TrialsRow]:
    """Run the study; one row per (structure, M, count). Counts share the same samples."""
    cells = [(s, m) for s in config.structures for m in config.n_trials_values]
    rows: list[TrialsRow] = []
    # One independent child seed per (structure, M) cell.
    for (structure, n_trials), child in zip(
        cells, np.random.SeedSequence(config.seed).spawn(len(cells)), strict=True
    ):
        rng = np.random.default_rng(child)
        best_sharpes = []
        results = []
        for _ in range(config.n_reps):
            x = simulate(structure, n_trials, config, rng)
            sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1)
            best_sharpes.append(float(sharpes.max()))
            results.append(evaluate(x, rng))
        for count in COUNTS:
            n_eff = np.array([r[count][0] for r in results], dtype=float)
            sr0 = np.array([r[count][1] for r in results])
            dsr = np.array([r[count][2] for r in results])
            rows.append(
                TrialsRow(
                    structure=structure,
                    n_trials=n_trials,
                    count=count,
                    n_reps=config.n_reps,
                    mean_n_eff=float(n_eff.mean()),
                    mean_sr0=float(sr0.mean()),
                    mean_best_sharpe=float(np.mean(best_sharpes)),
                    median_dsr=float(np.median(dsr)),
                    false_positive_rate=float(np.mean(dsr > 0.95)),
                )
            )
    return rows


def wilson_interval(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion ``p`` observed on ``n`` trials."""
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4 * n**2)) / denom
    # The interval always contains p; clamp rounding errors at p = 0 and p = 1.
    return min(max(centre - half, 0.0), p), max(min(centre + half, 1.0), p)


def summarize(rows: Sequence[TrialsRow], config: TrialsConfig, elapsed: float | None = None) -> str:
    """Markdown report of the study."""
    lines = [
        "# Effective number of trials and the Deflated Sharpe Ratio",
        "",
        "_Generated by `experiments/effective_trials.py` — do not edit by hand._",
        "",
        f"M no-skill trials (zero mean, per-period vol {config.vol:.0%}, T = {config.n_obs}, "
        "Gaussian) with the stated correlation structure; the best in-sample trial is "
        "deflated with V, the variance of the Sharpe ratios across the M trials, and N = M "
        "(raw) or N = ceil(effective number of trials) for each rule of "
        f"`effective_number_of_trials`. {config.n_reps} replications per cell (all counts see "
        f"the same samples), seed {config.seed}. Sharpe ratios are per period. "
        '"Best SR" is the Monte Carlo mean of the best Sharpe ratio, the quantity that SR0 '
        "should match on average. Brackets: 95 % Wilson interval of the false positive rate "
        "P(DSR > 0.95).",
        "",
        "| trials | M | N used | mean N | mean SR0 | best SR | median DSR | P(DSR > 0.95) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lo, hi = wilson_interval(row.false_positive_rate, row.n_reps)
        lines.append(
            f"| {row.structure.name} | {row.n_trials} | {row.count} | {row.mean_n_eff:.1f} "
            f"| {row.mean_sr0:.4f} | {row.mean_best_sharpe:.4f} | {row.median_dsr:.2f} "
            f"| {row.false_positive_rate:.1%} [{lo:.1%}, {hi:.1%}] |"
        )
    lines += ["", "Reading the table:", "", *READING]
    if elapsed is not None:
        lines += ["", f"Runtime: {elapsed:.0f} s."]
    return "\n".join(lines) + "\n"


# Conclusions of the published run (default configuration).
READING = (
    "- Independent trials: the three eigenvalue rules return M, and SR0 matches the mean best "
    "Sharpe ratio (0.0709 against 0.0713 for M = 10, 0.0917 against 0.0908 for M = 30); the "
    "DSR has a median of 0.5 and no false positive. ONC finds clusters in pure noise (3.0 and "
    "8.0 on average for 10 and 30 independent trials): its benchmark is too low and its false "
    "positive rate is 7-8 %.",
    "- Equicorrelated trials: the raw count M already gives the right benchmark (0.0477 "
    "against 0.0486 and 0.0652 against 0.0632 at c = 0.5; somewhat high, 0.0294 against "
    "0.0256, for M = 30 at c = 0.9). The reason is that V is measured across the trials: a "
    "common component moves every Sharpe ratio together, so it is absent from V, and the "
    "spread around it comes from M independent idiosyncratic parts. The eigenvalue rules "
    "count the correlation a second time: they lower N, SR0 falls below the mean best Sharpe "
    "ratio, the median DSR rises (up to 0.62) and the false positive rate to 2-7 % (Li & Ji "
    "and Nyholt reach 7.3 % at c = 0.9, M = 10). ONC, with 2.5 clusters on average, gives "
    "8-23 %.",
    "- Clustered trials: here the raw count is too high for M = 30 (SR0 0.0839 against a "
    "mean best Sharpe ratio of 0.0761, median DSR 0.44). Galwey is the closest rule (17.0 "
    "trials, SR0 0.0740, median 0.53); Nyholt stays near M (27.0) and Li & Ji and ONC go too "
    "low (12.9 and 5.0). With two trials per cluster (M = 10), M and Nyholt are closest. False "
    "positives stay at 3 % or less: the DSR remains conservative in this structure.",
    "- In practice, when V is the variance of the Sharpe ratios across the same trials, keep "
    "N = M unless the trials form distinct groups, and then prefer Galwey to the other rules. "
    "López de Prado & Lewis (2019) pair the ONC count with a variance measured across "
    "cluster-level strategies, not across all trials; that pairing is not studied here.",
    "- Brackets are 95 % intervals for each row separately; the five counts share the "
    "samples, so their differences within a cell are more precise than the brackets suggest.",
)


def _output_dir(out_dir: Path | None, quick: bool) -> Path:
    """``--out-dir`` if given; else a new temporary directory for ``--quick`` smoke runs, so
    that they never overwrite the published results; else ``RESULTS_DIR``."""
    if out_dir is not None:
        return out_dir
    if quick:
        return Path(tempfile.mkdtemp(prefix="effective_trials-"))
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
    config = TrialsConfig(n_reps=10) if args.quick else TrialsConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "effective_trials.md"
    report.write_text(summarize(rows, config, elapsed), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
