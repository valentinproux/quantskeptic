"""DSR calibration: false positive rates of PSR and DSR under non-Gaussian returns.

Monte Carlo study. Every simulated strategy has a true Sharpe ratio of 0.
For five return models (Gaussian, fat-tailed Student-t, negatively skewed jump mixture,
positively autocorrelated AR(1), Gaussian GARCH(1,1)) and two sample lengths, we measure how
often

- the Probabilistic Sharpe Ratio of a single strategy exceeds ``1 - alpha`` (a false
  discovery of a test of size ``alpha``), and
- the Deflated Sharpe Ratio of the best of ``N`` strategies exceeds ``1 - alpha``,

each with the IID standard error of the Sharpe ratio (``method="mertens"``, the default) and
with the HAC one (``method="hac"``), computed on the same simulated samples.

For the PSR the table also gives the rate predicted by theory: ``alpha`` for IID returns
(the PSR denominator equals 1 at ``SR = 0`` whatever the skewness and kurtosis), for GARCH
returns (serially uncorrelated, so their mean has variance ``vol**2 / T`` asymptotically)
and for the HAC version under every model; ``1 - Phi(z_alpha * sqrt((1 - rho) / (1 + rho)))``
for the IID version under an AR(1), whose Sharpe ratio has a variance
``(1 + rho) / (1 - rho)`` times larger than the IID formula assumes (Lo 2002).

Run from the repository root::

    python experiments/dsr_calibration.py           # full study, a few minutes
    python experiments/dsr_calibration.py --quick   # smoke run, to a temporary directory

It writes ``experiments/results/dsr_calibration.md``. Conventions are those of
``docs/METHODS.md`` (§2, §4, §6, §7).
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
from scipy import stats

from quantskeptic import (
    ar1_returns,
    deflated_sharpe_ratio_from_trials,
    garch_returns,
    gaussian_returns,
    probabilistic_sharpe_ratio,
    skewed_returns,
    student_t_returns,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Scenario:
    """A zero-mean return model: ``kind`` in {"gaussian", "student_t", "skewed", "ar1",
    "garch"}.

    ``param`` is the degrees of freedom (Student-t), the skewness (skewed), the lag-1
    autocorrelation (AR(1)) or the ARCH coefficient ``alpha`` (GARCH(1,1), whose
    persistence ``alpha + beta`` is fixed at ``GARCH_PERSISTENCE``); it is ignored for the
    Gaussian model.
    """

    name: str
    kind: str
    param: float = 0.0


GARCH_PERSISTENCE = 0.98

DEFAULT_SCENARIOS = (
    Scenario("Gaussian", "gaussian"),
    Scenario("Student-t, df = 5 (excess kurtosis 6)", "student_t", 5.0),
    Scenario("Skewed jump mixture, skewness -1", "skewed", -1.0),
    Scenario("AR(1), rho = 0.2", "ar1", 0.2),
    Scenario("GARCH(1,1), alpha = 0.08, beta = 0.90", "garch", 0.08),
)

StdErrorMethod = Literal["mertens", "hac"]

METHODS: tuple[StdErrorMethod, ...] = ("mertens", "hac")


@dataclass(frozen=True)
class CalibrationConfig:
    """Parameters of the study (defaults: the published run)."""

    scenarios: tuple[Scenario, ...] = DEFAULT_SCENARIOS
    n_obs_values: tuple[int, ...] = (250, 1000)
    n_trials_values: tuple[int, ...] = (10, 100)
    methods: tuple[StdErrorMethod, ...] = METHODS
    n_reps_psr: int = 4000
    n_reps_dsr: int = 1000
    vol: float = 0.01
    alpha: float = 0.05
    seed: int = 20261206


@dataclass(frozen=True)
class CalibrationRow:
    """Outcome for one scenario, sample length, number of trials (1 = PSR) and standard error
    method of the Sharpe ratio."""

    scenario: Scenario
    n_obs: int
    n_trials: int
    method: str
    n_reps: int
    false_positive_rate: float
    expected_rate: float | None  # closed form for the PSR, None for the DSR
    median: float
    share_above_half: float


def simulate(
    scenario: Scenario, n_obs: int, vol: float, seed: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Draw ``n_obs`` zero-mean returns from the scenario's model."""
    if scenario.kind == "gaussian":
        return gaussian_returns(n_obs, vol=vol, seed=seed)
    if scenario.kind == "student_t":
        return student_t_returns(n_obs, df=scenario.param, vol=vol, seed=seed)
    if scenario.kind == "skewed":
        return skewed_returns(n_obs, skew=scenario.param, vol=vol, seed=seed)
    if scenario.kind == "ar1":
        return ar1_returns(n_obs, rho=scenario.param, vol=vol, seed=seed)
    if scenario.kind == "garch":
        beta = GARCH_PERSISTENCE - scenario.param
        return garch_returns(n_obs, alpha=scenario.param, beta=beta, vol=vol, seed=seed)
    raise ValueError(f"unknown scenario kind {scenario.kind!r}")


def expected_psr_rate(scenario: Scenario, alpha: float, method: str = "mertens") -> float:
    """Large-sample false positive rate of ``PSR > 1 - alpha`` under the null ``SR = 0``.

    The HAC standard error is consistent under every model of the study, so its PSR has the
    nominal size asymptotically; so has the IID one under serially uncorrelated returns
    (IID or GARCH).
    """
    z = float(stats.norm.ppf(1.0 - alpha))
    if scenario.kind == "ar1" and method == "mertens":
        rho = scenario.param
        # Var(SR^) ~ (1 + rho) / (1 - rho) / T at SR = 0, while the PSR assumes 1 / T.
        return float(stats.norm.sf(z * math.sqrt((1.0 - rho) / (1.0 + rho))))
    return alpha


def _row(
    scenario: Scenario,
    n_obs: int,
    n_trials: int,
    method: str,
    values: npt.NDArray[np.float64],
    alpha: float,
    expected: float | None,
) -> CalibrationRow:
    return CalibrationRow(
        scenario=scenario,
        n_obs=n_obs,
        n_trials=n_trials,
        method=method,
        n_reps=int(values.size),
        false_positive_rate=float(np.mean(values > 1.0 - alpha)),
        expected_rate=expected,
        median=float(np.median(values)),
        share_above_half=float(np.mean(values > 0.5)),
    )


def run(config: CalibrationConfig) -> list[CalibrationRow]:
    """Run the Monte Carlo study; one row per (scenario, T, N, method), N = 1 meaning the PSR.

    Within a (scenario, T, N) cell every method is evaluated on the same simulated samples,
    so the methods are compared on paired data.
    """
    rows: list[CalibrationRow] = []
    cells = [(s, t) for s in config.scenarios for t in config.n_obs_values]
    # One independent child seed per (scenario, T) cell.
    for (scenario, n_obs), child in zip(
        cells, np.random.SeedSequence(config.seed).spawn(len(cells)), strict=True
    ):
        rng = np.random.default_rng(child)
        methods = config.methods
        psr = np.empty((len(methods), config.n_reps_psr))
        for k in range(config.n_reps_psr):
            sample = simulate(scenario, n_obs, config.vol, rng)
            for m, method in enumerate(methods):
                psr[m, k] = probabilistic_sharpe_ratio(sample, 0.0, method=method)
        for m, method in enumerate(methods):
            expected = expected_psr_rate(scenario, config.alpha, method)
            rows.append(_row(scenario, n_obs, 1, method, psr[m], config.alpha, expected))
        for n_trials in config.n_trials_values:
            dsr = np.empty((len(methods), config.n_reps_dsr))
            for k in range(config.n_reps_dsr):
                # N independent strategies = N consecutive segments of one long path. For the
                # AR(1) the segments of a stationary path are stationary AR(1) samples, and
                # their cross-correlation (rho^lag across a boundary) is negligible; for the
                # GARCH the returns of different segments are uncorrelated and only the
                # volatility of the first periods of a segment depends on the previous one.
                path = simulate(scenario, n_obs * n_trials, config.vol, rng)
                trials = path.reshape(n_trials, n_obs).T
                for m, method in enumerate(methods):
                    result = deflated_sharpe_ratio_from_trials(trials, method=method)
                    dsr[m, k] = result.deflated_sharpe_ratio
            for m, method in enumerate(methods):
                rows.append(_row(scenario, n_obs, n_trials, method, dsr[m], config.alpha, None))
    return rows


def wilson_interval(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a binomial proportion ``p`` observed on ``n`` trials.

    Unlike the normal approximation it stays informative at ``p = 0`` (upper bound about
    ``3.84 / n``).
    """
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4 * n**2)) / denom
    # The interval always contains p; clamp rounding errors at p = 0 and p = 1.
    return min(max(centre - half, 0.0), p), max(min(centre + half, 1.0), p)


def summarize(
    rows: Sequence[CalibrationRow], config: CalibrationConfig, elapsed: float | None = None
) -> str:
    """Markdown report of the study."""
    level = 1.0 - config.alpha
    lines = [
        "# DSR calibration",
        "",
        "_Generated by `experiments/dsr_calibration.py` — do not edit by hand._",
        "",
        f"Every simulated strategy has a true Sharpe ratio of 0 (zero mean, per-period vol "
        f"{config.vol:.0%}). A false positive is a PSR (one strategy, N = 1) or a DSR (best "
        f"of N independent strategies) above {level:.2f}, i.e. a test of nominal size "
        f"{config.alpha:.0%}. Standard error of the Sharpe ratio: `mertens` (IID, the "
        "default) or `hac` (Lo 2002); both see the same samples. Replications: "
        f"{config.n_reps_psr} per PSR cell, {config.n_reps_dsr} per DSR cell; brackets: "
        f"95 % Wilson interval; seed {config.seed}.",
        "",
        f"| returns | T | N | std error | false positive rate (> {level:.2f}) "
        "| theory (large T) | median | share > 0.5 |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        fpr = row.false_positive_rate
        lo, hi = wilson_interval(fpr, row.n_reps)
        expected = "—" if row.expected_rate is None else f"{row.expected_rate:.1%}"
        lines.append(
            f"| {row.scenario.name} | {row.n_obs} | {row.n_trials} | {row.method} "
            f"| {fpr:.1%} [{lo:.1%}, {hi:.1%}] | {expected} "
            f"| {row.median:.2f} | {row.share_above_half:.0%} |"
        )
    lines += [
        "",
        "Reading the table:",
        "",
        "- N = 1 rows test the PSR. Under IID returns its size is the nominal one whatever "
        "the tails or the skewness: at SR = 0 the skewness and kurtosis terms of the PSR "
        "denominator vanish (METHODS §4), so non-normality matters for strategies with a "
        "non-zero Sharpe ratio, not for the null of no skill.",
        "- Under positive autocorrelation the default PSR is anti-conservative: it uses the "
        "IID variance of the Sharpe ratio, which understates the true one by the factor "
        '(1 + rho) / (1 - rho). `method="hac"` estimates the long-run variance instead '
        "and brings the size back near the nominal one (METHODS §3, §4).",
        "- GARCH returns are serially uncorrelated, so volatility clustering alone does not "
        "distort the size of the PSR at SR = 0, with either standard error.",
        "- N > 1 rows test the DSR of the best of N strategies. It is conservative: its "
        "benchmark SR₀ is the *expected* maximum of N null Sharpe ratios and the best one "
        "is centred near it, so the DSR is centred near 0.5 and rarely exceeds 0.95 "
        "(METHODS §7). Autocorrelation and fat tails are inherited from the "
        "PSR, but the deflation dominates, with either standard error.",
        "- The brackets are 95 % intervals for each cell separately: across the "
        f"{len(rows)} cells, a few intervals missing the theoretical rate is expected from "
        "sampling noise alone.",
    ]
    if elapsed is not None:
        lines += ["", f"Runtime: {elapsed:.0f} s."]
    return "\n".join(lines) + "\n"


def _output_dir(out_dir: Path | None, quick: bool) -> Path:
    """``--out-dir`` if given; else a new temporary directory for ``--quick`` smoke runs, so
    that they never overwrite the published results; else ``RESULTS_DIR``."""
    if out_dir is not None:
        return out_dir
    if quick:
        return Path(tempfile.mkdtemp(prefix="dsr_calibration-"))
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
    config = CalibrationConfig(n_reps_psr=400, n_reps_dsr=50) if args.quick else CalibrationConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "dsr_calibration.md"
    report.write_text(summarize(rows, config, elapsed), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
