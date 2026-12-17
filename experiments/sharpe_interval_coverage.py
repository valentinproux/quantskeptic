"""Sharpe interval coverage: do 95 % confidence intervals for the Sharpe ratio cover it?

Monte Carlo study. Returns are drawn from models whose true Sharpe ratio is known (Gaussian,
fat-tailed Student-t, negatively skewed jump mixture, autocorrelated AR(1)), and four
intervals are computed on each sample:

- ``SR +- z * SE`` with the IID standard error (``sharpe_std_error``, Mertens 2002),
- ``SR +- z * SE`` with the HAC standard error (``method="hac"``, Lo 2002),
- the stationary-bootstrap percentile interval with the default block length ``T^(1/3)``,
- the same with the data-driven block length of Politis & White (2004).

For each we report how often the interval contains the true Sharpe ratio and its mean width
relative to the ideal one, ``2 z sqrt(V / T)``, where ``V`` is the closed-form asymptotic
variance of the estimated Sharpe ratio times ``T``.

Run from the repository root::

    python experiments/sharpe_interval_coverage.py           # full study, a few minutes
    python experiments/sharpe_interval_coverage.py --quick   # smoke run, to a temporary directory

It writes ``experiments/results/sharpe_interval_coverage.md``. Conventions are those of
``docs/METHODS.md`` (§3, §15).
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
from scipy import stats

from quantskeptic import (
    ar1_returns,
    gaussian_returns,
    optimal_block_length,
    sharpe_ratio,
    sharpe_ratio_confidence_interval,
    sharpe_std_error,
    skewed_returns,
    student_t_returns,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

MERTENS = "Mertens (IID)"
HAC = "HAC"
BOOTSTRAP_DEFAULT = "bootstrap, default block"
BOOTSTRAP_OPTIMAL = "bootstrap, optimal block"
METHODS = (MERTENS, HAC, BOOTSTRAP_DEFAULT, BOOTSTRAP_OPTIMAL)

# Jump probability of the skewed mixture (the default of ``skewed_returns``).
JUMP_PROB = 0.05


@dataclass(frozen=True)
class Scenario:
    """A return model: ``kind`` in {"gaussian", "student_t", "skewed", "ar1"}.

    ``param`` is the degrees of freedom (Student-t), the skewness (skewed) or the lag-1
    autocorrelation (AR(1)); it is ignored for the Gaussian model.
    """

    name: str
    kind: str
    param: float = 0.0


DEFAULT_SCENARIOS = (
    Scenario("Gaussian", "gaussian"),
    Scenario("Student-t, df = 5", "student_t", 5.0),
    Scenario("Skewed, skewness -1", "skewed", -1.0),
    Scenario("AR(1), rho = 0.2", "ar1", 0.2),
    Scenario("AR(1), rho = 0.5", "ar1", 0.5),
)


@dataclass(frozen=True)
class CoverageConfig:
    """Parameters of the study (defaults: the published run)."""

    scenarios: tuple[Scenario, ...] = DEFAULT_SCENARIOS
    n_obs_values: tuple[int, ...] = (120, 500)
    sharpe: float = 0.1
    vol: float = 0.01
    confidence: float = 0.95
    n_reps: int = 1500
    n_bootstrap: int = 1000
    seed: int = 20261217


@dataclass(frozen=True)
class CoverageRow:
    """Outcome of one method in one (scenario, sample length) cell."""

    scenario: Scenario
    n_obs: int
    method: str
    n_reps: int
    coverage: float
    expected_coverage: float  # limit for T -> infinity
    mean_width: float
    ideal_width: float
    mean_block_length: float | None  # bootstrap methods only


def simulate(
    scenario: Scenario, n_obs: int, sharpe: float, vol: float, seed: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Draw ``n_obs`` returns with per-period Sharpe ratio ``sharpe`` from the model."""
    mean = sharpe * vol
    if scenario.kind == "gaussian":
        return gaussian_returns(n_obs, mean=mean, vol=vol, seed=seed)
    if scenario.kind == "student_t":
        return student_t_returns(n_obs, df=scenario.param, mean=mean, vol=vol, seed=seed)
    if scenario.kind == "skewed":
        return skewed_returns(
            n_obs, skew=scenario.param, mean=mean, vol=vol, jump_prob=JUMP_PROB, seed=seed
        )
    if scenario.kind == "ar1":
        return ar1_returns(n_obs, rho=scenario.param, mean=mean, vol=vol, seed=seed)
    raise ValueError(f"unknown scenario kind {scenario.kind!r}")


def _skewness_kurtosis(scenario: Scenario) -> tuple[float, float]:
    """Population skewness and non-excess kurtosis of the marginal distribution."""
    if scenario.kind == "student_t":
        return 0.0, 3.0 + 6.0 / (scenario.param - 4.0)
    if scenario.kind == "skewed":
        # Cumulants add up: the Gaussian component has none beyond the variance, and the jump
        # (a Bernoulli(p) times a constant) has excess kurtosis (1 - 6pq) / (pq). With v
        # the share of variance due to jumps: skew = (1 - 2p) / sqrt(pq) v^(3/2) and
        # excess kurtosis = (1 - 6pq) / (pq) v^2.
        pq = JUMP_PROB * (1.0 - JUMP_PROB)
        v = (abs(scenario.param) * math.sqrt(pq) / (1.0 - 2.0 * JUMP_PROB)) ** (2.0 / 3.0)
        return scenario.param, 3.0 + (1.0 - 6.0 * pq) / pq * v**2
    return 0.0, 3.0


def asymptotic_variances(scenario: Scenario, sharpe: float) -> tuple[float, float]:
    """Limits of ``T * Var(SR^)``: ``(assumed by the IID formula, true)``, METHODS §3.

    They differ only for the AR(1), whose true value is
    ``(1 + rho) / (1 - rho) + SR^2 (1 + rho^2) / (2 (1 - rho^2))``.
    """
    skew, kurt = _skewness_kurtosis(scenario)
    iid = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2
    if scenario.kind == "ar1":
        rho = scenario.param
        true = (1.0 + rho) / (1.0 - rho) + sharpe**2 * (1.0 + rho**2) / (2.0 * (1.0 - rho**2))
        return iid, true
    return iid, iid


def intervals(
    r: npt.NDArray[np.float64], config: CoverageConfig, rng: np.random.Generator
) -> dict[str, tuple[float, float, float | None]]:
    """``(lower, upper, mean block length)`` of every method on one sample."""
    z = float(stats.norm.ppf(0.5 + config.confidence / 2.0))
    sr = sharpe_ratio(r)
    out: dict[str, tuple[float, float, float | None]] = {}
    for name, se in (
        (MERTENS, sharpe_std_error(r)),
        (HAC, sharpe_std_error(r, method="hac")),
    ):
        out[name] = (sr - z * se, sr + z * se, None)
    for name, length in (
        (BOOTSTRAP_DEFAULT, None),
        (BOOTSTRAP_OPTIMAL, optimal_block_length(r)),
    ):
        ci = sharpe_ratio_confidence_interval(
            r,
            confidence=config.confidence,
            mean_block_length=length,
            n_bootstrap=config.n_bootstrap,
            seed=rng,
        )
        out[name] = (ci.lower, ci.upper, ci.mean_block_length)
    return out


def run(config: CoverageConfig) -> list[CoverageRow]:
    """Run the study; one row per (scenario, T, method). Methods share the same samples."""
    z = float(stats.norm.ppf(0.5 + config.confidence / 2.0))
    cells = [(s, t) for s in config.scenarios for t in config.n_obs_values]
    rows: list[CoverageRow] = []
    # One independent child seed per (scenario, T) cell.
    for (scenario, n_obs), child in zip(
        cells, np.random.SeedSequence(config.seed).spawn(len(cells)), strict=True
    ):
        rng = np.random.default_rng(child)
        samples = [
            intervals(simulate(scenario, n_obs, config.sharpe, config.vol, rng), config, rng)
            for _ in range(config.n_reps)
        ]
        iid_variance, true_variance = asymptotic_variances(scenario, config.sharpe)
        for method in METHODS:
            lower = np.array([s[method][0] for s in samples])
            upper = np.array([s[method][1] for s in samples])
            blocks = [b for s in samples if (b := s[method][2]) is not None]
            # The IID interval has half-width z sqrt(V_iid / T) in the limit, the others are
            # consistent under every model of the study.
            expected = config.confidence
            if method == MERTENS:
                expected = 2.0 * float(stats.norm.cdf(z * math.sqrt(iid_variance / true_variance)))
                expected -= 1.0
            rows.append(
                CoverageRow(
                    scenario=scenario,
                    n_obs=n_obs,
                    method=method,
                    n_reps=config.n_reps,
                    coverage=float(np.mean((lower <= config.sharpe) & (config.sharpe <= upper))),
                    expected_coverage=expected,
                    mean_width=float(np.mean(upper - lower)),
                    ideal_width=2.0 * z * math.sqrt(true_variance / n_obs),
                    mean_block_length=float(np.mean(blocks)) if blocks else None,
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


def summarize(
    rows: Sequence[CoverageRow], config: CoverageConfig, elapsed: float | None = None
) -> str:
    """Markdown report of the study."""
    lines = [
        "# Coverage of Sharpe ratio intervals",
        "",
        "_Generated by `experiments/sharpe_interval_coverage.py` — do not edit by hand._",
        "",
        f"True per-period Sharpe ratio {config.sharpe:g}, per-period vol {config.vol:.0%}, "
        f"two-sided {config.confidence:.0%} intervals, {config.n_reps} replications per cell "
        f"(the four methods see the same samples), {config.n_bootstrap} bootstrap resamples, "
        f'seed {config.seed}. Brackets: 95 % Wilson interval of the coverage. "Theory" is the '
        "limit of the coverage for a long sample. The relative width is the mean width divided "
        "by the width of an interval that uses the true asymptotic variance of the estimated "
        "Sharpe ratio (METHODS §3).",
        "",
        "| returns | T | method | coverage | theory | mean width | relative width | mean block |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lo, hi = wilson_interval(row.coverage, row.n_reps)
        block = "—" if row.mean_block_length is None else f"{row.mean_block_length:.1f}"
        lines.append(
            f"| {row.scenario.name} | {row.n_obs} | {row.method} "
            f"| {row.coverage:.1%} [{lo:.1%}, {hi:.1%}] | {row.expected_coverage:.1%} "
            f"| {row.mean_width:.3f} | {row.mean_width / row.ideal_width:.2f} | {block} |"
        )
    lines += ["", "Reading the table:", "", *READING]
    if elapsed is not None:
        lines += ["", f"Runtime: {elapsed:.0f} s."]
    return "\n".join(lines) + "\n"


# Conclusions of the published run (default configuration).
READING = (
    "- Under IID returns, Gaussian or not, the four intervals are close to their nominal "
    "coverage. The HAC interval costs almost nothing there: its mean width is that of the IID "
    "formula.",
    "- Under positive autocorrelation the IID interval is too narrow by the factor "
    "sqrt(V_iid / V), and its coverage falls to the predicted value whatever the sample length: "
    "more data does not help. The HAC interval has the right width on average and "
    "stays within two points of the nominal coverage.",
    "- The bootstrap intervals are consistent but converge from below: blocks cut the "
    "dependence at their ends, so the intervals are too narrow on short or strongly "
    "autocorrelated samples and improve with T. They still cover far better than the IID "
    "formula.",
    "- The data-driven block length is close to 1 on IID returns, where it removes most of the "
    "small width deficit of the default block T^(1/3). Under autocorrelation it does not "
    "clearly beat the default here: it is a noisy estimate, often too short on small samples, "
    "and it is designed for the variance of a mean, not for the coverage of an interval.",
    "- The four methods see the same samples, so a deviation that they share within a cell is "
    "one sampling fluctuation, not four. Brackets are for each row separately: with this many "
    "rows a few are expected to miss the theoretical value.",
)


def _output_dir(out_dir: Path | None, quick: bool) -> Path:
    """``--out-dir`` if given; else a new temporary directory for ``--quick`` smoke runs, so
    that they never overwrite the published results; else ``RESULTS_DIR``."""
    if out_dir is not None:
        return out_dir
    if quick:
        return Path(tempfile.mkdtemp(prefix="sharpe_interval_coverage-"))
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
    config = CoverageConfig(n_reps=40, n_bootstrap=200) if args.quick else CoverageConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "sharpe_interval_coverage.md"
    report.write_text(summarize(rows, config, elapsed), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
