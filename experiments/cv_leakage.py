"""CV leakage: bias of cross-validation estimates on overlapping labels.

Monte Carlo study (BACKLOG M5.5). The setting is that of ``tests/cv/test_leakage.py``
(López de Prado 2018, sections 7.2-7.3): three persistent AR(1) features (rho = 0.99) and
labels equal to the sign of the forward ``H``-bar return of an *independent* white-noise
series. No model can predict these labels, so the true accuracy of any classifier is 0.5
and every point of CV accuracy above 0.5 is bias. For ``H > 1`` neighbouring labels share
``H - 1`` returns: a test observation's temporal neighbours, which are also its nearest
neighbours in feature space, carry almost the same label. A 1-nearest-neighbour classifier
is scored with

- scikit-learn ``KFold`` shuffled and contiguous (no purging),
- ``PurgedKFold`` and ``CombinatorialPurgedCV`` (purging + 1 % embargo),
- ``WalkForwardSplit`` (expanding window) without and with purging.

Run from the repository root (needs the ``sklearn`` extra)::

    python experiments/cv_leakage.py            # full study, under a minute
    python experiments/cv_leakage.py --quick    # smoke run, to a temporary directory

It writes ``experiments/results/cv_leakage.md``. Conventions: ``docs/METHODS.md`` §10-§12.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from quantskeptic import CombinatorialPurgedCV, PurgedKFold, WalkForwardSplit, ar1_returns

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# A splitter factory receives the label end times t1 and the replication index.
SplitterFactory = Callable[[pd.Series, int], Any]


def default_splitters() -> dict[str, SplitterFactory]:
    """The CV schemes compared, in report order."""
    from sklearn.model_selection import KFold

    return {
        "KFold(5), shuffled": lambda _t1, rep: KFold(5, shuffle=True, random_state=rep),
        "KFold(5), contiguous": lambda _t1, _rep: KFold(5),
        "PurgedKFold(5), embargo 1 %": lambda t1, _rep: PurgedKFold(5, t1=t1, embargo=0.01),
        "CombinatorialPurgedCV(6, 2), embargo 1 %": lambda t1, _rep: CombinatorialPurgedCV(
            6, 2, t1=t1, embargo=0.01
        ),
        "WalkForwardSplit(5), not purged": lambda _t1, _rep: WalkForwardSplit(5),
        "WalkForwardSplit(5), purged": lambda t1, _rep: WalkForwardSplit(5, t1=t1),
    }


@dataclass(frozen=True)
class LeakageConfig:
    """Parameters of the study (defaults: the published run)."""

    horizons: tuple[int, ...] = (1, 5, 20)
    n_obs: int = 2000
    n_reps: int = 100
    feature_rho: float = 0.99
    n_features: int = 3
    seed: int = 20261207


@dataclass(frozen=True)
class LeakageRow:
    """CV accuracy of one scheme at one label horizon, over the replications."""

    splitter: str
    horizon: int
    accuracies: npt.NDArray[np.float64]

    @property
    def mean(self) -> float:
        """Mean CV accuracy over replications."""
        return float(self.accuracies.mean())

    @property
    def bias(self) -> float:
        """Mean CV accuracy minus the true accuracy 0.5."""
        return self.mean - 0.5

    @property
    def std_error(self) -> float:
        """Standard error of the mean CV accuracy."""
        return float(self.accuracies.std(ddof=1) / math.sqrt(self.accuracies.size))


def no_skill_data(
    n_obs: int, horizon: int, config: LeakageConfig, rng: np.random.Generator
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], pd.Series]:
    """Persistent features, unpredictable overlapping labels and their end times ``t1``."""
    x = np.column_stack(
        [
            ar1_returns(n_obs, rho=config.feature_rho, vol=1.0, seed=rng)
            for _ in range(config.n_features)
        ]
    )
    returns = ar1_returns(n_obs + horizon, rho=0.0, seed=rng)  # white noise, independent of x
    cum = np.concatenate([[0.0], np.cumsum(returns)])
    forward = cum[1 + horizon : 1 + horizon + n_obs] - cum[1 : 1 + n_obs]  # r[t+1..t+H]
    y = (forward > 0).astype(np.int64)
    # Label t is known once bars t + 1, ..., t + H are observed: its span is [t, t + H].
    t1 = pd.Series(np.arange(n_obs) + horizon, index=pd.RangeIndex(n_obs))
    return x, y, t1


def run(
    config: LeakageConfig, splitters: dict[str, SplitterFactory] | None = None
) -> list[LeakageRow]:
    """Run the Monte Carlo study; one row per (horizon, splitter)."""
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    splitters = default_splitters() if splitters is None else splitters
    rows: list[LeakageRow] = []
    children = np.random.SeedSequence(config.seed).spawn(len(config.horizons))
    for horizon, child in zip(config.horizons, children, strict=True):
        rng = np.random.default_rng(child)
        scores = {name: np.empty(config.n_reps) for name in splitters}
        for rep in range(config.n_reps):
            # Every scheme scores the same data set: differences are not sampling noise.
            x, y, t1 = no_skill_data(config.n_obs, horizon, config, rng)
            for name, make in splitters.items():
                model = KNeighborsClassifier(n_neighbors=1)
                scores[name][rep] = cross_val_score(model, x, y, cv=make(t1, rep)).mean()
        rows += [LeakageRow(name, horizon, scores[name]) for name in splitters]
    return rows


def summarize(
    rows: Sequence[LeakageRow], config: LeakageConfig, elapsed: float | None = None
) -> str:
    """Markdown report of the study."""
    lines = [
        "# CV leakage",
        "",
        "_Generated by `experiments/cv_leakage.py` — do not edit by hand._",
        "",
        f"{config.n_reps} replications of {config.n_obs} observations: {config.n_features} "
        f"AR(1) features (rho = {config.feature_rho}), labels = sign of the forward H-bar "
        "return of an independent white noise, so the true accuracy of any model is 0.50. "
        "Model: 1-nearest neighbour. Bias = mean CV accuracy - 0.50; ± is one standard "
        f"error over replications; sd is the spread of one CV estimate. Seed {config.seed}.",
        "",
        "| CV scheme | H | mean CV accuracy | bias | sd |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.splitter} | {row.horizon} | {row.mean:.3f} "
            f"| {row.bias:+.3f} ± {row.std_error:.3f} | {row.accuracies.std(ddof=1):.3f} |"
        )
    lines += [
        "",
        "Reading the table:",
        "",
        "- H = 1: labels do not overlap and every scheme is unbiased (to about 0.002); "
        "persistent features "
        "alone do not leak information about independent labels.",
        "- H > 1: shuffled K-fold puts the temporal neighbours of every test observation in "
        "the training set; they share most of its label's returns, and the estimate is "
        "strongly inflated, increasingly with H.",
        "- Contiguous K-fold and unpurged walk-forward leak only at the train/test "
        "boundaries (about H training labels per boundary overlap the test span), which "
        "affects only the test observations next to a boundary: here the bias is within "
        "a few standard errors of 0. It is a real leak nonetheless, which grows with H "
        "relative to the fold size; purging removes it by construction instead of relying "
        "on it being small.",
        "- Purging (and the embargo) removes the training labels that overlap the test span: "
        "`PurgedKFold`, `CombinatorialPurgedCV` and purged `WalkForwardSplit` are centred "
        "on 0.50 (METHODS §10-§12).",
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
        return Path(tempfile.mkdtemp(prefix="cv_leakage-"))
    return RESULTS_DIR


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--quick", action="store_true", help="small smoke run (3 replications)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: experiments/results/, or a temporary one with --quick)",
    )
    args = parser.parse_args(argv)
    config = LeakageConfig(n_reps=3) if args.quick else LeakageConfig()
    out_dir = _output_dir(args.out_dir, args.quick)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run(config)
    elapsed = time.perf_counter() - start
    report = out_dir / "cv_leakage.md"
    report.write_text(summarize(rows, config, elapsed), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
