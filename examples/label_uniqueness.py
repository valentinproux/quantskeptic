"""How many independent labels does a data set of overlapping labels really hold?

A model is trained on 100 labels triggered by events over 1 000 trading days, each defined
by the return over the next 1 to 20 days (a triple-barrier style horizon that varies with
the event). Overlapping labels share the same returns, so they are not independent
observations. The script measures the overlap (number of concurrent labels per bar), the
average uniqueness of each label, which is the effective fraction of independent labels and
the usual sample weight, and compares the standard bootstrap with the sequential bootstrap,
which draws labels that overlap the sample least (López de Prado 2018, ch. 4).

Run: python examples/label_uniqueness.py
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from quantskeptic import average_uniqueness, num_concurrent_events, sequential_bootstrap

N_BARS, N_LABELS, MAX_HORIZON, N_DRAWS = 1000, 100, 20, 50


def show(label: str, value: float, fmt: str = ".3f") -> None:
    print(f"  {label:<46}{value:>8{fmt}}")


def sample_uniqueness(
    starts: npt.NDArray[np.int64], ends: npt.NDArray[np.int64], draws: npt.NDArray[np.int64]
) -> float:
    """Mean average uniqueness of the drawn labels, computed among the draws only.

    Repeated draws count as separate labels, as in the bootstrap sample a model is trained
    on (AFML section 4.5.3).
    """
    n_bars = int(ends.max()) + 1
    coverage = np.zeros(n_bars + 1)
    np.add.at(coverage, starts[draws], 1.0)
    np.add.at(coverage, ends[draws] + 1, -1.0)
    concurrency = np.cumsum(coverage)[:n_bars]
    uniq = [float(np.mean(1.0 / concurrency[starts[j] : ends[j] + 1])) for j in draws]
    return float(np.mean(uniq))


# Labels start on N_LABELS distinct event bars and end after a horizon of 1 to MAX_HORIZON.
rng = np.random.default_rng(7)
starts = np.sort(rng.choice(N_BARS, size=N_LABELS, replace=False)).astype(np.int64)
ends = starts + rng.integers(1, MAX_HORIZON + 1, size=N_LABELS)
bars = np.arange(int(ends.max()) + 1)
t1 = pd.Series(ends, index=starts)

concurrency = num_concurrent_events(t1, bar_index=bars)
uniqueness = average_uniqueness(t1, bar_index=bars)
print(f"{N_LABELS} labels on {N_BARS} bars, horizons of 1 to {MAX_HORIZON} bars")
show(
    "mean concurrent labels per bar with a label", float(concurrency[concurrency > 0].mean()), ".1f"
)
show("largest number of concurrent labels", int(concurrency.max()), "d")
show("mean average uniqueness", float(uniqueness.mean()))
show("effective number of independent labels", float(uniqueness.sum()), ".0f")

# Bootstrap samples of N_LABELS draws: uniform with replacement versus sequential.
standard = [
    sample_uniqueness(starts, ends, rng.integers(0, N_LABELS, size=N_LABELS))
    for _ in range(N_DRAWS)
]
sequential = [
    sample_uniqueness(starts, ends, sequential_bootstrap(t1, bar_index=bars, seed=seed))
    for seed in range(N_DRAWS)
]
print(f"\nUniqueness of bootstrap samples ({N_DRAWS} samples of {N_LABELS} draws each)")
show("standard bootstrap, mean sample uniqueness", float(np.mean(standard)))
show("sequential bootstrap, mean sample uniqueness", float(np.mean(sequential)))

print("\nWeight each label by its average uniqueness, and resample with the sequential")
print("bootstrap, so that overlapping labels do not count as independent evidence.")
