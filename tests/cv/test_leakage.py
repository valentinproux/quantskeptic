"""Statistical demonstration that purged splitters remove label-overlap leakage (M3.5).

Setting (López de Prado 2018, sections 7.2-7.3): features are persistent AR(1) processes,
labels are the sign of the forward 20-bar return of an *independent* white-noise series, so
no model can predict them (true accuracy 50 %). Labels overlap: ``y_t`` and ``y_{t+1}`` share
19 of their 20 returns. Under shuffled K-fold, the training set contains the temporal
neighbours of every test observation, which are also its nearest neighbours in feature space
(persistent features) and carry almost the same label, so a 1-nearest-neighbour classifier
looks skilful. Purging removes every training label whose span overlaps the test span, so the
estimate falls back to chance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from quantskeptic import CombinatorialPurgedCV, PurgedKFold, ar1_returns

N_OBS = 2000
HORIZON = 20  # label span in bars: t1 = t0 + HORIZON
SEEDS = (0, 1, 2, 3)


def _no_skill_data(seed: int) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    rng = np.random.default_rng(seed)
    # Three persistent features, independent of the returns that define the labels.
    x = np.column_stack([ar1_returns(N_OBS, rho=0.99, vol=1.0, seed=rng) for _ in range(3)])
    returns = ar1_returns(N_OBS + HORIZON, rho=0.0, seed=rng)
    forward = np.array([returns[t + 1 : t + 1 + HORIZON].sum() for t in range(N_OBS)])
    y = (forward > 0).astype(int)
    # Label i is known over bars [i, i + HORIZON].
    t1 = pd.Series(np.arange(N_OBS) + HORIZON, index=pd.RangeIndex(N_OBS))
    return x, y, t1


def _mean_accuracy(make_cv: Any) -> float:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    neighbors = pytest.importorskip("sklearn.neighbors")
    scores = []
    for seed in SEEDS:
        x, y, t1 = _no_skill_data(seed)
        model = neighbors.KNeighborsClassifier(n_neighbors=1)
        scores.append(sklearn_ms.cross_val_score(model, x, y, cv=make_cv(t1)).mean())
    return float(np.mean(scores))


# Tolerances from a 30-seed Monte Carlo study of single-seed accuracies with this exact
# setting (run when the test was written): shuffled K-fold mean 0.729, sd 0.020, min 0.687;
# PurgedKFold mean 0.495, sd 0.036; CombinatorialPurgedCV(6, 2) mean 0.496, sd 0.028.
# With the fixed seeds below: 0.736, 0.517 and 0.519. Averaging 4 seeds divides the sd by 2,
# so the bands below are >= 4 standard deviations wide (and the seeds are fixed anyway).


def test_shuffled_kfold_inflates_accuracy_on_unpredictable_labels() -> None:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    accuracy = _mean_accuracy(lambda _t1: sklearn_ms.KFold(5, shuffle=True, random_state=0))
    assert accuracy > 0.65


@pytest.mark.parametrize(
    "make_cv",
    [
        pytest.param(lambda t1: PurgedKFold(5, t1=t1, embargo=0.01), id="PurgedKFold"),
        pytest.param(lambda t1: CombinatorialPurgedCV(6, 2, t1=t1), id="CombinatorialPurgedCV"),
    ],
)
def test_purged_splitters_give_chance_accuracy(make_cv: Any) -> None:
    accuracy = _mean_accuracy(make_cv)
    assert 0.42 < accuracy < 0.58


def test_purging_removes_the_inflation() -> None:
    sklearn_ms = pytest.importorskip("sklearn.model_selection")
    shuffled = _mean_accuracy(lambda _t1: sklearn_ms.KFold(5, shuffle=True, random_state=0))
    purged = _mean_accuracy(lambda t1: PurgedKFold(5, t1=t1, embargo=0.01))
    # Expected gap about 0.23 (MC means above); 0.15 leaves > 4 sd of the 4-seed average.
    assert shuffled - purged > 0.15
