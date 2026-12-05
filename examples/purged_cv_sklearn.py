"""Leakage-free cross-validation of a scikit-learn model on overlapping labels.

Labels are the sign of the next 20 returns of a series that the features know nothing
about, so the true accuracy of any model is 50 %. Neighbouring labels share 19 of their 20
returns: shuffled K-fold leaks them across folds, purged splitters do not. The last part
rebuilds full-length out-of-sample backtest paths with Combinatorial Purged CV.

Requires the sklearn extra. Run: python examples/purged_cv_sklearn.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from quantskeptic import CombinatorialPurgedCV, PurgedKFold, WalkForwardSplit, ar1_returns

N_OBS, HORIZON = 2000, 20
rng = np.random.default_rng(0)

# Persistent features (AR(1), rho = 0.99) and unpredictable, overlapping labels.
x = np.column_stack([ar1_returns(N_OBS, rho=0.99, vol=1.0, seed=rng) for _ in range(3)])
noise = ar1_returns(N_OBS + HORIZON, rho=0.0, seed=rng)
y = np.array([noise[t + 1 : t + 1 + HORIZON].sum() > 0 for t in range(N_OBS)], dtype=int)
t1 = pd.Series(np.arange(N_OBS) + HORIZON)  # label t is only known at bar t + HORIZON

model = KNeighborsClassifier(n_neighbors=1)
schemes = {
    "KFold, shuffled (leaks)": KFold(5, shuffle=True, random_state=0),
    "PurgedKFold, 1 % embargo": PurgedKFold(n_splits=5, t1=t1, embargo=0.01),
    "CombinatorialPurgedCV(6, 2)": CombinatorialPurgedCV(6, 2, t1=t1, embargo=0.01),
    "WalkForwardSplit, purged": WalkForwardSplit(n_splits=5, t1=t1),
}
print("Cross-validated accuracy (truth: 0.50)")
for name, cv in schemes.items():
    print(f"  {name:<30}{cross_val_score(model, x, y, cv=cv).mean():.3f}")

# CPCV backtest paths: each of the C(6, 2) = 15 splits predicts 2 of the 6 groups; the
# predictions are stitched into phi = C(5, 1) = 5 full-length out-of-sample paths.
cpcv = CombinatorialPurgedCV(6, 2, t1=t1, embargo=0.01)
predictions = []
for train, test in cpcv.split(x):
    predictions.append(model.fit(x[train], y[train]).predict(x[test]))
paths = cpcv.assemble_paths(predictions)  # shape (N_OBS, phi)
accuracy = (paths == y[:, None]).mean(axis=0)
print(f"\n{cpcv.get_n_paths()} CPCV backtest paths, accuracy per path:")
print("  " + "  ".join(f"{a:.3f}" for a in accuracy))
