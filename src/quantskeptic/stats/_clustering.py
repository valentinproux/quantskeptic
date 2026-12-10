"""Optimal Number of Clusters (ONC) of a correlation matrix (private).

López de Prado & Lewis (2019); López de Prado (2020), Machine Learning for Asset Managers,
ch. 4, snippets 4.1 (base clustering) and 4.2 (top-level recursion). Self-contained NumPy
k-means and silhouette (scikit-learn is an optional dependency, D32).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

__all__ = ["optimal_number_of_clusters"]

IntArray = npt.NDArray[np.intp]
FloatArray = npt.NDArray[np.float64]

#: k-means restarts per number of clusters (snippet 4.1: ``n_init=10``).
_N_INIT = 10
#: Squared angular distances below this are rounding of a correlation of 1.
_ROUNDING_D2 = 1e-12
#: Lloyd iterations per k-means run (scikit-learn's default ``max_iter``).
_MAX_ITER = 300


def optimal_number_of_clusters(corr: FloatArray, rng: np.random.Generator) -> list[IntArray]:
    """Clusters of the ``M`` variables of a correlation matrix by ONC (``M >= 3``).

    Returns the clusters as sorted index arrays, ordered by their smallest index. A single
    cluster is returned only when all variables are perfectly correlated.
    """
    # Snippet 4.1: the observation matrix is the angular distance d = sqrt((1 - rho) / 2);
    # k-means and the silhouette treat its rows as points of R^M (Euclidean distance).
    # d^2 below _ROUNDING_D2 is rounding of rho = 1 (~1e-16), which sqrt would inflate to
    # ~1e-8 distances that k-means splits: such pairs are identical trials (D32).
    d2 = (1.0 - corr) / 2.0
    x = np.sqrt(np.where(d2 < _ROUNDING_D2, 0.0, d2))
    clusters = _cluster_top(x, np.arange(x.shape[0], dtype=np.intp), rng)
    return sorted((np.sort(c) for c in clusters), key=lambda c: int(c[0]))


def _cluster_top(x: FloatArray, idx: IntArray, rng: np.random.Generator) -> list[IntArray]:
    """Snippet 4.2 on the variables ``idx`` (positions in the full matrix ``x``)."""
    sub = x[np.ix_(idx, idx)]
    labels = _cluster_base(sub, max_clusters=idx.size - 1, rng=rng)
    clusters = [idx[labels == g] for g in range(int(labels.max()) + 1)]
    silhouette = _silhouette_samples(_pairwise(sub), labels)
    tstats = np.array([_tstat(silhouette[labels == g]) for g in range(len(clusters))])
    tstat_mean = _mean(tstats)
    # NaN (perfect and anti-perfect clusters together) compares False: nothing is redone.
    redo = [g for g in range(len(clusters)) if tstats[g] < tstat_mean]
    # Snippet 4.2 stops when at most one cluster is below the mean. Two or more clusters
    # below it hold at least 3 variables unless both are singletons, which the book's code
    # cannot re-cluster (k-means is tried for 2..n - 1 clusters): kept as they are (D32).
    if len(redo) <= 1:
        return clusters
    keys_redo = np.sort(np.concatenate([clusters[g] for g in redo]))
    if keys_redo.size < 3:
        return clusters
    kept = [clusters[g] for g in range(len(clusters)) if g not in redo]
    new_clusters = kept + _cluster_top(x, keys_redo, rng)
    # The new partition of idx is kept only if its mean cluster t-stat beats the mean t-stat
    # of the re-clustered ones (snippet 4.2, makeNewOutputs and the final comparison).
    new_labels = np.empty(idx.size, dtype=np.intp)
    position = {int(v): i for i, v in enumerate(idx)}
    for g, members in enumerate(new_clusters):
        new_labels[[position[int(v)] for v in members]] = g
    new_silhouette = _silhouette_samples(_pairwise(sub), new_labels)
    new_mean = _mean(
        np.array([_tstat(new_silhouette[new_labels == g]) for g in range(len(new_clusters))])
    )
    redo_mean = _mean(tstats[redo])
    return new_clusters if new_mean > redo_mean else clusters


def _mean(values: FloatArray) -> float:
    """Mean that may be ``±inf`` or NaN (``inf - inf``) without a warning."""
    with np.errstate(invalid="ignore"):
        return float(np.mean(values))


def _cluster_base(x: FloatArray, max_clusters: int, rng: np.random.Generator) -> IntArray:
    """Snippet 4.1: best k-means partition (2 <= k <= max_clusters) by silhouette t-stat."""
    distances = _pairwise(x)
    sq_distances = distances * distances
    best_labels: IntArray | None = None
    best_q = -math.inf
    for _ in range(_N_INIT):
        for k in range(2, max_clusters + 1):
            labels = _kmeans(x, sq_distances, k, rng)
            q = _tstat(_silhouette_samples(distances, labels))
            # Strict improvement keeps the first of equally good partitions (snippet 4.1).
            if best_labels is None or q > best_q:
                best_labels, best_q = labels, q
    assert best_labels is not None  # max_clusters >= 2
    return best_labels


def _tstat(values: FloatArray) -> float:
    """``mean / std`` (``ddof = 0``, as ``np.std`` in the book) of silhouette coefficients.

    A zero spread gives ``+inf`` for a positive mean (a perfect cluster), ``-inf`` for a
    negative one and 0 for a zero mean (singletons, whose silhouette is 0); the book's
    code divides by zero there (D32).
    """
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std > 1e-12 * max(1.0, abs(mean)):
        return mean / std
    if abs(mean) <= 1e-12:
        return 0.0
    return math.copysign(math.inf, mean)


def _pairwise(x: FloatArray) -> FloatArray:
    """Euclidean distances between the rows of ``x``."""
    sq = np.einsum("ij,ij->i", x, x)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    d = np.sqrt(np.clip(d2, 0.0, None))
    np.fill_diagonal(d, 0.0)
    return np.asarray(d, dtype=np.float64)


def _silhouette_samples(distances: FloatArray, labels: IntArray) -> FloatArray:
    """Silhouette coefficients (Rousseeuw 1987); 0 for members of singleton clusters.

    ``a_i`` = mean distance to the other members of its cluster, ``b_i`` = smallest mean
    distance to the members of another cluster, ``s_i = (b_i - a_i) / max(a_i, b_i)``
    (scikit-learn's ``silhouette_samples`` conventions, including ``0`` when ``a = b = 0``).
    """
    n_clusters = int(labels.max()) + 1
    if n_clusters == 1:
        # k-means cannot split identical rows (all trials perfectly correlated); the
        # silhouette is undefined for one cluster (scikit-learn raises), counted as 0.
        return np.zeros(labels.size)
    onehot = np.zeros((labels.size, n_clusters))
    onehot[np.arange(labels.size), labels] = 1.0
    sizes = onehot.sum(axis=0)
    sums = distances @ onehot  # sum of distances from each point to each cluster
    own = labels
    own_size = sizes[own]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = sums[np.arange(labels.size), own] / (own_size - 1.0)
        means = sums / sizes
    means[np.arange(labels.size), own] = np.inf
    means[:, sizes == 0] = np.inf
    b = means.min(axis=1)
    denom = np.maximum(a, b)
    s = np.zeros(labels.size)
    ok = (own_size > 1) & (denom > 0)
    s[ok] = (b[ok] - a[ok]) / denom[ok]
    return s


def _kmeans(x: FloatArray, sq_distances: FloatArray, k: int, rng: np.random.Generator) -> IntArray:
    """Lloyd's k-means with k-means++ seeding; labels renumbered ``0..k'-1`` by first use.

    An empty cluster is re-seeded at the point farthest from its centre (scikit-learn
    relocates empty clusters the same way). Iterations stop when the labels no longer
    change or, as in scikit-learn, when the total squared shift of the centres is at most
    ``1e-4`` times the mean variance of the columns of ``x`` (without it, relocations made
    Lloyd cycle until ``_MAX_ITER`` on near-duplicate rows, D32).
    """
    n = x.shape[0]
    tol = 1e-4 * float(np.mean(np.var(x, axis=0)))
    centres = x[_kmeans_plus_plus(sq_distances, k, rng)]
    labels = np.full(n, -1, dtype=np.intp)
    for _ in range(_MAX_ITER):
        d2 = _sq_distances(x, centres)
        new_labels = np.argmin(d2, axis=1).astype(np.intp)
        counts = np.bincount(new_labels, minlength=k)
        for g in np.flatnonzero(counts == 0):
            far = int(np.argmax(d2[np.arange(n), new_labels]))
            if counts[new_labels[far]] <= 1 or d2[far, new_labels[far]] <= tol:
                # Every point already sits on its centre (fewer distinct rows than k):
                # moving one would only make Lloyd cycle; keep the empty cluster.
                break
            counts[new_labels[far]] -= 1
            new_labels[far] = g
            counts[g] = 1
            d2[far, :] = 0.0
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        onehot = np.zeros((k, n))
        onehot[labels, np.arange(n)] = 1.0
        sizes = onehot.sum(axis=1)
        filled = sizes > 0  # an empty cluster (duplicate rows only) keeps its centre
        new_centres = centres.copy()
        new_centres[filled] = (onehot[filled] @ x) / sizes[filled, None]
        shift = float(np.sum((new_centres - centres) ** 2))
        centres = new_centres
        if shift <= tol:
            break
    _, renumbered = np.unique(labels, return_inverse=True)
    return renumbered.astype(np.intp)


def _kmeans_plus_plus(sq_distances: FloatArray, k: int, rng: np.random.Generator) -> IntArray:
    """Greedy k-means++ seeding, as scikit-learn's ``KMeans`` used by the book.

    Each new centre is the best (lowest resulting inertia) of ``2 + floor(ln k)``
    candidates drawn with probability proportional to the squared distance to the nearest
    centre (Arthur & Vassilvitskii 2007, greedy variant). Plain k-means++ (one candidate)
    merged blocks of a 10-block structure noticeably more often (D32). The centres are data
    points, so their squared distances are read from ``sq_distances`` (rows of ``x``).
    Returns the row indices of the ``k`` initial centres.
    """
    n = sq_distances.shape[0]
    n_trials = 2 + int(math.log(k))
    picks = np.empty(k, dtype=np.intp)
    picks[0] = rng.integers(n)
    closest = sq_distances[picks[0]].copy()
    for g in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:  # every point already coincides with a centre
            candidates = rng.integers(n, size=n_trials)
        else:
            candidates = rng.choice(n, size=n_trials, p=closest / total)
        candidate_closest = np.minimum(closest[None, :], sq_distances[candidates])
        best = int(np.argmin(candidate_closest.sum(axis=1)))
        picks[g] = candidates[best]
        closest = candidate_closest[best]
    return picks


def _sq_distances(x: FloatArray, centres: FloatArray) -> FloatArray:
    d2 = (
        np.einsum("ij,ij->i", x, x)[:, None]
        + np.einsum("ij,ij->i", centres, centres)[None, :]
        - 2.0 * (x @ centres.T)
    )
    return np.asarray(np.clip(d2, 0.0, None), dtype=np.float64)
