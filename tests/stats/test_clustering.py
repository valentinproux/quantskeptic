"""Tests of the private ONC building blocks (M7.6, D32)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import quantskeptic.stats._clustering as onc

# ---------------------------------------------------------------- silhouette


def _silhouette_by_definition(points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rousseeuw (1987) by double loop: a(i), b(i), s(i); 0 for singletons."""
    n = len(labels)
    out = np.zeros(n)
    for i in range(n):
        dist = [math.dist(points[i], points[j]) for j in range(n)]
        own = [dist[j] for j in range(n) if labels[j] == labels[i] and j != i]
        if not own:
            continue
        a = sum(own) / len(own)
        b = min(
            np.mean([dist[j] for j in range(n) if labels[j] == g])
            for g in set(labels.tolist())
            if g != labels[i]
        )
        out[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return out


@pytest.mark.parametrize("seed", range(4))
def test_silhouette_matches_the_definition(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(17, 5))
    labels = rng.integers(0, 4, size=17)
    labels[0] = 4  # a singleton cluster
    labels = np.unique(labels, return_inverse=True)[1]
    got = onc._silhouette_samples(onc._pairwise(points), labels)
    np.testing.assert_allclose(got, _silhouette_by_definition(points, labels), atol=1e-12)


def test_silhouette_matches_scikit_learn() -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(7)
    points = np.vstack([rng.normal(c, 0.3, size=(8, 3)) for c in (0.0, 2.0, 5.0)])
    points = np.vstack([points, [[9.0, 9.0, 9.0]]])  # singleton
    labels = np.repeat([0, 1, 2, 3], [8, 8, 8, 1])
    got = onc._silhouette_samples(onc._pairwise(points), labels)
    np.testing.assert_allclose(got, metrics.silhouette_samples(points, labels), atol=1e-12)


def test_silhouette_of_a_single_cluster_is_zero() -> None:
    assert np.all(onc._silhouette_samples(np.zeros((3, 3)), np.zeros(3, dtype=np.intp)) == 0)


def test_tstat_conventions() -> None:
    assert onc._tstat(np.array([0.5, 0.7, 0.9])) == pytest.approx(0.7 / np.std([0.5, 0.7, 0.9]))
    assert onc._tstat(np.array([1.0, 1.0])) == math.inf  # perfect cluster
    assert onc._tstat(np.array([-0.2, -0.2])) == -math.inf
    assert onc._tstat(np.array([0.0])) == 0.0  # singleton


# ---------------------------------------------------------------- k-means


def test_kmeans_recovers_separated_blobs() -> None:
    rng = np.random.default_rng(3)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    points = np.vstack([rng.normal(c, 0.5, size=(15, 2)) for c in centres])
    truth = np.repeat(np.arange(4), 15)
    sq = onc._pairwise(points) ** 2
    for seed in range(5):
        labels = onc._kmeans(points, sq, 4, np.random.default_rng(seed))
        # Same partition up to renumbering: a bijection between labels and truth.
        pairs = set(zip(labels.tolist(), truth.tolist(), strict=True))
        assert len(pairs) == 4


def test_kmeans_with_fewer_distinct_rows_than_clusters_terminates() -> None:
    # 3 distinct rows, k = 5: at most 3 clusters, and no Lloyd cycling (D32).
    points = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 4, axis=0)
    sq = onc._pairwise(points) ** 2
    labels = onc._kmeans(points, sq, 5, np.random.default_rng(0))
    assert labels.max() + 1 == 3
    assert len(set(zip(labels.tolist(), np.repeat([0, 1, 2], 4).tolist(), strict=True))) == 3


def _three_blobs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    return np.vstack([rng.normal(c, 0.5, size=(6, 2)) for c in centres]), np.repeat([0, 1, 2], 6)


def test_kmeans_relocates_an_empty_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two initial centres on the same point: the second gets no point and is re-seeded at
    # the point farthest from its centre (scikit-learn's rule); Lloyd then finds the blobs.
    points, truth = _three_blobs()
    monkeypatch.setattr(onc, "_kmeans_plus_plus", lambda sq, k, rng: np.array([0, 0, 1]))
    labels = onc._kmeans(points, onc._pairwise(points) ** 2, 3, np.random.default_rng(0))
    assert len(set(zip(labels.tolist(), truth.tolist(), strict=True))) == 3


def test_kmeans_stops_at_the_iteration_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # One Lloyd step from three centres inside the first blob: a valid labelling is still
    # returned when the cap is reached before convergence.
    points, _ = _three_blobs()
    monkeypatch.setattr(onc, "_MAX_ITER", 1)
    monkeypatch.setattr(onc, "_kmeans_plus_plus", lambda sq, k, rng: np.array([0, 1, 2]))
    labels = onc._kmeans(points, onc._pairwise(points) ** 2, 3, np.random.default_rng(0))
    assert labels.shape == (18,)
    assert set(labels.tolist()) <= {0, 1, 2}


def test_kmeans_plus_plus_on_identical_rows() -> None:
    picks = onc._kmeans_plus_plus(np.zeros((4, 4)), 3, np.random.default_rng(0))
    assert picks.shape == (3,)
    assert np.all((picks >= 0) & (picks < 4))


def test_kmeans_plus_plus_picks_distinct_points_when_it_can() -> None:
    rng = np.random.default_rng(1)
    points = rng.normal(size=(30, 3))
    sq = onc._pairwise(points) ** 2
    for seed in range(10):
        picks = onc._kmeans_plus_plus(sq, 8, np.random.default_rng(seed))
        assert len(set(picks.tolist())) == 8  # a chosen point has probability 0


# ---------------------------------------------------------------- top-level recursion


def _stub_base(monkeypatch: pytest.MonkeyPatch, partitions: dict[int, list[int]]) -> None:
    """Make the base clustering return a fixed partition for each sub-problem size."""

    def base(x: np.ndarray, max_clusters: int, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(partitions[x.shape[0]], dtype=np.intp)

    monkeypatch.setattr(onc, "_cluster_base", base)


def _square(points: list[float]) -> np.ndarray:
    """Square observation matrix |p_i - p_j| of 1-D points (ONC slices rows and columns)."""
    p = np.asarray(points)
    return np.abs(p[:, None] - p[None, :])


def _tstats(x: np.ndarray, labels: list[int]) -> np.ndarray:
    lab = np.asarray(labels, dtype=np.intp)
    s = onc._silhouette_samples(onc._pairwise(x), lab)
    return np.array([onc._tstat(s[lab == g]) for g in range(lab.max() + 1)])


def test_recursion_keeps_two_singletons_below_the_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    # Clusters {0, 1} (perfect, t = +inf) and singletons {2}, {3} (t = 0): both singletons
    # are below the mean but cannot be re-clustered (2 variables), so the base is kept.
    x = _square([0.0, 0.0, 5.0, 9.0])
    np.testing.assert_array_equal(_tstats(x, [0, 0, 1, 2]), [math.inf, 0.0, 0.0])
    _stub_base(monkeypatch, {4: [0, 0, 1, 2]})
    clusters = onc._cluster_top(x, np.arange(4), np.random.default_rng(0))
    assert [c.tolist() for c in clusters] == [[0, 1], [2], [3]]


def test_recursion_accepts_a_better_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    # Re-clustering the 7 variables of the two loose clusters separates the pairs
    # {2, 3}, {4, 5} from {6, 7, 8}; the new partition has a higher mean t-stat.
    # Top level: a tight pair, then two loose clusters (below the mean t-stat).
    top_labels = [0, 0, 1, 1, 1, 1, 2, 2, 2]
    x = _square([0.0, 0.1, 10.0, 10.1, 20.0, 20.1, 30.0, 30.5, 31.0])
    top = _tstats(x, top_labels)
    assert top[0] > top.mean() > max(top[1], top[2])
    better = [0, 0, 1, 1, 2, 2, 3, 3, 3]
    assert _tstats(x, better).mean() > top[1:].mean()
    _stub_base(monkeypatch, {9: top_labels, 7: [0, 0, 1, 1, 2, 2, 2]})
    clusters = onc._cluster_top(x, np.arange(9), np.random.default_rng(0))
    assert sorted(c.tolist() for c in clusters) == [[0, 1], [2, 3], [4, 5], [6, 7, 8]]


def test_recursion_rejects_a_worse_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    # Top level {0, 1}, {2, 3, 4}, {5, 6}: the first two are below the mean t-stat. The
    # stubbed re-clustering of their 5 variables interleaves them ({0, 2, 4}, {1, 3}); the
    # new mean t-stat (over all clusters, snippet 4.2) does not beat the mean of the two
    # re-clustered ones, so the top-level partition is returned. Configuration found by
    # an exhaustive search over 2-way splits (the kept tight clusters usually win).
    points = [0.3, 1.8, 3.0, 4.2, 5.4, 7.3, 8.6]
    top_labels = [0, 0, 1, 1, 1, 2, 2]
    x = _square(points)
    top = _tstats(x, top_labels)
    assert max(top[0], top[1]) < top.mean() < top[2]
    worse = [1, 2, 1, 2, 1, 0, 0]
    assert _tstats(x, worse).mean() <= top[:2].mean()
    _stub_base(monkeypatch, {7: top_labels, 5: [0, 1, 0, 1, 0]})
    clusters = onc._cluster_top(x, np.arange(7), np.random.default_rng(0))
    assert [c.tolist() for c in clusters] == [[0, 1], [2, 3, 4], [5, 6]]
