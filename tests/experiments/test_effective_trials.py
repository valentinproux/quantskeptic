"""Smoke, consistency and closed-form tests of the effective-trials experiment.

The experiment script lives outside the package (``experiments/``), so it is loaded from its
path. Configurations are small; the published numbers are in ``experiments/results/``.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import stats

from quantskeptic import (
    deflated_sharpe_ratio,
    deflated_sharpe_ratio_from_trials,
    effective_number_of_trials,
    expected_max_sharpe,
)

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "effective_trials.py"


@pytest.fixture(scope="module")
def et() -> ModuleType:
    spec = importlib.util.spec_from_file_location("effective_trials_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _config(et: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {"n_trials_values": (10,), "n_obs": 120, "n_reps": 4, "seed": 3}
    params.update(kwargs)
    return et.TrialsConfig(**params)


def test_simulate_correlation_structures(et: ModuleType) -> None:
    # 100 000 rows: SE of a sample correlation <= 3.2e-3; tolerance 0.015 (> 4.5 SE).
    config = _config(et, n_obs=100_000)
    rng = np.random.default_rng(0)
    eq = et.simulate(et.DEFAULT_STRUCTURES[1], 10, config, rng)
    corr = np.corrcoef(eq, rowvar=False)
    np.testing.assert_allclose(corr[~np.eye(10, dtype=bool)], 0.5, atol=0.015)
    clustered = et.simulate(et.DEFAULT_STRUCTURES[3], 10, config, rng)
    corr = np.corrcoef(clustered, rowvar=False)
    same = np.kron(np.eye(5), np.ones((2, 2))).astype(bool) & ~np.eye(10, dtype=bool)
    np.testing.assert_allclose(corr[same], 0.8, atol=0.015)
    np.testing.assert_allclose(
        corr[~np.kron(np.eye(5), np.ones((2, 2))).astype(bool)], 0.0, atol=0.015
    )
    np.testing.assert_allclose(clustered.std(axis=0), 0.01, rtol=0.02)
    with pytest.raises(ValueError, match="multiple of 5"):
        et.simulate(et.DEFAULT_STRUCTURES[3], 12, config, rng)
    with pytest.raises(ValueError, match="unknown structure kind"):
        et.simulate(et.Structure("x", "garch", 0.0), 10, config, rng)


def test_evaluate_uses_the_library(et: ModuleType) -> None:
    rng = np.random.default_rng(4)
    x = et.simulate(et.DEFAULT_STRUCTURES[2], 10, _config(et, n_obs=300), rng)
    got = et.evaluate(x, np.random.default_rng(5))
    assert tuple(got) == et.COUNTS
    sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1)
    best = int(np.argmax(sharpes))
    variance = float(np.var(sharpes, ddof=1))
    # Independent SR0: Bailey & López de Prado (2014), eq. for E[max] of N standard normals,
    # (1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)), times sqrt(V).
    gamma = 0.5772156649015329
    for name, (n, sr0, dsr) in got.items():
        expected_sr0 = math.sqrt(variance) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / n) + gamma * stats.norm.ppf(1 - 1 / (n * math.e))
        )
        assert sr0 == pytest.approx(expected_sr0, rel=1e-9)
        assert dsr == pytest.approx(deflated_sharpe_ratio(x[:, best], n, variance), rel=1e-12)
        if name == "raw M":
            assert n == 10
        elif name != "ONC":
            rule = et.RULES[name]
            assert n == math.ceil(effective_number_of_trials(x, rule))


def test_raw_count_matches_the_best_sharpe_on_equicorrelated_trials(et: ModuleType) -> None:
    # The premise of the study's main finding: with V measured across trials, a common
    # component is absent from V, so SR0(M, V) tracks the mean best Sharpe ratio. 300 samples
    # of M = 10, c = 0.5, T = 500: the best Sharpe ratio has a std of about sqrt(c / T) = 0.032,
    # so its mean has an SE of 0.0018; tolerance 0.007 also covers the approximation of
    # E[max] in SR0. (ONC is left out to keep the test fast.)
    config = _config(et, n_obs=500)
    rng = np.random.default_rng(6)
    best, sr0, sr0_galwey = [], [], []
    for _ in range(300):
        x = et.simulate(et.DEFAULT_STRUCTURES[1], 10, config, rng)
        result = deflated_sharpe_ratio_from_trials(x)
        best.append(result.sharpe_ratio)
        sr0.append(result.expected_max_sharpe)
        n_galwey = math.ceil(effective_number_of_trials(x, "galwey"))
        sr0_galwey.append(expected_max_sharpe(n_galwey, result.sr_variance))
    assert np.mean(sr0) == pytest.approx(np.mean(best), abs=0.007)
    # Galwey gives fewer trials (about 8), hence a lower benchmark in every sample.
    assert np.all(np.array(sr0_galwey) <= np.array(sr0))
    assert np.mean(sr0_galwey) < np.mean(best) - 0.002


def test_run_structure_and_reproducibility(et: ModuleType) -> None:
    config = _config(et, structures=et.DEFAULT_STRUCTURES[::3])
    rows = et.run(config)
    assert len(rows) == 2 * len(et.COUNTS)
    assert tuple(r.count for r in rows[: len(et.COUNTS)]) == et.COUNTS
    for row in rows:
        assert 1.0 <= row.mean_n_eff <= row.n_trials
        assert 0.0 <= row.median_dsr <= 1.0
        assert 0.0 <= row.false_positive_rate <= 1.0
    independent = {row.count: row for row in rows[: len(et.COUNTS)]}
    assert independent["raw M"].mean_n_eff == 10.0
    assert et.run(config) == rows


def test_summarize_table(et: ModuleType) -> None:
    config = _config(et, structures=et.DEFAULT_STRUCTURES[:1])
    text = et.summarize(et.run(config), config, elapsed=4.0)
    table = [line.split("|") for line in text.splitlines() if line.startswith("| independent")]
    assert [row[3].strip() for row in table] == list(et.COUNTS)
    assert [row[4].strip() for row in table[:1]] == ["10.0"]
    assert "Runtime: 4 s." in text
    assert "Reading the table:" in text


def test_wilson_interval_published_value(et: ModuleType) -> None:
    # Newcombe (1998), Table I, method 3: 81/263 -> [0.2553, 0.3662]; 0/10 -> [0, 0.2775].
    assert et.wilson_interval(81 / 263, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert et.wilson_interval(0.0, 10) == pytest.approx((0.0, 0.2775), abs=5e-5)


def test_main_output_directories(
    et: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --quick writes to --out-dir, or to a new temporary directory, never to RESULTS_DIR.
    tiny = functools.partial(
        et.TrialsConfig, n_trials_values=(5,), n_obs=60, structures=et.DEFAULT_STRUCTURES[:1]
    )
    monkeypatch.setattr(et, "TrialsConfig", tiny)
    et.main(["--quick", "--out-dir", str(tmp_path / "out")])
    report = tmp_path / "out" / "effective_trials.md"
    assert report.read_text(encoding="utf-8").startswith("# Effective number of trials")
    published = tmp_path / "results"
    published.mkdir()
    monkeypatch.setattr(et, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    et.main(["--quick"])
    assert list(published.iterdir()) == []
    assert list((tmp_path / "tmp").glob("effective_trials-*/*.md"))
    assert et._output_dir(None, False) == published
