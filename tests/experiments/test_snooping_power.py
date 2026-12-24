"""Smoke, consistency and calibration tests of the data-snooping power experiment.

The experiment script lives outside the package (``experiments/``), so it is loaded from its
path. Configurations are small; the published numbers are in ``experiments/results/``.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy import stats

from quantskeptic import (
    adjust_pvalues,
    deflated_sharpe_ratio_from_trials,
    reality_check,
    stepm,
    superior_predictive_ability,
)

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "snooping_power.py"


@pytest.fixture(scope="module")
def sp() -> ModuleType:
    spec = importlib.util.spec_from_file_location("snooping_power_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _config(sp: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {
        "n_obs": 120,
        "n_strategies": 6,
        "correlations": (0.0, 0.8),
        "n_edges_values": (0, 2),
        "n_reps": 6,
        "n_bootstrap": 50,
        "seed": 3,
    }
    params.update(kwargs)
    return sp.SnoopingConfig(**params)


def test_simulate_adds_the_edge_to_the_first_columns(sp: ModuleType) -> None:
    # 200 000 rows: SE of a per-period Sharpe ratio 2.2e-3 and of a correlation < 2.2e-3;
    # tolerances of ~5 SE.
    config = _config(sp, n_obs=200_000, edge=0.1)
    x = sp.simulate(config, 0.6, 2, np.random.default_rng(0))
    sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1)
    np.testing.assert_allclose(sharpes, [0.1, 0.1, 0, 0, 0, 0], atol=0.011)
    corr = np.corrcoef(x, rowvar=False)
    np.testing.assert_allclose(corr[~np.eye(6, dtype=bool)], 0.6, atol=0.011)


def test_claims_use_the_library_procedures(sp: ModuleType) -> None:
    config = _config(sp, n_obs=300, n_bootstrap=200)
    x = sp.simulate(config, 0.3, 2, np.random.default_rng(1))
    x[:, 0] += 0.003  # a clear edge, so that every procedure has something to claim
    got = sp.claims(x, config, np.random.default_rng(2))
    assert tuple(got) == sp.METHODS
    # Independent p-values: one-sided t-test of the mean with the Sharpe-ratio t-statistic.
    sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1)
    pvalues = stats.norm.sf(np.sqrt(300) * sharpes)
    for name, method in (("Bonferroni", "bonferroni"), ("Holm", "holm"), ("BHY", "bhy")):
        np.testing.assert_array_equal(got[name], adjust_pvalues(pvalues, method) <= 0.05)
    np.testing.assert_array_equal(got["Sidak"], adjust_pvalues(pvalues, "sidak") <= 0.05)
    seed = int(np.random.default_rng(2).integers(2**63))
    rc = reality_check(x, n_bootstrap=200, seed=seed)
    spa = superior_predictive_ability(x, n_bootstrap=200, seed=seed)
    for name, result in (("Reality Check", rc), ("SPA", spa)):
        expected = np.zeros(6, dtype=bool)
        expected[result.best_index] = result.pvalue <= 0.05
        np.testing.assert_array_equal(got[name], expected)
    np.testing.assert_array_equal(got["StepM"], stepm(x, n_bootstrap=200, seed=seed).rejected)
    dsr = deflated_sharpe_ratio_from_trials(x)
    assert got["DSR"].sum() == (dsr.deflated_sharpe_ratio > 0.95)
    assert got["Bonferroni"][0]
    assert got["StepM"][0]


def test_run_structure_rates_and_reproducibility(sp: ModuleType) -> None:
    config = _config(sp)
    rows = sp.run(config)
    assert len(rows) == 2 * 2 * len(sp.METHODS)
    assert tuple(r.method for r in rows[: len(sp.METHODS)]) == sp.METHODS
    for row in rows:
        assert 0.0 <= row.mean_fdp <= row.fwer <= 1.0  # FDP > 0 implies a false claim
        if row.n_edges == 0:
            assert row.any_true is None
            assert row.mean_share_true is None
        else:
            assert row.mean_share_true is not None
            assert 0.0 <= row.mean_share_true <= row.any_true <= 1.0
    # Bonferroni claims a subset of Holm's claims on every sample, so its rates are lower.
    by_key = {(r.correlation, r.n_edges, r.method): r for r in rows}
    for c in config.correlations:
        holm, bonf = by_key[(c, 2, "Holm")], by_key[(c, 2, "Bonferroni")]
        assert bonf.fwer <= holm.fwer
        assert bonf.mean_share_true <= holm.mean_share_true
    assert sp.run(config) == rows


def test_bonferroni_size_is_nominal_on_independent_strategies(sp: ModuleType) -> None:
    # 400 samples of N = 10 independent Gaussian strategies, T = 250. The Bonferroni FWER is
    # 1 - (1 - 0.005)^10 = 4.89 % in the limit (Sidak's identity); SE of a rate of 5 % over
    # 400 samples is 1.1 %, tolerance 3.5 SE. The DSR is far more conservative (< 2 %).
    config = _config(
        sp,
        n_obs=250,
        n_strategies=10,
        correlations=(0.0,),
        n_edges_values=(0,),
        n_reps=400,
        n_bootstrap=2,
        seed=11,
    )
    rows = {row.method: row for row in sp.run(config)}
    assert rows["Bonferroni"].fwer == pytest.approx(1 - 0.995**10, abs=0.04)
    assert rows["DSR"].fwer < 0.02


def test_summarize_table(sp: ModuleType) -> None:
    config = _config(sp, correlations=(0.5,))
    size_rows = [sp.SizeRow(100, 0.2, 200, 0.05, 0.06, 0.17)]
    text = sp.summarize(sp.run(config), size_rows, config, elapsed=3.0)
    table = [line.split("|") for line in text.splitlines() if line.startswith("| 0.5 |")]
    assert [row[3].strip() for row in table] == list(sp.METHODS) * 2
    assert [row[6].strip() for row in table[: len(sp.METHODS)]] == ["—"] * len(sp.METHODS)
    assert "Runtime: 3 s." in text
    assert "## Reading the tables" in text
    size_line = next(line for line in text.splitlines() if line.startswith("| 100 | 0.2 |"))
    assert [cell.split()[0] for cell in size_line.split("|")[3:6]] == ["5.0%", "6.0%", "17.0%"]


def test_run_size_structure_and_reproducibility(sp: ModuleType) -> None:
    # Restudentizing lowers the size on short samples; 60 samples only bound it loosely, but
    # both tests see the same resamples, so the ordering is stable (0.07 against 0.23 here).
    config = _config(
        sp, n_strategies=10, n_reps=60, n_bootstrap=99, size_n_obs=(60,), size_rhos=(0.0, 0.2)
    )
    rows = sp.run_size(config)
    assert [(r.n_obs, r.rho, r.n_reps) for r in rows] == [(60, 0.0, 60), (60, 0.2, 60)]
    assert all(0.0 <= r.reality_check <= 1.0 for r in rows)
    assert sum(r.spa for r in rows) < sum(r.spa_fixed for r in rows)
    assert sp.run_size(config) == rows


def test_wilson_interval_published_value(sp: ModuleType) -> None:
    # Newcombe (1998), Table I, method 3: 81/263 -> [0.2553, 0.3662]; 0/10 -> [0, 0.2775].
    assert sp.wilson_interval(81 / 263, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert sp.wilson_interval(0.0, 10) == pytest.approx((0.0, 0.2775), abs=5e-5)


def test_main_output_directories(
    sp: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --quick writes to --out-dir, or to a new temporary directory, never to RESULTS_DIR.
    tiny = functools.partial(
        sp.SnoopingConfig,
        n_obs=60,
        n_strategies=4,
        correlations=(0.0,),
        n_edges_values=(1,),
        size_n_obs=(60,),
        size_rhos=(0.0,),
    )
    monkeypatch.setattr(sp, "SnoopingConfig", tiny)
    sp.main(["--quick", "--out-dir", str(tmp_path / "out")])
    report = tmp_path / "out" / "snooping_power.md"
    assert report.read_text(encoding="utf-8").startswith("# Size and power of data-snooping")
    published = tmp_path / "results"
    published.mkdir()
    monkeypatch.setattr(sp, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    sp.main(["--quick"])
    assert list(published.iterdir()) == []
    assert list((tmp_path / "tmp").glob("snooping_power-*/*.md"))
    assert sp._output_dir(None, False) == published
