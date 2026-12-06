"""Smoke and consistency tests of the mining-noise experiment (M5.3).

The experiment script lives outside the package (``experiments/``), so it is loaded from its
path. Configurations are tiny: these tests check the plumbing and the invariants of the
study, not its statistical conclusions (those are in ``experiments/results/``).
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

from quantskeptic import (
    deflated_sharpe_ratio_from_trials,
    gaussian_returns,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    random_signal_strategies,
    sharpe_ratio,
)

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "mining_noise.py"


@pytest.fixture(scope="module")
def mining() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mining_noise_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _tiny(mining: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {
        "n_values": (1, 5, 20),
        "n_markets": 3,
        "n_is": 240,
        "n_oos": 120,
        "max_window": 20,
        "n_blocks": 4,
        "seed": 7,
    }
    params.update(kwargs)
    return mining.MiningNoiseConfig(**params)


@pytest.fixture(scope="module")
def results(mining: ModuleType) -> Any:
    return mining.run(_tiny(mining))


def test_shapes_and_ranges(results: Any) -> None:
    for name in ("best_is_sharpe", "oos_sharpe", "naive_psr", "dsr", "expected_max_sharpe"):
        a = getattr(results, name)
        assert a.shape == (3, 3)
        assert np.isfinite(a).all()
    for name in ("naive_psr", "dsr"):
        a = getattr(results, name)
        assert ((a >= 0) & (a <= 1)).all()
    pbo = results.pbo
    assert np.isnan(pbo[:, 0]).all()  # undefined for a single rule
    assert ((pbo[:, 1:] >= 0) & (pbo[:, 1:] <= 1)).all()


def test_nested_search_properties(results: Any) -> None:
    # The first n rules are a subset of the first n' > n rules: the best IS Sharpe ratio
    # cannot decrease with N, and the naive PSR follows it (same moments up to selection).
    best = results.best_is_sharpe
    assert (np.diff(best, axis=1) >= 0).all()
    # N = 1: SR_0 = 0, so the DSR is the PSR against 0 (METHODS §7).
    np.testing.assert_allclose(results.dsr[:, 0], results.naive_psr[:, 0], rtol=1e-12)
    np.testing.assert_array_equal(results.expected_max_sharpe[:, 0], 0.0)
    # SR_0 increases with N for a given market only through log N and V; it is positive.
    assert (results.expected_max_sharpe[:, 1:] > 0).all()


def test_matches_direct_computation(mining: ModuleType) -> None:
    # Independent re-implementation of one market of the study with the library calls,
    # following the seeding scheme documented in run().
    config = _tiny(mining, n_markets=1)
    res = mining.run(config)
    rng = np.random.default_rng(np.random.SeedSequence(7).spawn(1)[0])
    warmup = 19
    market = gaussian_returns(warmup + 240 + 120, vol=0.01, seed=rng)
    strat = random_signal_strategies(market, 20, max_window=20, seed=rng)[warmup:]
    is_r, oos_r = strat[:240], strat[240:]
    ann = math.sqrt(252)
    for j, n in enumerate((1, 5, 20)):
        sharpes = [sharpe_ratio(is_r[:, k]) for k in range(n)]
        best = int(np.argmax(sharpes))
        assert res.best_is_sharpe[0, j] == pytest.approx(sharpes[best] * ann, rel=1e-12)
        assert res.oos_sharpe[0, j] == pytest.approx(sharpe_ratio(oos_r[:, best]) * ann)
        assert res.naive_psr[0, j] == pytest.approx(probabilistic_sharpe_ratio(is_r[:, best]))
        dsr = deflated_sharpe_ratio_from_trials(is_r[:, :n]).deflated_sharpe_ratio
        assert res.dsr[0, j] == pytest.approx(dsr)
        if n >= 2:
            pbo = probability_of_backtest_overfitting(is_r[:, :n], n_blocks=4).pbo
            assert res.pbo[0, j] == pytest.approx(pbo)


def test_reproducible_and_market_seeds_independent_of_count(mining: ModuleType) -> None:
    a = mining.run(_tiny(mining, n_markets=2))
    b = mining.run(_tiny(mining, n_markets=3))
    # Market i uses the i-th child seed whatever the number of markets.
    np.testing.assert_array_equal(a.best_is_sharpe, b.best_is_sharpe[:2])
    np.testing.assert_array_equal(a.oos_sharpe, b.oos_sharpe[:2])
    c = mining.run(_tiny(mining, n_markets=2))
    np.testing.assert_array_equal(a.dsr, c.dsr)


def test_summarize_table(mining: ModuleType, results: Any) -> None:
    text = mining.summarize(results, elapsed=1.0)
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert [row.split("|")[1].strip() for row in rows] == ["1", "5", "20"]
    assert rows[0].split("|")[7].strip() == "—"  # no PBO for N = 1
    assert "Runtime: 1 s." in text


def test_plot_and_main_write_outputs(
    mining: ModuleType, results: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    paths = mining.plot(results, tmp_path)
    assert [p.name for p in paths] == ["mining_noise_sharpe.png", "mining_noise_diagnostics.png"]
    assert all(p.stat().st_size > 0 for p in paths)
    # main() with a tiny configuration in place of the published one.
    tiny = functools.partial(
        mining.MiningNoiseConfig,
        n_values=(1, 5),
        n_is=120,
        n_oos=60,
        max_window=10,
        n_blocks=4,
    )
    monkeypatch.setattr(mining, "MiningNoiseConfig", tiny)
    out = tmp_path / "out"
    mining.main(["--quick", "--out-dir", str(out)])
    assert sorted(p.name for p in out.iterdir()) == [
        "mining_noise.md",
        "mining_noise_diagnostics.png",
        "mining_noise_sharpe.png",
    ]
    assert (out / "mining_noise.md").read_text(encoding="utf-8").startswith("# Mining noise")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(float("nan"), "—"), (-0.004, "0.00"), (-0.005001, "-0.01"), (1.234, "1.23"), (0.0, "0.00")],
)
def test_format_number(mining: ModuleType, value: float, expected: str) -> None:
    assert mining._fmt(value) == expected


def test_quick_run_without_out_dir_leaves_results_untouched(
    mining: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R2026-49.3: a smoke run must not overwrite the committed results. RESULTS_DIR is
    # redirected to a stand-in holding a "published" report, and temporary directories
    # are created under tmp_path, so the test never writes outside it.
    pytest.importorskip("matplotlib")
    tiny = functools.partial(
        mining.MiningNoiseConfig, n_values=(1, 5), n_is=120, n_oos=60, max_window=10, n_blocks=4
    )
    monkeypatch.setattr(mining, "MiningNoiseConfig", tiny)
    published = tmp_path / "results"
    published.mkdir()
    (published / "mining_noise.md").write_text("published", encoding="utf-8")
    monkeypatch.setattr(mining, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    mining.main(["--quick"])
    assert [p.name for p in published.iterdir()] == ["mining_noise.md"]
    assert (published / "mining_noise.md").read_text(encoding="utf-8") == "published"
    (written,) = (tmp_path / "tmp").glob("mining_noise-*/mining_noise.md")
    assert written.read_text(encoding="utf-8").startswith("# Mining noise")
    # A full run still defaults to RESULTS_DIR; an explicit --out-dir always wins.
    assert mining._output_dir(None, False) == published
    assert mining._output_dir(tmp_path, True) == tmp_path
