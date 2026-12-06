"""Smoke and consistency tests of the CV leakage experiment (M5.5).

The experiment script lives outside the package (``experiments/``), so it is loaded from its
path. The statistical claim itself (shuffled K-fold inflated, purged splitters at chance) is
tested in ``tests/cv/test_leakage.py``; here the configurations are tiny.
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
import pandas as pd
import pytest

from quantskeptic import PurgedKFold, ar1_returns

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "cv_leakage.py"


@pytest.fixture(scope="module")
def leak() -> ModuleType:
    pytest.importorskip("sklearn")
    spec = importlib.util.spec_from_file_location("cv_leakage_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _config(leak: ModuleType, **kwargs: Any) -> Any:
    params: dict[str, Any] = {"horizons": (1, 4), "n_obs": 300, "n_reps": 2, "seed": 5}
    params.update(kwargs)
    return leak.LeakageConfig(**params)


def test_no_skill_data_labels_and_spans(leak: ModuleType) -> None:
    config = _config(leak)
    rng = np.random.default_rng(0)
    x, y, t1 = leak.no_skill_data(50, 4, config, rng)
    assert x.shape == (50, 3)
    assert set(np.unique(y)) <= {0, 1}
    pd.testing.assert_series_equal(t1, pd.Series(np.arange(50) + 4, index=pd.RangeIndex(50)))
    # Recompute the labels with an explicit loop over the same random stream: the three
    # features are drawn first, then the H + T white-noise returns.
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    x_a, y_a, _ = leak.no_skill_data(30, 3, config, rng_a)
    features = [ar1_returns(30, rho=0.99, vol=1.0, seed=rng_b) for _ in range(3)]
    returns = ar1_returns(33, rho=0.0, seed=rng_b)
    np.testing.assert_array_equal(x_a, np.column_stack(features))
    expected = [int(returns[t + 1 : t + 4].sum() > 0) for t in range(30)]
    np.testing.assert_array_equal(y_a, expected)


def test_run_structure_and_reproducibility(leak: ModuleType) -> None:
    config = _config(leak)
    rows = leak.run(config)
    names = list(leak.default_splitters())
    assert [(r.horizon, r.splitter) for r in rows] == [(h, n) for h in (1, 4) for n in names]
    for row in rows:
        assert row.accuracies.shape == (2,)
        assert ((row.accuracies >= 0) & (row.accuracies <= 1)).all()
        assert row.bias == pytest.approx(row.mean - 0.5)
        assert row.std_error == pytest.approx(row.accuracies.std(ddof=1) / np.sqrt(2))
    again = leak.run(config)
    for a, b in zip(rows, again, strict=True):
        np.testing.assert_array_equal(a.accuracies, b.accuracies)


def test_matches_direct_cross_val_score(leak: ModuleType) -> None:
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    config = _config(leak, horizons=(4,), n_reps=1)
    splitters = {"purged": lambda t1, _rep: PurgedKFold(5, t1=t1, embargo=0.01)}
    (row,) = leak.run(config, splitters)
    rng = np.random.default_rng(np.random.SeedSequence(5).spawn(1)[0])
    x, y, t1 = leak.no_skill_data(300, 4, config, rng)
    cv = PurgedKFold(5, t1=t1, embargo=0.01)
    expected = cross_val_score(KNeighborsClassifier(n_neighbors=1), x, y, cv=cv).mean()
    assert row.accuracies[0] == pytest.approx(expected)


def test_summarize_table(leak: ModuleType) -> None:
    config = _config(leak, horizons=(2,))
    rows = leak.run(config)
    text = leak.summarize(rows, config, elapsed=3.0)
    table = [line for line in text.splitlines() if line.startswith("| ") and "|---" not in line]
    assert len(table) == 1 + len(rows)  # header + one line per row
    assert table[1].startswith("| KFold(5), shuffled | 2 |")
    assert "Runtime: 3 s." in text


def test_main_writes_report(
    leak: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny = functools.partial(leak.LeakageConfig, horizons=(3,), n_obs=200)
    monkeypatch.setattr(leak, "LeakageConfig", tiny)
    leak.main(["--quick", "--out-dir", str(tmp_path)])
    text = (tmp_path / "cv_leakage.md").read_text(encoding="utf-8")
    assert text.startswith("# CV leakage")


def test_quick_run_without_out_dir_leaves_results_untouched(
    leak: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R2026-49.3: a smoke run must not overwrite the committed results. RESULTS_DIR is
    # redirected to a stand-in holding a "published" report, and temporary directories
    # are created under tmp_path, so the test never writes outside it.
    tiny = functools.partial(leak.LeakageConfig, horizons=(3,), n_obs=200)
    monkeypatch.setattr(leak, "LeakageConfig", tiny)
    published = tmp_path / "results"
    published.mkdir()
    (published / "cv_leakage.md").write_text("published", encoding="utf-8")
    monkeypatch.setattr(leak, "RESULTS_DIR", published)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    leak.main(["--quick"])
    assert [p.name for p in published.iterdir()] == ["cv_leakage.md"]
    assert (published / "cv_leakage.md").read_text(encoding="utf-8") == "published"
    (written,) = (tmp_path / "tmp").glob("cv_leakage-*/cv_leakage.md")
    assert written.read_text(encoding="utf-8").startswith("# CV leakage")
    # A full run still defaults to RESULTS_DIR; an explicit --out-dir always wins.
    assert leak._output_dir(None, False) == published
    assert leak._output_dir(tmp_path, True) == tmp_path
