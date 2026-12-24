"""Tests of the market-timing case study, on synthetic data files.

The published numbers come from a data file that is not part of the repository; here the
script runs on small simulated markets written to ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from quantskeptic import ar1_returns

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "market_timing.py"


@pytest.fixture(scope="module")
def mt() -> ModuleType:
    spec = importlib.util.spec_from_file_location("market_timing_experiment", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


def _market(returns: np.ndarray, start: str = "1960-01") -> pd.Series:
    return pd.Series(returns, index=pd.period_range(start, periods=len(returns), freq="M"))


def _write(market: pd.Series, path: Path) -> Path:
    index = pd.PeriodIndex(market.index)
    pd.DataFrame({"Date": index.strftime("%Y%m"), "Mkt-RF": 100.0 * market.to_numpy()}).to_csv(
        path, index=False
    )
    return path


def test_load_market(mt: ModuleType, tmp_path: Path) -> None:
    market = _market(np.array([0.01, -0.02, 0.005]))
    pd.testing.assert_series_equal(
        mt.load_market(_write(market, tmp_path / "m.csv.gz")), market, check_names=False
    )
    with pytest.raises(ValueError, match="without gaps"):
        mt.load_market(_write(market.iloc[[0, 2]], tmp_path / "gap.csv"))
    (tmp_path / "bad.csv").write_text("Date,X\n196001,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Mkt-RF"):
        mt.load_market(tmp_path / "bad.csv")


def test_rule_returns_by_hand(mt: ModuleType) -> None:
    # Lookbacks 1 and 2, no cost. Months 0..5; both rules trade from the end of month 1.
    r = np.array([0.01, -0.03, 0.05, 0.02, -0.01, 0.04])
    config = mt.TimingConfig(max_lookback=2, cost_bps=0.0)
    rules = mt.rule_returns(_market(r), config)
    assert list(rules.columns) == [
        "1 m, long/flat",
        "1 m, long/short",
        "2 m, long/flat",
        "2 m, long/short",
    ]
    # Signals at the end of months 1..4: lookback 1 -, +, +, -; lookback 2 -, +, +, +.
    np.testing.assert_allclose(rules["1 m, long/flat"], [0.0, 0.02, -0.01, 0.0])
    np.testing.assert_allclose(rules["1 m, long/short"], [-0.05, 0.02, -0.01, -0.04])
    np.testing.assert_allclose(rules["2 m, long/flat"], [0.0, 0.02, -0.01, 0.04])


def test_rules_never_use_the_future(mt: ModuleType) -> None:
    r = np.random.default_rng(0).normal(0.0, 0.04, 80)
    config = mt.TimingConfig(max_lookback=6)
    changed = r.copy()
    changed[50:] = -changed[50:]
    before = mt.rule_returns(_market(r), config)
    after = mt.rule_returns(_market(changed), config)
    pd.testing.assert_frame_equal(before.iloc[: 50 - 6], after.iloc[: 50 - 6])


def test_main_on_a_trending_market(mt: ModuleType, tmp_path: Path) -> None:
    # Strong momentum (rho = 0.5) and no premium: timing works, in and out of sample.
    returns = ar1_returns(600, rho=0.5, vol=0.04, seed=4)
    data = _write(_market(returns), tmp_path / "market.csv")
    mt.main(["--data", str(data), "--out-dir", str(tmp_path / "out")])
    text = (tmp_path / "out" / "market_timing.md").read_text(encoding="utf-8")
    assert text.startswith("# Market timing on real data")
    # The published conclusions are not attached to other data.
    assert "Reading the tables" not in text
    result = mt.run(mt.load_market(data), mt.TimingConfig(n_bootstrap=200))
    assert (result.n_is, result.n_oos) == (360 - 24, 240)
    assert result.best_is > result.market_is
    assert result.best_oos > result.market_oos
    assert result.n_beat_zero > 0
    assert result.dsr > 0.95
    assert mt.summarize(result, mt.TimingConfig(), mt.PUBLISHED_SHA256).count("Reading") == 1
