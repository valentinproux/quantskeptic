"""The scripts in ``examples/`` run and print what their docstrings promise."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _run(name: str, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    out = capsys.readouterr().out
    values: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.strip().rsplit(maxsplit=1)
        if len(parts) == 2:
            values[parts[0]] = parts[1]
    return values


def test_deflated_sharpe_example(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run("deflated_sharpe.py", capsys)
    # Both strategies look equally good to the PSR; only the DSR sees the 100 trials.
    assert float(out["PSR vs 0 (ignores the search)"]) > 0.95
    assert float(out["PSR vs 0 (no search: nothing to deflate)"]) > 0.95
    assert float(out["Deflated Sharpe Ratio"]) < 0.95


def test_pbo_example(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(EXAMPLES / "pbo.py"), run_name="__main__")
    out = capsys.readouterr().out
    noise, momentum = out.split("Market with")[1:]
    pbo = [
        float(next(ln for ln in block.splitlines() if "PBO" in ln).split()[-1])
        for block in (noise, momentum)
    ]
    # Fixed seeds: 0.62 on the noise market, 0.18 with momentum.
    assert pbo[0] > 0.4
    assert pbo[1] < 0.3


def test_purged_cv_example(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("sklearn")
    out = _run("purged_cv_sklearn.py", capsys)
    assert float(out["KFold, shuffled (leaks)"]) > 0.65
    for name in (
        "PurgedKFold, 1 % embargo",
        "CombinatorialPurgedCV(6, 2)",
        "WalkForwardSplit, purged",
    ):
        assert 0.42 < float(out[name]) < 0.58


def test_data_snooping_example(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(EXAMPLES / "data_snooping.py"), run_name="__main__")
    out = capsys.readouterr().out
    _, noise, rest = out.split("Market with")
    edge, tail = rest.split("The winner")

    def value(block: str, label: str) -> float:
        return float(next(ln for ln in block.splitlines() if label in ln).split()[-1])

    # Fixed seeds: RC 0.47 / SPA 0.52 on noise, both 0.000 with the edge; StepM finds
    # nothing in the noise market and exactly the one skilled variant otherwise.
    assert value(noise, "Reality Check") > 0.2
    assert value(noise, "SPA consistent") > 0.2
    assert value(noise, "beating the benchmark") == 0
    assert value(edge, "Reality Check") < 0.05
    assert value(edge, "SPA consistent") < 0.05
    assert value(edge, "beating the benchmark") == 1
    assert "(variant 0)" in tail
    lower, upper = value(tail, "lower"), value(tail, "upper")
    assert lower < value(tail, "Sharpe ratio of the winner") < upper
    assert value(tail, "block length") >= 1.0
    assert 0.0 < value(tail, "equal-Sharpe") <= 1.0


def test_strategy_audit_example(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run("strategy_audit.py", capsys)
    # Fixed seeds: the skilled variant 0 is selected; the HAC PSR is 1.000, the DSR 0.86
    # (below 0.95: the hardest check), PBO 0.01, StepM rejects only variant 0.
    assert out["Selected variant 0 of 40 (4 years of daily"] == "returns)"
    assert float(out["PSR vs 0, HAC standard error"]) > 0.95
    assert float(out["PSR vs 0, HAC standard error"]) <= float(out["PSR vs 0, IID standard error"])
    # Positive autocorrelation lengthens the track record needed (factor ~1.5 at rho 0.2).
    assert float(out["minimum track record (years, HAC)"]) > float(
        out["minimum track record (years, IID)"]
    )
    assert 1.0 <= float(out["effective number of trials (Galwey)"]) <= 40.0
    assert 0.5 < float(out["Deflated Sharpe Ratio (HAC)"]) < 0.95
    assert float(out["Probability of Backtest Overfitting"]) < 0.1
    assert out["StepM: variants beating zero"] == "1"
    lower = float(out["95 % bootstrap interval, lower (annualized)"])
    upper = float(out["95 % bootstrap interval, upper (annualized)"])
    assert 0.0 < lower < float(out["annualized Sharpe ratio"]) < upper
    assert (
        0.0
        < float(out["haircut Sharpe ratio (Holm, effective trials)"])
        < float(out["annualized Sharpe ratio"])
    )
    assert out["DSR > 0.95 (HAC)"] == "FAIL"
    assert out["checks passed"] == "6/7"


def test_label_uniqueness_example(capsys: pytest.CaptureFixture[str]) -> None:
    out = _run("label_uniqueness.py", capsys)
    uniqueness = float(out["mean average uniqueness"])
    assert 0.0 < uniqueness < 1.0
    # The effective number of labels is the sum of the average uniquenesses.
    assert float(out["effective number of independent labels"]) == pytest.approx(
        100 * uniqueness, abs=0.6
    )
    assert int(out["largest number of concurrent labels"]) >= 2
    # Fixed seeds: 0.453 (standard) against 0.519 (sequential) over 50 samples each.
    standard = float(out["standard bootstrap, mean sample uniqueness"])
    sequential = float(out["sequential bootstrap, mean sample uniqueness"])
    assert sequential > standard + 0.03
