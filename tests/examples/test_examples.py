"""The scripts in ``examples/`` run and print what their docstrings promise (M6.1)."""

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
