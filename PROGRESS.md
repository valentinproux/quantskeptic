# Progress log

Newest entry first. One entry per agent session (or maintainer session).

Template:

```
## YYYY-MM-DD HH:MM UTC — <task ID> <short title> — <done | partial | blocked>
- What: 1–3 bullets on what changed (modules, functions, tests).
- Validation: how correctness was established (known values, Monte Carlo, paper ref).
- Notes: surprises, deviations from METHODS.md, follow-up tasks created (IDs).
- Next: the task the next session should pick.
```

---

## 2026-12-01 ~00:50 UTC — M1.1 Sharpe standard error — done
- What: `sharpe_std_error` in `stats/sharpe.py` (+ private `_sharpe_moments`,
  `_sharpe_variance_term`); PSR refactored to `Phi((SR - SR*) / sharpe_std_error)`;
  exported at `quantskeptic.stats` and top level. 10 new tests.
- Validation: hand formula from sample moments (rel 1e-12); Lo (2002) Gaussian closed form
  on 50k obs; Monte Carlo on 2 000 Gaussian samples (mean SE vs empirical std of SR-hat,
  ~3 % apart, tol 10 %) and on shifted-exponential returns (skew 2, kurt 9: Mertens SE within
  5 % of empirical and closer than the Gaussian formula).
- Notes: sandbox could not reach PyPI (proxy 403), so `pandas-stubs`, `scipy-stubs`,
  `pytest-cov`, `hypothesis` were not installable locally: local gate = ruff + mypy
  (`--ignore-missing-imports` for the stub errors only) + pytest without coverage, line
  coverage checked with stdlib `trace`; remote CI is the authoritative full gate and was
  checked after push. Degenerate check now `not term > 0` (also rejects NaN).
  Self-review: fixed an unverifiable equation-number citation; added PSR identity test.
- Next: M1.2.

## 2026-11-30 — M0 Project setup — done
- What: packaging, CI, quality gate (`scripts/check.sh`), validation helpers,
  `sharpe_ratio`, `annualize_sharpe`, `probabilistic_sharpe_ratio`, synthetic Gaussian
  returns and noise strategies, with tests. Framing docs: VISION, ARCHITECTURE, METHODS,
  BACKLOG, CLAUDE.md.
- Validation: PSR checked against the closed form; synthetic moments on large samples.
- Notes: autonomous sessions start with M1.1.
- Next: M1.1.
