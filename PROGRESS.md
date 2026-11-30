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

## 2026-11-30 — M0 Project setup — done
- What: packaging, CI, quality gate (`scripts/check.sh`), validation helpers,
  `sharpe_ratio`, `annualize_sharpe`, `probabilistic_sharpe_ratio`, synthetic Gaussian
  returns and noise strategies, with tests. Framing docs: VISION, ARCHITECTURE, METHODS,
  BACKLOG, CLAUDE.md.
- Validation: PSR checked against the closed form; synthetic moments on large samples.
- Notes: autonomous sessions start with M1.1.
- Next: M1.1.
