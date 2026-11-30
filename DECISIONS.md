# Decision log

Lightweight architecture/method decision records. Append-only; newest at the bottom.

Template:

```
### D<n> — <title> (YYYY-MM-DD, <agent|maintainer>)
Decision: ...
Why: ...
Alternatives considered: ...
```

---

### D1 — Scope and stack (2026-11-30, maintainer)
Decision: pure-Python library on NumPy/SciPy/pandas; scikit-learn and matplotlib only as
optional extras; src layout; hatchling build; ruff + mypy strict + pytest with 90 % coverage.
Why: small dependency surface, easy to audit, standard tooling for quant teams.
Alternatives considered: polars (less common in quant research codebases), numba (premature).

### D2 — Units convention (2026-11-30, maintainer)
Decision: all statistics work on per-period, non-annualized excess returns; annualization is
always explicit via `periods_per_year`. Kurtosis arguments are non-excess (Pearson).
Why: matches Bailey & López de Prado (2012, 2014) formulas and avoids silent unit bugs.

### D3 — Agent workflow (2026-11-30, maintainer)
Decision: autonomous agent sessions push directly to `main` behind `scripts/check.sh`;
the maintainer reviews weekly via PROGRESS.md / QUESTIONS.md.
Why: maintainer wants a fully autonomous project; the quality gate replaces per-commit review.
