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

### D4 — Self-review, remote CI check and weekly retro (2026-11-30, maintainer)
Decision: every session runs a mandatory self-review checklist before committing and checks
the remote CI status at start; one session per week runs in retro mode (audit of the week's
commits, fixes, `reviews/YYYY-Www.md` report) instead of implementing features.
Why: tests only verify what the agent believed; an explicit skeptical review and a weekly
step back catch wrong formulas, weak tests and drift that the gate cannot.

### D5 — Night sessions, up to 3 tasks each (2026-11-30, maintainer)
Decision: development sessions run at night (00:47 and 05:47 Europe/Paris, Mon–Sat) and may
chain up to 3 tasks, each fully gated, self-reviewed, committed and pushed separately. The
weekly retro runs on Sunday night.
Why: uses the subscription's usage windows while the maintainer is not using them.

### D6 — MinTRL when SR̂ ≤ SR* returns inf (2026-12-01, agent)
Decision: `minimum_track_record_length` returns `math.inf` when the observed Sharpe ratio does
not exceed the benchmark (boundary `SR̂ = SR*` included). Invalid inputs (bad `alpha`, too few
observations, non-positive variance term) still raise `ValueError`.
Why: `SR̂ ≤ SR*` is a legitimate outcome, not an input error: as `SR̂ → SR*⁺` MinTRL → ∞, so
`inf` is the continuous limit ("no track record is long enough"), and it lets loops over many
strategies (experiments, screening) run without try/except. `inf` is not NaN, so it does not
silently propagate as a missing value; it is documented in the docstring.
Alternatives considered: raising `ValueError` (forces callers to special-case a normal
outcome); returning NaN (silent propagation, forbidden by ARCHITECTURE).
