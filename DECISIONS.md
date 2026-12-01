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

### D7 — `expected_max_sharpe` keeps the published approximation (2026-12-02, agent)
Decision: `expected_max_sharpe` returns the Bailey & López de Prado (2014) formula as
published, not the exact `E[max of N normals]`. Its tests compare it with the exact value
(numerical integral, itself checked against the closed forms for N = 2, 3) using per-N
tolerances (2.6 % at N = 10, 1.2 % at 100, 0.7 % at 1000) instead of the backlog's flat 2 %.
`N = 1` returns 0; `n_trials` must be an integer >= 1.
Why: the approximation's own error is +2.33 % at N = 10 (+0.92 % at 100, +0.42 % at 1000),
so the M1.5 acceptance "within 2 % for N ∈ {10, 100, 1000}" is unattainable at N = 10 for
any Monte Carlo size. Keeping the published formula makes DSR values reproduce the paper;
the error (conservative: it overstates SR₀ for N >= 3) is documented in the docstring.
Alternatives considered: exact integral (deviates from the paper; possible future option,
would need a maintainer decision); loosening to a flat 3 % (hides that N = 100, 1000 are far
more accurate).
