# Questions for the maintainer

Agents add questions here when a decision needs a human (new dependency, deviation from a
paper, scope, public API change). Then they move on to another task — never wait.
The maintainer answers during the weekly review; an answered question is an instruction.

Template:

```
### Q<n> — <short title> (opened YYYY-MM-DD, task <ID>)
Context: ...
Options: A) ... B) ...
Agent recommendation: ...
**Answer:** _(maintainer)_
```

---

## Open

_(none)_

## Answered

### Q1 — Harvey–Liu–Zhu simulation for Holm/BHY haircuts (opened 2026-12-03, task M2.2)
Context: Harvey & Liu (2015) compute Holm/BHY haircuts of a single strategy by simulating the
other N tests from the Harvey, Liu & Zhu (2016) model (with probability p0 a strategy has
zero mean, otherwise an exponential mean with scale λ; correlation ρ; σ = 15 %; 5 000 sets;
median adjusted p-value). `haircut_sharpe` currently either uses the other tests' p-values
supplied by the user, or a conservative upper bound (`m p`, `m c(m) p`), see DECISIONS D9.
The bound is far harsher than the paper for BH/BHY (≈ 0.08 vs 0.44 haircut SR in the
paper's Exhibit 5 example).
Options: A) keep the bound only (simple, model-free, never understates the haircut);
B) add an opt-in `simulate_others=True` mode with HLZ's Exhibit 7 parameters, which you
would need to supply or confirm (I could not extract them reliably from the PDF);
C) add the paper's independence formula `1 − (1 − p)^N` ("sidak") as a fifth method.
Agent recommendation: A now, C as a small follow-up if you want the paper's headline
example reproduced exactly; B only with verified parameters.
**Answer:** A now — keep the conservative bound (model-free, never understates the haircut). C (`sidak`, `1 − (1 − p)^N`) is approved as a small follow-up task after the v0.1.0 release. No B without verified HLZ parameters. (maintainer, 2026-12-14)

### Q2 — Unblock the release checklist without the hypothesis pass? (opened 2026-12-08, task M6.4)
Context: M6.4 (release checklist) depends on every M6 task, including M6.3 (hypothesis
fuzzing), which is blocked because the scheduled sandbox has no network to install
`hypothesis` (nor `pandas-stubs`, `scipy-stubs`, `pytest-cov`, so `check.sh` never runs
end to end locally and remote CI is unreadable after the repository rename). M6.3a covered
the same goal with a deterministic catalog (238 cases, D25). M7 cannot start before M6.
Options: A) enable package installs / network for the scheduled sessions (unblocks M6.3 and
the full local gate); B) let M6.4 proceed now and move M6.3 to M7 (post-release);
C) both.
Agent recommendation: C — A restores the real quality gate, which matters more than M6.3.
Update 2026-12-09 (agent): the 2026-12-09 session could install the dev extras
(`uv sync --all-extras`), so `scripts/check.sh` ran end to end (strict mypy with stubs,
coverage) and M6.3 is done; M6.4 is unblocked. Remote CI is still unreadable (renamed repo).
**Answer:** Closed — moot, M6.3 is done and the full local gate runs. (maintainer, 2026-12-14)

### Q3 — Rename two Sharpe arguments before v0.1.0? (opened 2026-12-08, task M6.6)
Context: pre-release audit of the 31 exported names (`__version__` included) (signatures, docstrings, sub-package
`__all__`). All are documented with References and Examples and re-exported consistently.
The only naming inconsistency is the Sharpe ratio argument itself:

| function | today | papers / rest of the API |
|---|---|---|
| `annualize_sharpe` | `sharpe` | `sharpe_ratio` (as in `sharpe_to_tstat`) |
| `haircut_sharpe` | `sr_annual`, `years` | `sharpe_ratio` (as in `HaircutSharpeResult.sharpe_ratio`), `years` |

Differences kept on purpose (no change proposed): `annualize_sharpe_lo` takes an integer
`periods_per_year` (Lo 2002, "Time aggregation": the sum runs over lags 1..q−1) while
`annualize_sharpe` accepts a float; `WalkForwardSplit.gap` counts observations (as
scikit-learn's `TimeSeriesSplit`) while `embargo` in `PurgedKFold` / `CombinatorialPurgedCV` is a fraction of T (AFML §7.4);
`probability_of_backtest_overfitting(perf_matrix)` vs
`deflated_sharpe_ratio_from_trials(trial_returns)` (PBO accepts any performance series,
DSR needs returns).
A rename breaks keyword callers once released. Before v0.1.0 it only touches the two
signatures, docstrings and error messages, the CHANGELOG and one keyword-based test table in
`tests/stats/test_multiple_testing.py` (examples and experiments pass them positionally).
Options: A) keep the names; B) rename `sr_annual` → `sharpe_ratio` in `haircut_sharpe`;
C) B and `sharpe` → `sharpe_ratio` in `annualize_sharpe`.
Agent recommendation: C, before the release (the docstring keeps saying "annualized").
**Answer:** C — rename `sr_annual` → `sharpe_ratio` in `haircut_sharpe` and `sharpe` → `sharpe_ratio` in `annualize_sharpe`, before v0.1.0. Fold in any rename that R2026-50.1 finds, under the same rule (papers' vocabulary, consistency across the API). (maintainer, 2026-12-14)
Update 2026-12-14 (agent, R2026-50.1): one more rename folded in under this answer —
`n_obs` → `n_observations` in the five data generators (D39); applied by M7.7.

### Q4 — Release v0.1.0? (opened 2026-12-09, task M6.4)
Context: `docs/RELEASE.md` is the checklist. Every VISION "done" criterion is met locally
(M1–M6 complete, coverage 100 %, the wheel passes the tests on Python 3.11, 3.12 and 3.13)
except one I cannot see: remote CI (the API refuses the renamed repository). Agents must not
tag or publish. Three points need you: (a) Q3 (argument renames) is the last cheap moment
before keyword callers exist; (b) the sdist ships the agent workflow files (`CLAUDE.md`,
`.claude/`, `PROGRESS.md`, `reviews/`), excluding them needs a
`[tool.hatch.build.targets.sdist]` section; (c) `pyproject.toml` URLs and the README install
commands still name `vqlentinn/quantskeptic`.
Options: A) you release now from the checklist (steps 8–9 are yours; I can do steps 3–7 in a
`chore(release)` commit if you say so); B) wait for Q3 to be applied first; C) postpone and
let M7 proceed. Meanwhile, sessions continue with M7 (additive only).
Agent recommendation: B — answer Q3, then let a session apply it, bump to 0.1.0, exclude
the agent files from the sdist and update the URLs; you then check CI, tag and publish.
**Answer:** B — first do R2026-50.1 and apply Q3, then a session does checklist steps 3–7 in a `chore(release)` commit: bump to 0.1.0, exclude the agent files (`CLAUDE.md`, `.claude/`, `PROGRESS.md`, `QUESTIONS.md`, `BACKLOG.md`, `DECISIONS.md`, `reviews/`) from the sdist, and replace every `vqlentinn/quantskeptic` URL with `valentinproux/quantskeptic`. The maintainer checks CI, tags and publishes. Until the release is out, pause new `Proposed` features: work only on retro tasks, Q1–Q4 follow-ups and release preparation. (maintainer, 2026-12-14)

### Q5 — Ledoit–Wolf HAC test: standardized columns (opened 2026-12-09, task M7.3)
Context: `sharpe_ratio_difference_test(method="hac")` follows Ledoit & Wolf (2008) §3.1
(prewhitened QS kernel, Andrews' bandwidth), except that the four moment columns are
standardized before prewhitening and the bandwidth rule (D29 (4)). Without it the singular
value cap and the equal bandwidth weights depend on the units of each series, so the
p-value changed when a series was rescaled. I could not check Ledoit & Wolf's own code, so
I do not know whether their published numbers use raw or standardized columns.
Options: A) keep the standardization (scale-invariant, differs from the raw-column rule
only through the cap and the bandwidth); B) raw columns as literally written, accepting the
unit dependence.
Agent recommendation: A.
**Answer:** A — keep the standardized columns (maintainer, 2026-12-09, live session).
