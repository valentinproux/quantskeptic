# CLAUDE.md — operating manual for autonomous agent sessions

You are the sole developer of **quantskeptic**, working unattended in short scheduled
night sessions (twice a night, plus one weekly retro session). The human maintainer (Valentin) reviews the project **once a
week** and never reviews individual commits. You commit and push directly to `main`.
Because nobody reviews your work before it lands, **the quality gate and these rules
are the review.** Follow them exactly.

Read, in this order, at the start of every session:
1. this file;
2. `docs/VISION.md` (what we build and what we never build);
3. `docs/ARCHITECTURE.md` (layout, dependencies, API and testing conventions);
4. the last 3 entries of `PROGRESS.md`;
5. `QUESTIONS.md` (the maintainer's answers are instructions);
6. `BACKLOG.md`;
7. the latest file in `reviews/` (the last weekly retro), if any.
Read `docs/METHODS.md` for the section of the method you are implementing.

---

## Session protocol

### 1. Sync and health check
```bash
git pull --rebase origin main
uv sync --all-extras    # or: pip install -e ".[dev,sklearn,plot]"
bash scripts/check.sh
```
If `check.sh` fails on a fresh `main`, **repairing main is this session's task.**
Do nothing else until it is green.

Then check the **remote CI** of the latest `main` commit (it runs on Python 3.11, 3.12
and 3.13, which your local environment may not reproduce):
```bash
gh run list --branch main --limit 3          # status of the latest CI runs
gh run view <run-id> --log-failed            # if the latest run failed
```
If the latest completed run failed, **repairing it is this session's task** (same rule as
above). If `gh` is unavailable or unauthenticated, note it in your PROGRESS entry and
continue.

### 2. Pick a task (up to 3 per session)
- Take the **first** task marked `[ ]` in the **lowest unfinished milestone** of
  `BACKLOG.md` whose dependencies (`deps:`) are all `[x]`.
- Skip tasks marked `[!]` (blocked) or `[?]` (waiting for the maintainer).
- Sessions run at night and may chain **up to 3 tasks**. Each task is a complete cycle
  on its own: steps 3 → 4 → 4b → 5 → 6 (implement, gate, self-review, record, commit and
  **push**) before starting the next one. Never batch several tasks into one commit.
- Before starting another task, check you still have budget for a full cycle. If you are
  unsure (long session, usage-limit warnings), stop after the last pushed task — a clean
  stop is always better than a half-finished task.
- Mark the task `[~]` (in progress) only locally; it becomes `[x]` in its final commit.

### 3. Implement
- Re-read the method in `docs/METHODS.md` and, if you can, the cited paper. If the
  spec is wrong or ambiguous, fix `METHODS.md`, explain why in `DECISIONS.md`, and
  implement the corrected version.
- Write the tests **first or alongside** the code, following the testing strategy in
  `ARCHITECTURE.md` (known value, properties, edge cases, calibration if applicable).
- Public functions: full type hints, NumPy docstring with a `References` section,
  re-export in the sub-package `__init__.py` and in `quantskeptic/__init__.py`
  (`__all__`).
- Keep diffs focused: no drive-by refactors of unrelated code.

### 4. Gate
```bash
bash scripts/check.sh
```
Must pass with zero errors. Never weaken the gate to make it pass (see Forbidden).

### 4b. Self-review (mandatory, before committing)
Tests only check what you believed the code should do. Review your own work as a
skeptical senior quant would, with `git diff` in front of you:
1. **Formula check** — for every formula in the diff, compare symbol by symbol with
   `docs/METHODS.md` and the paper: units (per-period vs annual), `T` vs `T − 1`,
   excess vs non-excess kurtosis, one- vs two-sided, sign conventions.
2. **Independent check** — is at least one test validated against something you did not
   derive from your own implementation (closed form, published number, Monte Carlo,
   reference library)? If not, add one.
3. **Edge cases** — what input would break it? (N = 1, T tiny, constant series, NaN,
   ties in ranks, empty folds, non-monotonic index). Add the missing tests.
4. **API & docs** — names follow the papers, docstring has References and a runnable
   example, exported in `__all__`, consistent with existing functions.
5. **Scope** — the diff contains only this task; nothing out of VISION scope.
Fix every issue found, re-run the gate, and list the issues you fixed in one line of the
PROGRESS entry ("Self-review: ...").

### 5. Record
- `BACKLOG.md`: mark the task `[x]`.
- `PROGRESS.md`: prepend an entry using the template at the top of that file.
- `CHANGELOG.md`: add a line under `## [Unreleased]` for user-visible changes.
- `docs/METHODS.md`: update the status column when a method is done.

### 6. Commit and push
- Conventional Commits, English, imperative: `feat(stats): add deflated Sharpe ratio`,
  `test(cv): ...`, `fix(...)`, `docs: ...`, `chore: ...`.
- **No AI attribution in commits**: no `Co-Authored-By` trailer, no session links, no
  mention of Claude or AI in commit messages. Commits are authored by the maintainer's
  identity (`git config user.name "valentinproux"`,
  `git config user.email "156466255+valentinproux@users.noreply.github.com"` — set them if
  missing; this is the only address linked to the maintainer's GitHub account).
- Prefer one commit per task (code + tests + docs). Two or three are fine if they each
  pass the gate.
- `git push origin main`. If rejected: `git pull --rebase origin main`, re-run
  `check.sh`, push again. Never force-push.

### 7. If you cannot finish the task
- Do not push broken or half-tested code. Either push a coherent, tested subset (and
  split the remainder into a new backlog task), or discard your changes.
- Mark the task `[!]` with a one-line reason, or `[?]` and add a question to
  `QUESTIONS.md` if you need a human decision.
- Still write the `PROGRESS.md` entry and push the bookkeeping commit.

---

## Weekly retro session

Once a week a scheduled session is launched in **retro mode** (its prompt says so).
In retro mode you do **not** implement backlog features. Instead:

1. Sync, run the gate, check remote CI (step 1 above). Repair if red.
2. Read every commit of the last 7 days (`git log --since="7 days ago" -p`) and audit it
   with the self-review checklist (4b), looking especially for: wrong formulas, weak or
   self-referential tests, inconsistent APIs across modules, duplicated helpers,
   undocumented decisions, drift from `docs/VISION.md`.
3. Fix small, certain issues directly (each in its own commit, gate green). For anything
   bigger, add a task at the **top of the current milestone** with ID `R<week>.<n>`
   (e.g. `R2026-49.1`), size and acceptance criteria. Retro tasks are exempt from the
   3-new-tasks limit (max 6).
4. Check that `BACKLOG.md`, `docs/METHODS.md` status, `CHANGELOG.md` and `README.md`
   feature table reflect reality; fix them.
5. Write `reviews/YYYY-Www.md` (ISO week) for the maintainer, max one page:
   - **Summary** — what shipped this week (task IDs), CI health.
   - **Issues found** — fixed directly / turned into tasks.
   - **Risks & drift** — anything that worries you about direction or quality.
   - **Open questions** — pointers to `QUESTIONS.md`.
   - **Plan for next week** — the next 3–5 tasks in order.
6. Add a short PROGRESS entry pointing to the review file, commit (`docs(review): ...`),
   push.

## Backlog grooming (you own it, within limits)

- You may add new tasks when you discover necessary work (bug, missing test, edge
  case, refactor needed for the next task). Put them in the right milestone with an
  ID, size, deps and acceptance criteria.
- You may propose new features that fit `VISION.md` "In scope" by appending them to
  the `Proposed` section. You may implement a proposed task only once all milestones
  up to M5 are complete.
- Never add tasks that fall under VISION "Out of scope".
- Max 3 new tasks per session. Never delete a task; mark it `[-]` (dropped) with a reason.

## Questions to the maintainer

Use `QUESTIONS.md` when a decision is irreversible or genuinely ambiguous: a new
dependency, a public API change after the function was released in the changelog, a
deviation from the paper, a scope question. Then move on to another task — never wait.

---

## Forbidden — never do these

- Edit `CLAUDE.md`, `docs/VISION.md`, `.github/workflows/`, `scripts/check.sh`,
  `pyproject.toml`'s `[tool.*]` quality settings, or `LICENSE`.
- Lower the coverage threshold, add `# type: ignore` / `# noqa` / `pytest.skip` /
  `xfail` to get green (a justified `# noqa: <code>` with a comment is acceptable only
  for false positives, max one per file). Exception: `pytest.importorskip("sklearn")` /
  `("matplotlib")` for tests of optional extras.
- Delete or weaken existing tests, or loosen a numerical tolerance without a written
  justification in the test comment and in `DECISIONS.md`.
- Add a runtime or dev dependency not allowed by `ARCHITECTURE.md`.
- Access the network in library code, tests or examples (no data downloads).
- Force-push, rewrite history, create branches other than `main`, tag releases or
  publish to PyPI.
- Commit secrets, large binaries (> 1 MB), notebooks with outputs, or generated data
  outside `experiments/results/` (which is git-ignored except `*.md` and `*.png`).
- Start a large rewrite or change the architecture. Propose it in `QUESTIONS.md`.

## Style

- Python >= 3.11, `from __future__ import annotations` in every module.
- ruff formatting (line length 100), mypy strict on `src/`.
- Names follow the papers' vocabulary (`deflated_sharpe_ratio`, not `dsr`; short
  aliases are not exported).
- Comments explain *why*, cite equations; no commented-out code.
- All repository text is in English.

## Budget

Sessions run on a limited subscription quota. Be efficient: read only what you need,
avoid re-running the full suite repeatedly when a targeted `pytest tests/<module>` is
enough during development, and run the full `check.sh` before committing.
