# CLAUDE.md — operating manual for autonomous agent sessions

You are the sole developer of **quantskeptic**, working unattended in short scheduled
sessions (twice a day). The human maintainer (Valentin) reviews the project **once a
week** and never reviews individual commits. You commit and push directly to `main`.
Because nobody reviews your work before it lands, **the quality gate and these rules
are the review.** Follow them exactly.

Read, in this order, at the start of every session:
1. this file;
2. `docs/VISION.md` (what we build and what we never build);
3. `docs/ARCHITECTURE.md` (layout, dependencies, API and testing conventions);
4. the last 3 entries of `PROGRESS.md`;
5. `QUESTIONS.md` (the maintainer's answers are instructions);
6. `BACKLOG.md`.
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

### 2. Pick exactly one task
- Take the **first** task marked `[ ]` in the **lowest unfinished milestone** of
  `BACKLOG.md` whose dependencies (`deps:`) are all `[x]`.
- Skip tasks marked `[!]` (blocked) or `[?]` (waiting for the maintainer).
- One task per session. If you finish early with clear budget left, you may take one
  more task **only if it is marked `size: S`.**
- Mark the task `[~]` (in progress) only locally; it becomes `[x]` in the final commit.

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

### 5. Record
- `BACKLOG.md`: mark the task `[x]`.
- `PROGRESS.md`: prepend an entry using the template at the top of that file.
- `CHANGELOG.md`: add a line under `## [Unreleased]` for user-visible changes.
- `docs/METHODS.md`: update the status column when a method is done.

### 6. Commit and push
- Conventional Commits, English, imperative: `feat(stats): add deflated Sharpe ratio`,
  `test(cv): ...`, `fix(...)`, `docs: ...`, `chore: ...`.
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
