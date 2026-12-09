# Release checklist — v0.1.0

> Agents prepare releases but never tag or publish (CLAUDE.md, "Forbidden"). The maintainer
> decides to release (QUESTIONS.md Q4) and runs, or delegates, the steps below.

## 1. Readiness against VISION.md "What done looks like for v0.1.0"

State on 2026-12-09 (task M6.4), commit after `5c3c55c`:

| Criterion | Status | Evidence |
|---|---|---|
| Milestones M1–M4 complete | ✅ | `BACKLOG.md` (M5 and M6 also complete) |
| Test coverage >= 90 % | ✅ 100 % | `bash scripts/check.sh`, 1 245 tests and doctests |
| Every public function documented, cited, validated | ✅ | `tests/test_api.py` (docstring sections), M6.6 audit, `docs/METHODS.md` status column |
| Input validation of the public API | ✅ | M6.3a deterministic sweep, M6.3 hypothesis pass (D25, D26) |
| "Mining noise" experiment from a single command | ✅ | `python experiments/mining_noise.py` (≈ 90 s), figures in the README |
| `pip install .` works on Python 3.11–3.13 | ✅ locally | wheel built and its test suite run on 3.11.18, 3.12.3, 3.13.18 (below) |
| CI green | ❓ unknown | the GitHub API refuses the renamed repository from agent sessions; check the Actions tab |

Local verification done for this checklist (2026-12-09):
- `uvx --from build pyproject-build --outdir <tmp>` (equivalent to `python -m build`) builds
  `quantskeptic-0.0.1.tar.gz` and `quantskeptic-0.0.1-py3-none-any.whl` with hatchling.
- The wheel contains only `quantskeptic/` (18 files incl. `py.typed`) and the license.
- The wheel installed with `[dev,sklearn,plot]` in fresh virtual environments passes the
  1 204 tests of `tests/` on Python 3.11, 3.12 and 3.13; the full `scripts/check.sh`
  (strict mypy with stubs, coverage) passes on 3.11 and 3.13 with an editable install.

## 2. Decisions to take before tagging

- **Q3** — rename the Sharpe arguments of `annualize_sharpe` / `haircut_sharpe`. A rename
  after the release breaks keyword callers, so this is the last cheap moment.
- **Q4** — release itself, and the open points below (sdist content, version, repository URL).
- Q1 (HLZ simulation for Holm / BHY haircuts) and M7.5 (combinatorial size limit) can wait:
  both are additive.

## 3. Release steps

1. **Sync and gate.** `git pull --rebase origin main`, `uv sync --all-extras` (or
   `pip install -e ".[dev,sklearn,plot]"`), `bash scripts/check.sh` → all checks passed.
2. **Remote CI.** The latest `main` run is green on 3.11, 3.12 and 3.13 (Actions tab).
3. **Version bump** to `0.1.0` in both places, then reinstall so that the metadata follows:
   - `pyproject.toml` → `[project] version = "0.1.0"`;
   - `src/quantskeptic/__init__.py` → `__version__ = "0.1.0"`;
   - optionally the classifier `Development Status :: 2 - Pre-Alpha` → `3 - Alpha`.
   `tests/test_api.py::test_version_matches_the_package_metadata` fails if only one of the
   two is changed.
4. **Changelog.** Rename `## [Unreleased]` to `## [0.1.0] - YYYY-MM-DD`, add an empty
   `## [Unreleased]` above it, and check that every entry describes the released behavior
   (entries were written incrementally; a few describe fixes of unreleased code).
5. **README.** Installation URL points to the current repository name; the feature table
   and the experiments table match `experiments/results/*.md`.
6. **Build.** `python -m build` (needs `pip install build`; or
   `uvx --from build pyproject-build`) → `dist/quantskeptic-0.1.0.tar.gz` and
   `dist/quantskeptic-0.1.0-py3-none-any.whl`. Check with `python -m zipfile -l dist/*.whl`
   and `tar tzf dist/*.tar.gz`; `twine check dist/*` if publishing to PyPI.
7. **Smoke test the wheel** in a clean environment per supported Python:
   `python -m venv /tmp/qs && /tmp/qs/bin/pip install "dist/<wheel>[dev,sklearn,plot]"`,
   then from a directory containing only `tests/`, `examples/`, `experiments/` and
   `pyproject.toml`: `/tmp/qs/bin/python -m pytest tests`.
8. **Commit** `chore(release): 0.1.0` and push; wait for CI.
9. **Maintainer only:** tag `v0.1.0`, create the GitHub release from the changelog section,
   publish to PyPI if wanted (`twine upload dist/*`).
10. **After the release:** changing a public signature now needs a QUESTIONS.md entry
    (CLAUDE.md); M7 may start.

## 4. Known points for the maintainer

- **sdist content.** Hatchling's default sdist includes every tracked file, so it ships
  the agent workflow files (`CLAUDE.md`, `.claude/settings.json`, `PROGRESS.md`,
  `QUESTIONS.md`, `reviews/`) next to the sources, tests, docs and experiment results
  (277 kB compressed). The wheel is clean. Excluding them needs a `[tool.hatch.build.targets.sdist]` section — a packaging
  decision left to you (Q4).
- **Repository name.** Sessions report that the repository moved to
  `valentinproux/quantskeptic`; `pyproject.toml` (`Repository`, `Changelog` URLs) and the
  README install commands still use `vqlentinn/quantskeptic`, which works only through
  GitHub's redirect.
