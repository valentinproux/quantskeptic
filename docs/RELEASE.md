# Release checklist — v0.1.0

## 1. Readiness against VISION.md "What done looks like for v0.1.0"

| Criterion | Status | Evidence |
|---|---|---|
| Sharpe statistics, multiple testing, leakage-free CV, overfitting diagnostics | ✅ | `docs/METHODS.md` status column |
| Test coverage >= 90 % | ✅ 100 % | `bash scripts/check.sh`, 1 673 tests and doctests |
| Every public function documented, cited, validated | ✅ | `tests/test_api.py` (docstring sections), `docs/METHODS.md` |
| Input validation of the public API | ✅ | `tests/test_input_validation.py` (deterministic sweep), `tests/test_fuzz.py` (hypothesis) |
| "Mining noise" experiment from a single command | ✅ | `python experiments/mining_noise.py` (≈ 90 s), figures in the README |
| `pip install .` works on Python 3.11–3.13 | ✅ | wheel built and its test suite run on 3.11.18, 3.12.3, 3.13.18 (below) |
| CI green | ✅ | GitHub Actions on 3.11, 3.12 and 3.13 |

## 2. Release steps

1. **Sync and gate.** `git pull --rebase origin main`, `uv sync --all-extras` (or
   `pip install -e ".[dev,sklearn,plot]"`), `bash scripts/check.sh` → all checks passed.
2. **Remote CI.** The latest `main` run is green on 3.11, 3.12 and 3.13 (Actions tab).
3. **Version bump** in both places, then reinstall so that the metadata follows:
   `pyproject.toml` (`[project] version`) and `src/quantskeptic/__init__.py`
   (`__version__`). `tests/test_api.py::test_version_matches_the_package_metadata` fails
   if only one of the two is changed.
4. **Changelog.** Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and add an empty
   `## [Unreleased]` above it.
5. **README.** Installation URL points to the current repository; the feature table and
   the experiments table match `experiments/results/*.md`.
6. **Build.** `python -m build` (needs `pip install build`; or
   `uvx --from build pyproject-build`) → `dist/quantskeptic-X.Y.Z.tar.gz` and
   `dist/quantskeptic-X.Y.Z-py3-none-any.whl`. Check with `python -m zipfile -l dist/*.whl`
   and `tar tzf dist/*.tar.gz`; `twine check dist/*` if publishing to PyPI.
7. **Smoke test the wheel** in a clean environment per supported Python:
   `python -m venv /tmp/qs && /tmp/qs/bin/pip install "dist/<wheel>[dev,sklearn,plot]"`,
   then from a directory containing only `tests/`, `examples/`, `experiments/` and
   `pyproject.toml`: `/tmp/qs/bin/python -m pytest tests`.
8. **Commit** `chore(release): X.Y.Z` and push; wait for CI.
9. **Tag** `vX.Y.Z`, create the GitHub release from the changelog section, publish to PyPI
   if wanted (`twine upload dist/*`).
10. **After the release:** a change to a public signature is a breaking change and goes
    under `Changed` in the CHANGELOG.

## 3. State of v0.1.0 (2026-12-14)

Steps 1–8 are done; step 9 (tag, GitHub release, PyPI) is left.
- Version `0.1.0` in `pyproject.toml` and `__init__.py`; classifier `3 - Alpha`; CHANGELOG
  section `[0.1.0] - 2026-12-14` with an empty `[Unreleased]` above it.
- The wheel contains only `quantskeptic/` and the license.
- The wheel installed with `[dev,sklearn,plot]` in fresh venvs passes the 1 617 tests of
  `tests/` on Python 3.11.18, 3.12.3 and 3.13.18; `scripts/check.sh` passes
  (1 673 tests and doctests, coverage 100 %).
- If the tag is not cut on 2026-12-14, update the date of the CHANGELOG heading.
