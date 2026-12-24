# Release checklist

1. **Sync and gate.** `git pull --rebase origin main`, `uv sync --all-extras` (or
   `pip install -e ".[dev,sklearn,plot,docs]"`), `bash scripts/check.sh` and
   `mkdocs build --strict` pass.
2. **Remote CI.** The latest `main` run is green on 3.11, 3.12 and 3.13 (Actions tab).
3. **Version bump** in both places, then reinstall so that the metadata follows:
   `pyproject.toml` (`[project] version`) and `src/quantskeptic/__init__.py`
   (`__version__`). `tests/test_api.py::test_version_matches_the_package_metadata` fails
   if only one of the two is changed.
4. **Changelog.** Rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and add an empty
   `## [Unreleased]` above it.
5. **README.** The feature table and the experiments table match
   `experiments/results/*.md`. Links are absolute: PyPI shows the README too.
6. **Build.** `python -m build` (needs `pip install build`; or
   `uvx --from build pyproject-build`) → `dist/quantskeptic-X.Y.Z.tar.gz` and
   `dist/quantskeptic-X.Y.Z-py3-none-any.whl`; `twine check --strict dist/*`. The wheel
   contains only `quantskeptic/` and the license.
7. **Smoke test the wheel** in a clean environment per supported Python:
   `python -m venv /tmp/qs && /tmp/qs/bin/pip install "dist/<wheel>[dev,sklearn,plot]"`,
   then from a directory containing only `tests/`, `examples/`, `experiments/`, `docs/` and
   `pyproject.toml`: `/tmp/qs/bin/python -m pytest tests`.
8. **Commit** `chore(release): X.Y.Z` and push; wait for CI.
9. **Tag** `vX.Y.Z` and create the GitHub release from the changelog section.
10. **PyPI.** Actions → Publish → Run workflow, on the tag. The workflow refuses any ref
    other than the tag of the packaged version.

A change to a public signature or to a default result goes under `Changed` in the CHANGELOG.

## One-time setup

- **PyPI trusted publishing** (no token to store): on <https://pypi.org/manage/account/publishing/>
  add a pending publisher with project `quantskeptic`, owner `valentinproux`, repository
  `quantskeptic`, workflow `publish.yml`, environment `pypi`.
- **Documentation site**: Settings → Pages → Source: *GitHub Actions*. The `Docs` workflow
  builds the site on every push and deploys it once Pages is enabled. Then link
  <https://valentinproux.github.io/quantskeptic/> from the README and `pyproject.toml`.
