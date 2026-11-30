#!/usr/bin/env bash
# Quality gate. Run before every commit; CI runs exactly this script.
# Agents must not edit this file (see CLAUDE.md).
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> ruff lint"
ruff check .

echo "==> ruff format (check)"
ruff format --check .

echo "==> mypy (strict, src/)"
mypy

echo "==> pytest + coverage + doctests"
python -m pytest \
  --cov=quantskeptic --cov-report=term-missing --cov-fail-under=90 \
  --doctest-modules src tests

echo "==> all checks passed"
