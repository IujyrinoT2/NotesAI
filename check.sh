#!/usr/bin/env bash
# Static checks for NotesAI. Runs the pinned venv tooling, in order.
set -euo pipefail
cd "$(dirname "$0")"

VENV=".venv/bin"

echo "== ruff check =="
"$VENV"/ruff check notesai

echo "== ruff format (diff only) =="
if ! "$VENV"/ruff format --diff notesai tests; then
    echo "format: run '$VENV/ruff format notesai tests'"
    exit 1
fi
echo "format: clean"

echo "== unit tests =="
"$VENV"/python -m unittest discover -s tests -t .

echo "== mypy (strict) =="
"$VENV"/mypy notesai

echo "all checks passed"
