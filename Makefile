VENV := .venv/bin
PYTHON := $(VENV)/python
SESSION ?= probe1

.PHONY: check lint test type install install-deps install-package bench bench-refine

check: lint test type

lint:
	$(VENV)/ruff check .
	$(VENV)/ruff format --check .

test:
	$(PYTHON) -m unittest discover -s tests -t .

type:
	$(VENV)/mypy notesai

install: install-deps install-package

install-deps:
	uv pip install --python $(PYTHON) -r requirements-dev.txt

install-package:
	uv pip install --python $(PYTHON) -e .

bench:
	@echo "notesai bench is not implemented yet: it needs the ICSI corpus and DER scoring"
	@exit 1

# Timed refined-pass comparison (GPU vs CPU) for one session: make bench-refine SESSION=probe1
bench-refine:
	@./scripts/bench-refine.sh "$(SESSION)"
