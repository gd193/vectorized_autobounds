# vectorized_autobounds — test/bench/diagnostic targets.
#
# Layered test invocation:
#
#   make test-fast       — unit + property tests (target: a few minutes,
#                          fast enough for the pre-commit / iteration loop).
#   make test            — fast tier + integration (target: ~10 min).
#   make test-all        — adds the e2e tier (bunny suites, ~10-20 min more).
#
# Benchmarks and diagnostics are NOT run by any test target — they're
# tools, not gates.

PY ?= $(or $(wildcard /system/apps/userenv/$(USER)/jax_env/bin/python),python3.14)
PYTEST ?= $(PY) -m pytest
PYTEST_ARGS ?=
RUFF ?= ruff
PYRIGHT ?= pyright
PYTHONPATH := $(CURDIR)/src
export PYTHONPATH

.PHONY: test-fast test test-jax test-warp test-mlp test-all lint lint-fix format format-check typecheck check clean help

help:
	@echo "Targets:"
	@echo "  test-fast    — unit + property tests"
	@echo "  test         — fast tier + integration"
	@echo "  test-jax     — unit + property + integration, excluding Warp and MLP tests"
	@echo "  test-warp    — Warp-marked unit + integration tests, excluding MLP tests"
	@echo "  test-mlp     — dedicated JAX and Warp MLP integration tests"
	@echo "  test-all     — full suite (fast + integration + e2e)"
	@echo "  lint         — ruff check (config: ruff.toml)"
	@echo "  lint-fix     — ruff check --fix (safe fixes only)"
	@echo "  format       — ruff format"
	@echo "  format-check — ruff format --check (no writes)"
	@echo "  typecheck    — pyright (config: pyrightconfig.json)"
	@echo "  check        — lint + format-check + typecheck"
	@echo "  benchmarks/  — Warp composition and polynomial layout benchmarks"
	@echo "  tools/       — test coverage and parameter-axis audits"
	@echo "  diagnostics/ — diagnostic scripts"

test-fast:
	$(PYTEST) tests/unit tests/property $(PYTEST_ARGS)

test:
	$(PYTEST) tests/unit tests/property tests/integration $(PYTEST_ARGS)

test-jax:
	$(PYTEST) tests/unit tests/property tests/integration -m "not warp and not mlp" $(PYTEST_ARGS)

test-warp:
	$(PYTEST) tests/unit tests/integration \
		-m "warp and not mlp" $(PYTEST_ARGS)

test-mlp:
	$(PYTEST) tests/integration/test_taylor_bounds_mlp.py -m mlp $(PYTEST_ARGS)

test-all:
	$(PYTEST) tests $(PYTEST_ARGS)

lint:
	$(RUFF) check .

lint-fix:
	$(RUFF) check --fix .

format:
	$(RUFF) format .

format-check:
	$(RUFF) format --check .

check: lint format-check typecheck

typecheck:
	$(PYRIGHT)

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
