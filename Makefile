# vectorized_autobounds — test and development targets.
#
# Layered test invocation:
#
#   make test-fast       — unit tests (target: a few minutes,
#                          fast enough for the pre-commit / iteration loop).
#   make test            — fast tier + integration (target: ~10 min).
#   make test-all        — adds the e2e tier (bunny suites, ~10-20 min more).

PY ?= $(or $(wildcard /system/apps/userenv/$(USER)/jax_env/bin/python),python3.14)
PYTEST ?= $(PY) -m pytest
PYTEST_ARGS ?=
RUFF ?= ruff
PYRIGHT ?= pyright
PYTHONPATH := $(CURDIR)/src
export PYTHONPATH

.PHONY: test-fast test test-cpu test-cuda test-mlp test-all lint lint-fix format format-check typecheck check clean help lint-cpp format-cpp format-check-cpp typecheck-cpp check-cpp

help:
	@echo "Targets:"
	@echo "  test-fast    — unit tests"
	@echo "  test         — fast tier + integration"
	@echo "  test-cpu     — CPU unit + integration tests, excluding MLP tests"
	@echo "  test-cuda    — CUDA-marked unit + integration tests, excluding MLP tests"
	@echo "  test-mlp     — sampled MLP containment"
	@echo "  test-all     — full suite (fast + integration + e2e)"
	@echo "  lint         — Ruff and clang-tidy"
	@echo "  lint-fix     — ruff check --fix (safe fixes only)"
	@echo "  format       — Ruff and clang-format"
	@echo "  format-check — verify Python and native C++ formatting"
	@echo "  typecheck    — Pyright, clang++ and nvcc"
	@echo "  check        — lint + format-check + typecheck"
	@echo "  lint-cpp, format-cpp, format-check-cpp, typecheck-cpp, check-cpp — native headers and FFI bridge"
	@echo "  tools/       — test coverage and parameter-axis audits"
	@echo "  diagnostics/ — diagnostic scripts"

test-fast:
	$(PYTEST) tests/unit $(PYTEST_ARGS)

test:
	$(PYTEST) tests/unit tests/integration $(PYTEST_ARGS)

test-cpu:
	JAX_PLATFORMS=cpu $(PYTEST) tests/unit tests/integration -m "not cuda and not mlp" $(PYTEST_ARGS)

test-cuda:
	$(PYTEST) tests/unit tests/integration -m "cuda and not mlp" $(PYTEST_ARGS)

test-mlp:
	$(PYTEST) tests/integration/test_taylor_bounds_mlp.py -m mlp $(PYTEST_ARGS)

test-all:
	$(PYTEST) tests --runslow $(PYTEST_ARGS)

lint: lint-cpp
	$(RUFF) check .

lint-fix:
	$(RUFF) check --fix .

format: format-cpp
	$(RUFF) format .

format-check: format-check-cpp
	$(RUFF) format --check .

check: lint format-check typecheck

typecheck: typecheck-cpp
	$(PYRIGHT)

lint-cpp format-cpp format-check-cpp typecheck-cpp:
	$(PY) tools/check_native_cpp.py $(patsubst %-cpp,%,$@)

check-cpp: lint-cpp format-check-cpp typecheck-cpp

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf .ruff_cache src/jnp_bounds.egg-info
