"""Top-level pytest configuration shared by every test tier.

GPU pinning: the test suite assumes a single device — multi-GPU JAX
can split work across devices, which makes per-element ulp tolerances
unstable across runs. Pinning runs all tiers (unit, property,
integration, e2e) on the same physical GPU.

Set at module import time so it lands before any `import jax` in test
modules (pytest imports conftest before collecting tests). Honors a
caller-set CUDA_VISIBLE_DEVICES; otherwise pins to GPU 1.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")


def pytest_configure(config):
    # The `slow` marker tags tests whose runtime exceeds ~30s on the
    # project GPU — bunny e2e validity sweeps, multi-batch TinyNN
    # validity loops, etc. Default `make test`/`make test-all` runs
    # them; users iterating fast can deselect with `-m "not slow"`.
    config.addinivalue_line(
        "markers",
        "slow: long-running tests (>30s); deselect with `-m \"not slow\"`",
    )
