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
from collections import defaultdict

import pytest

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
    # `required_axes(<axis>={values...}, ...)` declared at module
    # scope (`pytestmark = pytest.mark.required_axes(...)`) enforces
    # that the union of `parametrize` cells across every `def test_*`
    # in that module covers the declared values for each axis. Used
    # to lock the dim/dtype/degree matrix on the polynomial+IA test
    # files so future tests can't silently ship fp32-only or dim<3.
    # Failure raises `pytest.UsageError` at collection time, before
    # any test runs.
    config.addinivalue_line(
        "markers",
        "required_axes(**axes): every test in the module must collectively "
        "cover the declared axis values via `parametrize`",
    )
    config.addinivalue_line(
        "markers",
        "no_required_axes: opt out of the required_axes coverage check",
    )


def _normalize(val):
    """Normalize a parametrize value to a comparable string (handles
    jnp.float32, ints, str). Strips module prefix and class-repr
    boilerplate so `jnp.float32` and the string `"float32"` compare
    equal."""
    name = getattr(val, "__name__", None)
    if name is not None:
        return name
    s = str(val)
    return s.split(".")[-1] if "." in s else s


def _ids_for_axis(item, axis):
    cs = getattr(item, "callspec", None)
    if cs is None or axis not in cs.params:
        return set()
    return {_normalize(cs.params[axis])}


def pytest_collection_modifyitems(config, items):
    """Per-test enforcement: a test marked (directly or via module-
    level `pytestmark`) with `required_axes(axis=values, ...)` must
    have its parametrize cells collectively cover every declared
    value on every declared axis. Tests can opt out with the
    `no_required_axes` marker (e.g. constructor sanity tests that
    don't depend on dim or dtype).

    Module-level use:
        pytestmark = pytest.mark.required_axes(
            dim={1, 2, 3},
            dtype={"float32", "float64"},
        )

    Per-test opt-out:
        @pytest.mark.no_required_axes
        def test_pytree_roundtrip(): ...
    """
    by_func = defaultdict(list)
    for item in items:
        base = item.nodeid.split("[", 1)[0]
        by_func[base].append(item)

    gaps = []
    for base, group in by_func.items():
        first = group[0]
        if any(m.name == "no_required_axes" for m in first.iter_markers()):
            continue
        markers = list(first.iter_markers("required_axes"))
        if not markers:
            continue
        required = {}
        for m in markers:
            required.update(m.kwargs)
        if not required:
            continue

        seen = {axis: set() for axis in required}
        for item in group:
            for axis in required:
                seen[axis] |= _ids_for_axis(item, axis)

        for axis, required_vals in required.items():
            required_str = {_normalize(v) for v in required_vals}
            missing = required_str - seen[axis]
            if missing:
                gaps.append(
                    f"  {base}: axis '{axis}' missing {sorted(missing)} "
                    f"(saw {sorted(seen[axis])})"
                )

    if gaps:
        raise pytest.UsageError(
            "required_axes coverage gaps detected:\n" + "\n".join(gaps)
        )
