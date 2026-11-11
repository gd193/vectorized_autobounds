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
import re
from collections import defaultdict
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# Persistent XLA compilation cache, keyed by HLO: repeated runs and xdist workers
# reuse compiled programs, including the small per-shape ones of eager dispatch.
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "jnp_bounds" / "jax")
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
# Each xdist worker is a JAX process; the default 75% GPU preallocation per
# process cannot fit more than one worker on the device.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--runslow",
        action="store_true",
        default=False,
        help="Include slow tests (expensive compilation or execution).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: expensive compilation or execution (>30s); opt in with --runslow",
    )
    config.addinivalue_line(
        "markers",
        "warp: requires or executes Warp/CUDA kernels; included in the Warp gate",
    )
    config.addinivalue_line(
        "markers",
        "mlp: end-to-end MLP enclosure test; included only in the dedicated MLP gate",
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


def _normalize(val: object) -> str:
    """Normalize a parametrize value to a comparable string (handles
    jnp.float32, ints, str). Strips module prefix and class-repr
    boilerplate so `jnp.float32` and the string `"float32"` compare
    equal."""
    name = getattr(val, "__name__", None)
    if isinstance(name, str):
        return name
    s = str(val)
    return s.split(".")[-1] if "." in s else s


def _ids_for_axis(item: pytest.Item, axis: str) -> set[str]:
    cs = getattr(item, "callspec", None)
    if cs is None or axis not in cs.params:
        return set()
    return {_normalize(cs.params[axis])}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Avoid importing modules excluded from backend-specific test gates.

    Marker deselection normally happens after module import, which is too late:
    importing a Warp test can initialize CUDA. Module-level ``pytestmark`` is
    deliberately easy to detect before collection.
    """
    markexpr = config.option.markexpr.strip()
    if markexpr == "not warp":
        excluded_markers = ("warp",)
    elif markexpr == "not warp and not mlp":
        excluded_markers = ("warp", "mlp")
    elif markexpr == "warp and not mlp":
        excluded_markers = ("mlp",)
    elif markexpr == "mlp":
        excluded_markers = ("warp",)
    else:
        return None
    path = str(collection_path)
    if not path.endswith(".py"):
        return None
    try:
        source = collection_path.read_text(encoding="utf-8")
    except OSError:
        return None
    for marker in excluded_markers:
        if f"pytestmark = pytest.mark.{marker}" in source:
            return True
        marker_list = re.search(
            rf"pytestmark\s*=\s*\[[^\]]*pytest\.mark\.{marker}",
            source,
            re.DOTALL,
        )
        if marker_list is not None:
            return True
    return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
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

        seen: dict[str, set[str]] = {axis: set() for axis in required}
        for item in group:
            for axis in required:
                seen[axis] |= _ids_for_axis(item, axis)

        for axis, required_vals in required.items():
            required_str = {_normalize(v) for v in required_vals}
            missing = required_str - seen[axis]
            if missing:
                gaps.append(
                    f"  {base}: axis '{axis}' missing {sorted(missing)} (saw {sorted(seen[axis])})"
                )

    if gaps:
        raise pytest.UsageError("required_axes coverage gaps detected:\n" + "\n".join(gaps))

    # Validate the declared coverage above before excluding expensive cases.
    # Keep existing -m backend gates unchanged; --runslow only adds eligibility.
    if not config.getoption("--runslow"):
        slow = [item for item in items if item.get_closest_marker("slow") is not None]
        if slow:
            items[:] = [item for item in items if item.get_closest_marker("slow") is None]
            config.hook.pytest_deselected(items=slow)


@pytest.fixture(params=["endpoints", "midpoint_radius"])
def representation(request):
    """Shared storage cases; compact-radius tests can opt in through parametrization."""
    from jnp_bounds.types import Interval, MidpointRadius, ScalarRadius

    return {
        "endpoints": Interval,
        "midpoint_radius": MidpointRadius,
        "scalar_radius": ScalarRadius,
    }[request.param]
