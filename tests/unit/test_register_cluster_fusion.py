"""Public lowering, numerical equivalence, and offline audits for register fusion."""

import ast
import re
import shutil
import sys
from itertools import product
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import tracing
from jnp_bounds.autobounds import TaylorBounds, taylor_bounds
from jnp_bounds.compiler.dot_boundary import (
    DotBoundarySpec,
    get_dot_boundary,
    inspect_adjacent_affine,
    registered_dot_boundaries,
)
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.polynomial_roots import RootStatus
from jnp_bounds.primitives import bindings, registry
from jnp_bounds.primitives.composition import working_coefficient_layout
from jnp_bounds.runtime import KernelSpec, assert_fp32_clean, audit_ptx, compile_cuda_ptx, ffi
from jnp_bounds.runtime.compose import compose_enclosure
from jnp_bounds.runtime.roots import fused_compose_ray_roots, ray_envelope_roots
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from tests._containment import ContainmentCheck
from tests._polynomial_references import exact_range

Platform = Literal["cpu", "cuda"]
Representation = Literal["endpoints", "midpoint_radius"]

_BACKENDS = ("cpu", pytest.param("cuda", marks=pytest.mark.cuda))
_DTYPES = (np.float32, np.float64)
_REPRESENTATIONS = ("endpoints", "midpoint_radius")
_CODECS = (
    pytest.param(Interval, id="endpoints"),
    pytest.param(MidpointRadius, id="midpoint_radius"),
)
_PACKAGE = Path(__file__).resolve().parents[2] / "src/jnp_bounds"
_HALF_WIDTH = 0.125
_MATRIX_VECTOR_AXES = (((1,), (0,)), ((), ()))


def _device(backend: Platform) -> jax.Device:
    try:
        return jax.local_devices(backend=backend)[0]
    except (IndexError, RuntimeError, ValueError):
        if backend == "cpu":
            raise
        pytest.skip("CUDA device required")


@pytest.fixture
def cpu_device():
    with jax.default_device(_device("cpu")):
        yield


def _chain(x):
    return jax.nn.softplus(jnp.exp(x))


def _residual(x):
    return x + jax.nn.softplus(x)


def _activation_product(x):
    return jnp.tanh(x) * jax.nn.sigmoid(x)


def _diamond(x):
    hidden = jax.nn.softplus(x)
    return hidden, jnp.exp(hidden)


def _powers(x):
    return jnp.sqrt(x) + jax.lax.rsqrt(x)


def _sharp_chain(x):
    return jax.nn.swish(jax.nn.gelu(x, approximate=False))


def _weights(dtype):
    w1 = jnp.asarray([[4, 2, -1], [1, -3, 5], [-2, 4, 3], [3, 1, 2]], dtype=dtype) / 16
    w2 = jnp.asarray([[5, -2, 3, 1], [-1, 2, 4, 3]], dtype=dtype) / 8
    return w1, w2


def _residual_mlp(dtype):
    w1, w2 = _weights(dtype)
    b1 = jnp.asarray([0.25, 0.5, 0.125, 0.375], dtype=dtype)
    b2 = jnp.asarray([0.375, 0.25], dtype=dtype)

    def forward(x):
        hidden = jax.lax.dot_general(w1, x, _MATRIX_VECTOR_AXES) + b1
        return jax.lax.dot_general(w2, _residual(hidden), _MATRIX_VECTOR_AXES) + b2

    return forward


def _center(dim, dtype=np.float32, *, batch=None):
    point = jnp.arange(dim, dtype=dtype) / 8 + 0.375
    if batch is None:
        return point
    shifts = (jnp.arange(batch, dtype=dtype) % 4)[:, None] / 32
    return point + shifts


def _builder(
    forward,
    *,
    optimize: bool = True,
    batched: bool = False,
    representation: Representation = "endpoints",
    providers=None,
    trace_hook=None,
):
    bound = taylor_bounds(
        forward,
        2,
        optimize=optimize,
        batched=batched,
        composition_algorithm="specialized",
        interval_representation=representation,
        providers=providers,
        trace_hook=trace_hook,
    )

    def build(center):
        return bound(center, trust_region_size=jnp.asarray(2 * _HALF_WIDTH, dtype=center.dtype))

    return build


def _record_launches(monkeypatch: pytest.MonkeyPatch, *, execute: bool = False) -> list[KernelSpec]:
    """Record the common FFI invocation even when callers import it by name."""
    calls = []
    invoke = ffi.invoke_kernel

    def record(spec, inputs, result_shape_dtypes, **kwargs):
        calls.append(spec)
        if execute:
            return invoke(spec, inputs, result_shape_dtypes, **kwargs)
        return tuple(jnp.zeros(result.shape, result.dtype) for result in result_shape_dtypes)

    for name, module in tuple(sys.modules.items()):
        if name.startswith("jnp_bounds.") and getattr(module, "invoke_kernel", None) is invoke:
            monkeypatch.setattr(module, "invoke_kernel", record)
    return calls


def _assert_same_polynomial(actual: TaylorBounds, expected: TaylorBounds) -> None:
    a, b = actual.polynomial_enclosure, expected.polynomial_enclosure
    assert a.dim == b.dim
    assert a.degree == b.degree
    assert type(a.interval_coeffs) is type(b.interval_coeffs)
    for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_cluster_nested_vmap_matches_individual_queries(backend: Platform) -> None:
    with jax.default_device(_device(backend)):
        centers = jnp.linspace(-0.75, 0.75, 6, dtype=jnp.float32).reshape(2, 3, 1)
        build = _builder(_activation_product)
        mapped = jax.jit(jax.vmap(jax.vmap(build)))(centers)
        for i, j in product(range(2), range(3)):
            _assert_same_polynomial(jax.tree.map(lambda leaf: leaf[i, j], mapped), build(centers[i, j]))


@pytest.mark.parametrize(
    "forward, unfused_calls",
    (
        pytest.param(_chain, 2, id="chain"),
        pytest.param(_residual, 1, id="residual"),
        pytest.param(_activation_product, 3, id="product"),
    ),
)
def test_cluster_launch_count(cpu_device, monkeypatch, forward, unfused_calls) -> None:
    calls = _record_launches(monkeypatch)
    center = _center(2)
    _builder(forward, optimize=False)(center)
    assert len(calls) == unfused_calls
    unfused = tuple(calls)

    calls.clear()
    _builder(forward)(center)
    (fused,) = calls
    assert fused not in unfused


def test_cluster_preserves_both_diamond_outputs(cpu_device, monkeypatch) -> None:
    calls = _record_launches(monkeypatch, execute=True)
    center = _center(2)
    actual = _builder(_diamond)(center)
    (kernel,) = calls
    assert kernel.source.count("::template compose<") == 2

    expected = _builder(_diamond, optimize=False)(center)
    for a, b in zip(actual, expected, strict=True):
        _assert_same_polynomial(a, b)


def test_cluster_emits_distinct_power_configurations(cpu_device, monkeypatch) -> None:
    calls = _record_launches(monkeypatch, execute=True)
    center = _center(1)
    actual = _builder(_powers)(center)
    (kernel,) = calls
    configs = re.findall(
        r"(?:(?:namespace\s+(\w+)\s*\{)\s*)?struct\s+(PowCfg\w*)\b", kernel.source
    )
    assert len(configs) == len(set(configs)) == 2, configs
    _assert_same_polynomial(actual, _builder(_powers, optimize=False)(center))


def test_trace_hook_opts_out_of_register_fusion(cpu_device, monkeypatch) -> None:
    calls = _record_launches(monkeypatch)
    events = {False: [], True: []}

    def hook(optimize):
        def observe(operation, *_):
            events[optimize].append(tuple(eqn.primitive.name for eqn in operation.eqns))

        return observe

    for optimize in (False, True):
        calls.clear()
        _builder(_chain, optimize=optimize, trace_hook=hook(optimize))(_center(1))
        assert len(calls) == 2

    assert len(events[False]) >= 2
    assert events[True] == events[False]


def test_two_sharp_searches_split_at_the_register_boundary(cpu_device, monkeypatch) -> None:
    calls = _record_launches(monkeypatch)
    _builder(_sharp_chain, providers={"swish": "swish/sharp", "gelu": "gelu/sharp"})(_center(1))
    first, second = calls
    assert "GeluSharp" in first.source
    assert "SwishSharp" in second.source
    assert "SwishSharp" not in first.source
    assert "GeluSharp" not in second.source


def test_cluster_reuses_the_cached_artifact_across_batch_sizes(cpu_device) -> None:
    build = _builder(_chain, batched=True)
    keys = set()
    for batch in (32, 256, 1024):
        center = _center(1, batch=batch)
        jaxpr = jax.make_jaxpr(build)(center).jaxpr
        (launch,) = (eqn for eqn in jaxpr.eqns if eqn.primitive.name == "ffi_call")
        attributes = dict(launch.params["attributes"])
        assert attributes["batch"] == batch
        keys.add(attributes["artifact_key"])
        result = build(center)
        assert result.polynomial_enclosure.data_shape == (batch, 1)
    assert len(keys) == 1


def _check_sampled_containment(forward, bound: TaylorBounds, check: ContainmentCheck, label: str):
    """Compare exact evaluation of stored coefficients with the rounded JAX forward pass."""
    poly = bound.polynomial_enclosure
    assert isinstance(poly, MixedIntervalPolynomial)
    center = bound.x0
    dim = poly.dim
    rng = np.random.default_rng(515)
    offsets = np.vstack(
        (
            np.zeros((1, dim)),
            list(product((-_HALF_WIDTH, _HALF_WIDTH), repeat=dim)),
            rng.integers(-32, 33, (12, dim)) / 256,
        )
    )
    points = center + jnp.asarray(
        offsets[:, None, :] if bound.batched else offsets, dtype=center.dtype
    )
    native = jax.vmap(forward) if bound.batched else forward
    truth = np.asarray(jax.jit(jax.vmap(native))(points))
    center_host = np.asarray(center, dtype=np.float64)
    exponents = np.asarray(poly.exponents)
    features = int(np.prod(poly.data_shape[1:]))
    columns = int(np.prod(poly.data_shape))
    with mp.workdps(80):
        for index, point in enumerate(np.asarray(points)):
            # Centers and offsets are dyadic, including the sampled box corners.
            delta = point - center_host
            endpoints = [
                exact_range(
                    poly, column, exponents, delta[column // features] if bound.batched else delta
                )
                for column in range(columns)
            ]
            lo, hi = (
                np.asarray(values, dtype=object).reshape(truth[index].shape)
                for values in zip(*endpoints, strict=True)
            )
            check.observe(
                lo,
                hi,
                truth[index],
                msg=f"{label}, center={np.asarray(center)}, offset={delta}, degree={poly.degree}",
            )


_ELEMENTWISE_CASES = (
    *(
        pytest.param(_chain, dim, dtype, rep, False, id=f"chain-d{dim}-{dtype.__name__}-{rep}")
        for dim, dtype, rep in product((1, 2), _DTYPES, _REPRESENTATIONS)
    ),
    *(
        pytest.param(
            _residual, dim, np.float32, "endpoints", batched, id=f"residual-d{dim}-b{batched}"
        )
        for dim, batched in product((2, 3), (False, True))
    ),
    *(
        pytest.param(_activation_product, dim, np.float32, "endpoints", False, id=f"product-d{dim}")
        for dim in (1, 2)
    ),
)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("forward, dim, dtype, representation, batched", _ELEMENTWISE_CASES)
def test_elementwise_cluster_equivalence_and_containment(
    backend, forward, dim, dtype, representation, batched, monkeypatch
) -> None:
    with jax.enable_x64(True), jax.default_device(_device(backend)):
        center = _center(dim, dtype, batch=4 if batched else None)
        opts = dict(batched=batched, representation=representation)
        calls = _record_launches(monkeypatch, execute=True)
        fused = _builder(forward, **opts)(center)
        (kernel,) = calls
        assert kernel.name == "register_cluster"
        unfused = _builder(forward, optimize=False, **opts)(center)
        _assert_same_polynomial(fused, unfused)
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        for label, bound in (("unfused", unfused), ("fused", fused)):
            _check_sampled_containment(
                forward, bound, check, f"{label} {backend} {representation}"
            )
        check.finish()


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("representation", _REPRESENTATIONS)
def test_prepared_residual_mlp_equivalence_and_containment(
    backend, representation, monkeypatch
) -> None:
    with jax.default_device(_device(backend)), jax.default_matmul_precision("highest"):
        center = _center(3, batch=4)
        forward = _residual_mlp(np.float32)
        opts = dict(batched=True, representation=representation)
        calls = _record_launches(monkeypatch, execute=True)
        fused = _builder(forward, **opts)(center)
        (kernel,) = calls
        assert "::store_prepared(" in kernel.source
        unfused = _builder(forward, optimize=False, **opts)(center)
        a, b = fused.polynomial_enclosure, unfused.polynomial_enclosure
        assert type(a.interval_coeffs) is type(b.interval_coeffs)
        assert a.degree == b.degree == 2
        # Prepared interval matmuls can round differently from the unfused contraction.
        tol = 32 * np.finfo(np.float32).eps
        np.testing.assert_allclose(a.real_coeffs, b.real_coeffs, rtol=tol, atol=tol)
        for left, right in zip(
            ia.endpoints(a.interval_coeffs), ia.endpoints(b.interval_coeffs), strict=True
        ):
            np.testing.assert_allclose(left, right, rtol=tol, atol=tol)
        derivative = jax.jit(jax.vmap(jax.jacfwd(forward)))(center)
        axes, _ = quadratic_layout(3)
        derivative_coeffs = jnp.moveaxis(derivative[..., list(axes)], -1, 0)
        for poly in (a, b):
            np.testing.assert_allclose(poly.real_coeffs[1:], derivative_coeffs, rtol=tol, atol=tol)
        check = ContainmentCheck(dtype=center.dtype, ulp_tolerance=4)
        for label, bound in (("unfused", unfused), ("fused", fused)):
            _check_sampled_containment(
                forward, bound, check, f"{label} residual MLP {backend} {representation}"
            )
        check.finish()


def _ray_inputs(dim, degree, dtype, codec):
    fixed, top = working_coefficient_layout(dim, degree)
    center = jnp.asarray([0.25, 0.375, 0.5], dtype=dtype)
    real = jnp.zeros((fixed, center.size), dtype=dtype).at[0].set(center)
    real = real.at[1 : dim + 1].set(0.5)
    lower = jnp.full((top, center.size), -1 / 64, dtype=dtype)
    upper = jnp.full((top, center.size), 1 / 32, dtype=dtype)
    poly = MixedIntervalPolynomial(real, ia.from_endpoints(lower, upper, like=codec), dim=dim)
    half = jnp.full((dim,), 0.5, dtype=dtype)
    box = ia.from_endpoints(-half, half, like=codec)
    direction = jnp.asarray([1.0, -0.25, 0.125][:dim], dtype=dtype)
    return poly, box, direction


_TERMINAL_ROOT_PRIMITIVES = (
    ("softplus", None, jax.nn.softplus),
    ("exp", None, jnp.exp),
    ("tanh", None, jnp.tanh),
    ("swish", "swish/sharp", jax.nn.swish),
)

_TERMINAL_ROOT_CASES = (
    # Full primitive x dtype x codec matrix across (1,2), (1,3), (3,2) + targeted (3,3) witnesses
    # so cold NVRTC/Clang compilation stays practical while covering every axis.
    *(
        pytest.param(
            prim, prov, fwd, dtype, codec, dim, deg, bias, rng, open_lo,
            id=f"{prim}-{dtype.__name__}-{'ep' if codec is Interval else 'mr'}-d{dim}g{deg}",
        )
        for (dim, deg, bias, rng, open_lo) in (
            (1, 2, False, False, False),
            (1, 3, True, False, True),
            (3, 2, False, True, True),
        )
        for i, (prim, prov, fwd) in enumerate(_TERMINAL_ROOT_PRIMITIVES)
        for dtype, codec in (
            (_DTYPES[i % 2], Interval),
            (_DTYPES[(i + 1) % 2], MidpointRadius),
        )
    ),
    pytest.param(
        "softplus", None, jax.nn.softplus, np.float32, Interval, 3, 3, True, True, False,
        id="softplus-float32-ep-d3g3",
    ),
    pytest.param(
        "exp", None, jnp.exp, np.float64, MidpointRadius, 3, 3, True, True, False,
        id="exp-float64-mr-d3g3",
    ),
)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "primitive, provider, forward, dtype, codec, dim, degree, has_bias, has_range, lower_open",
    _TERMINAL_ROOT_CASES,
)
def test_terminal_compose_roots_match_unfused_exactly(
    backend,
    primitive,
    provider,
    forward,
    dtype,
    codec,
    dim,
    degree,
    has_bias,
    has_range,
    lower_open,
    monkeypatch,
) -> None:
    with jax.enable_x64(True), jax.default_device(_device(backend)):
        poly, box, direction = _ray_inputs(dim, degree, dtype, codec)
        bias = jnp.asarray(0.0625, dtype=dtype) if has_bias else None
        supplied_range = (
            ia.from_endpoints(
                jnp.asarray(-0.1875, dtype=dtype), jnp.asarray(0.9375, dtype=dtype), like=codec
            )
            if has_range
            else None
        )
        composed, _ = compose_enclosure(
            primitive, poly, box, supplied_range, degree=degree, provider=provider, bias=bias
        )
        assert isinstance(composed, MixedIntervalPolynomial)
        level = forward(poly.real_coeffs[0] + (0 if bias is None else bias) + 0.125)
        level = level.at[-1].set(composed.real_coeffs[0, -1])
        opts = dict(
            side=jnp.asarray([-1, 1, 1], dtype=jnp.int32),
            domain=(0.0, 0.5),
            lower_open=lower_open,
            level=level,
        )
        expected = ray_envelope_roots(composed, direction, **opts)
        calls = _record_launches(monkeypatch, execute=True)
        actual = fused_compose_ray_roots(
            primitive,
            poly,
            box,
            direction,
            degree=degree,
            provider=provider,
            bias=bias,
            supplied_range=supplied_range,
            **opts,
        )
        (kernel,) = calls
        assert "ray_envelope_roots" in kernel.source
        for field in ("roots", "valid", "status"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
        assert np.all(np.asarray(actual.status) == RootStatus.OK)
        assert np.all(np.any(np.asarray(actual.valid)[:, :2], axis=0))
        assert bool(np.any(np.asarray(actual.roots)[:, -1] == 0)) == (not lower_open)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(("side", "domain"), ((0, (0.0, 0.5)), (1, (-0.125, 0.5))))
def test_terminal_compose_roots_reports_invalid_input(backend, side, domain) -> None:
    with jax.default_device(_device(backend)):
        poly, box, direction = _ray_inputs(1, 2, np.float32, Interval)
        actual = fused_compose_ray_roots(
            "softplus", poly, box, direction, side=side, domain=domain, degree=2, level=0.875
        )
    assert np.all(np.asarray(actual.status) == RootStatus.INVALID_INPUT)
    assert not np.any(np.asarray(actual.valid))
    assert np.all(np.isnan(np.asarray(actual.roots)))


@pytest.mark.parametrize("codec", _CODECS)
def test_dot_boundary_registered_codec_uses_a_freestanding_header(codec) -> None:
    spec = get_dot_boundary(codec)
    assert isinstance(spec, DotBoundarySpec)
    assert spec in registered_dot_boundaries()
    assert spec.representation is codec
    assert spec.prepared_buffers == (1 if codec is Interval else 2)
    header = _PACKAGE / "native/include" / spec.header
    source = header.read_text(encoding="utf-8")
    assert source.splitlines()[0] == "#pragma once"
    for include in re.findall(r"^\s*#\s*include(?:_next)?\s+([^\n]+)", source, re.MULTILINE):
        assert re.fullmatch(r'"jnp/[^"]+"', include.strip()), (header, include)


def test_adjacent_affine_inspection_requires_static_weights(cpu_device) -> None:
    w1, w2 = _weights(np.float32)
    center = _center(3)

    def forward(first, second, x):
        hidden = jax.lax.dot_general(first, x, _MATRIX_VECTOR_AXES) + np.float32(0.125)
        return jax.lax.dot_general(second, jax.nn.softplus(hidden), _MATRIX_VECTOR_AXES)

    registry = bindings.snapshot()
    static = tracing.plan(jax.make_jaxpr(lambda x: forward(w1, w2, x))(center), registry)
    dynamic = tracing.plan(jax.make_jaxpr(forward)(w1, w2, center), registry)
    (pair,) = inspect_adjacent_affine(static)
    constants = dict(zip(static.closed.jaxpr.constvars, static.closed.consts, strict=True))
    for operation, weight, expected in (
        (pair.first_dot, pair.first_weight, w1),
        (pair.second_dot, pair.second_weight, w2),
    ):
        (equation,) = operation.eqns
        assert equation.primitive is jax.lax.dot_general_p
        assert weight in operation.invars
        assert weight in constants
        np.testing.assert_array_equal(constants[weight], expected)
    assert pair.activation is not None
    assert inspect_adjacent_affine(dynamic) == ()


def test_register_cluster_compiler_remains_primitive_blind() -> None:
    names = "|".join(re.escape(name) for name in sorted(registry.primitives()))
    primitive = re.compile(rf"(?<![a-z0-9])(?:{names})(?![a-z0-9])", re.IGNORECASE)
    files = sorted((_PACKAGE / "compiler").rglob("*.py"))
    assert files
    for path in (*files, _PACKAGE / "graph_optimizations.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                spelling = node.value
            elif isinstance(node, ast.Attribute):
                spelling = node.attr
            elif isinstance(node, (ast.alias, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                spelling = node.name
            elif isinstance(node, ast.Name):
                spelling = node.id
            else:
                continue
            assert not primitive.search(spelling), (path, node.lineno, spelling)


def _audit_fp32(kernel: KernelSpec, *, stackless: bool = False) -> None:
    local_ptxas = Path(sys.executable).resolve().with_name("ptxas")
    if not local_ptxas.is_file() and shutil.which("ptxas") is None:
        pytest.skip("Offline spill audit requires ptxas")
    try:
        ptx = compile_cuda_ptx(
            kernel.source,
            compute_arch="compute_90",
            fast_math=kernel.fast_math,
            maxrregcount=kernel.maxrregcount,
        )
    except RuntimeError as error:
        if str(error).startswith("Could not load CUDA NVRTC"):
            pytest.skip(str(error))
        raise
    report = audit_ptx(ptx, arch="sm_90", block_size=kernel.block_size)
    assert report.registers is not None, report
    assert report.spill_stores_bytes == report.spill_loads_bytes == 0, report
    if stackless:
        assert report.stack_frame_bytes == 0, report
    assert_fp32_clean(report, max_registers=255)


@pytest.mark.parametrize(
    "case, dim, representation",
    (
        ("chain", 1, "endpoints"),
        ("chain", 3, "endpoints"),
        ("prepared_residual", 3, "endpoints"),
        ("prepared_residual", 3, "midpoint_radius"),
        ("product", 2, "endpoints"),
    ),
)
def test_register_cluster_fp32_ptx(cpu_device, monkeypatch, case, dim, representation) -> None:
    forward = {"chain": _chain, "product": _activation_product}.get(case)
    if forward is None:
        forward = _residual_mlp(np.float32)
    calls = _record_launches(monkeypatch)
    _builder(forward, representation=representation)(_center(dim))
    (kernel,) = calls
    if case == "prepared_residual":
        codec = Interval if representation == "endpoints" else MidpointRadius
        spec = get_dot_boundary(codec)
        assert spec.cpp_codec in kernel.source
        assert "::store_prepared(" in kernel.source
    _audit_fp32(kernel)


@pytest.mark.parametrize(
    "name, activation",
    (("gelu", lambda x: jax.nn.gelu(x, approximate=False)), ("swish", jax.nn.swish)),
)
def test_sharp_residual_dispatch_is_stackless(cpu_device, monkeypatch, name, activation) -> None:
    calls = _record_launches(monkeypatch)
    _builder(lambda x: activation(x) + x, providers={name: f"{name}/sharp"})(_center(1))
    (kernel,) = calls
    _audit_fp32(kernel, stackless=True)


@pytest.mark.parametrize(
    ("primitive", "dim", "degree"),
    (("softplus", 3, 2), ("softplus", 1, 3), ("exp", 3, 2)),
)
def test_terminal_compose_roots_fp32_ptx(cpu_device, monkeypatch, primitive, dim, degree) -> None:
    poly, box, direction = _ray_inputs(dim, degree, np.float32, Interval)
    calls = _record_launches(monkeypatch)
    fused_compose_ray_roots(primitive, poly, box, direction, side=1, degree=degree, level=0.875)
    (kernel,) = calls
    assert "ray_envelope_roots" in kernel.source
    _audit_fp32(kernel)
