"""Contracts for native composition, specialization, and the XLA FFI boundary."""

import ast
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from inspect import signature
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds.autobounds import taylor_bounds
from jnp_bounds.compiler import emit
from jnp_bounds.primitives import dispatch, registry
from jnp_bounds.primitives.composition import Params, working_coefficient_layout
from jnp_bounds.runtime import compose, roots, stages
from jnp_bounds.runtime.compiler import compile_cuda_ptx
from jnp_bounds.runtime.ffi import KernelSpec
from jnp_bounds.runtime.ptx_audit import audit_ptx
from jnp_bounds.types import Interval, MixedIntervalPolynomial
from tests._composition import compose_enclosure, composition_witness

_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _ROOT / "src/jnp_bounds"
_INCLUDE = _PACKAGE / "native/include"
_COMPOSITION = _INCLUDE / "jnp/composition"
_FP32 = np.dtype(np.float32)
_ALGORITHMS = {
    "Generic",
    "Path",
    "MonotonePath",
    "SharedPath",
    "Cubic",
    "SharpScalar",
    "Centered",
    "LogPath",
    "Reciprocal",
    "PositivePower",
}
_SQRT = (("exponent", 0.5), ("native", "sqrt"))


@pytest.fixture
def cpu_device() -> Iterator[None]:
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        yield


@pytest.mark.no_required_axes
def test_no_legacy_warp_or_jax_enclosures_references() -> None:
    for package in ("warp_kernels", "jax_enclosures"):
        assert not (_PACKAGE / package).exists(), package

    legacy = re.compile(r"\b(?:warp_kernels|jax_enclosures)\b|\b(?:from|import)\s+warp\b")
    source_files = [
        path for path in sorted(_PACKAGE.rglob("*")) if path.suffix in {".py", ".hpp", ".cpp"}
    ]
    matches = [
        f"{path.relative_to(_PACKAGE)}:{line_number}: {line.strip()}"
        for path in source_files
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if legacy.search(line)
    ]
    assert not matches, "\n".join(matches)
    for path in source_files:
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            assert not any(
                isinstance(node, ast.alias) and node.name.partition(".")[0] == "warp"
                for node in ast.walk(tree)
            ), path.relative_to(_PACKAGE)


def _without_cpp_comments(source: str) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.DOTALL)


@pytest.mark.no_required_axes
def test_native_headers_are_freestanding_and_hygienic() -> None:
    headers = sorted((_INCLUDE / "jnp").rglob("*.hpp"))
    assert headers
    includes: dict[Path, list[Path]] = {}
    generic_layers = {"core", "math", "codecs", "algebra", "composition"}
    include_root = _INCLUDE.resolve()

    for path in headers:
        header = path.relative_to(_INCLUDE)
        source = path.read_text(encoding="utf-8")
        assert source.partition("\n")[0] == "#pragma once", header
        assert not re.search(r"\b(?:CUDA_CALLABLE|WP_FORCEINLINE)\b|\bwp\s*::", source), header

        includes[header] = []
        source = _without_cpp_comments(source.replace("\\\n", ""))
        for directive in re.findall(r"^\s*#\s*(include(?:_next)?\b[^\n]*)", source, re.MULTILINE):
            match = re.fullmatch(r'include\s*"(jnp/[^"]+)"\s*', directive)
            assert match is not None, (header, directive)
            dependency = Path(match[1])
            resolved = (include_root / dependency).resolve()
            assert resolved.is_relative_to(include_root) and resolved.is_file(), (
                header,
                dependency,
            )
            assert resolved == include_root / dependency, (header, dependency)
            if header.parts[1] in generic_layers:
                assert dependency.parts[:2] != ("jnp", "primitives"), (header, dependency)
            if header.parts[1] == "core":
                assert dependency.parts[1] != "codecs", (header, dependency)
            includes[header].append(dependency)

    visited: set[Path] = set()

    def visit(header: Path, chain: tuple[Path, ...]) -> None:
        assert header not in chain, " -> ".join(map(str, (*chain, header)))
        if header in visited:
            return
        assert header in includes, f"Native dependency is outside the audited headers: {header}"
        for dependency in includes[header]:
            visit(dependency, (*chain, header))
        visited.add(header)

    for header in includes:
        visit(header, ())


@pytest.mark.no_required_axes
def test_uniform_compose_interface_across_algorithms() -> None:
    # Algorithms may specialize Dim or Deg, but every occurrence must agree.
    contract = re.compile(
        r"\bComposeResult\s*<\s*T\s*,\s*(?P<dim>Dim|[123])\s*,\s*(?P<deg>Deg|[123])\s*>"
        r"\s+compose\s*\(\s*const\s+Enclosure\s*<\s*T\s*,\s*(?P=dim)\s*,\s*(?P=deg)\s*,\s*F\s*>"
        r"\s*&\s*P\s*,\s*const\s+Box\s*<\s*T\s*,\s*(?P=dim)\s*>\s*&\s*X"
        r"\s*,\s*Interval\s*<\s*T\s*>\s+Y\s*\)"
    )
    range_presence = re.compile(
        r"\b(?:has_?(?:supplied_?)?range|range_?present|optional)\b"
        r"|\bbool\s+\w*(?:range|supplied)\w*",
        re.IGNORECASE,
    )

    algorithms = set()
    for filename in ("generic.hpp", "path.hpp", "sharp.hpp", "centered.hpp", "shared_path.hpp"):
        source = _without_cpp_comments((_COMPOSITION / filename).read_text(encoding="utf-8"))
        assert not range_presence.search(source), filename
        _, namespace, body = source.partition("namespace jnp::algo {")
        assert namespace, filename
        structs = re.split(r"^\s*struct\s+(\w+)\s*\{", body, flags=re.MULTILINE)
        for name, definition in zip(structs[1::2], structs[2::2], strict=True):
            assert name not in algorithms, (filename, name)
            algorithms.add(name)
            assert len(re.findall(r"\bcompose\s*\(", definition)) == 1, (filename, name)
            assert contract.search(definition), (filename, name)
    assert algorithms >= _ALGORITHMS


@pytest.mark.no_required_axes
@pytest.mark.parametrize(
    "module",
    (
        "runtime/compose.py",
        "interpreter.py",
        "compiler/ir.py",
        "compiler/clusters.py",
        "compiler/emit.py",
        "runtime/layout.py",
        "runtime/ffi.py",
        "runtime/compiler.py",
        "runtime/stages.py",
        "runtime/roots.py",
        "primitives/dispatch.py",
        "primitives/composition.py",
    ),
)
def test_generic_code_is_primitive_blind(module: str) -> None:
    primitive = re.compile(
        r"(?<![a-z0-9])(?:softplus|swish|gelu|sigmoid|tanh|sin|cos|log|exp|ipow)(?![a-z0-9])",
        re.IGNORECASE,
    )
    tree = ast.parse((_PACKAGE / module).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            spelling = node.value
        elif isinstance(node, ast.Attribute):
            spelling = node.attr
        elif isinstance(node, (ast.alias, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            spelling = node.name
        elif isinstance(node, ast.Name) and (module != "runtime/compiler.py" or node.id != "log"):
            spelling = node.id
        else:
            continue
        assert not primitive.search(spelling), (module, node.lineno, spelling)


@pytest.mark.no_required_axes
def test_minimal_algorithm_header_inclusion() -> None:
    algorithms = set()
    # Enumerate registrations, including non-default providers.
    for spec in registry._providers.values():  # pyright: ignore[reportPrivateUsage]
        witnesses: tuple[Params, ...]
        match spec.param_names:
            case ():
                witnesses = ((),)
            case ("exponent",):
                witnesses = ((("exponent", -1),), (("exponent", 3),))
            case ("exponent", "native"):
                witnesses = (
                    _SQRT,
                    (("exponent", -1.0), ("native", "pow")),
                    (("exponent", -2.0), ("native", "pow")),
                )
            case _:
                pytest.fail(f"Add parameter witnesses for {spec.primitive}/{spec.id}")

        emitted = set()
        for algorithm, dim, degree, params in product(
            registry.ALGORITHMS, (1, 2, 3), (1, 2, 3), witnesses
        ):
            target = registry.select_target(
                spec.primitive,
                algorithm,
                params,
                dim=dim,
                degree=degree,
                dtype=_FP32,
                provider=spec.id,
            )
            if target.algorithm_name in emitted:
                continue
            emitted.add(target.algorithm_name)
            kernel = composition_witness(
                target,
                dtype=_FP32,
                dim=dim,
                degree=degree,
                stored=working_coefficient_layout(dim, degree),
            )
            header = f'#include "jnp/composition/{target.algo_header}"'
            assert header in kernel.source, (spec.id, target.algorithm_name, header)
        assert {"Generic", *(rule.algorithm_name for rule in spec.rules)} <= emitted, spec.id
        algorithms.update(emitted)

    assert algorithms >= _ALGORITHMS


@pytest.mark.no_required_axes
@pytest.mark.parametrize(
    "emit, kwargs",
    (
        (compose.emit_scalar_kernel, {"degree": 2}),
        (composition_witness, {"dim": 1, "degree": 2, "stored": (2, 1)}),
        (
            stages.emit_product_kernel,
            {"dim": 1, "degree": 2, "stored_a": (2, 1), "stored_b": (2, 1)},
        ),
        (roots.emit_cubic_bound_kernel, {"steps": 6}),
        (roots.emit_quadratic_distance_kernel, {"dim": 1, "steps": 24}),
    ),
)
def test_kernel_cache_keys_are_canonical_and_batch_independent(emit, kwargs) -> None:
    parameters = signature(emit).parameters
    assert all("batch" not in name for name in parameters)
    kwargs = dict(kwargs)
    args = equivalent_args = ()
    if emit in (composition_witness, compose.emit_scalar_kernel):
        args = (registry.select_target("exp", "generic", (), dtype=np.float32, dim=1, degree=2),)
        equivalent_args = (
            registry.select_target("exp", "generic", (), dtype=jnp.float32, dim=1, degree=2),
        )
    elif "representation" in parameters:
        kwargs["representation"] = Interval
    equivalent = {
        name: tuple(map(np.int64, value)) if isinstance(value, tuple) else value
        for name, value in kwargs.items()
    }
    assert emit(*args, dtype=np.float32, **kwargs) is emit(
        *equivalent_args, dtype=jnp.float32, **equivalent
    )


@pytest.mark.no_required_axes
@pytest.mark.parametrize(
    "interval_count, has_bias, has_range, return_value_range",
    (
        (0, False, False, False),
        (1, False, False, False),
        (0, True, False, False),
        (0, False, True, False),
        (0, False, False, True),
        (1, True, True, True),
    ),
)
def test_fixed_only_and_optional_ffi_active_buffers(
    monkeypatch: pytest.MonkeyPatch,
    cpu_device: None,
    interval_count: int,
    has_bias: bool,
    has_range: bool,
    return_value_range: bool,
) -> None:
    real = jnp.array([[1.0, 1.5], [0.5, 0.25]], dtype=jnp.float32)
    top = jnp.zeros((interval_count, 2), dtype=jnp.float32)
    region = Interval(jnp.full((1,), -0.5, real.dtype), jnp.full((1,), 0.5, real.dtype))
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=1)
    bias = jnp.array([0.25, 0.5], dtype=real.dtype) if has_bias else None
    supplied = Interval(real[0] - 0.25, real[0] + 0.25) if has_range else None
    expected = [region.lower.reshape(1, 1), region.upper.reshape(1, 1), real]
    if interval_count:
        expected.extend((top, top))
    if supplied is not None:
        expected.extend((supplied.lower, supplied.upper))
    if bias is not None:
        expected.append(bias)

    calls: list[KernelSpec] = []

    def fake_invoke(spec: KernelSpec, inputs, result_shape_dtypes, **_):
        calls.append(spec)
        assert len(inputs) == len(expected)
        for actual, wanted in zip(inputs, expected, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        assert len(result_shape_dtypes) == (5 if return_value_range else 3)
        return tuple(jnp.zeros(result.shape, result.dtype) for result in result_shape_dtypes)

    monkeypatch.setattr("jnp_bounds.compiler.emit.invoke_kernel", fake_invoke)
    _, image = compose_enclosure(
        "exp", inner, region, supplied, degree=2, bias=bias, return_value_range=return_value_range
    )
    (kernel,) = calls
    assert ("Interval<T>::unconstrained()" in kernel.source) is (not has_range)
    assert (image is not None) is return_value_range


@pytest.fixture
def cluster_calls(monkeypatch):
    calls = []
    invoke = emit.invoke_kernel

    def record_call(spec, inputs, outputs, **kwargs):
        calls.append((spec.source, len(inputs), len(outputs)))
        return invoke(spec, inputs, outputs, **kwargs)

    monkeypatch.setattr(emit, "invoke_kernel", record_call)
    return calls


@pytest.mark.parametrize("optimize", [True, False])
def test_supplied_ranges_kernel_contract(monkeypatch, cpu_device, cluster_calls, optimize):
    """The first composition feeds a dot whose result feeds another composition."""
    keys = []
    emit_kernel = emit.emit_cluster_kernel

    def record_key(ir, axes, wide):
        keys.append(ir.cache_key())
        return emit_kernel(ir, axes, wide)

    monkeypatch.setattr(emit, "emit_cluster_kernel", record_key)
    weight = jnp.array([[0.5]], dtype=jnp.float32)

    def run(**options):
        keys.clear()
        cluster_calls.clear()
        bound = taylor_bounds(
            lambda x: jnp.exp(jnp.exp(x) @ weight),
            2,
            composition_algorithm="generic",
            interval_representation="endpoints",
            optimize=optimize,
            **options,
        )
        result = bound(jnp.zeros(1, weight.dtype), trust_region_size=jnp.float32(0.1))
        return tuple(keys), tuple(cluster_calls), result.polynomial_enclosure

    default_keys, default_calls, default = run()
    on_keys, on_calls, on = run(supplied_ranges=True)
    assert (default_keys, default_calls) == (on_keys, on_calls)
    for a, b in zip(jax.tree.leaves(default), jax.tree.leaves(on), strict=True):
        np.testing.assert_array_equal(a, b)

    off_keys, off_calls, _ = run(supplied_ranges=False)
    assert len(off_keys) == len(on_keys) == 2
    assert all(a != b for a, b in zip(on_keys, off_keys, strict=True))
    # Region endpoints plus fixed coefficients, then also top-degree endpoints.
    # A fused dot packs its interval coefficients in one output buffer.
    first_outputs = 2 if optimize else 3
    assert [(n, m) for _, n, m in off_calls] == [(3, first_outputs), (5, 3)]
    assert [(n, m) for _, n, m in on_calls] == [(5, first_outputs + 2), (7, 3)]
    for source, _, _ in off_calls:
        assert "Interval<T>::unconstrained()" in source
        assert ".range;" not in source
    for source, _, _ in on_calls:
        assert "Interval<T>::unconstrained()" not in source


@pytest.mark.parametrize("batched", [False, True])
def test_trace_hook_observes_but_does_not_supply_ranges(cpu_device, cluster_calls, batched):
    def hook(operation, inputs, outputs, region):
        assert inputs[0].value_range is not None
        assert outputs[0].value_range is not None

    bound = taylor_bounds(
        lambda x: jnp.exp(jnp.exp(x)),
        2,
        composition_algorithm="generic",
        interval_representation="endpoints",
        trace_hook=hook,
        supplied_ranges=False,
        batched=batched,
    )
    center = jnp.zeros((2, 1) if batched else (1,), jnp.float32)
    bound(center, trust_region_size=jnp.float32(0.1))
    assert len(cluster_calls) == 2
    for source, _, _ in cluster_calls:
        assert "Interval<T>::unconstrained()" in source
        assert ".range;" in source


@pytest.mark.no_required_axes
def test_selection_and_plan_retire_degree_above_three(cpu_device: None) -> None:
    assert not hasattr(dispatch.Selection(degree=2, dim=1, algorithm="generic"), "backend")
    coeffs = jnp.array([1.0, 0.5], dtype=jnp.float32)
    empty = jnp.empty((0,), dtype=coeffs.dtype)
    inner = MixedIntervalPolynomial(coeffs, Interval(empty, empty), dim=1)
    selection = dispatch.Selection(degree=4, dim=1, algorithm="generic")
    with pytest.raises(NotImplementedError):
        dispatch.plan("exp", inner, selection)
    with pytest.raises(NotImplementedError):
        taylor_bounds(
            jnp.exp, 4, composition_algorithm="generic", interval_representation="endpoints"
        )


@pytest.mark.no_required_axes
@pytest.mark.parametrize("degree", [1, 3])
def test_power_specialization_needs_only_the_requested_degree(degree: int) -> None:
    # NVRTC instantiates static policy members even when only the scalar kernel
    # is used. A nonquadratic power has no Plan2::kind.
    target = registry.select_target("pow", "generic", _SQRT, dtype=_FP32, dim=1, degree=degree)
    kernel = compose.emit_scalar_kernel(target, dtype=_FP32, degree=degree)
    try:
        ptx = compile_cuda_ptx(kernel.source)
    except RuntimeError as error:
        if str(error).startswith("Could not load CUDA NVRTC"):
            pytest.skip(str(error))
        raise
    assert "jnp_entry" in ptx


@pytest.mark.no_required_axes
@pytest.mark.parametrize("algorithm", ["generic", "specialized"])
def test_negative_power_without_primitive_image(cpu_device, algorithm):
    """Negative fractional powers need the composed polynomial's range."""
    real = jnp.array([2.0, 0.5], dtype=jnp.float32)
    empty = jnp.empty((0,), real.dtype)
    inner = MixedIntervalPolynomial(real, Interval(empty, empty), dim=1)
    box = Interval(jnp.array([-0.5], real.dtype), jnp.array([0.5], real.dtype))
    _, image = compose_enclosure(
        "pow",
        inner,
        box,
        degree=2,
        algorithm=algorithm,
        params=(("exponent", -2.5), ("native", "pow")),
        return_value_range=True,
    )
    assert isinstance(image, Interval)
    assert np.isfinite([image.lower, image.upper]).all()
    assert float(image.lower) <= 2.25**-2.5 < 1.75**-2.5 <= float(image.upper)


def _fp32_kernel(name: str) -> KernelSpec:
    if name.startswith(("quadratic/", "affine/")):
        form, primitive = name.split("/")
        affine = form == "affine"
        target = registry.select_target(primitive, "specialized", (), dtype=_FP32, dim=1, degree=2)
        return composition_witness(
            target,
            dtype=_FP32,
            dim=1,
            degree=2,
            stored=(2, 0) if affine else working_coefficient_layout(1, 2),
            has_bias=affine,
            range_axes=1 if affine else None,
            return_value_range=affine,
        )
    if name.startswith(("shared3/", "shared/")):
        dim = 2 if name.startswith("shared/") else 3
        target = registry.select_target(
            "softplus", "specialized", (), dtype=_FP32, dim=dim, degree=2
        )
        return composition_witness(
            target,
            dtype=_FP32,
            dim=dim,
            degree=2,
            stored=(dim + 1, 0) if name.endswith("/affine") else working_coefficient_layout(dim, 2),
            has_bias=True,
            range_axes="direct",
            return_value_range=True,
        )
    if name.startswith("scalar/"):
        target = registry.select_target(
            name.removeprefix("scalar/"), "generic", (), dtype=_FP32, dim=1, degree=2
        )
        return compose.emit_scalar_kernel(target, dtype=_FP32, degree=2)
    if name.startswith("product/"):
        dim, degree = (2, 3) if name == "product/taylor" else (3, 2)
        stored = working_coefficient_layout(dim, degree)
        return stages.emit_product_kernel(
            dtype=_FP32,
            dim=dim,
            degree=degree,
            stored_a=(dim + 1, 0) if name == "product/affine" else stored,
            stored_b=stored if name == "product/taylor" else (dim + 1, 0),
            representation=Interval,
        )
    primitive = name.partition("/")[0]
    dim = 2 if primitive == "pow" else 1
    target = registry.select_target(
        primitive,
        "specialized",
        _SQRT if primitive == "pow" else (),
        dtype=_FP32,
        dim=dim,
        degree=2,
        provider=name,
    )
    return composition_witness(
        target,
        dtype=_FP32,
        dim=dim,
        degree=2,
        stored=working_coefficient_layout(dim, 2),
        has_bias=True,
        range_axes=1,
        return_value_range=True,
    )


@pytest.mark.no_required_axes
@pytest.mark.parametrize(
    "name",
    (
        "exp",
        "softplus",
        "affine/sin",
        "affine/gelu",
        "affine/sigmoid",
        "affine/softplus",
        "quadratic/exp",
        "quadratic/softplus",
        "quadratic/tanh",
        "quadratic/sigmoid",
        "shared3/affine",
        "shared3/quadratic",
        "shared/affine",
        "shared/quadratic",
        "swish/sharp",
        "sin/sharp",
        "scalar/sin",
        "scalar/cos",
        "scalar/swish",
        "scalar/gelu",
        "scalar/tanh",
        "scalar/sigmoid",
        "log",
        "pow",
        "product/taylor",
        "product/affine",
        "product/mixed",
    ),
)
def test_fp32_ptx_clean_and_zero_spills_contract(name: str) -> None:
    local_ptxas = Path(sys.executable).resolve().with_name("ptxas")
    if not local_ptxas.is_file() and shutil.which("ptxas") is None:
        pytest.skip("Offline spill audit requires ptxas")
    kernel = _fp32_kernel(name)
    register_limits = {
        "affine/sin": 40,
        "affine/gelu": 40,
        "affine/sigmoid": 40,
        "affine/softplus": 40,
        "quadratic/exp": 32,
        "quadratic/softplus": 40,
        "quadratic/tanh": 56,
        "quadratic/sigmoid": 64,
        "shared3/affine": 48,
        "shared3/quadratic": 72,
        "shared/affine": 40,
        "shared/quadratic": 48,
        "product/affine": 40,
        "product/mixed": 48,
    }
    architectures = (86, 90) if name in register_limits or name.startswith("scalar/") else (90,)
    for arch in architectures:
        try:
            ptx = compile_cuda_ptx(
                kernel.source,
                compute_arch=f"compute_{arch}",
            )
        except RuntimeError as error:
            if str(error).startswith("Could not load CUDA NVRTC"):
                pytest.skip(str(error))
            raise
        report = audit_ptx(ptx, arch=f"sm_{arch}")
        assert not report.f64_instructions, report.f64_instructions
        assert report.spill_stores_bytes == report.spill_loads_bytes == 0, report
        if name.startswith("quadratic/"):
            # With no level cuts or image output, the quadratic vertex
            # range and its outward-rounded reciprocal must disappear.
            assert not re.search(r"\b(?:div|rcp)\.r[mp](?:\.ftz)?\.f32\b", ptx)
        if arch == 86 and name in register_limits:
            assert report.registers is not None and report.registers <= register_limits[name], (
                report
            )
            assert report.stack_frame_bytes == 0 and not report.local_memory_ops, report
        if arch == 86 and name.startswith("scalar/"):
            # At 128 threads per block the RTX 3090 loses two blocks above 40 registers.
            assert report.occupancy and report.occupancy.occupancy == 1, report
            assert report.stack_frame_bytes == 0 and not report.local_memory_ops, report
            assert re.search(r"\b(?:div|rcp)\.approx(?:\.ftz)?\.f32\b", ptx)
            assert not re.search(r"\b(?:div|rcp)\.(?:rn|full)(?:\.ftz)?\.f32\b", ptx)


@pytest.mark.no_required_axes
def test_input_forms_specialize_before_codegen() -> None:
    if shutil.which("clang++") is None:
        pytest.skip("Static input checks require clang++")
    source = r"""
#include "jnp/core/views.hpp"
#include "jnp/codecs/endpoint.hpp"
#include "jnp/algebra/arithmetic.hpp"
#include "jnp/composition/path.hpp"
#include "jnp/composition/sharp.hpp"
#include "jnp/math/scalar_rules.hpp"

using namespace jnp;
using namespace jnp::algebra;
template<int Fixed, int Top, int Deg = 2>
using Input = views::CoeffReader<float, 2, Deg, Fixed, Top, codecs::Endpoint>::Input;
using A = Enclosure<float, 2, 2, Form::Affine>;
using P = Enclosure<float, 2, 2>;
static_assert(sizeof(A) == 3 * sizeof(float));
static_assert(same_as<Input<1, 0>, A> && same_as<Input<3, 0>, A>);
static_assert(same_as<Input<3, 3>, P> && same_as<Input<6, 0>, P>);
static_assert(same_as<Input<6, 0, 3>, Enclosure<float, 2, 3>>);
static_assert(same_as<decltype(scale(sub(A{}, add(A{}, A{})), 2.f)), A>);
static_assert(same_as<decltype(add(A{}, P{})), P> && same_as<decltype(sub(P{}, A{})), P>);
static_assert(same_as<decltype(reduced_product(A{}, A{}, Box<float, 2>{})), P>);
using Linear = Input<3, 0, 1>;
static_assert(same_as<decltype(scale(Linear{}, 2.f)), Enclosure<float, 2, 1>>);
constexpr Enclosure<float, 2, 1> promoted = Linear{{{1.f, -2.f, 3.f}}};
static_assert(promoted.top[0].lo == -2.f && promoted.top[1].hi == 3.f);

// Instantiating the Taylor secant would trigger the assertion, even at -O0.
struct Probe {
    static constexpr bool sharp_affine_remainder = true;
    using Scalar = float;
    template<int D> static Jet<float, D> native_jet(float) { return {}; }
    template<int D> static Interval<float> top_coeff(float, Interval<float>) { return {}; }
    template<class T> static Interval<T> sharp_quadratic(const Prepared<T, 1, 2>&) {
        static_assert(!same_as<T, float>);
        return {};
    }
    template<class T> static Interval<T> path_slope(Interval<T>, Interval<T>) {
        static_assert(!same_as<T, float>);
        return {};
    }
};
auto interval_probe(float c, Interval<float> absolute) {
    return rules::scalar_enclosure<Probe, 2>(c, absolute);
}
auto sharp_probe(Enclosure<float, 1, 2, Form::Affine> a, Box<float, 1> x, Interval<float> y) {
    return algo::SharpScalar::compose<Probe>(a, x, y);
}
auto affine_probe(A a, Box<float, 2> x, Interval<float> y) {
    return algo::Path::compose<Probe>(a, x, y);
}
"""
    subprocess.run(
        ["clang++", "-std=c++23", "-nostdinc++", "-fsyntax-only", "-I", _INCLUDE, "-x", "c++", "-"],
        input=source,
        text=True,
        check=True,
    )


@pytest.mark.no_required_axes
def test_native_headers_typecheck() -> None:
    if shutil.which("clang++") is None:
        pytest.skip("Native typecheck requires clang++ on PATH")
    if not (shutil.which("nvcc", path=str(Path(sys.executable).parent)) or shutil.which("nvcc")):
        pytest.skip("Native typecheck requires nvcc in the Python bin directory or on PATH")
    subprocess.run([sys.executable, _ROOT / "tools/check_native_cpp.py", "typecheck"], check=True)
