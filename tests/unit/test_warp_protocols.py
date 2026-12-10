"""Static extension contracts and shared primitive input/reference profiles."""

import importlib
import inspect
import re
import subprocess
import sys
from functools import cache, partial
from graphlib import TopologicalSorter
from itertools import product
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from jax.extend.core import Var

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels import (
    CompositionHooks,
    WarpEnclosureSpec,
    WarpImplementation,
    build_enclosure_kernel,
    get_enclosure,
)
from jnp_bounds.warp_kernels.common.headers import NativeHeaders
from jnp_bounds.warp_kernels.common.io.intervals import interval_codec
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, enclosure_type
from tests._helpers import assert_close, warp_plan
from tests._primitive_cases import check_scalar_degrees, scalar_groups, settings
from tests._primitive_references import PRIMITIVES

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
@pytest.mark.usefixtures("register_test_providers")
def test_warp_only_provider_graph_transfer(dtype):
    # The graph transfer must not require a JAX implementation from this provider.
    from jnp_bounds import intermediate_enclosures as rules
    from jnp_bounds.primitives.bindings import Binding

    jdtype = jnp.float32 if dtype == wp.float32 else jnp.float64
    region = Interval(jnp.array([-0.25], jdtype), jnp.array([0.25], jdtype))
    arithmetic = TaylorEnclosureArithmetic(
        1, region, composition_algorithm="generic", composition_implementation="warp"
    )
    inner = MixedIntervalPolynomial(
        jnp.array([[0.5]], jdtype),
        Interval(jnp.ones((1, 1), jdtype), jnp.ones((1, 1), jdtype)),
        dim=1,
    )
    actual = Interval(jnp.array([0.25], jdtype), jnp.array([0.75], jdtype))
    transfer = rules._elementwise_pushforward_fun(arithmetic, Binding("test_identity"))
    result = jax.jit(transfer)(rules.IntermediateEnclosure(inner, actual))[0]
    jax.tree.map(np.testing.assert_array_equal, result.enclosure, inner)
    jax.tree.map(np.testing.assert_array_equal, result.trust_region, actual)


@cache
def scaled_factory(dtype, scale=1.0):
    """f(x) = scale*x, with scale a compile-time static parameter."""
    enclosure = enclosure_type(dtype, 1)
    fixed, interval = wp.types.vector(length=1, dtype=dtype), dtype_to_vec2_map[dtype]

    @wp.func
    def enclose(center: dtype, lower: dtype, upper: dtype) -> enclosure:
        s = dtype(wp.static(scale))
        return enclosure(fixed(s * center), interval(s, s))

    return enclose


@cache
def scaled_fixed(dtype, degree, scale=1.0):
    @wp.func
    def fixed(c: dtype):
        return dtype(wp.static(scale)) * c, dtype(wp.static(scale)), dtype(0)

    return fixed


@pytest.fixture
def register_test_providers(monkeypatch):
    monkeypatch.setattr(catalog, "_providers", catalog._providers.copy())
    monkeypatch.setattr(catalog, "_defaults", catalog._defaults.copy())
    for name, params in (("test_identity", ()), ("test_scaled", ("scale",))):
        implementation = partial(
            WarpImplementation,
            enclosures=(WarpEnclosureSpec(1, scaled_factory, params=params),),
            hooks=CompositionHooks(scaled_fixed),
        )
        catalog.register(catalog.Provider(name, name, warp=implementation), default=True)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
@pytest.mark.usefixtures("register_test_providers")
def test_static_parameters_reach_warp_factories(dtype):
    for name, params, scale in (
        ("test_identity", (), 1.0),
        ("test_scaled", (("scale", 2.0),), 2.0),
        ("test_scaled", (("scale", -0.5),), -0.5),
    ):
        kernel = build_enclosure_kernel(name, dtype, 1, params=params, interval_representation=Interval)
        assert kernel is build_enclosure_kernel(name, dtype, 1, params=params, interval_representation=Interval)
        center = wp.array([-2.0, 0.0, 2.0], dtype=dtype)
        real = wp.empty((1, 3), dtype=dtype)
        lower, upper = (wp.empty((1, 3), dtype=dtype) for _ in range(2))
        wp.launch(kernel, dim=3, inputs=[center, center, center], outputs=[real, lower, upper])
        np.testing.assert_array_equal(real.numpy()[0], scale * center.numpy())
        np.testing.assert_array_equal(lower.numpy(), np.full((1, 3), scale))
        np.testing.assert_array_equal(upper.numpy(), np.full((1, 3), scale))
        inner = _layout_polynomial(1, 1, jnp.float32 if dtype == wp.float32 else jnp.float64)
        plan = warp_plan(
            inner, degree=1, primitive=name, algorithm="generic", params=params
        )
        assert isinstance(plan.composition.warp, wp.Function)
    for params in ((), (("exponent", 2.0),)):
        with pytest.raises(NotImplementedError, match="parameters"):
            get_enclosure("test_scaled", dtype, 1, params=params)


def _layout_polynomial(degree, dim, dtype, stored=None):
    from jnp_bounds.primitives.composition import working_coefficient_layout

    fixed, top = working_coefficient_layout(dim, degree) if stored is None else stored
    return MixedIntervalPolynomial(
        jnp.zeros((fixed,), dtype), ia.from_point(jnp.zeros((top,), dtype)), dim=dim
    )


@pytest.mark.usefixtures("register_test_providers")
def test_registry_contracts():
    from dataclasses import replace

    provider = catalog.get("log")
    impl = catalog.warp_implementation(provider)
    incomplete = replace(impl, hooks=replace(impl.hooks, path=None))
    with pytest.raises(ValueError, match="/warp missing composition hook path"):
        catalog.warp_implementation(replace(provider, warp=lambda: incomplete))
    with pytest.raises(NotImplementedError, match="provider"):
        get_enclosure("test_missing_provider", wp.float32, 2)
    with pytest.raises(ValueError, match="already registered"):
        catalog.register(catalog.get("test_identity"), default=True)


@pytest.fixture(scope="module")
def verified_compositions():
    return set()


@pytest.mark.parametrize(
    "case,backend",
    [
        (name, backend)
        for name, ref in PRIMITIVES.items()
        for backend in sorted(catalog.get(ref.primitive).backends)
    ] + [(name, "warp") for name in settings()["quadratic_composition"]["warp_sharp_providers"]],
)
def test_registered_composition_signatures(case, backend, verified_compositions):
    provider_id = case if "/" in case else None
    case = case.partition("/")[0]
    reference = PRIMITIVES[case]
    primitive, params = reference.primitive, reference.params
    provider = catalog.get(primitive, provider_id)
    providers = ((primitive, provider.id),)
    warp = backend == "warp"
    specs = (catalog.warp_implementation(provider) if warp else provider.jax).enclosures
    check_scalar_degrees(scalar_groups(), case, backend, specs)
    for spec in specs:
        if spec.degree == 0 or set(spec.params) != catalog.param_names(params):
            continue
        for dim, stored_dtype, algorithm in product((1, 2, 3), spec.dtypes, dispatch.ALGORITHMS):
            dtype = wp.dtype_to_jax(stored_dtype) if warp else stored_dtype
            inner = _layout_polynomial(spec.degree, dim, dtype)
            selection = dispatch.Selection(spec.degree, dim, algorithm, backend, providers)
            plan = dispatch.plan(primitive, inner, selection, params)
            composition = plan.composition
            key = (provider, backend, composition.factory)
            if key in verified_compositions:
                continue
            compose = composition.warp.func if warp else composition.jax
            assert tuple(inspect.signature(compose).parameters) == ("P", "X", "Y")
            box = ia.from_point(jnp.zeros(dim, dtype))
            launch = partial(plan.launch, return_value_range=True)
            poly, image = jax.eval_shape(launch, inner, box, None)
            assert isinstance(poly, MixedIntervalPolynomial) and poly.dim == dim
            assert isinstance(poly.interval_coeffs, type(inner.interval_coeffs))
            assert (poly.num_real_coeffs, poly.num_interval_coeffs) == composition.stored
            assert isinstance(image, Interval) and image.shape == inner.data_shape
            verified_compositions.add(key)


def test_native_header_dependencies():
    root = Path(__file__).resolve().parents[2] / "src/jnp_bounds/warp_kernels"
    headers = set(root.glob("**/native/*.h"))
    graph = TopologicalSorter()
    includes: dict[Path, set[Path]] = {header: set() for header in headers}
    for header in headers:
        source = header.read_text()
        assert source.splitlines()[0] == "#pragma once", header
        source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source.replace("\\\n", ""), flags=re.S)
        for delimiter, name in re.findall(r'^\s*#\s*include\s*(["<])([^">]+)[">]', source, re.M):
            directories = (header.parent, root) if delimiter == '"' else (root,)
            for directory in directories:
                target = (directory / name).resolve()
                if target in headers:
                    if header.relative_to(root).parts[0] in {"common", "composition"}:
                        assert target.relative_to(root).parts[0] != "primitives", (header, target)
                    graph.add(header, target)
                    includes[header].add(target)
                    break
    graph.prepare()  # raises CycleError with the offending path

    def closure(entries):
        seen: set[Path] = set()
        pending = [Path(entry).resolve() for entry in entries]
        while pending:
            path = pending.pop()
            if path not in seen:
                seen.add(path)
                pending.extend(includes.get(path, ()))
        return seen

    declared_groups: list[tuple[str, NativeHeaders]] = []
    for path in sorted(root.rglob("*.py")):
        if "package_headers" not in path.read_text():
            continue
        rel = path.relative_to(root.parents[1]).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        module = importlib.import_module(".".join(parts))
        for name, value in vars(module).items():
            if isinstance(value, NativeHeaders):
                declared_groups.append((f"{module.__name__}.{name}", value))
    for provider in catalog._providers.values():
        if "warp" not in provider.backends:
            continue
        warp_impl = catalog.warp_implementation(provider)
        if warp_impl.native_headers is not None:
            declared_groups.append((f"provider:{provider.id}", warp_impl.native_headers))

    assert declared_groups
    for label, group in declared_groups:
        declared = set(map(Path, group.to_build_options().extra_build_dependencies))
        expected = closure(group.headers)
        assert declared == expected, (
            f"{label}: missing={sorted(expected - declared)}, extra={sorted(declared - expected)}"
        )


def test_native_headers_typecheck():
    runner = Path(__file__).resolve().parents[2] / "tools/check_native_cpp.py"
    subprocess.run([sys.executable, runner, "typecheck"], check=True)


@pytest.mark.parametrize("primitive", ["sin", "cos", "swish", "gelu"])
def test_sharp_native_warp_capability(primitive, tmp_path):
    from jnp_bounds.warp_kernels.orchestration import build_composition_kernel

    providers = ((primitive, f"{primitive}/sharp"),)
    for dtype, dim, hook in (
        (jnp.float64, 1, "path"), (jnp.float32, 2, "path"), (jnp.float32, 1, "stationary"),
    ):
        selection = dispatch.Selection(2, dim, "specialized", "warp", providers)
        plan = dispatch.plan(primitive, _layout_polynomial(2, dim, dtype), selection)
        assert plan.composition.factory.hook == hook

    # Compile the stationary path with both supplied and returned ranges active.
    kernel = build_composition_kernel(
        plan, 7, range_layout=((1, 7),), return_value_range=True,
    ).kernel
    # Resolve each quoted include from the actual build preamble. Every package
    # file in that closure must participate in Warp's module hash.
    build = kernel.module.options["extra_build_options"]
    root, = build.extra_cuda_include_dirs
    assert build.extra_cpu_include_dirs == [root]
    assert build.extra_cpu_preamble == build.extra_cuda_preamble
    includes = re.compile(r'^#include "([^"]+)"', re.M)
    pending = [Path(name) for name in includes.findall(build.extra_cuda_preamble)]
    closure = set()
    while pending:
        path = pending.pop()
        if path not in closure:
            closure.add(path)
            pending.extend(root / name for name in includes.findall(path.read_text()))
    assert closure and closure == set(map(Path, build.extra_build_dependencies))
    arch = wp.get_device("cuda:0").arch
    paths = wp.compile_aot_module(kernel.module, arch=arch, use_ptx=True, module_dir=tmp_path)
    ptx = next(path for path in paths if path.suffix == ".ptx").read_text()
    ops = re.findall(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]+)\s", ptx, re.M)
    assert "div.approx.f32" in ops
    assert not any(".f64" in op or op.startswith(("ld.local.", "st.local.")) for op in ops)


@pytest.mark.parametrize("primitive", ["sin", "cos", "swish", "gelu"])
def test_sharp_native_finite_inputs(primitive):
    provider = catalog.get(primitive, f"{primitive}/sharp")
    selection = dispatch.Selection(2, 1, "specialized", "warp", ((primitive, provider.id),))
    invalid = jnp.array([jnp.nan, jnp.inf, -jnp.inf], jnp.float32)
    zero = jnp.zeros_like(invalid)
    real = jnp.stack((jnp.concatenate((invalid, zero)), jnp.concatenate((zero, invalid))))
    inner = MixedIntervalPolynomial(real, ia.from_point(jnp.zeros_like(real[:1])), dim=1)
    box = Interval(jnp.array([-1.0], real.dtype), jnp.array([1.0], real.dtype))
    plan = dispatch.plan(primitive, inner, selection)
    assert plan.composition.factory.hook == "stationary"
    output, _ = plan.launch(inner, box, None)
    for endpoint in ia.endpoints(output.interval_coeffs):
        assert np.isnan(endpoint).all()


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_storage_codec_uses_interval_backend(representation):
    codec = interval_codec(representation)
    assert codec is ia.get_interval_backend(representation).warp_codec()
    value = ia.from_endpoints(jnp.array([-1.0]), jnp.array([2.0]), like=representation)
    rebuilt = codec.rebuild(*codec.components(value))
    jax.tree.map(np.testing.assert_array_equal, rebuilt, value)


def test_warp_composition_launch_dimension_limit():
    params = ()
    inner = MixedIntervalPolynomial(jnp.ones(5), Interval(jnp.zeros(10), jnp.zeros(10)), dim=4)
    warp = dispatch.Selection(2, 4, "specialized", "warp")
    jax_selection = dispatch.Selection(2, 4, "specialized")
    with pytest.raises(NotImplementedError, match="dimension 4"):
        dispatch.plan("sin", inner, warp, params)
    assert callable(dispatch.plan("sin", inner, jax_selection, params).composition.jax)


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
def test_warp_register_degree_matches_batched_factory(degree):
    from jnp_bounds.autobounds import taylor_bounds
    from jnp_bounds.warp_kernels.composition.nodes import layout

    def batched_factory():
        return taylor_bounds(
            jnp.exp,
            degree,
            composition_algorithm="generic",
            composition_implementation="warp",
            batched=True,
            interval_representation="endpoints",
        )

    if 1 <= degree <= 3:
        assert callable(batched_factory())
        assert layout(wp.float32, 1, degree)
    else:
        with pytest.raises(ValueError, match="Warp batching"):
            batched_factory()
        with pytest.raises(ValueError, match="Warp composition"):
            layout(wp.float32, 1, degree)


def test_warp_register_composition_cache_excludes_epilogue():
    from dataclasses import replace

    inner = _layout_polynomial(2, 1, jnp.float32)
    choice = dispatch.Selection(2, 1, "specialized", "warp")
    plan = dispatch.plan("sin", inner, choice)
    assert plan.composition.warp is dispatch.plan("sin", inner, choice).composition.warp
    equivalent = replace(plan.composition, dtype=np.float32, dim=np.array(1), degree=np.int64(2))
    assert equivalent.warp is plan.composition.warp
    other = dispatch.plan("sin", inner, choice, has_bias=True)
    assert plan.composition.warp is other.composition.warp


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "primitive,params",
    [
        ("softplus", ()),
        ("exp", ()),
        ("sigmoid", ()),
        ("tanh", ()),
        ("log", ()),
        pytest.param("pow", (("exponent", -1.0), ("native", "reciprocal")), id="reciprocal"),
        pytest.param("pow", (("exponent", 0.5), ("native", "sqrt")), id="sqrt"),
        pytest.param("pow", (("exponent", -0.5), ("native", "rsqrt")), id="rsqrt"),
        pytest.param("pow", (("exponent", 1 / 3), ("native", "cbrt")), id="cbrt"),
        pytest.param("pow", (("exponent", 2.5), ("native", "pow")), id="fractional-power"),
        pytest.param("ipow", (("exponent", 2),), id="even-integer-power"),
        pytest.param("ipow", (("exponent", 7),), id="odd-integer-power"),
        pytest.param("ipow", (("exponent", -2),), id="negative-integer-power"),
    ],
)
def test_sharp_scalar_warp_capability_and_protocol(dtype, primitive, params, tmp_path):
    from jnp_bounds.jax_enclosures.composition import sharp_scalar
    from jnp_bounds.warp_kernels.composition import sharp_scalar as device_sharp
    from jnp_bounds.warp_kernels.orchestration import build_composition_kernel

    choice = dispatch.Selection(2, 1, "specialized", "warp")
    inner = _layout_polynomial(2, 1, dtype)
    warp_plan = dispatch.plan(primitive, inner, choice, params)
    jax_plan = dispatch.plan(primitive, inner, dispatch.Selection(2, 1, "specialized"), params)
    composition = warp_plan.composition
    assert jax_plan.composition == composition
    assert composition.factory.jax is sharp_scalar
    assert composition.factory.warp is device_sharp
    assert composition.factory.hook == "stationary"
    assert isinstance(composition.warp, wp.Function)
    assert tuple(inspect.signature(composition.jax).parameters) == ("P", "X", "Y")
    assert tuple(inspect.signature(composition.warp.func).parameters) == ("P", "X", "Y")

    box = ia.from_point(jnp.zeros(1, dtype))
    admitted = ia.from_point(jnp.ones(inner.data_shape, dtype))
    for bound in (jax_plan, warp_plan):
        launch = partial(bound.launch, return_value_range=True)
        for supplied in (None, admitted):
            poly, image = jax.eval_shape(launch, inner, box, supplied)
            assert isinstance(poly, MixedIntervalPolynomial) and poly.dim == 1
            assert (poly.num_real_coeffs, poly.num_interval_coeffs) == (2, 1)
            assert isinstance(image, Interval) and image.shape == inner.data_shape
            assert poly.dtype == image.dtype == dtype

    launch = partial(warp_plan.launch, return_value_range=True)
    for supplied in (None, admitted):
        program = jax.make_jaxpr(launch)(inner, box, supplied).jaxpr
        assert sum(eq.primitive.name == "ffi_call" for eq in program.eqns) == 1

    for degree, dim in ((2, 2), (3, 1)):
        other = _layout_polynomial(degree, dim, dtype)
        selection = dispatch.Selection(degree, dim, "specialized", "warp")
        factory = dispatch.plan(primitive, other, selection, params).composition.factory
        assert factory.warp is not device_sharp

    for has_bias in (False, True):
        bound = dispatch.plan(primitive, inner, choice, params, has_bias=has_bias)
        assert bound.composition.warp is composition.warp
        opts = dict(bias_size=int(has_bias), return_jax_ffi_flag=False)
        kernel = build_composition_kernel(bound, 7, **opts)
        assert kernel is build_composition_kernel(bound, np.int64(7), **opts)

    if dtype == jnp.float32:
        # FP32 kernels stay in FP32, device math calls included. Warp declares
        # unused FP64 constants, so check opcodes, predicated ones included.
        for supplied in (None, ((1, 7),)):
            kernel = build_composition_kernel(
                warp_plan, 7, range_layout=supplied, return_value_range=True
            ).kernel
            paths = wp.compile_aot_module(
                kernel.module, arch=wp.get_device("cuda:0").arch, use_ptx=True, module_dir=tmp_path,
            )
            ptx = next(path for path in paths if path.suffix == ".ptx").read_text()
            f64 = re.findall(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*\.f64\b[\w.]*)\s", ptx, re.M)
            assert not f64, f"{kernel.key} emitted {sorted(set(f64))}"


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree,dim", [(1, 3), (2, 1), (2, 2), (3, 3)])
def test_warp_plan_owns_affine_eligibility(dtype, degree, dim):
    from jnp_bounds.warp_kernels import build_composition_kernel

    inner = _layout_polynomial(degree, dim, dtype)
    selection = dispatch.Selection(degree, dim, "specialized", "warp")
    for codec in (Interval, MidpointRadius):
        packed = MixedIntervalPolynomial(
            inner.real_coeffs, ia.convert(inner.interval_coeffs, codec), dim=dim
        )
        bias_plan = dispatch.plan("softplus", packed, selection, has_bias=True)
        assert bias_plan.has_bias
        features = (2,)
        wide = MixedIntervalPolynomial(
            jnp.broadcast_to(packed.real_coeffs[:, None], (packed.num_real_coeffs, *features)),
            ia.map_structure(
                lambda x: jnp.broadcast_to(x[:, None], (packed.num_interval_coeffs, *features)),
                packed.interval_coeffs,
            ),
            dim=dim,
        )
        contraction = ia.ContractionSpec(features, (0,))
        dot_plan = dispatch.plan(
            "softplus", wide, selection, has_bias=True, contraction=contraction, compute_dtype=dtype
        )
        build_composition_kernel(dot_plan, 4, bias_size=1)
        other = jnp.float64 if dtype == jnp.float32 else jnp.float32
        with pytest.raises(ValueError, match="compute_dtype to match storage dtype"):
            dispatch.plan("softplus", packed, selection, has_bias=True, compute_dtype=other)


def test_graph_fusion_delegates_eligibility_to_plan():
    import ast
    import inspect

    from jnp_bounds import graph_optimizations

    syntax = ast.parse(inspect.getsource(graph_optimizations))
    names = {n.id for n in ast.walk(syntax) if isinstance(n, ast.Name)}
    attributes = {n.attr for n in ast.walk(syntax) if isinstance(n, ast.Attribute)}
    literals = {n.value for n in ast.walk(syntax) if isinstance(n, ast.Constant)}
    assert not names & {"MidpointRadius"}
    assert not attributes & {"degree", "max_degree", "float32", "float64"}
    assert not literals & {"endpoints", "midpoint_radius", "fp32", "fp64"}
    assert literals.isdisjoint(catalog.primitives() | set(dispatch.ALGORITHMS))
    for node in ast.walk(syntax):
        if isinstance(node, ast.Compare) and any(
            isinstance(item, ast.Attribute) and item.attr == "dim" for item in ast.walk(node)
        ):
            assert not any(isinstance(item, ast.Constant) for item in ast.walk(node))
    (affine_plan,) = [
        node
        for node in ast.walk(syntax)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "dispatch"
        and node.func.attr == "plan"
    ]
    forwarded = {kw.arg for kw in affine_plan.keywords}
    assert {"has_bias", "compute_dtype", "contraction"} <= forwarded


def test_unsupported_warp_composition_raises():
    arithmetic = TaylorEnclosureArithmetic(
        4,
        Interval(-jnp.ones(1), jnp.ones(1)),
        composition_algorithm="generic",
        composition_implementation="warp",
    )
    inner = MixedIntervalPolynomial(jnp.ones((2, 1)), ia.from_point(jnp.empty((0, 1))), dim=1)
    with pytest.raises(NotImplementedError, match=r"No warp composition.*degree 4"):
        arithmetic.get_elementwise_fun("sin")(inner)
    from jnp_bounds.warp_kernels.api import compose_enclosure

    with pytest.raises(ValueError, match="dimensions must match"):
        compose_enclosure(
            warp_plan(
                inner,
                primitive="softplus",
                algorithm="specialized",
                degree=2,
            ),
            inner,
            Interval(-jnp.ones(2), jnp.ones(2)),
        )[0]


def test_unregistered_storage_is_rejected():
    with pytest.raises(ValueError, match="Unknown interval representation"):
        interval_codec("missing")
    with pytest.raises(TypeError, match="No interval backend registered"):
        interval_codec(object)


@jax.tree_util.register_pytree_node_class
class ReflectedStorage:
    """Test-only native storage [-right, -left], independent of built-ins."""

    def __init__(self, left, right):
        self.left, self.right = left, right

    @property
    def shape(self):
        return self.left.shape

    @property
    def ndim(self):
        return self.left.ndim

    @property
    def dtype(self):
        return self.left.dtype

    def tree_flatten(self):
        return (self.left, self.right), None

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(*children)


@cache
def reflected_device_functions(dtype):
    from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def reflect(value: interval) -> interval:
        return interval(-value[1], -value[0])

    return reflect, reflect


class ReflectedBackend:
    @staticmethod
    def endpoints(value):
        return -value.right, -value.left

    @staticmethod
    def from_endpoints(lower, upper):
        return ReflectedStorage(-upper, -lower)

    @staticmethod
    def from_point(value):
        return ReflectedStorage(-value, -value)

    map_structure = staticmethod(jax.tree.map)

    @staticmethod
    def warp_codec():
        from jnp_bounds.warp_kernels.common.io.intervals import IntervalCodec

        return IntervalCodec(
            ReflectedStorage,
            lambda value: (value.left, value.right),
            ReflectedStorage,
            requires_conversion=True,
            device_functions=reflected_device_functions,
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_registered_storage_composes_without_primitive_changes(dtype, monkeypatch):
    from jnp_bounds.warp_kernels import compose_enclosure

    monkeypatch.setitem(ia._BACKENDS, ReflectedStorage, ReflectedBackend())
    real = jnp.array([[0.3, -2.0], [1.0, -0.2]], dtype=dtype)
    lower = jnp.array([[-0.2, -0.1]], dtype=dtype)
    upper = jnp.array([[0.3, 0.2]], dtype=dtype)
    region = Interval(jnp.array([-0.5], dtype=dtype), jnp.array([0.5], dtype=dtype))
    endpoint = MixedIntervalPolynomial(real, Interval(lower, upper), dim=1)
    encoded = MixedIntervalPolynomial(
        real,
        ia.from_endpoints(lower, upper, like=ReflectedStorage),
        dim=1,
    )
    options = {"primitive": "softplus", "algorithm": "specialized"}
    encoded_region = ia.convert(region, ReflectedStorage)
    actual = jax.jit(
        lambda p: compose_enclosure(warp_plan(p, **options), p, encoded_region)[0]
    )(encoded)
    expected = jax.jit(lambda p: compose_enclosure(warp_plan(p, **options), p, region)[0])(endpoint)
    assert type(actual.interval_coeffs) is ReflectedStorage
    np.testing.assert_array_equal(actual.real_coeffs, expected.real_coeffs)
    jax.tree.map(
        np.testing.assert_array_equal,
        ia.endpoints(actual.interval_coeffs),
        ia.endpoints(expected.interval_coeffs),
    )
    # The terminal root stage must use this registered codec as well; it cannot
    # assume endpoint or midpoint/radius storage fields after either launch mode.
    from jnp_bounds.polynomial_roots import ray_envelope_roots

    roots = jax.jit(
        lambda p: ray_envelope_roots(p, jnp.ones(1, dtype), side=1, level=1, implementation="warp")
    )
    jax.tree.map(np.testing.assert_array_equal, roots(actual), roots(expected))


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize(
    "degree,stored_degree,with_range",
    [
        (2, 0, False),
        (3, 0, False),
        (2, 1, False),
        (3, 1, False),
        (1, 1, False),
        (2, 2, True),
        (3, 3, False),
    ],
)
def test_fixed_only_composition_normalizes_in_registers(
    representation, degree, stored_degree, with_range
):
    from jnp_bounds.warp_kernels import compose_enclosure

    dim, shape = 2, (2, 3)
    batch = 6
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    total = dim_degree_to_coeff_len_cache[dim, degree]
    stored = dim_degree_to_coeff_len_cache[dim, stored_degree]
    real = (jnp.arange(stored * batch, dtype=jnp.float32) + 1).reshape(stored, *shape) / 64
    empty = ia.from_point(real[:0], like=representation)
    inner = MixedIntervalPolynomial(real, empty, dim=dim)
    padded = jnp.pad(real, ((0, total - stored), (0, 0), (0, 0)))
    dense = MixedIntervalPolynomial(
        padded[:fixed], ia.from_point(padded[fixed:], like=representation), dim=dim
    )
    if representation is MidpointRadius:
        region = MidpointRadius(jnp.full(dim, 0.125, real.dtype), jnp.full(dim, 0.375, real.dtype))
    else:
        region = Interval(jnp.full(dim, -0.25, real.dtype), jnp.full(dim, 0.5, real.dtype))

    def call(poly, region):
        return compose_enclosure(
            warp_plan(
                poly,
                degree=degree,
                primitive="exp",
                algorithm="generic",
            ),
            poly,
            region,
            return_value_range=with_range,
        )

    compiled = jax.jit(call)
    jax.tree.map(np.testing.assert_array_equal, compiled(inner, region), compiled(dense, region))

    program = jax.make_jaxpr(call)(inner, region).jaxpr
    # Coefficient inputs reach the calls directly or through a reshape.
    coefficient_vars = set(program.invars[:3])
    calls = []
    for eq in program.eqns:
        if eq.primitive.name == "ffi_call":
            calls.append(eq)
        elif any(v in coefficient_vars for v in eq.invars if isinstance(v, Var)):
            assert eq.primitive.name == "reshape"
            coefficient_vars.update(eq.outvars)
    assert len(calls) == 1
    assert [len(eq.invars) for eq in calls] == [3]
    for eq in calls:
        assert all(0 not in v.aval.shape for v in eq.invars)
        operand = eq.invars[-1]
        assert operand in coefficient_vars
        assert operand.aval.shape == (stored, batch)
    assert dict(calls[-1].params["input_output_aliases"]) == ({2: 0} if stored == fixed else {})


@pytest.mark.parametrize("kind", ["product", "range", "roots"])
def test_fixed_only_ffi_inputs(kind):
    from jnp_bounds.warp_kernels import api

    width = 7
    fixed = jnp.ones((3, width), jnp.float32)
    empty = fixed[:0]
    poly = MixedIntervalPolynomial(fixed, Interval(empty, empty), dim=1)
    region = Interval(-jnp.ones(1, fixed.dtype), jnp.ones(1, fixed.dtype))
    if kind == "product":
        call = lambda p: api.multiply_enclosures(p, p, region, degree=2)
        expected = [(1, 1)] * 2 + [(3, width)] * 2
    elif kind == "range":
        call = lambda p: api.polynomial_range(p, region)
        expected = [(1, 1)] * 2 + [(3, width)]
    else:
        call = lambda p: api.ray_envelope_roots(
            p, region.upper, side=1, domain=(0, 1), lower_open=False, level=0
        )
        expected = [(3, width), (1, 1), (4, width)]
    program = jax.make_jaxpr(call)(poly).jaxpr
    (ffi,) = (eq for eq in program.eqns if eq.primitive.name == "ffi_call")
    assert [var.aval.shape for var in ffi.invars] == expected
    assert all(0 not in var.aval.shape for var in ffi.outvars)


@pytest.mark.parametrize("fixed_only", [False, True])
@pytest.mark.parametrize("with_bias,with_supplied", list(product((False, True), repeat=2)))
@pytest.mark.parametrize("primitive,dim", [("exp", 2), ("softplus", 1)])
def test_composition_ffi_active_inputs(fixed_only, with_bias, with_supplied, primitive, dim):
    from jnp_bounds.warp_kernels import compose_enclosure

    batch = 7
    n_top = dim * (dim + 1) // 2
    real = jnp.ones((dim + 1, batch), jnp.float32)
    top = jnp.ones((0 if fixed_only else n_top, batch), real.dtype)
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=dim)
    region = Interval(-jnp.ones(dim, real.dtype), jnp.ones(dim, real.dtype))
    bias = jnp.zeros(batch, real.dtype) if with_bias else None
    actual = Interval(real[0], real[0]) if with_supplied else None

    def call(p, z, b, y):
        return compose_enclosure(
            warp_plan(
                p,
                primitive=primitive,
                algorithm="specialized",
                bias=b,
            ),
            p,
            z,
            bias=b,
            supplied_range=y,
            return_value_range=True,
        )

    program = jax.make_jaxpr(call)(inner, region, bias, actual).jaxpr
    shared = [(dim, 1)] * 2 + [(batch,)] * with_bias + [(1, batch)] * (2 * with_supplied)
    coefficients = [(dim + 1, batch)] + [(n_top, batch)] * (0 if fixed_only else 2)
    expected = [shared + coefficients]
    calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
    assert [[v.aval.shape for v in eq.invars] for eq in calls] == expected
    producers = {v: eq for eq in program.eqns for v in eq.outvars if isinstance(v, Var)}
    for call in calls:
        for argument, original in zip(
            call.invars[-len(coefficients) :], program.invars[: len(coefficients)], strict=True
        ):
            while argument in producers:
                eq = producers[argument]
                assert eq.primitive.name == "reshape"
                (argument,) = eq.invars
            assert argument is original
    assert all(0 not in v.aval.shape for eq in calls for v in (*eq.invars, *eq.outvars))
    r_index = len(expected[-1]) - len(coefficients)
    assert dict(calls[-1].params["input_output_aliases"]) == {
        r_index + i: i for i in range(len(coefficients))
    }
    assert len(calls[-1].outvars) == 5


@pytest.mark.parametrize(
    "primitive,algorithm,params",
    [
        ("exp", "generic", ()),
        ("exp", "specialized", ()),
        ("sigmoid", "specialized", ()),
        ("log", "specialized", ()),
        ("pow", "specialized", (("exponent", 0.5), ("native", "sqrt"))),
        ("pow", "specialized", (("exponent", -1.0), ("native", "reciprocal"))),
    ],
)
@pytest.mark.parametrize("backend", dispatch.BACKENDS)
def test_composition_value_range_reuses_parts(monkeypatch, primitive, algorithm, params, backend):
    from importlib import import_module
    from unittest.mock import Mock

    parts = import_module("jnp_bounds.jax_enclosures.composition.parts")
    quadratic_range = Mock(wraps=parts.quadratic_range)
    monkeypatch.setattr(parts, "quadratic_range", quadratic_range)

    def unexpected_range(*args):
        pytest.fail("The univariate quadratic uses the vertex range in parts")

    from jnp_bounds.warp_kernels.composition import nodes

    monkeypatch.setattr(nodes, "polynomial_range_function", unexpected_range)
    reciprocal = ("native", "reciprocal") in params
    # On [-1, 1], 4 + z has range [3, 5]. The reciprocal case uses
    # 2 + 2*z + z**2, with exact range [1, 5] although the box reaches zero.
    real = jnp.asarray([[2.0], [2.0]] if reciprocal else [[4.0], [1.0]], jnp.float32)
    top = jnp.ones_like(real[:1]) if reciprocal else jnp.zeros_like(real[:1])
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=1)
    region = Interval(jnp.array([-1.0], real.dtype), jnp.array([1.0], real.dtype))
    actual = Interval(
        jnp.array([1.0 if reciprocal else 3.0], real.dtype), jnp.array([5.0], real.dtype)
    )

    def call(p, y):
        selection = dispatch.Selection(2, 1, algorithm, backend)
        plan = dispatch.plan(primitive, p, selection, params)
        return plan.launch(p, region, y, return_value_range=True)

    compiled = jax.jit(call)
    poly, prepared_image = compiled(inner, None)
    _, supplied_image = compiled(inner, actual)
    assert isinstance(poly, MixedIntervalPolynomial) and isinstance(poly.interval_coeffs, Interval)
    assert (poly.real_coeffs.shape, poly.interval_coeffs.shape) == (real.shape, top.shape)
    assert isinstance(prepared_image, Interval) and prepared_image.shape == inner.data_shape
    if backend == "jax":
        assert quadratic_range.call_count == 2  # one input-range evaluation per trace
    assert np.all(np.isfinite(ia.endpoints(supplied_image)))
    if reciprocal:
        # The specialized range includes outward rounding at the stationary
        # point. Both images must enclose the mathematical range [1/5, 1].
        for image in (prepared_image, supplied_image):
            assert np.all(np.asarray(image.lower, dtype=np.float64) <= 1 / 5)
            assert np.all(image.upper >= 1)
        jax.tree.map(assert_close, prepared_image, supplied_image)
    else:
        jax.tree.map(np.testing.assert_array_equal, prepared_image, supplied_image)


def test_quadratic_range_keeps_lanes_independent():
    from jnp_bounds.jax_enclosures.composition.parts import quadratic_range

    x = jnp.ones(7, jnp.float32)
    box = Interval(-x, x)
    program = jax.make_jaxpr(quadratic_range)(x, x, box, box).jaxpr
    assert all(eq.primitive.name != "cond" for eq in program.eqns)
    assert all(
        1 not in eq.params["axes"] for eq in program.eqns if eq.primitive.name == "reduce_and"
    )

    # The second lane overflows g² at the vertex but its termwise box is finite.
    g = jnp.array([2.0, 2.0**70], jnp.float32)
    a = jnp.array([1.0, 2.0**70], g.dtype)
    z = Interval(-jnp.ones_like(g), jnp.ones_like(g))
    value = jax.jit(quadratic_range)(jnp.zeros_like(g), g, Interval(a, a), z)
    assert np.isfinite(ia.endpoints(value)).all()
    assert value.lower[1] <= -(2.0**68) and value.upper[1] >= 2.0**71
    np.testing.assert_allclose([value.lower[0], value.upper[0]], [-1, 3], rtol=2e-6)


@pytest.mark.parametrize("hint_shape", [(), (1, 3, 1), (2, 1, 4)])
def test_supplied_range_broadcasts_in_warp_reader(hint_shape):
    shape = (2, 3, 4)
    real = jnp.ones((2, *shape), jnp.float32)
    p = MixedIntervalPolynomial(real, ia.from_point(jnp.zeros_like(real[:1])), dim=1)
    x = Interval(-jnp.ones(1, real.dtype), jnp.ones(1, real.dtype))
    plan = warp_plan(p, primitive="exp", algorithm="specialized")
    hints = jnp.linspace(0, 1, 2 * int(np.prod(hint_shape)), dtype=real.dtype).reshape(2, *hint_shape)

    def image(y):
        return plan.launch(p, x, Interval(y, y), return_value_range=True)[1]

    program = jax.make_jaxpr(image)(hints[0]).jaxpr
    (launch,) = (eq for eq in program.eqns if eq.primitive.name == "ffi_call")
    assert [v.aval.shape for v in launch.invars[2:4]] == [(1, hints[0].size)] * 2
    actual = jax.jit(jax.vmap(image))(hints)
    expected = jax.vmap(lambda y: jnp.broadcast_to(jnp.exp(y), shape))(hints)
    for endpoint in ia.endpoints(actual):
        np.testing.assert_allclose(endpoint, expected, rtol=2e-6)


def test_elemental_kernel_delegates_storage_io():
    import ast
    from jnp_bounds.warp_kernels import orchestration

    tree = ast.parse(inspect.getsource(orchestration._build_enclosure_kernel))
    thread, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "enclose_one")
    buffers = {arg.arg for arg in thread.args.args[:-1]}
    indexed = (n.value for n in ast.walk(thread) if isinstance(n, ast.Subscript))
    assert buffers.isdisjoint(n.id for n in indexed if isinstance(n, ast.Name))
    assert not any(isinstance(n, ast.Name) and n.id == "interval_codec" for n in ast.walk(tree))


def test_composition_routing_treats_compositions_as_opaque():
    import ast
    import inspect

    from jnp_bounds import (
        autobounds,
        enclosure_arithmetic,
        graph_optimizations,
        intermediate_enclosures,
        interpreter,
        tracing,
    )
    from jnp_bounds.warp_kernels import api, orchestration

    graph = (
        autobounds, tracing, enclosure_arithmetic, graph_optimizations, intermediate_enclosures, interpreter,
    )
    for module in (*graph, dispatch, api, orchestration):
        source = inspect.getsource(module)
        if module in graph:
            assert "supports_warp_register_degree" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in {"plan", "selected"}:
                    allowed = {"launch"} if module in graph else {
                        "backend", "composition", "representation", "has_bias", "contraction"
                    }
                    assert node.attr in allowed, (module.__name__, node.attr)
                if isinstance(node.value, ast.Name) and node.value.id == "composition":
                    assert module not in graph
                    assert node.attr in {"warp", "dtype", "stored", "dim", "degree"}
                if isinstance(node.value, ast.Attribute) and node.value.attr == "composition":
                    assert module not in graph and node.attr == "warp"
            if isinstance(node, ast.Compare):
                assert not any(
                    isinstance(operand, ast.Attribute) and operand.attr == "composition"
                    for operand in (node.left, *node.comparators)
                ), module.__name__


def test_degree_four_integer_power_calls_planned_composition(monkeypatch):
    from jnp_bounds.autobounds import taylor_bounds

    calls = []
    plan = dispatch.plan

    def record(primitive, inner, selection, params, **kwargs):
        selected = plan(primitive, inner, selection, params, **kwargs)
        assert tuple(inspect.signature(selected.composition.jax).parameters) == ("P", "X", "Y")

        bound = selected.composition.jax

        def compose(P, X, Y):
            assert P is inner
            calls.append((primitive, selection.degree, params, X.shape, Y.shape))
            return bound(P, X, Y)

        monkeypatch.setitem(selected.composition.__dict__, "jax", compose)
        return selected

    monkeypatch.setattr(dispatch, "plan", record)
    bound = taylor_bounds(lambda x: x**4, 4, composition_algorithm="specialized", interval_representation="endpoints")(
        jnp.array([2.0]), trust_region_size=jnp.array(0.5)
    )
    assert calls == [("ipow", 4, (("exponent", 4),), (1,), (1,))]
    np.testing.assert_array_equal(bound.polynomial_enclosure.real_coeffs[:, 0], [16, 32, 24, 8, 1])


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("hooked", [False, True])
def test_graph_requests_only_consumed_range_buffers(optimize, hooked):
    from jnp_bounds.autobounds import taylor_bounds

    @jax.jit
    def first(x, bias):
        return jnp.exp(x + bias)

    @jax.jit
    def finish(y):
        return jnp.reshape(y, ()) + 1

    def network(bias, x):
        # Only the first activation feeds another composition. The structural
        # tail crosses a call boundary and consumes only polynomial coefficients.
        y = first(x, bias)
        return y, finish(first(y, bias))

    observed = []

    def observe(op, inputs, outputs, region):
        observed.extend(value.trust_region is not None for value in outputs)

    build = taylor_bounds(
        network,
        2,
        composition_algorithm="generic",
        composition_implementation="warp",
        optimize=optimize,
        trace_hook=observe if hooked else None,
        interval_representation="endpoints",
    )
    x = jnp.ones(1, dtype=jnp.float32)
    program = jax.make_jaxpr(build)(x, x, trust_region_size=jnp.array(0.25, x.dtype)).jaxpr
    calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
    # The enclosure has three buffers. Its optional lower and upper image
    # endpoints occupy the final two FFI outputs.
    assert [len(eq.outvars) for eq in calls] == [5, 5 if hooked else 3]
    if hooked:
        assert observed and all(observed)


def test_composition_has_no_static_forks_on_optional_helpers():
    import ast
    from pathlib import Path

    from jnp_bounds.warp_kernels import composition

    def checks_none(expr):
        return any(isinstance(node, ast.Constant) and node.value is None for node in ast.walk(expr))

    root = Path(composition.__file__).parent.parent
    for source in (
        file
        for directory in ("composition", "common", "primitives")
        for file in (root / directory).rglob("*.py")
    ):
        tree = ast.parse(source.read_text())
        flags = {
            target.id
            for assignment in ast.walk(tree)
            if isinstance(assignment, ast.Assign)
            and checks_none(assignment.value)
            and isinstance(assignment.value, ast.Compare)
            for target in assignment.targets
            if isinstance(target, ast.Name)
        }
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == "wp.static":
                assert not any(checks_none(arg) for arg in call.args), (source.name, call.lineno)
                assert not any(
                    isinstance(node, ast.Name) and node.id in flags
                    for arg in call.args
                    for node in ast.walk(arg)
                ), (source, call.lineno)


def test_warp_parts_applies_supplied_range_once():
    import ast
    import inspect
    import textwrap

    from jnp_bounds.warp_kernels.composition import nodes

    prepare = nodes.parts(wp.float32, 2, 2)
    syntax = ast.parse(textwrap.dedent(inspect.getsource(prepare.func)))
    calls = [
        node.func.id
        for node in ast.walk(syntax)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("evaluate") == calls.count("intersect") == 1


@pytest.mark.parametrize(
    "degree,real,lower,upper",
    [(1, (), (1.0,), (2.0,)), (2, (1.0,), (0.125,), (0.25,))],
)
@pytest.mark.parametrize("algorithm", dispatch.ALGORITHMS)
@pytest.mark.parametrize("backend", dispatch.BACKENDS)
def test_dispatch_rejects_interval_coefficients_below_degree(
    degree, real, lower, upper, algorithm, backend
):
    real, lower, upper = (jnp.asarray(x, dtype=jnp.float32) for x in (real, lower, upper))
    inner = MixedIntervalPolynomial(real, Interval(lower, upper), dim=1)
    with pytest.raises(NotImplementedError, match="interval coefficients below"):
        dispatch.plan("exp", inner, dispatch.Selection(degree, 1, algorithm, backend))


@pytest.mark.parametrize("stored_degree,has_intervals", [(2, True), (4, False)])
def test_dispatch_rejects_unsupported_composition_layout(stored_degree, has_intervals):
    dim, degree = 2, 3
    total = dim_degree_to_coeff_len_cache[dim, stored_degree]
    split = dim_degree_to_coeff_len_cache[dim, stored_degree - 1] if has_intervals else total
    coeffs = jnp.ones((total,), dtype=jnp.float32)
    inner = MixedIntervalPolynomial(coeffs[:split], ia.from_point(coeffs[split:]), dim=dim)
    with pytest.raises(NotImplementedError, match="coefficient layout"):
        dispatch.plan("exp", inner, dispatch.Selection(degree, dim, "generic", "warp"))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_builder_cache_keys_are_canonical(dtype):
    from math import prod

    from jnp_bounds.warp_kernels import registry
    from jnp_bounds.warp_kernels.common.degree_reduction import range_stage
    from jnp_bounds.warp_kernels.orchestration import (
        build_composition_kernel,
        build_cubic_bound_kernel,
        build_quadratic_distance_kernel,
        build_ray_roots_kernel,
        build_stage_kernel,
    )

    batch = prod((64, 1024))
    layout = (2, 1)
    native = wp.dtype_from_jax(dtype)
    inner = _layout_polynomial(2, 1, dtype, layout)
    plan = warp_plan(inner, primitive="softplus", algorithm="specialized")
    options = {"return_jax_ffi_flag": False}
    kernel = build_composition_kernel(
        plan, batch, **options
    )
    assert kernel is build_composition_kernel(
        warp_plan(inner, primitive="softplus", algorithm="specialized"),
        prod((1024, 64)),
        **options,
    )
    assert build_composition_kernel(
        plan, np.int64(batch), range_layout=[[1, np.int64(batch)]], return_jax_ffi_flag=0
    ) is build_composition_kernel(plan, batch, range_layout=((1, batch),), **options)
    assert kernel is not build_composition_kernel(plan, batch + 1, **options)

    stage_args = (1, batch, (layout,), (("shared", 1),))
    stage = range_stage(native, 1, 2)
    assert build_stage_kernel(
        stage,
        dtype,
        np.int64(1), np.array(batch), [list(layout)], [["shared", np.int64(1)]],
        ["shared", np.int64(1)],
        interval_representation="midpoint_radius",
        return_jax_ffi_flag=False,
    ) is build_stage_kernel(
        stage,
        native,
        *stage_args,
        interval_representation=MidpointRadius,
        return_jax_ffi_flag=False,
    )
    power = (("exponent", 0.5), ("native", "sqrt"))
    provider = catalog.get("pow").id
    binding = registry.get_enclosure("pow", native, 2, params=power)
    misses = registry._bind_enclosure.cache_info().misses
    assert registry.get_enclosure("pow", native, 2, provider, power[::-1]) is binding
    for alias in (dtype, np.dtype(dtype).type):
        assert registry.get_enclosure("pow", alias, np.array(2), params=power) is binding
    assert registry._bind_enclosure.cache_info().misses == misses
    assert build_enclosure_kernel("pow", dtype, 2, params=power, interval_representation=Interval) is build_enclosure_kernel(
        "pow", native, 2, provider, power[::-1], interval_representation=Interval
    )
    assert build_ray_roots_kernel(
        dtype, np.array(1), np.int64(2), batch, list(layout), np.array(1), "endpoints", 0, return_jax_ffi_flag=0
    ) is build_ray_roots_kernel(
        native,
        1,
        2,
        batch,
        layout,
        1,
        Interval,
        False,
        return_jax_ffi_flag=False,
    )
    for alias, representation in (("endpoints", Interval), ("midpoint_radius", MidpointRadius)):
        assert build_enclosure_kernel(
            "softplus", dtype, 2, interval_representation=alias
        ) is build_enclosure_kernel(
            "softplus", native, 2, interval_representation=representation
        )
    assert build_cubic_bound_kernel(
        dtype, batch, 6, return_jax_ffi_flag=False
    ) is build_cubic_bound_kernel(native, np.array(batch), np.array(6), return_jax_ffi_flag=0)
    assert build_quadratic_distance_kernel(
        dtype, 1, batch, 24, return_jax_ffi_flag=False
    ) is build_quadratic_distance_kernel(
        native, np.array(1), np.array(batch), np.array(24), return_jax_ffi_flag=0
    )


def test_enclosure_io_cache_keys_are_canonical():
    from jnp_bounds.warp_kernels.common.io.enclosures import (
        coefficient_reader,
        coefficient_writer,
        elemental_io,
        interval_writer,
        region_reader,
        value_range_reader,
    )

    assert elemental_io(wp.float32, 2, Interval) is elemental_io(np.float32, np.array(2), "endpoints")
    cases = (
        (coefficient_reader, ((2, 1), (2, 1), 6), ([np.int64(2), 1], [2, 1], np.array(6))),
        (region_reader, (1, 6), (np.array(1), np.array(6))),
        (coefficient_writer, ((2, 1), 6), ([np.int64(2), 1], np.array(6))),
        (interval_writer, (6,), (np.array(6),)),
        (value_range_reader, (6, ((1, 3),)), (np.array(6), [[1, np.int64(3)]])),
    )
    for factory, args, aliases in cases:
        cached = factory(wp.float32, *args, interval_representation=MidpointRadius, contiguous=True)
        for dtype in (jnp.float32, np.float32):
            assert cached is factory(dtype, *aliases, interval_representation="midpoint_radius", contiguous=1)
        assert cached is not factory(wp.float32, *args, interval_representation=Interval, contiguous=True)


def test_math_builder_cache_keys_are_canonical():
    from jnp_bounds.warp_kernels import (
        cubic_bound_function, degree_reduction_function, polynomial_range_function,
        quadratic_distance_function, real_root_function, restriction_function,
    )
    from jnp_bounds.warp_kernels.common.composition import product_stage
    from jnp_bounds.warp_kernels.common.degree_reduction import range_stage
    from jnp_bounds.warp_kernels.primitives.gelu.enclosures import value_range as gelu_range
    from jnp_bounds.warp_kernels.primitives.swish.enclosures import value_range as swish_range

    cases = (
        (degree_reduction_function, (1, 2, 1), (np.array(1), np.int64(2), 1, np.array(2))),
        (product_stage, (1, 2), (np.array(1), np.int64(2))),
        (range_stage, (1, 2), (np.array(1), np.int64(2))),
        (polynomial_range_function, (1, 2), (np.array(1), np.int64(2))),
        (restriction_function, (1, 2, True), (np.array(1), np.int64(2), 1)),
        (real_root_function, (2, True), (np.int64(2), 1)),
        (cubic_bound_function, (6,), (np.array(6),)),
        (quadratic_distance_function, (1, 6), (np.int64(1), np.array(6))),
        (gelu_range, (), ()),
        (swish_range, (), ()),
    )
    for factory, args, aliases in cases:
        cached = factory(wp.float32, *args)
        for dtype in (np.float32, jnp.float32):
            assert cached is factory(dtype, *aliases)


@pytest.mark.parametrize("contiguous", [False, True])
def test_array_io_caches_each_direction_and_handles_stacked_launches(contiguous):
    from jnp_bounds.warp_kernels.common.io.arrays import _array_reader, _array_writer, array_reader, array_writer

    dtype: Any = wp.float64
    batch, rows = 3, 2
    options: dict[str, Any] = {"stride": 2, "offset": 1, "contiguous": contiguous}
    writer_cache = _array_writer.cache_info()
    read = array_reader(rows, dtype, batch, **options)
    assert read is array_reader(rows, dtype, batch, **options)
    assert _array_writer.cache_info() == writer_cache
    reader_cache = _array_reader.cache_info()
    write = array_writer(rows, dtype, batch, **options)
    assert write is array_writer(rows, dtype, batch, **options)
    assert _array_reader.cache_info() == reader_cache

    for factory, bound in ((array_reader, read), (array_writer, write)):
        for alias in (jnp.float64, np.float64):
            assert bound is factory(
                np.int64(rows), alias, np.array(batch), stride=np.array(2),
                offset=np.array(1), contiguous=int(contiguous),
            )
        assert factory(rows, dtype, batch) is factory(rows, dtype, batch, contiguous=False)

    arr = wp.array2d(dtype=dtype)
    local_t = wp.types.vector(length=4, dtype=dtype)

    @wp.kernel(module="unique", enable_backward=False)
    def copy(src: arr, dst: arr):
        tid = wp.tid()
        local = read(src, local_t(), tid)
        write(dst, local, tid)

    values = np.arange(4 * batch, dtype=np.float64).reshape(4, batch)
    if contiguous:
        src = wp.array(values, device="cpu")
        dst = wp.empty(values.shape, dtype=dtype, device="cpu")
    else:
        src = wp.array(values.T.copy(), device="cpu").transpose()
        dst = wp.empty(values.T.shape, dtype=dtype, device="cpu").transpose()
    wp.launch(copy, 2 * batch, inputs=[src], outputs=[dst], device="cpu")
    np.testing.assert_array_equal(dst.numpy(), values)


@pytest.mark.parametrize(
    "primitive,degree,dim,real,top,actual",
    [
        ("softplus", 1, 1, [1.0], (-3.0, 3.0), (0.9, 1.1)),
        # The sharp upper endpoint occurs at z=-1, where the upper branch reaches 1.
        ("softplus", 2, 1, [2.0, 1.0], (-8.0, 0.0), (1.5, 3.0)),
        ("softplus", 2, 3, [2.0, 0.0, 0.0, 0.0], (0.0, 8.0), (2.0, 2.0)),
        ("softplus", 3, 1, [2.0, 1.0, 0.0], (0.0, 8.0), (1.0, 3.0)),
        ("pow", 2, 1, [1.0, 0.0], (-0.875, 1.0), (0.9, 2.0)),
    ],
)
def test_specialized_transfer_uses_supplied_range(primitive, degree, dim, real, top, actual):
    from jnp_bounds.warp_kernels import compose_enclosure

    params = (("exponent", -1.0), ("native", "reciprocal")) if primitive == "pow" else ()

    fixed = jnp.asarray(real, jnp.float32)
    count = dim_degree_to_coeff_len_cache[dim, degree] - len(real)
    coeffs = Interval(
        jnp.zeros(count, fixed.dtype).at[0].set(top[0]),
        jnp.zeros(count, fixed.dtype).at[0].set(top[1]),
    )
    inner = MixedIntervalPolynomial(fixed, coeffs, dim=dim)
    region = Interval(-jnp.ones(dim, fixed.dtype), jnp.ones(dim, fixed.dtype))
    tight_range = Interval(*(jnp.asarray(endpoint, fixed.dtype) for endpoint in actual))

    def compose(supplied_range):
        return compose_enclosure(
            warp_plan(
                inner,
                degree=degree,
                primitive=primitive,
                algorithm="specialized",
                params=params,
            ),
            inner,
            region,
            supplied_range=supplied_range,
        )[0]

    compiled = jax.jit(compose)
    wide, narrow = compiled(None), compiled(tight_range)
    np.testing.assert_array_equal(wide.real_coeffs, narrow.real_coeffs)
    lo, hi = ia.endpoints(narrow.interval_coeffs)
    assert np.all(np.isfinite((lo, hi))) and np.all(lo <= hi)
    assert hi[0] - lo[0] < wide.interval_coeffs.upper[0] - wide.interval_coeffs.lower[0]
