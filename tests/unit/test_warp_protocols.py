"""Static extension contracts and shared primitive input/reference profiles."""

from functools import cache
from itertools import product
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
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial, ScalarRadius
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    TransferStages,
    WarpEnclosureSpec,
    WarpImplementation,
    build_enclosure_kernel,
    generic_composition_algorithm,
    get_composition_functions,
    get_enclosure,
)
from jnp_bounds.warp_kernels.common.io.intervals import interval_codec
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, enclosure_type
from tests._helpers import assert_close
from tests._primitive_references import PRIMITIVES

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@cache
def identity_factory(dtype):
    enclosure = enclosure_type(dtype, 1)
    fixed, interval = wp.types.vector(length=1, dtype=dtype), dtype_to_vec2_map[dtype]

    @wp.func
    def enclose(center: dtype, lower: dtype, upper: dtype) -> enclosure:
        return enclosure(fixed(center), interval(dtype(1), dtype(1)))

    return enclose


def register_warp_only(primitive, provider, *compositions, value_range=None):
    """Default Warp-only test provider with the identity scalar enclosure."""
    catalog.register(
        catalog.Provider(
            primitive,
            provider,
            warp=lambda: WarpImplementation(
                enclosures=(WarpEnclosureSpec(1, identity_factory),),
                compositions=compositions,
                value_range=value_range,
            ),
        ),
        default=True,
    )


register_warp_only("test_identity", "test/identity", generic_composition_algorithm(degrees=(1,)))


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_registered_identity_kernel(dtype):
    kernel = build_enclosure_kernel("test_identity", dtype, 1)
    center = wp.array([-2.0, 0.0, 2.0], dtype=dtype)
    real = wp.empty((1, 3), dtype=dtype)
    lower, upper = (wp.empty((1, 3), dtype=dtype) for _ in range(2))
    wp.launch(kernel, dim=3, inputs=[center, center, center], outputs=[real, lower, upper])
    np.testing.assert_array_equal(real.numpy()[0], center.numpy())
    np.testing.assert_array_equal(lower.numpy(), np.ones((1, 3)))
    np.testing.assert_array_equal(upper.numpy(), np.ones((1, 3)))
    # The graph transfer must not require a JAX implementation from this provider.
    from jnp_bounds import intermediate_enclosures as rules
    from jnp_bounds.primitives.bindings import Binding

    jdtype = jnp.float32 if dtype == wp.float32 else jnp.float64
    region = Interval(jnp.array([-0.25], jdtype), jnp.array([0.25], jdtype))
    arithmetic = TaylorEnclosureArithmetic(
        1, region, composition_algorithm="generic", composition_implementation="warp_fused"
    )
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.5]], jdtype),
        Interval(jnp.ones((1, 1), jdtype), jnp.ones((1, 1), jdtype)),
        dim=1,
    )
    actual = Interval(jnp.array([0.25], jdtype), jnp.array([0.75], jdtype))
    transfer = rules._elementwise_pushforward_fun(arithmetic, Binding("test_identity"))
    result = jax.jit(transfer)(rules.IntermediateEnclosure(inner, actual))[0]
    jax.tree.map(np.testing.assert_array_equal, result.enclosure, inner)


@cache
def scaled_factory(dtype, scale):
    """f(x) = scale*x, with scale a compile-time static parameter."""
    enclosure = enclosure_type(dtype, 1)
    fixed, interval = wp.types.vector(length=1, dtype=dtype), dtype_to_vec2_map[dtype]

    @wp.func
    def enclose(center: dtype, lower: dtype, upper: dtype) -> enclosure:
        s = dtype(wp.static(scale))
        return enclosure(fixed(s * center), interval(s, s))

    return enclose


catalog.register(
    catalog.Provider(
        "test_scaled",
        "test/scaled",
        warp=lambda: WarpImplementation(
            enclosures=(WarpEnclosureSpec(1, scaled_factory, params=("scale",)),),
            compositions=(generic_composition_algorithm(degrees=(1,)),),
        ),
    ),
    default=True,
)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_static_parameters_reach_warp_factories(dtype):
    for scale in (2.0, -0.5):
        params = (("scale", scale),)
        kernel = build_enclosure_kernel("test_scaled", dtype, 1, params=params)
        assert kernel is build_enclosure_kernel("test_scaled", dtype, 1, params=params)
        center = wp.array([-2.0, 0.0, 2.0], dtype=dtype)
        real = wp.empty((1, 3), dtype=dtype)
        lower, upper = (wp.empty((1, 3), dtype=dtype) for _ in range(2))
        wp.launch(kernel, dim=3, inputs=[center, center, center], outputs=[real, lower, upper])
        np.testing.assert_array_equal(real.numpy()[0], scale * center.numpy())
        np.testing.assert_array_equal(lower.numpy(), np.full((1, 3), scale))
        np.testing.assert_array_equal(upper.numpy(), np.full((1, 3), scale))
        functions = get_composition_functions(
            dtype, 1, degree=1, primitive="test_scaled", algorithm="generic", params=params
        )
        assert functions.enclose is get_enclosure("test_scaled", dtype, 1, params=params)
    for params in ((), (("exponent", 2.0),)):
        with pytest.raises(NotImplementedError, match="parameters"):
            get_enclosure("test_scaled", dtype, 1, params=params)
        with pytest.raises(NotImplementedError, match="parameters"):
            get_composition_functions(
                dtype, 1, degree=1, primitive="test_scaled", algorithm="generic", params=params
            )


# Primitive -> {composition algorithm: {degree: supported dimensions}}.
_ALL = (1, 2, 3)
_TRANSFERS = ("sin", "cos", "tanh", "sigmoid", "swish", "gelu")
WARP_COMPOSITIONS = {
    primitive: {"generic": dict.fromkeys((1, 2, 3), _ALL)}
    for primitive in ("softplus", "exp", *_TRANSFERS, "pow", "ipow", "log")
}
for _primitive in _TRANSFERS:
    WARP_COMPOSITIONS[_primitive].update(
        {algorithm: {2: _ALL} for algorithm in ("softplus_cheap", "specialized")}
    )
for _algorithm in ("softplus_cheap", "specialized"):
    WARP_COMPOSITIONS["softplus"][_algorithm] = {1: _ALL, 2: _ALL, 3: (1,)}
for _primitive in ("pow", "ipow"):
    WARP_COMPOSITIONS[_primitive]["specialized"] = {2: _ALL}
for _primitive in ("exp", "log"):
    WARP_COMPOSITIONS[_primitive]["specialized"] = {2: _ALL}
ALGORITHMS = sorted({a for compositions in WARP_COMPOSITIONS.values() for a in compositions})


def test_registry_contracts():
    with pytest.raises(NotImplementedError, match="provider"):
        get_enclosure("test_missing_provider", wp.float32, 2)
    with pytest.raises(ValueError, match="already registered"):
        register_warp_only("test_identity", "test/identity")

    from jnp_bounds.warp_kernels.common.primitive import WarpPrimitive
    from jnp_bounds.warp_kernels.primitives.exp.enclosures import native, ratio, setup, top

    for degrees in ((1,), (2,), (3,), (1, 3)):
        primitive = WarpPrimitive(
            "test_partial_exp", degrees, ratio=ratio, native=native, top=top, setup=setup
        )
        implementation = primitive.implementation()
        assert tuple(spec.degree for spec in implementation.enclosures) == degrees
        assert (
            tuple(row.degree for row in implementation.algorithm("generic").capabilities) == degrees
        )
        assert primitive.implementation(compositions=()).compositions == ()


@pytest.mark.parametrize("primitive", sorted(PRIMITIVES))
def test_provider_capabilities(primitive):
    """Every shared-suite primitive: native dtypes, its declared algorithms bind its
    registered enclosure on their layouts and reject the others."""
    reference = PRIMITIVES[primitive]
    primitive, params = reference.primitive, reference.params
    compositions = WARP_COMPOSITIONS[primitive]
    implementation = catalog.warp_implementation(catalog.get(primitive))
    assert {spec.id for spec in implementation.compositions} == set(compositions)
    with pytest.raises(NotImplementedError, match="dtype"):
        get_enclosure(primitive, wp.float16, 2, params=params)
    with pytest.raises(NotImplementedError, match="degree 4"):
        get_enclosure(primitive, wp.float32, 4, params=params)
    for algorithm in ALGORITHMS:
        if algorithm not in compositions:
            with pytest.raises(
                NotImplementedError, match=f"no composition algorithm '{algorithm}'"
            ):
                get_composition_functions(
                    wp.float32, 1, degree=2, primitive=primitive, algorithm=algorithm, params=params
                )
            continue
        layouts = compositions[algorithm]
        for dtype, degree, dim in product((wp.float32, wp.float64), (1, 2, 3), (1, 2, 3)):
            options = {
                "degree": degree,
                "primitive": primitive,
                "algorithm": algorithm,
                "params": params,
            }
            if dim not in layouts.get(degree, ()):
                with pytest.raises(NotImplementedError, match=f"degree-{degree} composition"):
                    get_composition_functions(dtype, dim, **options)
                continue
            stages = get_composition_functions(dtype, dim, **options)
            assert stages is get_composition_functions(dtype, dim, **options)
            assert stages.enclose is get_enclosure(primitive, dtype, degree, params=params)
            # Aliases share device functions and their compilation/cache entries.
            alias = "softplus_cheap" if algorithm == "specialized" else None
            if alias in compositions:
                assert stages is get_composition_functions(
                    dtype, dim, degree=degree, primitive=primitive, algorithm=alias, params=params
                )


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_specialized_pow_parameters_and_generic_stage_identity(dtype):
    for exponent, native in (
        (-1.0, "pow"),
        (-1.0, "reciprocal"),
        (0.5, "pow"),
        (0.5, "sqrt"),
        (-2.0, "pow"),
    ):
        params = (("exponent", exponent), ("native", native))
        stages = get_composition_functions(
            dtype, 1, degree=2, primitive="pow", algorithm="specialized", params=params
        )
        generic = get_composition_functions(
            dtype, 1, degree=2, primitive="pow", algorithm="generic", params=params
        )
        assert stages is get_composition_functions(
            dtype, 1, degree=2, primitive="pow", algorithm="specialized", params=params
        )
        assert stages.enclose is get_enclosure("pow", dtype, 2, params=params)
        assert stages.checked is not generic.checked
        assert (stages.value_range is not None) == (exponent >= 0 or exponent == -1.0)
        for degree, dim, expected in (
            (2, 1, "specialized"),
            (2, 2, "specialized"),
            (2, 3, "specialized"),
            (1, 1, "generic"),
            (3, 1, "generic"),
        ):
            selection = dispatch.Selection(degree, dim, algorithm="specialized", backend="warp")
            assert dispatch.warp_algorithm("pow", selection, dtype, params) == expected


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_storage_codec_uses_interval_backend(representation):
    codec = interval_codec(representation)
    assert codec is ia.get_interval_backend(representation).warp_codec()
    value = ia.from_endpoints(jnp.array([-1.0]), jnp.array([2.0]), like=representation)
    rebuilt = codec.rebuild(*codec.components(value))
    jax.tree.map(np.testing.assert_array_equal, rebuilt, value)


@pytest.mark.parametrize(
    "primitive,degree,dim,algorithm,selected",
    [
        ("softplus", 2, 1, "softplus_cheap", "softplus_cheap"),
        ("softplus", 3, 3, "softplus_cheap", "generic"),
        ("softplus", 2, 2, "generic", "generic"),
        ("exp", 2, 1, "softplus_cheap", "generic"),
        ("exp", 3, 2, "generic", "generic"),
        ("exp", 2, 3, "specialized", "specialized"),
        ("exp", 1, 2, "specialized", "generic"),
        ("exp", 3, 1, "specialized", "generic"),
        ("log", 2, 2, "specialized", "specialized"),
        ("log", 1, 1, "specialized", "generic"),
        ("log", 3, 3, "specialized", "generic"),
        ("sin", 2, 3, "specialized", "specialized"),
        ("tanh", 2, 3, "specialized", "specialized"),
        ("sigmoid", 2, 2, "softplus_cheap", "softplus_cheap"),
        ("swish", 2, 3, "specialized", "specialized"),
        ("gelu", 2, 2, "specialized", "specialized"),
        ("cos", 1, 2, "generic", "generic"),
        ("cos", 2, 1, "softplus_cheap", "softplus_cheap"),
        ("sin", 3, 1, "generic", "generic"),
        ("cos", 3, 3, "softplus_cheap", "generic"),
        ("swish", 2, 1, "softplus_cheap", "softplus_cheap"),
        ("swish", 3, 3, "generic", "generic"),
        ("gelu", 1, 2, "softplus_cheap", "generic"),
        ("gelu", 3, 1, "generic", "generic"),
        ("log", 3, 3, "generic", "generic"),
        *((primitive, 2, 2, "generic", "generic") for primitive in WARP_COMPOSITIONS),
    ],
)
def test_warp_algorithm_follows_provider_capabilities(primitive, degree, dim, algorithm, selected):
    """The requested algorithm where supported, else generic, as JAX falls back."""
    arithmetic = TaylorEnclosureArithmetic(
        degree,
        Interval(-jnp.ones(dim), jnp.ones(dim)),
        composition_implementation="warp",
        composition_algorithm=algorithm,
    )
    params = next(spec.params for spec in PRIMITIVES.values() if spec.primitive == primitive)
    assert dispatch.warp_algorithm(primitive, arithmetic.selection, jnp.float32, params) == selected


@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_unsupported_warp_composition_raises(implementation):
    arithmetic = TaylorEnclosureArithmetic(
        4,
        Interval(-jnp.ones(1), jnp.ones(1)),
        composition_algorithm="generic",
        composition_implementation=implementation,
    )
    inner = MixedIntervalPolynomial.create(
        jnp.ones((2, 1)), Interval(jnp.zeros((1, 1)), jnp.zeros((1, 1))), dim=1
    )
    with pytest.raises(NotImplementedError, match=rf"No {implementation} composition.*degree 4"):
        arithmetic.get_elementwise_fun("sin")(inner)
    from jnp_bounds.warp_kernels.api import compose_enclosure

    with pytest.raises(ValueError, match="dimensions must match"):
        compose_enclosure(
            inner,
            Interval(-jnp.ones(2), jnp.ones(2)),
            primitive="softplus",
            algorithm="softplus_cheap",
            degree=2,
            fused=implementation == "warp_fused",
        )


@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_jax_polynomial_composition_rejects_warp_configuration(implementation):
    region = Interval(-jnp.ones(1), jnp.ones(1))
    arithmetic = TaylorEnclosureArithmetic(
        1, region, composition_algorithm="generic", composition_implementation=implementation
    )
    inner = MixedIntervalPolynomial.create(
        jnp.zeros((1, 1)),
        Interval(jnp.ones((1, 1)), jnp.ones((1, 1))),
        dim=1,
    )
    with pytest.raises(NotImplementedError, match="never falls back to JAX"):
        arithmetic.compose_enclosures(inner, inner)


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


ia.register_interval_backend(ReflectedStorage, ReflectedBackend())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fused", [False, True])
def test_registered_storage_composes_without_primitive_changes(dtype, fused):
    from jnp_bounds.warp_kernels import compose_enclosure

    real = jnp.array([[0.3, -2.0], [1.0, -0.2]], dtype=dtype)
    lower = jnp.array([[-0.2, -0.1]], dtype=dtype)
    upper = jnp.array([[0.3, 0.2]], dtype=dtype)
    region = Interval(jnp.array([-0.5], dtype=dtype), jnp.array([0.5], dtype=dtype))
    endpoint = MixedIntervalPolynomial.create(real, Interval(lower, upper), dim=1)
    encoded = MixedIntervalPolynomial.create(
        real,
        ia.from_endpoints(lower, upper, like=ReflectedStorage),
        dim=1,
    )
    options = {"fused": fused, "primitive": "softplus", "algorithm": "softplus_cheap"}
    actual = jax.jit(lambda p: compose_enclosure(p, region, **options))(encoded)
    expected = jax.jit(lambda p: compose_enclosure(p, region, **options))(endpoint)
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


def test_algorithms_declare_independent_capabilities():
    from jnp_bounds.warp_kernels.common.composition import generic_composition_functions

    register_warp_only(
        "test_capabilities",
        "test/capabilities",
        CompositionAlgorithm(
            "one",
            generic_composition_functions,
            (CompositionCapability(1, (1,), (wp.float32,)),),
        ),
        CompositionAlgorithm(
            "two",
            generic_composition_functions,
            (CompositionCapability(1, (2,), (wp.float64,)),),
        ),
    )
    for algorithm, dim, dtype in [("one", 1, wp.float32), ("two", 2, wp.float64)]:
        assert get_composition_functions(
            dtype, dim, degree=1, primitive="test_capabilities", algorithm=algorithm
        )
    for algorithm, dim, dtype in [
        ("one", 2, wp.float32),
        ("one", 1, wp.float64),
        ("two", 2, wp.float32),
    ]:
        with pytest.raises(NotImplementedError, match="composition"):
            get_composition_functions(
                dtype, dim, degree=1, primitive="test_capabilities", algorithm=algorithm
            )
    # The generic and cheap Softplus algorithms have different dimension support.
    assert (
        get_composition_functions(
            wp.float64, 3, degree=3, primitive="softplus", algorithm="generic"
        ).unchecked
        is None
    )


@cache
def composition_only_retry_factory(dtype, dim, degree, enclose):
    """Synthetic stages: marker output proves which branch ran, not enclosure math."""
    assert dim == degree == 1
    real = wp.types.vector(length=1, dtype=dtype)
    top = wp.types.vector(length=2, dtype=dtype)
    outer_type = enclosure_type(dtype, 1)
    interval = dtype_to_vec2_map[dtype]

    @wp.struct
    class Context:
        domain: interval
        probe: dtype

    @wp.func
    def prepare(r: real, a: top, lo: real, hi: real) -> Context:
        return Context(interval(r[0], r[0]), dtype(0))

    @wp.func
    def checked(r: real, a: top, lo: real, hi: real, outer: outer_type, ctx: Context):
        return r, a, dtype(0)

    @wp.func
    def unchecked(r: real, a: top, lo: real, hi: real, outer: outer_type, ctx: Context):
        result = real(r[0] + dtype(8))
        probe = dtype(0)
        if r[0] > dtype(0):
            probe = dtype(wp.nan)
        return result, a, probe

    return CompositionFunctions(
        enclose, TransferStages(prepare, checked), TransferStages(prepare, unchecked)
    )


@cache
def identity_image_factory(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def image(value: interval) -> interval:
        return value

    return image


register_warp_only(
    "test_retry",
    "test/retry",
    CompositionAlgorithm(
        "retry", composition_only_retry_factory, (CompositionCapability(1, (1,)),)
    ),
    value_range=identity_image_factory,
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("fixed_only", [False, True])
def test_composition_only_optimization_retries(dtype, fused, fixed_only):
    from jnp_bounds.warp_kernels import compose_enclosure

    functions = get_composition_functions(
        wp.dtype_from_jax(dtype), 1, degree=1, primitive="test_retry", algorithm="retry"
    )
    assert functions.unchecked is not None
    assert functions.checked.prepare is functions.unchecked.prepare
    real = jnp.array([[-1.0, 1.0]], dtype=dtype)
    points = jnp.array([[0.5, 0.5]], dtype=dtype)
    top = Interval(points, points if fixed_only else jnp.ones_like(points))
    if fixed_only:
        inner = MixedIntervalPolynomial.create(
            jnp.concatenate((real, points)), Interval(points[:0], points[:0]), dim=1
        )
    else:
        inner = MixedIntervalPolynomial.create(real, top, dim=1)
    region = Interval(jnp.array([-0.5], dtype=dtype), jnp.array([0.5], dtype=dtype))
    actual, image = jax.jit(
        lambda p: compose_enclosure(
            p,
            region,
            fused=fused,
            degree=1,
            primitive="test_retry",
            algorithm="retry",
            return_value_range=True,
        )
    )(inner)
    np.testing.assert_array_equal(actual.real_coeffs, [[7.0, 1.0]])
    jax.tree.map(np.testing.assert_array_equal, actual.interval_coeffs, top)
    # This provider's prepare context has no full range. The fallback encloses
    # the original input polynomial on [-0.5, 0.5], even on the checked retry.
    radius = 0.25 if fixed_only else 0.5
    lower, upper = real[0] - radius, real[0] + radius
    assert np.all(image.lower <= lower) and np.all(image.upper >= upper)
    assert_close(image.lower, lower, n_ulp=1)
    assert_close(image.upper, upper, n_ulp=1)


@pytest.mark.parametrize("representation", [Interval, MidpointRadius, ScalarRadius])
@pytest.mark.parametrize("fused", [False, True])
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
    representation, fused, degree, stored_degree, with_range
):
    from jnp_bounds.warp_kernels import compose_enclosure

    dim, shape = 2, (2, 3)
    batch = 6
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    total = dim_degree_to_coeff_len_cache[dim, degree]
    stored = dim_degree_to_coeff_len_cache[dim, stored_degree]
    real = (jnp.arange(stored * batch, dtype=jnp.float32) + 1).reshape(stored, *shape) / 64
    empty = ia.from_point(real[:0], like=representation)
    inner = MixedIntervalPolynomial.create(real, empty, dim=dim)
    padded = jnp.pad(real, ((0, total - stored), (0, 0), (0, 0)))
    dense = MixedIntervalPolynomial.create(
        padded[:fixed], ia.from_point(padded[fixed:], like=representation), dim=dim
    )
    if representation is MidpointRadius:
        region = MidpointRadius(jnp.full(dim, 0.125, real.dtype), jnp.full(dim, 0.375, real.dtype))
    else:
        region = Interval(jnp.full(dim, -0.25, real.dtype), jnp.full(dim, 0.5, real.dtype))
    backend = "warp_fused" if fused else "warp"
    plan = dispatch.plan("exp", inner, dispatch.Selection(degree, dim, "generic", backend))
    assert isinstance(plan, dispatch.WarpPlan) and plan.fused == fused

    def call(poly, region):
        return compose_enclosure(
            poly,
            region,
            fused=fused,
            degree=degree,
            primitive="exp",
            algorithm="generic",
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
    assert len(calls) == (1 if fused else 2)
    assert [len(eq.invars) for eq in calls] == ([3] if fused else [3, 6])
    for eq in calls:
        assert all(0 not in v.aval.shape for v in eq.invars)
        operand = eq.invars[-1]
        assert operand in coefficient_vars
        assert operand.aval.shape == (stored, batch)
    assert dict(calls[-1].params["input_output_aliases"]) == (
        {(2 if fused else 5): 0} if stored == fixed else {}
    )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("fixed_only", [False, True])
@pytest.mark.parametrize("with_bias,with_supplied", list(product((False, True), repeat=2)))
def test_composition_ffi_active_inputs(fused, fixed_only, with_bias, with_supplied):
    from jnp_bounds.warp_kernels import compose_enclosure

    batch = 7
    real = jnp.ones((3, batch), jnp.float32)
    top = jnp.ones((0 if fixed_only else 3, batch), real.dtype)
    inner = MixedIntervalPolynomial.create(real, Interval(top, top), dim=2)
    region = Interval(-jnp.ones(2, real.dtype), jnp.ones(2, real.dtype))
    bias = jnp.zeros(batch, real.dtype) if with_bias else None
    actual = Interval(real[0], real[0]) if with_supplied else None

    def call(p, z, b, y):
        return compose_enclosure(
            p,
            z,
            fused=fused,
            primitive="exp",
            algorithm="specialized",
            bias=b,
            supplied_range=y,
            return_value_range=True,
        )

    program = jax.make_jaxpr(call)(inner, region, bias, actual).jaxpr
    shared = [(2, 1)] * 2 + [(batch,)] * with_bias + [(1, batch)] * (2 * with_supplied)
    coefficients = [(3, batch)] * (1 if fixed_only else 3)
    expected = (
        [shared + coefficients]
        if fused
        else [shared + coefficients, [*shared, (2, batch), (1, batch), (1, batch), *coefficients]]
    )
    calls = [eq for eq in program.eqns if eq.primitive.name == "ffi_call"]
    assert [[v.aval.shape for v in eq.invars] for eq in calls] == expected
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
        ("log", "specialized", ()),
        ("pow", "specialized", (("exponent", 0.5), ("native", "sqrt"))),
        ("pow", "specialized", (("exponent", -1.0), ("native", "reciprocal"))),
    ],
)
def test_composition_value_range_reuses_context(monkeypatch, primitive, algorithm, params):
    from jnp_bounds.warp_kernels import compose_enclosure
    from jnp_bounds.warp_kernels.common import degree_reduction

    selection = {"primitive": primitive, "algorithm": algorithm, "params": params}
    # Resolve the provider first. Building the wrapper must use its prepared
    # context and must not request another polynomial range function.
    get_composition_functions(wp.float32, 1, **selection)

    def unexpected_range(*args):
        pytest.fail("The wrapper requested a second polynomial range function")

    monkeypatch.setattr(degree_reduction, "polynomial_range_function", unexpected_range)
    reciprocal = ("native", "reciprocal") in params
    # On [-1, 1], 4 + z has range [3, 5]. The reciprocal case uses
    # 2 + 2*z + z**2, with exact range [1, 5] although the box reaches zero.
    real = jnp.asarray([[2.0], [2.0]] if reciprocal else [[4.0], [1.0]], jnp.float32)
    top = jnp.ones_like(real[:1]) if reciprocal else jnp.zeros_like(real[:1])
    inner = MixedIntervalPolynomial.create(real, Interval(top, top), dim=1)
    region = Interval(jnp.array([-1.0], real.dtype), jnp.array([1.0], real.dtype))
    actual = Interval(
        jnp.array([1.0 if reciprocal else 3.0], real.dtype), jnp.array([5.0], real.dtype)
    )

    def call(p, y):
        return compose_enclosure(
            p, region, fused=True, supplied_range=y, return_value_range=True, **selection
        )

    compiled = jax.jit(call)
    _, prepared_image = compiled(inner, None)
    _, supplied_image = compiled(inner, actual)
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


@pytest.mark.parametrize("stored_degree,has_intervals", [(2, True), (4, False)])
@pytest.mark.parametrize("backend", ["warp", "warp_fused"])
def test_dispatch_rejects_unsupported_composition_layout(stored_degree, has_intervals, backend):
    from jnp_bounds.warp_kernels import compose_enclosure

    dim, degree = 2, 3
    total = dim_degree_to_coeff_len_cache[dim, stored_degree]
    split = dim_degree_to_coeff_len_cache[dim, stored_degree - 1] if has_intervals else total
    coeffs = jnp.ones((total,), dtype=jnp.float32)
    inner = MixedIntervalPolynomial.create(coeffs[:split], ia.from_point(coeffs[split:]), dim=dim)
    with pytest.raises(NotImplementedError, match="coefficient layout"):
        dispatch.plan("exp", inner, dispatch.Selection(degree, dim, "generic", backend))
    message = "selected top degree" if has_intervals else "Input degree exceeds"
    with pytest.raises(ValueError, match=message):
        compose_enclosure(
            inner,
            Interval(-jnp.ones(dim, coeffs.dtype), jnp.ones(dim, coeffs.dtype)),
            fused=backend == "warp_fused",
            degree=degree,
            primitive="exp",
            algorithm="generic",
        )


def test_builder_cache_keys_are_canonical():
    from math import prod

    from jnp_bounds.warp_kernels.common.degree_reduction import range_stage
    from jnp_bounds.warp_kernels.orchestration import (
        build_cubic_bound_kernel,
        build_kernel,
        build_quadratic_distance_kernel,
        build_ray_roots_kernel,
        build_stage_kernel,
    )

    batch = prod((64, 1024))
    layout = (2, 1)
    for dtype, native in [(jnp.float32, wp.float32), (jnp.float64, wp.float64)]:
        options: dict[str, Any] = {
            "primitive": "softplus",
            "algorithm": "softplus_cheap",
            "return_jax_ffi_flag": False,
        }
        kernel = build_kernel(batch, dtype, 1, interval_representation="endpoints", **options)
        assert kernel is build_kernel(
            prod((1024, 64)),
            native,
            1,
            compute_dtype=dtype,
            interval_representation=Interval,
            region_representation="endpoints",
            vector_features=4,
            region_radius_dim=1,
            region_radius_features=4,
            stored=layout,
            **options,
        )
        assert kernel is not build_kernel(batch + 1, dtype, 1, **options)
        assert kernel is not build_kernel(
            batch, dtype, 1, region_representation=MidpointRadius, **options
        )

        stage_args = (1, batch, (layout,), (("shared", 1),))
        stage = range_stage(native, 1, 2)
        assert build_stage_kernel(
            stage,
            dtype,
            *stage_args,
            interval_representation="midpoint_radius",
            region_representation="endpoints",
            return_jax_ffi_flag=False,
        ) is build_stage_kernel(
            stage,
            native,
            *stage_args,
            interval_representation=MidpointRadius,
            region_representation=Interval,
            vector_features=4,
            operand_features=(4,),
            region_radius_dim=1,
            region_radius_features=4,
            return_jax_ffi_flag=False,
        )
        assert build_ray_roots_kernel(
            dtype, 1, 2, batch, layout, 1, "endpoints", False, return_jax_ffi_flag=False
        ) is build_ray_roots_kernel(
            native,
            1,
            2,
            batch,
            layout,
            1,
            Interval,
            False,
            vector_features=4,
            return_jax_ffi_flag=False,
        )
        for alias, representation in (("endpoints", Interval), ("midpoint_radius", MidpointRadius)):
            assert build_enclosure_kernel(
                "softplus", dtype, 2, interval_representation=alias
            ) is build_enclosure_kernel(
                "softplus", native, 2, interval_representation=representation, vector_features=4
            )
        compact = build_enclosure_kernel(
            "softplus", dtype, 2, interval_representation="scalar_radius", vector_features=4
        )
        assert compact is build_enclosure_kernel(
            "softplus", native, 2, interval_representation=ScalarRadius, vector_features=4
        )
        assert compact is not build_enclosure_kernel(
            "softplus", native, 2, interval_representation=ScalarRadius
        )
        with pytest.raises(ValueError, match="vector_features must be positive"):
            build_enclosure_kernel(
                "softplus", native, 2, interval_representation=ScalarRadius, vector_features=0
            )
        assert build_cubic_bound_kernel(
            dtype, batch, 6, return_jax_ffi_flag=False
        ) is build_cubic_bound_kernel(native, batch, 6, return_jax_ffi_flag=False)
        assert build_quadratic_distance_kernel(
            dtype, 1, batch, 24, return_jax_ffi_flag=False
        ) is build_quadratic_distance_kernel(native, 1, batch, 24, return_jax_ffi_flag=False)


def test_enclosure_io_cache_keys_are_canonical():
    from jnp_bounds.warp_kernels.common.io.enclosures import (
        coefficient_reader,
        coefficient_writer,
        interval_writer,
        region_reader,
        value_range_reader,
    )

    cases: list[tuple[Any, tuple[Any, ...]]] = [
        (coefficient_reader, ((2, 1), (2, 1), 6)),
        (region_reader, (1, 6)),
        (coefficient_writer, ((2, 1), 6)),
        (interval_writer, (6,)),
    ]
    for factory, args in cases:
        read_or_write = factory(jnp.float32, *args, interval_representation="midpoint_radius")
        assert read_or_write is factory(wp.float32, *args, interval_representation=MidpointRadius)
        assert read_or_write is not factory(wp.float32, *args, interval_representation=Interval)
    assert value_range_reader(jnp.float32, 6) is value_range_reader(wp.float32, 6)


@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("volatile", [False, True])
def test_array_io_caches_each_direction_and_handles_stacked_launches(contiguous, volatile):
    from jnp_bounds.warp_kernels.common.io.arrays import array_reader, array_writer

    dtype: Any = wp.float64
    batch, rows = 3, 2
    options: dict[str, Any] = {"stride": 2, "offset": 1, "contiguous": contiguous}
    writer_cache = array_writer.cache_info()
    read = array_reader(rows, dtype, batch, volatile=volatile, **options)
    assert read is array_reader(rows, dtype, batch, volatile=volatile, **options)
    assert array_writer.cache_info() == writer_cache
    reader_cache = array_reader.cache_info()
    write = array_writer(rows, dtype, batch, **options)
    assert write is array_writer(rows, dtype, batch, **options)
    assert array_reader.cache_info() == reader_cache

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


class CompactEndpoints:
    """Test representation with shared upper components and identity conversion."""


@pytest.mark.parametrize(
    "representation", [Interval, MidpointRadius, ScalarRadius, CompactEndpoints]
)
def test_coefficient_writer_returns_compact_components_only(representation, monkeypatch):
    from dataclasses import replace

    from jnp_bounds.warp_kernels.common.io import enclosures
    from jnp_bounds.warp_kernels.common.io.arrays import array_writer

    if representation is CompactEndpoints:
        codec = replace(interval_codec(Interval), representation=CompactEndpoints, compact=True)
        monkeypatch.setattr(enclosures, "interval_codec", lambda rep: codec)
    else:
        codec = interval_codec(representation)
    dtype: Any = wp.float32
    write = enclosures.coefficient_writer(dtype, (1, 2), 1, interval_representation=representation)
    write_radii = array_writer(2, dtype, 1)
    compact = codec.compact
    arr = wp.array2d(dtype=dtype)
    real_t = wp.types.vector(length=1, dtype=dtype)
    top_t = wp.types.vector(length=4, dtype=dtype)

    @wp.kernel(module="unique", enable_backward=False)
    def store(real: arr, lower: arr, upper: arr, radii: arr):
        tid = wp.tid()
        current = write(real, lower, upper, real_t(7.0), top_t(-2.0, 4.0, -4.0, 2.0), tid)
        if wp.static(compact):
            write_radii(radii, current, tid)

    real = wp.empty((1, 1), dtype=dtype, device="cpu")
    lower = wp.empty((2, 1), dtype=dtype, device="cpu")
    upper = wp.full((2, 1), -99.0, dtype=dtype, device="cpu")
    radii = wp.full((2, 1), -99.0, dtype=dtype, device="cpu")
    wp.launch(store, 1, outputs=[real, lower, upper, radii], device="cpu")
    np.testing.assert_array_equal(real.numpy(), [[7.0]])
    first, second = (
        ([1.0, -1.0], [3.0, 3.0]) if codec.requires_conversion else ([-2.0, -4.0], [4.0, 2.0])
    )
    np.testing.assert_array_equal(lower.numpy()[:, 0], first)
    np.testing.assert_array_equal(upper.numpy()[:, 0], [-99.0, -99.0] if compact else second)
    np.testing.assert_array_equal(radii.numpy()[:, 0], second if compact else [-99.0, -99.0])


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "primitive,degree,dim,real,top,actual",
    [
        ("softplus", 1, 1, [1.0], (-3.0, 3.0), (0.9, 1.1)),
        ("softplus", 2, 1, [2.0, 1.0], (-8.0, 0.0), (1.0, 3.0)),
        ("softplus", 2, 3, [2.0, 0.0, 0.0, 0.0], (0.0, 8.0), (2.0, 2.0)),
        ("softplus", 3, 1, [2.0, 1.0, 0.0], (0.0, 8.0), (1.0, 3.0)),
        ("pow", 2, 1, [1.0, 0.0], (-0.875, 1.0), (0.9, 2.0)),
    ],
)
def test_specialized_transfer_uses_supplied_range(fused, primitive, degree, dim, real, top, actual):
    from jnp_bounds.warp_kernels import compose_enclosure
    from jnp_bounds.warp_kernels.common.composition import generic_composition_functions

    params = (("exponent", -1.0), ("native", "reciprocal")) if primitive == "pow" else ()
    if degree == 1:
        stages = get_composition_functions(
            wp.float32, dim, primitive=primitive, degree=degree, algorithm="specialized"
        )
        assert (
            stages.checked
            is generic_composition_functions(wp.float32, dim, degree, stages.enclose).checked
        )

    fixed = jnp.asarray(real, jnp.float32)
    count = dim_degree_to_coeff_len_cache[dim, degree] - len(real)
    coeffs = Interval(
        jnp.zeros(count, fixed.dtype).at[0].set(top[0]),
        jnp.zeros(count, fixed.dtype).at[0].set(top[1]),
    )
    inner = MixedIntervalPolynomial.create(fixed, coeffs, dim=dim)
    region = Interval(-jnp.ones(dim, fixed.dtype), jnp.ones(dim, fixed.dtype))
    tight_range = Interval(*(jnp.asarray(endpoint, fixed.dtype) for endpoint in actual))

    def compose(supplied_range):
        return compose_enclosure(
            inner,
            region,
            fused=fused,
            degree=degree,
            primitive=primitive,
            algorithm="specialized",
            params=params,
            supplied_range=supplied_range,
        )

    compiled = jax.jit(compose)
    wide, narrow = compiled(None), compiled(tight_range)
    np.testing.assert_array_equal(wide.real_coeffs, narrow.real_coeffs)
    lo, hi = ia.endpoints(narrow.interval_coeffs)
    assert np.all(np.isfinite((lo, hi))) and np.all(lo <= hi)
    assert hi[0] - lo[0] < wide.interval_coeffs.upper[0] - wide.interval_coeffs.lower[0]
