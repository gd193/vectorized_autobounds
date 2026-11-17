"""Static extension contracts and shared primitive input/reference profiles."""

from functools import cache
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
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


def register_warp_only(primitive, provider, *compositions):
    """Default Warp-only test provider with the identity scalar enclosure."""
    catalog.register(
        catalog.Provider(
            primitive,
            provider,
            warp=lambda: WarpImplementation(
                enclosures=(WarpEnclosureSpec(1, identity_factory),), compositions=compositions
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
    for primitive in ("softplus", "exp", *_TRANSFERS, "pow", "log")
}
for _primitive in _TRANSFERS:
    WARP_COMPOSITIONS[_primitive].update(
        {algorithm: {2: _ALL} for algorithm in ("softplus_cheap", "specialized")}
    )
for _algorithm in ("softplus_cheap", "specialized"):
    WARP_COMPOSITIONS["softplus"][_algorithm] = {1: _ALL, 2: _ALL, 3: (1,)}
WARP_COMPOSITIONS["pow"]["specialized"] = {2: _ALL}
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
        if exponent == -1.0:
            assert stages is not generic
            assert stages.value_range is not None
        else:
            assert stages is generic
            assert stages.value_range is None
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
    params = (("exponent", -1.0), ("native", "reciprocal")) if primitive == "pow" else ()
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


register_warp_only(
    "test_retry",
    "test/retry",
    CompositionAlgorithm(
        "retry", composition_only_retry_factory, (CompositionCapability(1, (1,)),)
    ),
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fused", [False, True])
def test_composition_only_optimization_retries(dtype, fused):
    from jnp_bounds.warp_kernels import compose_enclosure

    functions = get_composition_functions(
        wp.dtype_from_jax(dtype), 1, degree=1, primitive="test_retry", algorithm="retry"
    )
    assert functions.unchecked is not None
    assert functions.checked.prepare is functions.unchecked.prepare
    real = jnp.array([[-1.0, 1.0]], dtype=dtype)
    top = Interval(jnp.array([[0.5, 0.5]], dtype=dtype), jnp.array([[1.0, 1.0]], dtype=dtype))
    inner = MixedIntervalPolynomial.create(real, top, dim=1)
    region = Interval(jnp.array([-0.5], dtype=dtype), jnp.array([0.5], dtype=dtype))
    actual = jax.jit(
        lambda p: compose_enclosure(
            p, region, fused=fused, degree=1, primitive="test_retry", algorithm="retry"
        )
    )(inner)
    np.testing.assert_array_equal(actual.real_coeffs, [[7.0, 1.0]])
    jax.tree.map(np.testing.assert_array_equal, actual.interval_coeffs, top)
