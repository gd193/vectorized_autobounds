"""Static extension contracts and shared primitive input/reference profiles."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.primitive_enclosures import exp_enclosure, softplus_enclosure
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.warp_kernels import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    EnclosureProvider,
    EnclosureSpec,
    TransferStages,
    build_enclosure_kernel,
    generic_composition_algorithm,
    get_composition_functions,
    get_enclosure,
    register_provider,
)
from jnp_bounds.warp_kernels.common.io.intervals import interval_codec
from jnp_bounds.warp_kernels.common.types import get_enclosure_types
from tests._containment import ContainmentCheck

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@cache
def identity_factory(dtype):
    enclosure = get_enclosure_types(dtype)[0]

    @wp.func
    def enclose(center: dtype, lower: dtype, upper: dtype) -> enclosure:
        return enclosure(center, dtype(1), dtype(1))

    return enclose


register_provider(
    EnclosureProvider(
        id="test/identity",
        primitive="test_identity",
        enclosures=(EnclosureSpec(1, identity_factory),),
        compositions=(generic_composition_algorithm(degrees=(1,)),),
    ),
    default=True,
)


# A new primitive supplies a factory plus an independent profile; the shared
# launcher, storage and dtype sweep below need no per-primitive device code.
@dataclass(frozen=True)
class PrimitiveProfile:
    primitive: str
    degree: int
    reference: Callable
    centers: tuple[float, ...]
    offset_lower: tuple[float, ...]
    offset_upper: tuple[float, ...]
    fractions: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)


PROFILES = [
    PrimitiveProfile("test_identity", 1, lambda x: x, (-2.0, 0.0, 2.0), (-0.5,), (0.5,)),
    *[
        PrimitiveProfile("softplus", degree, jax.nn.softplus, (-2.0, 0.0, 2.0), (-0.5,), (0.5,))
        for degree in (1, 2, 3)
    ],
]


@pytest.mark.parametrize("profile", PROFILES, ids=lambda p: f"{p.primitive}-deg{p.degree}")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_registered_primitive_profile(profile, dtype):
    wp_dtype = wp.float32 if dtype == np.float32 else wp.float64
    degree = profile.degree
    centers = np.asarray(profile.centers, dtype=dtype)
    delta_l, delta_u = (
        np.broadcast_to(np.asarray(value, dtype=dtype), centers.shape)
        for value in (profile.offset_lower, profile.offset_upper)
    )
    lower, upper = centers + delta_l, centers + delta_u
    kernel = build_enclosure_kernel(profile.primitive, wp_dtype, degree)
    inputs = [wp.from_numpy(value, dtype=wp_dtype) for value in (centers, lower, upper)]
    outputs = [wp.empty((degree, centers.size), dtype=wp_dtype)] + [
        wp.empty((1, centers.size), dtype=wp_dtype) for _ in range(2)
    ]
    wp.launch(kernel, dim=centers.size, inputs=inputs, outputs=outputs)
    fixed, top_l, top_u = [value.numpy() for value in outputs]
    assert np.all(top_l <= top_u)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for fraction in profile.fractions:
        offset = dtype(fraction) * (delta_u if fraction >= 0 else -delta_l)
        polynomial = sum(fixed[i] * offset**i for i in range(degree))
        remainder = offset**degree
        lo = polynomial + np.where(remainder >= 0, top_l[0], top_u[0]) * remainder
        hi = polynomial + np.where(remainder >= 0, top_u[0], top_l[0]) * remainder
        actual = np.asarray(profile.reference(jnp.asarray(centers + offset)))
        check.observe(
            lo,
            hi,
            actual,
            msg=f"{profile.primitive} degree {degree}, fraction {fraction}, native JAX reference",
        )
    check.finish()


def test_static_binding_and_capabilities():
    for dtype in [wp.float32, wp.float64]:
        for degree, dim in [(1, 3), (2, 3), (3, 1)]:
            stages = get_composition_functions(dtype, dim, degree=degree)
            assert stages is get_composition_functions(dtype, dim, degree=degree)
            assert stages.enclose is get_enclosure("softplus", dtype, degree)
    with pytest.raises(NotImplementedError, match="degree-3 composition"):
        get_composition_functions(wp.float32, 3, degree=3)
    with pytest.raises(NotImplementedError, match="dtype"):
        get_enclosure("softplus", wp.float16, 2)
    with pytest.raises(NotImplementedError, match="degree 4"):
        get_enclosure("softplus", wp.float32, 4)
    with pytest.raises(NotImplementedError, match="provider"):
        get_enclosure("exp", wp.float32, 2)
    with pytest.raises(ValueError, match="already registered"):
        register_provider(
            EnclosureProvider(
                "test/identity", "test_identity", (EnclosureSpec(1, identity_factory),)
            )
        )


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
def test_storage_codec_uses_interval_backend(representation):
    codec = interval_codec(representation)
    assert codec is ia.get_interval_backend(representation).warp_codec()
    value = ia.from_endpoints(jnp.array([-1.0]), jnp.array([2.0]), like=representation)
    rebuilt = codec.rebuild(*codec.components(value))
    jax.tree.map(np.testing.assert_array_equal, rebuilt, value)


@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
@pytest.mark.parametrize(
    "primitive,degree,dim,algorithm",
    [
        (exp_enclosure, 2, 1, "softplus_cheap"),
        (softplus_enclosure, 2, 1, None),
        (softplus_enclosure, 3, 3, "softplus_cheap"),
    ],
)
def test_removed_paths_raise(implementation, primitive, degree, dim, algorithm):
    arithmetic = TaylorEnclosureArithmetic(
        degree,
        Interval(-jnp.ones(dim), jnp.ones(dim)),
        composition_implementation=implementation,
        composition_algorithm=algorithm,
    )
    inner = MixedIntervalPolynomial.create(
        jnp.zeros((dim + 1, 1)),
        Interval(jnp.empty((0, 1)), jnp.empty((0, 1))),
        dim=dim,
    )
    with pytest.raises(NotImplementedError, match="only optimized Softplus"):
        arithmetic.get_elementwise_fun(primitive)(inner)


@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_removed_generic_composition_raises(implementation):
    region = Interval(-jnp.ones(1), jnp.ones(1))
    arithmetic = TaylorEnclosureArithmetic(1, region, composition_implementation=implementation)
    inner = MixedIntervalPolynomial.create(
        jnp.zeros((1, 1)),
        Interval(jnp.ones((1, 1)), jnp.ones((1, 1))),
        dim=1,
    )
    with pytest.raises(
        NotImplementedError, match="Generic Warp polynomial composition was removed"
    ):
        arithmetic.compose_standard_enclosures(inner, inner, 1)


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
    actual = jax.jit(lambda p: compose_enclosure(p, region, fused=fused))(encoded)
    expected = jax.jit(lambda p: compose_enclosure(p, region, fused=fused))(endpoint)
    assert type(actual.interval_coeffs) is ReflectedStorage
    np.testing.assert_array_equal(actual.real_coeffs, expected.real_coeffs)
    jax.tree.map(
        np.testing.assert_array_equal,
        ia.endpoints(actual.interval_coeffs),
        ia.endpoints(expected.interval_coeffs),
    )


def test_algorithms_declare_independent_capabilities():
    from jnp_bounds.warp_kernels import supported_composition_layouts
    from jnp_bounds.warp_kernels.common.composition import generic_composition_functions

    provider = EnclosureProvider(
        "test/capabilities",
        "test_capabilities",
        (EnclosureSpec(1, identity_factory),),
        (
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
        ),
    )
    register_provider(provider, default=True)
    for algorithm, dim, dtype in [("one", 1, wp.float32), ("two", 2, wp.float64)]:
        assert get_composition_functions(
            dtype, dim, degree=1, primitive="test_capabilities", algorithm=algorithm
        )
        assert supported_composition_layouts(
            dim, 1, primitive="test_capabilities", algorithm=algorithm, dtype=dtype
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
        assert not supported_composition_layouts(
            dim, 1, primitive="test_capabilities", algorithm=algorithm, dtype=dtype
        )
    # The generic and cheap Softplus algorithms have different dimension support.
    assert get_composition_functions(wp.float64, 3, degree=3, algorithm="generic").unchecked is None


@cache
def composition_only_retry_factory(dtype, dim, degree, enclose):
    """Synthetic stages: marker output proves which branch ran, not enclosure math."""
    assert dim == degree == 1
    real = wp.types.vector(length=1, dtype=dtype)
    top = wp.types.vector(length=2, dtype=dtype)
    outer_type = get_enclosure_types(dtype)[0]
    from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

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


register_provider(
    EnclosureProvider(
        "test/retry",
        "test_retry",
        (EnclosureSpec(1, identity_factory),),
        (
            CompositionAlgorithm(
                "retry", composition_only_retry_factory, (CompositionCapability(1, (1,)),)
            ),
        ),
    ),
    default=True,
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
