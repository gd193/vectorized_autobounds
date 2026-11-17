"""Public equal-radius boxes against native JAX forward/JVP references.

Samples compare exact stored midpoint/radius boxes with a separately compiled
rounded native JAX network, not a real-arithmetic certificate. Positive misses
<=4 output ULPs are deferred after every storage, coefficient and sample check.
"""

from itertools import product
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import autobounds as ab
from jnp_bounds.polynomial_layout import MonomialLayout
from jnp_bounds.types import ScalarRadius
from tests._containment import ContainmentCheck

jax.config.update("jax_enable_x64", True)


def _network(dim, dtype):
    # Stored dyadic weights isolate propagation from parameter conversion.
    w1 = jnp.asarray([[0.5, -0.25, 0.75], [-0.5, 0.5, 0.25], [0.25, -0.75, 0.5]][:dim], dtype)
    w2 = jnp.asarray([[0.5, -0.25], [-0.5, 0.75], [0.25, 0.5]], dtype)
    b1, b2 = jnp.asarray([0.25, -0.5, 0.125], dtype), jnp.asarray([-0.25, 0.5], dtype)

    def forward(x):
        y = jax.nn.softplus(x @ w1 + b1)
        return jax.nn.softplus(y @ w2 + b2)

    return forward


def _build(forward, degree, implementation, batched, representation, centers, widths):
    build = ab.taylor_bounds(
        forward,
        degree,
        batched=batched,
        interval_representation=representation,
        composition_algorithm="softplus_cheap",
        composition_implementation=implementation,
    )
    call = lambda c, w: build(c, trust_region_size=w if batched else jnp.squeeze(w))
    return jax.jit(call if batched else jax.vmap(call))(centers, widths)


def _native_coefficient(forward, exponent, centers):
    derivative = forward
    for axis, count in enumerate(exponent):
        direction = jax.nn.one_hot(axis, centers.shape[-1], dtype=centers.dtype)
        for _ in range(count):
            previous = derivative
            derivative = lambda x, f=previous, v=direction: jax.jvp(f, (x,), (v,))[1]
    divisor = np.prod([factorial(int(n)) for n in exponent])
    return jax.jit(jax.vmap(derivative))(centers) / divisor


def _observe_stored_box(check, value, truth, *, msg):
    """Decode stored m±r or a fixed point without rounded endpoint extraction."""
    with mp.workdps(100):
        exact = np.frompyfunc(lambda x: mp.mpf(float(x)), 1, 1)
        if isinstance(value, ScalarRadius):
            midpoint = exact(np.asarray(value.midpoint))
            radius = exact(np.broadcast_to(np.asarray(value.radius), value.midpoint.shape))
        else:
            # Pure affine polynomials with no interval coefficients evaluate
            # to a fixed array, the other valid IntervalInput result.
            assert isinstance(value, jax.Array)
            midpoint = exact(np.asarray(value))
            radius = np.zeros(midpoint.shape, dtype=object)
        check.observe(midpoint - radius, midpoint + radius, truth, msg=msg)


_BACKENDS = [
    "jax",
    pytest.param("warp", marks=pytest.mark.warp),
    pytest.param("warp_fused", marks=pytest.mark.warp),
]


@pytest.mark.parametrize("implementation", _BACKENDS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim,degree", [(2, 1), (2, 2), (3, 1), (3, 2), (1, 3)])
@pytest.mark.slow
def test_scalar_radius_multilayer_native_and_layouts(implementation, dtype, dim, degree):
    """Affine/nonlinear layers preserve compact independent coefficient boxes."""
    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    forward = _network(dim, dtype)
    centers = jnp.asarray([[-0.5, 0.25, 0.125], [0.25, -0.25, 0.5], [0.75, 0.125, -0.5]], dtype)[
        :, :dim
    ]
    widths = jnp.asarray([[0.125], [0.5], [1.0]], dtype)
    # Corners, signed interior points, and the exact expansion center.
    offsets = np.asarray(
        [*product((-0.5, 0.5), repeat=dim), [0.0] * dim, [0.125 * (-1) ** i for i in range(dim)]]
    )
    samples = centers[:, None, :] + widths[:, None, :] * jnp.asarray(offsets, dtype)
    truth = np.asarray(jax.jit(jax.vmap(jax.vmap(forward)))(samples))
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    fixed_count = MonomialLayout(dim, degree - 1).coeff_len
    exponents = MonomialLayout(dim, degree - 1).exponents_static[0]
    native_coeffs = [_native_coefficient(forward, e, centers) for e in exponents]

    for batched in (True, False):
        bound = _build(forward, degree, implementation, batched, "scalar_radius", centers, widths)
        ordinary = _build(
            forward, degree, implementation, batched, "midpoint_radius", centers, widths
        )
        polynomial = bound.polynomial_enclosure
        compact = polynomial.interval_coeffs
        assert isinstance(compact, ScalarRadius)
        assert compact.midpoint.dtype == compact.radius.dtype == dtype
        assert compact.radius.shape == (*compact.midpoint.shape[:-1], 1)
        assert compact.radius.size * compact.midpoint.shape[-1] == compact.midpoint.size
        query_axis = 1 if batched else 0
        assert compact.radius.shape[query_axis] == len(centers)
        assert np.ptp(np.asarray(compact.radius), axis=query_axis).max() > 0
        if degree >= 2 and dim >= 2:
            coefficient_axis = 0 if batched else 1
            assert np.ptp(np.asarray(compact.radius), axis=coefficient_axis).max() > 0
        fixed = polynomial.real_coeffs if batched else jnp.moveaxis(polynomial.real_coeffs, 0, 1)
        assert fixed.shape[0] == fixed_count
        # Representation may change only the interval coefficient block.
        np.testing.assert_array_equal(
            polynomial.real_coeffs, ordinary.polynomial_enclosure.real_coeffs
        )
        for index, native in enumerate(native_coeffs):
            check.observe(
                fixed[index],
                fixed[index],
                native,
                msg=f"fixed native JVP coefficient={index} {implementation=} "
                f"{batched=} {dim=} {degree=}",
            )

        if batched:
            evaluate = lambda b, xs: jax.vmap(b, in_axes=1, out_axes=1)(xs)
        else:
            evaluate = lambda b, xs: jax.vmap(lambda bi, xi: jax.vmap(bi)(xi))(b, xs)
        values = jax.jit(evaluate)(bound, samples)
        assert isinstance(values, ScalarRadius)
        assert values.radius.shape == (*truth.shape[:-1], 1)
        _observe_stored_box(
            check,
            values,
            truth,
            msg=f"sampled native network {implementation=} {batched=} {dtype=} {dim=} {degree=}",
        )
    check.finish()


@pytest.mark.parametrize("implementation", _BACKENDS)
@pytest.mark.parametrize("output", ["sum", "index"])
def test_scalar_radius_scalar_outputs_keep_query_radii(implementation, output):
    """Reducing output features must not pool unrelated query radii."""
    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    dtype = jnp.float64
    weight = jnp.asarray([[0.5, -0.25], [-0.5, 0.75]], dtype)

    def forward(x):
        y = jax.nn.softplus(x @ weight)
        return jnp.sum(y, axis=-1) if output == "sum" else y[0]

    centers = jnp.asarray([[-0.5, 0.25], [0.25, -0.25], [0.75, 0.125]], dtype)
    widths = jnp.asarray([[0.125], [0.5], [1.0]], dtype)
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for batched in (True, False):
        bound = _build(forward, 2, implementation, batched, "scalar_radius", centers, widths)
        points = centers + widths * jnp.asarray([0.25, -0.125], dtype)
        evaluate = (
            (lambda b, x: b(x)) if batched else (lambda b, x: jax.vmap(lambda bi, xi: bi(xi))(b, x))
        )
        values = jax.jit(evaluate)(bound, points)
        assert isinstance(values, ScalarRadius)
        assert values.midpoint.shape == values.radius.shape == (len(centers),)
        assert np.ptp(np.asarray(values.radius)) > 0
        _observe_stored_box(
            check,
            values,
            jax.jit(jax.vmap(forward))(points),
            msg=f"scalar output query independence {implementation=} {batched=}",
        )
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("activation", [jax.nn.softplus, jnp.sin, jnp.cos])
def test_scalar_radius_multidimensional_cubic_generic(dtype, activation):
    """The generic cubic adapter retains compact storage and fixed JVPs."""
    weight = jnp.asarray([[0.5, -0.25], [-0.5, 0.75]], dtype)
    forward = lambda x: activation(x @ weight)
    centers = jnp.asarray([[0.25, -0.5], [-0.25, 0.5]], dtype)
    widths = jnp.asarray([[0.5], [1.0]], dtype)
    bound = _build(forward, 3, "jax", True, "scalar_radius", centers, widths)
    ordinary = _build(forward, 3, "jax", True, "midpoint_radius", centers, widths)
    polynomial = bound.polynomial_enclosure
    assert isinstance(polynomial.interval_coeffs, ScalarRadius)
    assert polynomial.interval_coeffs.radius.shape == (4, 2, 1)
    np.testing.assert_array_equal(polynomial.real_coeffs, ordinary.polynomial_enclosure.real_coeffs)
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for index, exponent in enumerate(MonomialLayout(2, 2).exponents_static[0]):
        fixed = polynomial.real_coeffs[index]
        check.observe(
            fixed,
            fixed,
            _native_coefficient(forward, exponent, centers),
            msg=f"generic cubic fixed native JVP {index=} {dtype=}",
        )
    for direction in ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5), (0.0, 0.0)):
        points = centers + widths * jnp.asarray(direction, dtype)
        values = jax.jit(lambda b, x: b(x))(bound, points)
        _observe_stored_box(
            check,
            values,
            jax.jit(jax.vmap(forward))(points),
            msg=f"generic cubic sampled native {dtype=} {direction=}",
        )
    check.finish()


def test_scalar_radius_explicit_region_preserves_default_representation():
    """An explicit compact absolute region selects compact public output storage."""
    centers = jnp.asarray([[-0.5, 0.25], [0.25, -0.25]], jnp.float64)
    radii = jnp.asarray([[0.125], [0.5]], centers.dtype)
    region = ScalarRadius(centers, radii)
    weights = jnp.asarray([[0.5, -0.25], [-0.5, 0.75]], centers.dtype)
    forward = lambda x: (x @ weights) @ weights
    build = ab.taylor_bounds(forward, 2, composition_algorithm="generic", batched=True)
    bound = jax.jit(lambda c, r: build(c, x_trust_region=r))(centers, region)
    coefficients = bound.polynomial_enclosure.interval_coeffs
    assert isinstance(coefficients, ScalarRadius)
    assert coefficients.radius.shape == (*coefficients.midpoint.shape[:-1], 1)
    points = centers + radii * jnp.asarray([0.5, -0.25], centers.dtype)
    values = jax.jit(lambda b, x: b(x))(bound, points)
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    _observe_stored_box(
        check, values, jax.jit(jax.vmap(forward))(points), msg="explicit compact region affine"
    )
    check.finish()
