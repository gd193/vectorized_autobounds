"""Warp polynomial box range: containment, eval agreement, box batching, routing."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval, MidpointRadius
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache
from jnp_bounds.warp_kernels.api import polynomial_range, supported_range
from tests._polynomial_references import HIGH, LOW, OFFSETS, exact_range, layouts, operand

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)

CASES = [
    (dim, degree, layout)
    for dim in (1, 2, 3)
    for degree in (1, 2, 3)
    for layout in ("top", "affine", "fixed")
]


def box(dim, dtype, low=LOW, high=HIGH):
    return jnp.full(dim, low, dtype=dtype), jnp.full(dim, high, dtype=dtype)


def endpoints(value):
    return tuple(np.asarray(x) for x in ia.endpoints(value))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("dim,degree,layout", CASES)
def test_range_contains_polynomial_on_box(dtype, representation, dim, degree, layout):
    """Exact containment of every pointwise polynomial range on an offset grid."""
    poly = operand(layouts(dim, degree)[layout], dtype, representation, 0, shape=(3,), dim=dim)
    assert supported_range(poly)
    result = jax.jit(lambda p: polynomial_range(p, *box(dim, dtype)))(poly)
    assert type(result) is representation
    lower, upper = endpoints(result)
    assert lower.shape == (3,) and np.all(lower <= upper)
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    with mp.workdps(60):
        for column in range(3):
            for z in product(*[OFFSETS] * dim):
                lo, hi = exact_range(poly, column, exponents, z)
                assert lower[column] <= lo and upper[column] >= hi, (column, z)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim,degree", [(1, 3), (2, 2), (3, 1), (3, 2), (3, 3)])
def test_range_agrees_with_eval(dtype, dim, degree):
    """Same algorithm as eval: no wider than eval beyond rounding."""
    poly = operand(layouts(dim, degree)["top"], dtype, Interval, 2, shape=(5,), dim=dim)
    lower, upper = box(dim, dtype)
    warp = endpoints(polynomial_range(poly, lower, upper))
    reference = endpoints(ipoly.eval(poly, Interval(lower=lower, upper=upper)))
    slack = 8 * np.finfo(dtype).eps * np.abs(np.stack(reference)).max()
    assert np.all(warp[0] >= reference[0] - slack)
    assert np.all(warp[1] <= reference[1] + slack)


def test_batched_boxes_match_single_boxes():
    dim, dtype = 3, np.float32
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 1, shape=(2, 3), dim=dim)
    lows = jnp.asarray([[LOW] * dim, [0.0] * dim, [-0.125, 0.0, -0.25]], dtype)
    highs = jnp.asarray([[HIGH] * dim, [0.125] * dim, [0.0, 0.25, 0.125]], dtype)
    batched = endpoints(polynomial_range(poly, lows, highs, batched=True))
    assert batched[0].shape == (3, 2, 3)
    for b in range(3):
        single = endpoints(polynomial_range(poly, lows[b], highs[b]))
        for x, y in zip(batched, single, strict=True):
            np.testing.assert_array_equal(x[b], y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scalar_radius_range_compact_batch_and_vmap(dtype):
    """Radius reduction preserves separate boxes and query axes."""
    from jnp_bounds.types import MixedIntervalPolynomial, ScalarRadius

    dim = 2
    poly = operand(layouts(dim, 2)["top"], dtype, ScalarRadius, 1, shape=(2, 4), dim=dim)
    lows = jnp.asarray([[LOW, LOW], [-0.125, 0.0]], dtype)
    highs = jnp.asarray([[HIGH, HIGH], [0.0, 0.125]], dtype)
    dense = MixedIntervalPolynomial.create(
        poly.real_coeffs, ia.scalar_radius_expand(poly.interval_coeffs), dim=poly.dim
    )
    result = jax.jit(lambda p: polynomial_range(p, lows, highs, batched=True))(poly)
    reference = polynomial_range(dense, lows, highs, batched=True)
    assert result.midpoint.shape == (2, 2, 4)
    assert result.radius.shape == (2, 2, 1)
    np.testing.assert_array_equal(result.midpoint, reference.midpoint)
    np.testing.assert_array_equal(result.radius, jnp.max(reference.radius, axis=-1, keepdims=True))
    vmapped = jax.jit(jax.vmap(lambda lo, hi: polynomial_range(poly, lo, hi)))(lows, highs)
    jax.tree.map(np.testing.assert_array_equal, result, vmapped)
    exponents = dim_degree_to_exponents_cache.static[dim, 2][0]
    lower, upper = endpoints(result)
    with mp.workdps(60):
        for box_index in range(2):
            for column in range(8):
                for z in product(
                    *[(float(l), float(h)) for l, h in zip(lows[box_index], highs[box_index])]
                ):
                    lo, hi = exact_range(poly, column, exponents, z)
                    assert lower.reshape(2, 8)[box_index, column] <= lo
                    assert upper.reshape(2, 8)[box_index, column] >= hi


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [2, 3])
def test_scalar_radius_ray_roots_read_compact_coefficients(dtype, degree):
    import warp as wp

    from jnp_bounds.types import MixedIntervalPolynomial, ScalarRadius
    from jnp_bounds.warp_kernels.api import build_ray_roots_kernel, ray_envelope_roots

    fixed, count = layouts(2, degree)["top"]
    real = (
        jnp.zeros((fixed, 2, 4), dtype)
        .at[:3]
        .set(jnp.broadcast_to(jnp.asarray([-1.0, 0.5, 0.25], dtype)[:, None, None], (3, 2, 4)))
    )
    midpoint = jnp.full((count, 2, 4), 0.125, dtype)
    radius = (jnp.arange(count * 2, dtype=dtype).reshape(count, 2, 1) + 4) / 256
    compact = MixedIntervalPolynomial.create(real, ScalarRadius(midpoint, radius), dim=2)
    dense = MixedIntervalPolynomial.create(
        real, ia.scalar_radius_expand(compact.interval_coeffs), dim=2
    )
    direction = jnp.asarray([1.0, -0.25], dtype)
    call = lambda p, d: ray_envelope_roots(
        p, d, side=1, domain=(0.0, 20.0), lower_open=False, level=0.0
    )
    actual, reference = jax.jit(call)(compact, direction), jax.jit(call)(dense, direction)
    assert np.all(actual.valid[0])
    jax.tree.map(np.testing.assert_array_equal, actual, reference)
    directions = jnp.stack((direction, direction * 0.5))
    mapped = jax.jit(jax.vmap(lambda d: call(compact, d)))(directions)
    expected = jax.jit(jax.vmap(lambda d: call(dense, d)))(directions)
    jax.tree.map(np.testing.assert_array_equal, mapped, expected)
    assert compact.interval_coeffs.radius.shape == (count, 2, 1)

    # Raw launches use actual strides for both the full midpoint columns and
    # compact radius columns; root/status outputs are also strided views.
    batch, wd = 8, wp.dtype_from_jax(jnp.dtype(dtype))

    def strided(value):
        return wp.array(np.ascontiguousarray(np.asarray(value).T), dtype=wd).transpose()

    def output(rows, kind=wd):
        return wp.empty((batch, rows + 1), dtype=kind).transpose()[:rows]

    queries = jnp.asarray([[1] * batch, [0] * batch, [20] * batch, [0] * batch], dtype)
    inputs = [
        strided(x)
        for x in (
            real.reshape(fixed, batch),
            midpoint.reshape(count, batch),
            radius.reshape(count, 2),
            direction[:, None],
            queries,
        )
    ]
    roots, status = output(3), output(1, wp.int32)
    kernel = build_ray_roots_kernel(
        wd,
        2,
        degree,
        batch,
        (fixed, count),
        batch,
        ScalarRadius,
        False,
        vector_features=4,
        return_jax_ffi_flag=False,
    )
    wp.launch(kernel, batch, inputs=inputs, outputs=[roots, status])
    np.testing.assert_array_equal(roots.numpy(), np.asarray(actual.roots).reshape(3, batch))
    np.testing.assert_array_equal(status.numpy()[0], np.asarray(actual.status).reshape(batch))


def test_per_column_boxes_match_single_boxes():
    """A [D, columns] box gives each column its own region."""
    dim, dtype = 2, np.float64
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 3, shape=(4,), dim=dim)
    lows = jnp.asarray(np.linspace(LOW, 0, 4)[None].repeat(dim, 0), dtype)
    highs = jnp.asarray(np.linspace(0.0625, HIGH, 4)[None].repeat(dim, 0), dtype)
    per_column = endpoints(polynomial_range(poly, lows, highs))
    for c in range(4):
        single = endpoints(polynomial_range(poly, lows[:, c], highs[:, c]))
        for x, y in zip(per_column, single, strict=True):
            assert x[c] == y[c]


def test_vmap_matches_individual_launches():
    dim, dtype = 3, np.float32
    polys = [
        operand(layouts(dim, 2)["top"], dtype, Interval, s, shape=(2,), dim=dim) for s in range(3)
    ]
    boxes = [box(dim, dtype, LOW * (s + 1) / 2, HIGH) for s in range(3)]
    stack = lambda xs: jax.tree.map(lambda *v: jnp.stack(v), *xs)
    lows, highs = (jnp.stack([b[i] for b in boxes]) for i in (0, 1))
    batched = endpoints(jax.vmap(polynomial_range)(stack(polys), lows, highs))
    for i in range(3):
        single = endpoints(polynomial_range(polys[i], *boxes[i]))
        for x, y in zip(batched, single, strict=True):
            np.testing.assert_array_equal(x[i], y)


def test_supported_range_rejections():
    dim, dtype = 3, np.float32
    assert not supported_range(operand((1, 0), dtype, Interval, 0, dim=dim))
    assert not supported_range(operand(layouts(dim, 4)["top"], dtype, Interval, 0, dim=dim))
    assert not supported_range(operand((1, 9), dtype, Interval, 0, dim=dim))
    assert not supported_range(operand(layouts(4, 2)["top"], dtype, Interval, 0, dim=4))
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 0, dim=dim)
    with pytest.raises(ValueError, match="dimensions must match"):
        polynomial_range(poly, *box(1, dtype))


@pytest.mark.parametrize("batched", [False, True])
def test_range_over_box_routes_or_raises(batched):
    dim, dtype = 3, np.float32
    lower, upper = box(dim, dtype)
    if batched:
        lower, upper = jnp.stack([lower, lower / 2]), jnp.stack([upper, upper / 2])
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 0, shape=(2,), dim=dim)
    unsupported = operand((1, 9), dtype, Interval, 0, shape=(2,), dim=dim)
    jax_result = endpoints(ipoly.range_over_box(poly, lower, upper, batched=batched))
    warp_result = endpoints(
        ipoly.range_over_box(poly, lower, upper, implementation="warp", batched=batched)
    )
    assert jax_result[0].shape == warp_result[0].shape
    ipoly.range_over_box(unsupported, lower, upper, batched=batched)
    with pytest.raises(NotImplementedError, match="No warp range"):
        ipoly.range_over_box(unsupported, lower, upper, implementation="warp", batched=batched)
    with pytest.raises(ValueError, match="unknown range implementation"):
        ipoly.range_over_box(poly, lower, upper, implementation="cuda")
