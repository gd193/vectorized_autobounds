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


def box(dim, dtype, low=LOW, high=HIGH, *, representation=Interval):
    return ia.from_endpoints(
        jnp.full(dim, low, dtype=dtype), jnp.full(dim, high, dtype=dtype), like=representation
    )


def endpoints(value):
    return tuple(np.asarray(x) for x in ia.endpoints(value))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("dim,degree,layout", CASES)
def test_range_contains_polynomial_on_box(dtype, representation, dim, degree, layout):
    """Exact containment of every pointwise polynomial range on an offset grid."""
    poly = operand(layouts(dim, degree)[layout], dtype, representation, 0, shape=(3,), dim=dim)
    assert supported_range(poly)
    region = box(dim, dtype, representation=representation)
    result = jax.jit(polynomial_range)(poly, region)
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
    region = box(dim, dtype)
    warp = endpoints(polynomial_range(poly, region))
    reference = endpoints(ipoly.eval(poly, region))
    slack = 8 * np.finfo(dtype).eps * np.abs(np.stack(reference)).max()
    assert np.all(warp[0] >= reference[0] - slack)
    assert np.all(warp[1] <= reference[1] + slack)


def test_batched_boxes_match_single_boxes():
    dim, dtype = 3, np.float32
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 1, shape=(2, 3), dim=dim)
    lows = jnp.asarray([[LOW] * dim, [0.0] * dim, [-0.125, 0.0, -0.25]], dtype)
    highs = jnp.asarray([[HIGH] * dim, [0.125] * dim, [0.0, 0.25, 0.125]], dtype)
    region = Interval(lows, highs)
    batched = endpoints(polynomial_range(poly, region, batched=True))
    assert batched[0].shape == (3, 2, 3)
    for b in range(3):
        single = endpoints(polynomial_range(poly, region[b]))
        for x, y in zip(batched, single, strict=True):
            np.testing.assert_array_equal(x[b], y)






def test_per_column_boxes_match_single_boxes():
    """A [D, columns] box gives each column its own region."""
    dim, dtype = 2, np.float32
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 3, shape=(4,), dim=dim)
    lows = jnp.asarray(np.linspace(LOW, 0, 4)[None].repeat(dim, 0), dtype)
    highs = jnp.asarray(np.linspace(0.0625, HIGH, 4)[None].repeat(dim, 0), dtype)
    region = Interval(lows, highs)
    per_column = endpoints(polynomial_range(poly, region))
    for c in range(4):
        single = endpoints(polynomial_range(poly, region[:, c]))
        for x, y in zip(per_column, single, strict=True):
            assert x[c] == y[c]


def test_vmap_matches_individual_launches():
    dim, dtype = 3, np.float32
    polys = [
        operand(layouts(dim, 2)["top"], dtype, Interval, s, shape=(2,), dim=dim) for s in range(3)
    ]
    boxes = [box(dim, dtype, LOW * (s + 1) / 2, HIGH) for s in range(3)]
    stack = lambda xs: jax.tree.map(lambda *v: jnp.stack(v), *xs)
    batched = endpoints(jax.vmap(polynomial_range)(stack(polys), stack(boxes)))
    for i in range(3):
        single = endpoints(polynomial_range(polys[i], boxes[i]))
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
        polynomial_range(poly, box(1, dtype))


@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("batched", [False, True])
def test_range_over_box_routes_or_raises(batched, representation):
    dim, dtype = 1, np.float32
    region = box(dim, dtype, representation=representation)
    if batched:
        half = box(dim, dtype, LOW / 2, HIGH / 2, representation=representation)
        region = ia.stack((region, half))
    poly = operand(layouts(dim, 2)["top"], dtype, representation, 0, shape=(2,), dim=dim)
    unsupported = operand((1, 9), dtype, representation, 0, shape=(2,), dim=dim)
    jax_result = endpoints(ipoly.range_over_box(poly, region, batched=batched))
    warp_result = endpoints(
        ipoly.range_over_box(poly, region, implementation="warp", batched=batched)
    )
    assert jax_result[0].shape == warp_result[0].shape
    ipoly.range_over_box(unsupported, region, batched=batched)
    with pytest.raises(NotImplementedError, match="No warp range"):
        ipoly.range_over_box(unsupported, region, implementation="warp", batched=batched)
    with pytest.raises(ValueError, match="unknown range implementation"):
        ipoly.range_over_box(poly, region, implementation="cuda")
