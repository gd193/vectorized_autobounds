"""Warp elementwise enclosure product: containment, JAX agreement, layouts, routing."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.warp_kernels.api import multiply_enclosures, supported_product
from tests._polynomial_references import HIGH, LOW, OFFSETS, exact_range, layouts, operand, region

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim,degree", [(1, 1), (2, 2), (3, 2)])
def test_scalar_radius_product_compact_storage(dtype, dim, degree):
    """Compact query/feature IO encloses exact products of stored parameters."""
    from jnp_bounds.types import ScalarRadius

    a, b = (
        operand(layouts(dim, degree)["top"], dtype, ScalarRadius, seed, shape=(2, 4), dim=dim)
        for seed in (0, 1)
    )
    box = region(dim, dtype, Interval)
    out = jax.jit(lambda a, b: multiply_enclosures(a, b, box, degree=degree))(a, b)
    assert out.interval_coeffs.radius.shape == (out.num_interval_coeffs, 2, 1)
    assert out.interval_coeffs.radius.size * 4 == out.interval_coeffs.midpoint.size
    # Compare the same register math with independent radii, before compacting.
    dense = lambda p: MixedIntervalPolynomial.create(
        p.real_coeffs, ia.scalar_radius_expand(p.interval_coeffs), dim=dim
    )
    reference = multiply_enclosures(dense(a), dense(b), box, degree=degree)
    np.testing.assert_array_equal(out.real_coeffs, reference.real_coeffs)
    np.testing.assert_array_equal(out.interval_coeffs.midpoint, reference.interval_coeffs.midpoint)
    np.testing.assert_array_equal(
        out.interval_coeffs.radius,
        jnp.max(reference.interval_coeffs.radius, axis=-1, keepdims=True),
    )
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    with mp.workdps(60):
        for column in range(8):
            for z in product(*[[LOW, 0.0, HIGH]] * dim):
                la, ua = exact_range(a, column, exponents, z)
                lb, ub = exact_range(b, column, exponents, z)
                lo, hi = exact_range(out, column, exponents, z)
                corners = (la * lb, la * ub, ua * lb, ua * ub)
                assert lo <= min(corners) and hi >= max(corners)


CASES = [
    (dim, degree, a, b)
    for dim, degree in [(1, 1), (3, 1), (1, 2), (2, 2), (3, 2)]
    for a, b in product(["top", "affine", "fixed"], repeat=2)
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("representation", [Interval, MidpointRadius])
@pytest.mark.parametrize("dim,degree,layout_a,layout_b", CASES)
def test_product_contains_operand_products(dtype, representation, dim, degree, layout_a, layout_b):
    """Exact containment of the pointwise interval product on an offset grid."""
    shapes = layouts(dim, degree)
    a = operand(shapes[layout_a], dtype, representation, 0, dim=dim)
    b = operand(shapes[layout_b], dtype, representation, 1, dim=dim)
    assert supported_product(a, b, degree)
    out = jax.jit(
        lambda a, b: multiply_enclosures(a, b, region(dim, dtype, representation), degree=degree)
    )(a, b)
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    assert out.num_real_coeffs == fixed
    assert out.num_coeffs == dim_degree_to_coeff_len_cache[dim, degree]
    assert type(out.interval_coeffs) is type(a.interval_coeffs)
    lower, upper = (np.asarray(x) for x in ia.endpoints(out.interval_coeffs))
    assert np.all(lower <= upper)
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    with mp.workdps(60):
        for z in product(*[OFFSETS] * dim):
            la, ua = exact_range(a, 0, exponents, z)
            lb, ub = exact_range(b, 0, exponents, z)
            corners = (la * lb, la * ub, ua * lb, ua * ub)
            lo, hi = exact_range(out, 0, exponents, z)
            assert lo <= min(corners), (z, lo, min(corners))
            assert hi >= max(corners), (z, hi, max(corners))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim,degree", [(1, 2), (3, 2), (3, 1)])
def test_product_agrees_with_jax(dtype, dim, degree):
    """Same fixed coefficients, and top intervals no wider than JAX's beyond rounding."""
    shapes = layouts(dim, degree)
    a = operand(shapes["top"], dtype, Interval, 0, shape=(4,), dim=dim)
    b = operand(shapes["top"], dtype, Interval, 1, shape=(4,), dim=dim)
    box = region(dim, dtype, Interval)
    warp = multiply_enclosures(a, b, box, degree=degree)
    reference = ipoly.enclose_in_trust_region(
        ipoly.multiply_interval_polynomials(a, b), box, degree
    )
    np.testing.assert_array_equal(warp.real_coeffs, reference.real_coeffs)
    (wl, wu), (jl, ju) = (
        (np.asarray(x) for x in ia.endpoints(p.interval_coeffs)) for p in (warp, reference)
    )
    slack = 8 * np.finfo(dtype).eps * np.maximum(np.abs(jl), np.abs(ju)).max()
    assert np.all(wl >= jl - slack)
    assert np.all(wu <= ju + slack)


@pytest.mark.parametrize("shape_b", [(1,), ()])
def test_single_column_operand_is_shared(shape_b):
    """A one-column operand gives the same bits as its explicit broadcast."""
    dim, degree, dtype = 3, 2, np.float32
    shapes = layouts(dim, degree)
    a = operand(shapes["top"], dtype, Interval, 0, shape=(5,), dim=dim)
    b = operand(shapes["top"], dtype, Interval, 1, shape=shape_b, dim=dim)
    wide = MixedIntervalPolynomial.create(
        jnp.broadcast_to(b.real_coeffs.reshape(-1, 1), (b.num_real_coeffs, 5)),
        ia.map_structure(
            lambda x: jnp.broadcast_to(x.reshape(-1, 1), (b.num_interval_coeffs, 5)),
            b.interval_coeffs,
        ),
        dim=b.dim,
    )
    box = region(dim, dtype, Interval)
    for left, right in ((a, b), (b, a)):
        shared = multiply_enclosures(left, right, box, degree=degree)
        explicit = multiply_enclosures(*((a, wide) if left is a else (wide, a)), box, degree=degree)
        np.testing.assert_array_equal(shared.real_coeffs, explicit.real_coeffs)
        for x, y in zip(
            ia.endpoints(shared.interval_coeffs),
            ia.endpoints(explicit.interval_coeffs),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y)


def test_vmap_matches_individual_launches():
    dim, degree, dtype = 3, 2, np.float32
    shapes = layouts(dim, degree)
    a = [operand(shapes["top"], dtype, Interval, s, shape=(2,), dim=dim) for s in range(3)]
    b = [operand(shapes["affine"], dtype, Interval, s + 5, shape=(2,), dim=dim) for s in range(3)]
    boxes = [
        ia.from_endpoints(
            jnp.full(dim, LOW * (s + 1), dtype=dtype), jnp.full(dim, HIGH, dtype=dtype)
        )
        for s in range(3)
    ]
    stack = lambda xs: jax.tree.map(lambda *v: jnp.stack(v), *xs)
    batched = jax.vmap(lambda a, b, box: multiply_enclosures(a, b, box, degree=degree))(
        stack(a), stack(b), stack(boxes)
    )
    for i in range(3):
        single = multiply_enclosures(a[i], b[i], boxes[i], degree=degree)
        np.testing.assert_array_equal(batched.real_coeffs[i], single.real_coeffs)
        for x, y in zip(
            ia.endpoints(batched.interval_coeffs), ia.endpoints(single.interval_coeffs), strict=True
        ):
            np.testing.assert_array_equal(x[i], y)


def test_supported_product_rejections():
    dim, dtype = 3, np.float32
    shapes = layouts(dim, 2)
    top = operand(shapes["top"], dtype, Interval, 0, shape=(4,), dim=dim)
    point = operand((1, 0), dtype, Interval, 0, shape=(4,), dim=dim)
    assert supported_product(top, top, 2)
    assert not supported_product(point, top, 2)
    assert not supported_product(
        top, operand(shapes["top"], dtype, Interval, 0, shape=(3,), dim=dim), 2
    )
    assert not supported_product(top, top, 3)
    assert not supported_product(
        top, operand(shapes["top"], dtype, MidpointRadius, 0, (4,), dim=dim), 2
    )
    lower_interval = operand((1, dim), dtype, Interval, 0, shape=(4,), dim=dim)
    assert not supported_product(top, lower_interval, 2)
    different_domain = MixedIntervalPolynomial(top.real_coeffs, top.interval_coeffs, dim=1)
    assert not supported_product(top, different_domain, 2)
    with pytest.raises(ValueError, match="dimensions must match"):
        multiply_enclosures(top, different_domain, region(dim, dtype, Interval), degree=2)
    with pytest.raises(ValueError, match="dimensions must match"):
        multiply_enclosures(top, top, region(1, dtype, Interval), degree=2)


def test_point_operand_scales_without_pairwise_product():
    """The scalar route returns the generic product's bits."""
    dim, dtype = 3, np.float32
    box = region(dim, dtype, Interval)
    arithmetic = TaylorEnclosureArithmetic(2, box, composition_algorithm="generic")
    poly = operand(layouts(dim, 2)["top"], dtype, Interval, 0, shape=(4,), dim=dim)
    for point in (
        operand((1, 0), dtype, Interval, 3, shape=(4,), dim=dim),
        operand((1, 0), dtype, Interval, 3, (), dim=dim),
    ):
        for left, right in ((point, poly), (poly, point)):
            scaled = arithmetic.multiply(left, right)
            generic = ipoly.multiply_interval_polynomials(left, right)
            np.testing.assert_array_equal(scaled.real_coeffs, generic.real_coeffs)
            for x, y in zip(
                ia.endpoints(scaled.interval_coeffs),
                ia.endpoints(generic.interval_coeffs),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_unsupported_warp_product_raises(implementation):
    """Warp never falls back to the JAX product; degree 3 has no product kernel."""
    dim, dtype = 3, np.float32
    arithmetic = TaylorEnclosureArithmetic(
        3,
        region(dim, dtype, Interval),
        composition_algorithm="generic",
        composition_implementation=implementation,
    )
    poly = operand(layouts(dim, 3)["top"], dtype, Interval, 0, shape=(4,), dim=dim)
    with pytest.raises(NotImplementedError, match=f"No {implementation} product at degree 3"):
        arithmetic.multiply(poly, poly)


def test_taylor_bounds_routes_products_to_warp():
    import jnp_bounds.autobounds as jb

    roll = jnp.asarray(np.roll(np.eye(3), -1, axis=0).T, jnp.float32)
    ones = jnp.ones((3, 1), jnp.float32)
    field = lambda x: (jnp.sin(x) * jnp.cos(x @ roll)) @ ones
    x, r = jnp.zeros(3, jnp.float32), jnp.full(3, 0.5, jnp.float32)
    results = {}
    for impl in ("jax", "warp_fused"):
        tb = jb.taylor_bounds(
            field, composition_algorithm="generic", max_degree=2, composition_implementation=impl
        )
        f = jax.jit(
            lambda x, r: tb(x, x_trust_region=None, trust_region_size=r).polynomial_enclosure
        )
        results[impl] = f(x, r)
        assert ("binary_enclosure_stage" in f.lower(x, r).as_text()) == (impl == "warp_fused")
    np.testing.assert_allclose(
        results["warp_fused"].real_coeffs, results["jax"].real_coeffs, rtol=1e-6, atol=1e-6
    )
