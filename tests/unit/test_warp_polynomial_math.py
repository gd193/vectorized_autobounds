"""Direct shared-math and new-primitive composition tests, with exact dyadic inputs."""

from functools import cache
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives import catalog
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)
from jnp_bounds.warp_kernels import (
    WarpEnclosureSpec,
    WarpImplementation,
    compose_enclosure,
    degree_reduction_function,
    generic_composition_algorithm,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, enclosure_type
from tests._containment import ContainmentCheck
from tests._primitive_references import PRIMITIVES, turning_points

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)


@cache
def polynomial_factory(dtype, degree):
    outer_type = enclosure_type(dtype, degree)
    fixed = wp.types.vector(length=degree, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(fixed(c), interval(dtype(1), dtype(1)))
    elif degree == 2:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(fixed(c * c, dtype(2) * c), interval(dtype(1), dtype(1)))
    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> outer_type:
            return outer_type(
                fixed(c * c * c, dtype(3) * c * c, dtype(3) * c), interval(dtype(1), dtype(1))
            )

    return enclose


def linear_factory(dtype):
    return polynomial_factory(dtype, 1)


def square_factory(dtype):
    return polynomial_factory(dtype, 2)


def cube_factory(dtype):
    return polynomial_factory(dtype, 3)


catalog.register(
    catalog.Provider(
        "test_polynomial",
        "test/polynomial",
        warp=lambda: WarpImplementation(
            enclosures=(
                WarpEnclosureSpec(1, linear_factory),
                WarpEnclosureSpec(2, square_factory),
                WarpEnclosureSpec(3, cube_factory),
            ),
            compositions=(generic_composition_algorithm(),),
        ),
    ),
    default=True,
)


def evaluate(real, lower, upper, exponents, offset):
    monomials = np.prod(np.asarray(offset)[None] ** np.asarray(exponents), axis=1)
    fixed = len(real)
    base = np.dot(real, monomials[:fixed])
    tail = monomials[fixed:]
    return (
        base + np.sum(np.where(tail >= 0, lower, upper) * tail),
        base + np.sum(np.where(tail >= 0, upper, lower) * tail),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_common_reduction(dtype, dim, degree):
    source_degree = 2 * degree
    source_count = dim_degree_to_coeff_len_cache[dim, source_degree]
    source_fixed = dim_degree_to_coeff_len_cache[dim, source_degree - 1]
    target_fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    target_count = dim_degree_to_coeff_len_cache[dim, degree]
    wd = wp.float32 if dtype == np.float32 else wp.float64
    reduce = degree_reduction_function(wd, dim, source_degree, degree)
    r_t = wp.types.vector(length=source_fixed, dtype=wd)
    a_t = wp.types.vector(length=2 * (source_count - source_fixed), dtype=wd)
    z_t = wp.types.vector(length=dim, dtype=wd)
    out_r = wp.types.vector(length=target_fixed, dtype=wd)
    out_a = wp.types.vector(length=2 * (target_count - target_fixed), dtype=wd)

    @wp.kernel(enable_backward=False, module="unique")
    def embedded(
        rs: wp.array(dtype=r_t),
        tops: wp.array(dtype=a_t),
        lows: wp.array(dtype=z_t),
        highs: wp.array(dtype=z_t),
        result: wp.array(dtype=out_r),
        top_result: wp.array(dtype=out_a),
    ):
        r, a = reduce(rs[0], tops[0], lows[0], highs[0])
        result[0] = r
        top_result[0] = a

    real = ((np.arange(source_fixed) % 5 - 2) / 16).astype(dtype)
    lower = np.full(source_count - source_fixed, -0.125, dtype=dtype)
    upper = np.full_like(lower, 0.25)
    lo, hi = np.full(dim, -0.5, dtype=dtype), np.full(dim, 0.25, dtype=dtype)
    arrays = [
        wp.array(value[None], dtype=kind, device="cuda:0")
        for value, kind in zip(
            (real, np.stack((lower, upper), axis=1).ravel(), lo, hi),
            (r_t, a_t, z_t, z_t),
            strict=True,
        )
    ]
    result, top_result = (
        wp.empty(1, dtype=out_r, device="cuda:0"),
        wp.empty(1, dtype=out_a, device="cuda:0"),
    )
    wp.launch(embedded, dim=1, inputs=arrays, outputs=[result, top_result], device="cuda:0")
    rr, aa = result.numpy()[0], top_result.numpy()[0].reshape(-1, 2)
    np.testing.assert_array_equal(rr, real[:target_fixed])
    assert np.all(aa[:, 0] <= aa[:, 1])
    source_exponents = dim_degree_to_exponents_cache.static[dim, source_degree][0]
    target_exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    for z in product(*[[-0.5, -0.25, 0.0, 0.125, 0.25]] * dim):
        expected_lo, expected_hi = evaluate(real, lower, upper, source_exponents, z)
        actual_lo, actual_hi = evaluate(rr, aa[:, 0], aa[:, 1], target_exponents, z)
        assert actual_lo <= expected_lo
        assert actual_hi >= expected_hi


def compose_layouts(test):
    """Every generic-composition layout: dtype, degree/dimension, fused, representation."""
    for mark in reversed(
        (
            pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64]),
            pytest.mark.parametrize(
                "degree,dim", [(1, 1), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]
            ),
            pytest.mark.parametrize("fused", [False, True]),
            pytest.mark.parametrize("representation", [Interval, MidpointRadius]),
        )
    ):
        test = mark(test)
    return test


def compose_dyadic(primitive, dtype, degree, dim, fused, representation, target=None):
    """Compose a dyadic inner polynomial over [-0.5, 0.25]^dim with the generic algorithm.

    With a target, the inner constant term moves by a multiple of 1/64 so the
    widest inner range at OFFSETS is centered on it; every layout's widest range
    exceeds 1/64, so it contains the target. Returns the inner (real, lower,
    upper), the output (real, lower, upper) and the exponents; asserts the output
    keeps the representation and ordered endpoints.
    """
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    count = dim_degree_to_coeff_len_cache[dim, degree]
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    real = ((np.arange(fixed) % 5 - 2) / 16).astype(dtype)
    lower, upper = (
        np.full(count - fixed, -0.125, dtype=dtype),
        np.full(count - fixed, 0.25, dtype=dtype),
    )
    if target is not None:
        ranges = [evaluate(real, lower, upper, exponents, z) for z in product(*[OFFSETS] * dim)]
        lo, hi = max(ranges, key=lambda r: r[1] - r[0])
        real[0] += dtype(round(64 * (target - (lo + hi) / 2)) / 64)
    inner = MixedIntervalPolynomial.create(
        jnp.asarray(real[:, None]),
        ia.from_endpoints(
            jnp.asarray(lower[:, None]), jnp.asarray(upper[:, None]), like=representation
        ),
        dim=dim,
    )
    region = ia.from_endpoints(
        jnp.full(dim, -0.5, dtype=dtype), jnp.full(dim, 0.25, dtype=dtype), like=representation
    )
    # Shared-suite references name their catalog primitive and static parameters.
    reference = PRIMITIVES.get(primitive)
    params = () if reference is None else reference.params
    primitive = primitive if reference is None else reference.primitive
    actual = jax.jit(
        lambda p: compose_enclosure(
            p,
            region,
            fused=fused,
            degree=degree,
            primitive=primitive,
            algorithm="generic",
            params=params,
        )
    )(inner)
    rr = np.asarray(actual.real_coeffs)[:, 0]
    al, au = (np.asarray(x)[:, 0] for x in ia.endpoints(actual.interval_coeffs))
    assert type(actual.interval_coeffs) is representation
    assert np.all(al <= au)
    return (real, lower, upper), (rr, al, au), exponents


OFFSETS = [-0.5, 0.0, 0.125, 0.25]


@compose_layouts
def test_new_primitive_uses_common_composition(dtype, degree, dim, fused, representation):
    inner, output, exponents = compose_dyadic(
        "test_polynomial", dtype, degree, dim, fused, representation
    )
    for z in product(*[OFFSETS] * dim):
        value_l, value_u = evaluate(*inner, exponents, z)
        output_l, output_u = evaluate(*output, exponents, z)
        # For the polynomial primitive, range of endpoints (and zero for square).
        reference_l, reference_u = value_l**degree, value_u**degree
        if degree == 2:
            reference_l, reference_u = min(reference_l, reference_u), max(reference_l, reference_u)
            if value_l <= 0 <= value_u:
                reference_l = 0.0
        assert output_l <= reference_l
        assert output_u >= reference_u
    assert output[0][0] == inner[0][0] ** degree


def _exact_evaluate(real, lower, upper, exponents, offset):
    """evaluate() in mpmath, for output coefficients that are not dyadic."""
    monomials = [mp.mpf(1) for _ in exponents]
    for i, alpha in enumerate(exponents):
        for z, k in zip(offset, alpha, strict=True):
            monomials[i] *= mp.mpf(z) ** int(k)
    fixed = len(real)
    base = sum(mp.mpf(float(c)) * m for c, m in zip(real, monomials[:fixed], strict=True))
    tail = list(zip(lower, upper, monomials[fixed:], strict=True))
    low = sum((mp.mpf(float(lo if m >= 0 else hi)) * m for lo, hi, m in tail), mp.mpf(0))
    high = sum((mp.mpf(float(hi if m >= 0 else lo)) * m for lo, hi, m in tail), mp.mpf(0))
    return base + low, base + high


@compose_layouts
@pytest.mark.parametrize(
    "primitive", sorted(p for p, s in PRIMITIVES.items() if s.increasing or 0 in s.extrema)
)
def test_primitive_uses_generic_composition(primitive, dtype, degree, dim, fused, representation):
    """Every shared-suite primitive with generic composition and known turns of f
    contains its native function on the inner range.

    Inner coefficients are dyadic, so its pointwise range is exact in float64 and
    representable in dtype. Native values at the range endpoints and, for a
    non-monotone f, at its turns inside the range (extrema[0]) bound it; the inner
    polynomial of a non-monotone f is shifted onto its first turn, that of a
    positive-domain reference onto its origin. Output polynomials are evaluated
    exactly in mpmath.
    """
    spec = PRIMITIVES[primitive]
    (real, lower, upper), (rr, al, au), exponents = compose_dyadic(
        primitive,
        dtype,
        degree,
        dim,
        fused,
        representation,
        float(spec.extrema[0][0]) if not spec.increasing else spec.origin or None,
    )
    native = jax.jit(PRIMITIVES[primitive].native)
    assert rr[0] == np.asarray(native(jnp.asarray(real[0])))
    offsets = list(product(*[OFFSETS] * dim))
    inner_ranges = [evaluate(real, lower, upper, exponents, z) for z in offsets]
    reference = np.asarray(native(jnp.asarray(np.asarray(inner_ranges, dtype=dtype))))
    with mp.workdps(60):
        bounds = [_exact_evaluate(rr, al, au, exponents, z) for z in offsets]
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        output_lower, output_upper = (np.array(side, dtype=object) for side in zip(*bounds))
        for end in (0, 1):
            values = np.array([mp.mpf(float(v)) for v in reference[:, end]], dtype=object)
            check.observe(
                output_lower, output_upper, values, msg=f"{primitive} {degree}/{dim}D end {end}"
            )
        if not spec.increasing:
            # Stored turns of f inside each inner range, with that range's offset index.
            turns = [
                (i, stored)
                for i, (lo, hi) in enumerate(inner_ranges)
                for p in turning_points(spec, 0, lo, hi)
                if lo <= (stored := float(np.asarray(float(p), dtype=dtype))) <= hi
            ]
            assert turns, f"{primitive}: no inner range reaches a turn of f"
            index = [i for i, _ in turns]
            values = native(jnp.asarray(np.asarray([p for _, p in turns], dtype=dtype)))
            check.observe(
                output_lower[index],
                output_upper[index],
                np.array([mp.mpf(float(v)) for v in np.asarray(values)], dtype=object),
                msg=f"{primitive} {degree}/{dim}D turns",
            )
        check.finish()
