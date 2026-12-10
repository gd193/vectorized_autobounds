"""Reusable polynomial composition, independent of primitive scalar formulas."""

from functools import cache

import warp as wp

from jnp_bounds.utils.bilinear import bilinear_exponents_cache
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

from ..protocols import RegisterStage, as_warp_dtype
from .degree_reduction import monomial_function, reduction_layout
from .interval_arithmetic import (
    corrected_interval_arithmetic,
)
from .types import dtype_to_vec2_map


@cache
def reduced_product_function(dtype: type, dim: int, degree: int):
    """Multiply two mixed polynomials and reduce to degree in registers.

    Fixed terms below degree use native scalar arithmetic. Other product terms
    are summed by monomial using checked interval arithmetic, then reduced with
    the common factoring rule. Scalar accumulators avoid materializing the full
    degree-2d coefficient vector; box factors are shared across monomials.
    """
    _, doubled, inverse = bilinear_exponents_cache.static[dim, degree, degree]
    reduction = {
        source: (target, residual)
        for target, source, residual in reduction_layout(dim, 2 * degree, degree)
    }
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    size = dim_degree_to_coeff_len_cache[(dim, degree)]
    count = size - fixed
    # TODO: Specialize product plans for known zero coefficients in powers of P-P(0).
    pairs = [[] for _ in doubled]
    # Cache rows are right-major; keep the existing left-major summation order.
    for i in range(size):
        for j in range(size):
            pairs[inverse[j * size + i]].append((i, j))
    groups = [[] for _ in range(count)]
    residuals = tuple(dict.fromkeys(residual for _, residual in reduction.values()))
    factor_lookup = {exponent: i for i, exponent in enumerate(residuals)}
    for source, (target, residual) in reduction.items():
        groups[target].append((source, factor_lookup[residual], any(residual)))
    factors = tuple(monomial_function(dtype, exponent) for exponent in residuals)
    real = wp.types.vector(length=fixed, dtype=dtype)
    top = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    factor_type = wp.types.vector(length=2 * len(residuals), dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    add, points, point, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)

    def coefficient_function(source):
        rows = tuple(pairs[source])
        if source < fixed:

            @wp.func(module="unique")
            def fixed_coefficient(r1: real, r2: real) -> dtype:
                value = dtype(0)
                for row in range(wp.static(len(rows))):
                    i, j = wp.static(rows[row][0]), wp.static(rows[row][1])
                    value = value + r1[i] * r2[j]
                return value

            return fixed_coefficient

        @wp.func(module="unique")
        def interval_coefficient(r1: real, a1: top, r2: real, a2: top) -> interval:
            value = interval(dtype(0), dtype(0))
            for row in range(wp.static(len(rows))):
                i, j = wp.static(rows[row][0]), wp.static(rows[row][1])
                term = interval(dtype(0), dtype(0))
                if wp.static(i < fixed and j < fixed):
                    term = points(r1[i], r2[j])
                elif wp.static(i < fixed):
                    index = wp.static(j - fixed)
                    term = point(interval(a2[2 * index], a2[2 * index + 1]), r1[i])
                elif wp.static(j < fixed):
                    index = wp.static(i - fixed)
                    term = point(interval(a1[2 * index], a1[2 * index + 1]), r2[j])
                else:
                    left, right = wp.static(i - fixed), wp.static(j - fixed)
                    term = mul(
                        interval(a1[2 * left], a1[2 * left + 1]),
                        interval(a2[2 * right], a2[2 * right + 1]),
                    )
                value = add(value, term)
            return value

        return interval_coefficient

    coefficients = tuple(coefficient_function(i) for i in range(len(doubled)))

    def top_function(target):
        rows = tuple(groups[target])

        @wp.func(module="unique")
        def top_coefficient(r1: real, a1: top, r2: real, a2: top, bounds: factor_type) -> interval:
            value = interval(dtype(0), dtype(0))
            for row in range(wp.static(len(rows))):
                source, factor = wp.static(rows[row][0]), wp.static(rows[row][1])
                term = wp.static(coefficients[source])(r1, a1, r2, a2)
                if wp.static(rows[row][2]):
                    term = mul(term, interval(bounds[2 * factor], bounds[2 * factor + 1]))
                value = add(value, term)
            return value

        return top_coefficient

    tops = tuple(top_function(i) for i in range(count))

    # TODO: Reduce code size/liveness so 3D cubic products avoid device calls and local memory.
    @wp.func(module="unique")
    def product(r1: real, a1: top, r2: real, a2: top, lo: region, hi: region):
        r, a, bounds = real(), top(), factor_type()
        # Each box factor is computed once, independently of cross-term count.
        for i in range(wp.static(len(residuals))):
            value = wp.static(factors[i])(lo, hi)
            bounds[2 * i] = value[0]
            bounds[2 * i + 1] = value[1]
        for i in range(wp.static(fixed)):
            r[i] = wp.static(coefficients[i])(r1, r2)
        for i in range(wp.static(count)):
            value = wp.static(tops[i])(r1, a1, r2, a2, bounds)
            a[2 * i] = value[0]
            a[2 * i + 1] = value[1]
        return r, a

    return product


def product_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    """Elementwise enclosure product reduced to degree, as an array stage."""
    return _product_stage(as_warp_dtype(dtype), int(dim), int(degree))


@cache
def _product_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    layout = (fixed, dim_degree_to_coeff_len_cache[(dim, degree)] - fixed)
    return RegisterStage(reduced_product_function(dtype, dim, degree), (layout, layout), layout)
