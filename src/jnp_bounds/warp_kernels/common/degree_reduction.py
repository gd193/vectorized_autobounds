"""Register-local degree reduction using the current JAX monomial factoring rule."""

from functools import cache

import warp as wp

from jnp_bounds.utils.degree_reduction import degree_reduction_cache
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)

from ..protocols import RegisterStage, as_warp_dtype
from .interval_arithmetic import corrected_interval_arithmetic, integer_power_function
from .types import dtype_to_vec2_map


@cache
def reduction_layout(dim: int, source_degree: int, target_degree: int):
    """(target top index, source coefficient index, residual exponent) rows."""
    if not 1 <= target_degree <= source_degree or dim < 1:
        raise ValueError("Require dimension >=1 and source_degree >= target_degree >=1")
    fixed = dim_degree_to_coeff_len_cache[(dim, target_degree - 1)]
    _, groups = degree_reduction_cache.static[dim, source_degree, target_degree]
    return tuple(
        (int(target) - fixed, int(index), tuple(int(p) for p in exponent))
        for target, indices, exponents in groups
        for index, exponent in zip(indices, exponents, strict=True)
    )


@cache
def monomial_function(dtype: type, exponents: tuple[int, ...]):
    """Box range of a monomial, with independent checked axis power hulls."""
    interval = dtype_to_vec2_map[dtype]
    region = wp.types.vector(length=len(exponents), dtype=dtype)
    mul = corrected_interval_arithmetic(dtype)[3]
    active = tuple(i for i, power in enumerate(exponents) if power)

    def prefix(count):
        if count == 0:

            @wp.func(module="unique")
            def constant(lo: region, hi: region) -> interval:
                return interval(dtype(1), dtype(1))

            return constant
        previous = prefix(count - 1)
        axis = active[count - 1]
        power = integer_power_function(dtype, exponents[axis])

        @wp.func(module="unique")
        def monomial(lo: region, hi: region) -> interval:
            return mul(previous(lo, hi), power(interval(lo[wp.static(axis)], hi[wp.static(axis)])))

        return monomial

    return prefix(len(active))


def degree_reduction_function(
    dtype: type,
    dim: int,
    source_degree: int,
    target_degree: int,
    source_num_fixed: int | None = None,
):
    """Build reduce(real, top, offset_lower, offset_upper) -> (real, top).

    Real coefficients below target_degree are copied. Each discarded monomial
    z**alpha is assigned the first degree-target beta <= alpha in JAX's layout;
    its coefficient multiplies the interval range of z**(alpha-beta). This is a
    pointwise polynomial enclosure in real arithmetic. Native interval operations
    cover their elementary rounding; fixed-prefix arithmetic is unchanged.
    Top endpoints are interleaved. No arrays, launches or FFI are involved.
    For range/degree-zero reduction use polynomial_range_function instead.
    """
    dim, source_degree = int(dim), int(source_degree)
    if source_num_fixed is None:
        source_num_fixed = dim_degree_to_coeff_len_cache[dim, source_degree - 1]
    return _degree_reduction_function(
        as_warp_dtype(dtype), dim, source_degree, int(target_degree), int(source_num_fixed)
    )


@cache
def _degree_reduction_function(
    dtype: type, dim: int, source_degree: int, target_degree: int, source_num_fixed: int,
):
    rows = reduction_layout(dim, source_degree, target_degree)
    source_count = dim_degree_to_coeff_len_cache[(dim, source_degree)]
    fixed = dim_degree_to_coeff_len_cache[(dim, target_degree - 1)]
    count = dim_degree_to_coeff_len_cache[(dim, target_degree)] - fixed
    if not fixed <= source_num_fixed < source_count:
        raise ValueError(
            "Source layout must keep every retained coefficient fixed and have a top block"
        )
    real_in = wp.types.vector(length=source_num_fixed, dtype=dtype)
    top_in = wp.types.vector(length=2 * (source_count - source_num_fixed), dtype=dtype)
    real_out = wp.types.vector(length=fixed, dtype=dtype)
    top_out = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)
    monomials = tuple(monomial_function(dtype, exponent) for _, _, exponent in rows)

    @wp.func(module="unique")
    def reduce(r: real_in, a: top_in, lo: region, hi: region):
        real, result = real_out(), top_out()
        for i in range(wp.static(fixed)):
            real[i] = r[i]
        for i in range(wp.static(len(rows))):
            target, source = wp.static(rows[i][0]), wp.static(rows[i][1])
            coefficient = interval(dtype(0), dtype(0))
            if wp.static(source < source_num_fixed):
                coefficient = interval(r[wp.static(source)], r[wp.static(source)])
            else:
                j = wp.static(source - source_num_fixed)
                coefficient = interval(a[2 * j], a[2 * j + 1])
            factor = wp.static(monomials[i])(lo, hi)
            value = add(
                interval(result[2 * target], result[2 * target + 1]), mul(coefficient, factor)
            )
            result[2 * target] = value[0]
            result[2 * target + 1] = value[1]
        return real, result

    return reduce


def polynomial_range_function(dtype: type, dim: int, degree: int):
    """Degree-zero box enclosure for a fixed prefix and top interval block."""
    return _polynomial_range_function(as_warp_dtype(dtype), int(dim), int(degree))


@cache
def _polynomial_range_function(dtype: type, dim: int, degree: int):
    if dim < 1 or degree < 1:
        raise ValueError("Require dimension and polynomial degree >=1")
    exponents = dim_degree_to_exponents_cache.static[dim, degree][0]
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    count = len(exponents)
    real = wp.types.vector(length=fixed, dtype=dtype)
    top = wp.types.vector(length=2 * (count - fixed), dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)
    monomials = tuple(monomial_function(dtype, tuple(e)) for e in exponents)

    @wp.func(module="unique")
    def evaluate(r: real, a: top, lo: region, hi: region) -> interval:
        value = interval(dtype(0), dtype(0))
        for i in range(wp.static(count)):
            coefficient = interval(dtype(0), dtype(0))
            if wp.static(i < fixed):
                coefficient = interval(r[i], r[i])
            else:
                j = wp.static(i - fixed)
                coefficient = interval(a[2 * j], a[2 * j + 1])
            value = add(value, mul(coefficient, wp.static(monomials[i])(lo, hi)))
        return value

    return evaluate


def range_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    """Box range of a degree-`degree` polynomial, as an array stage."""
    return _range_stage(as_warp_dtype(dtype), int(dim), int(degree))


@cache
def _range_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    layout = (fixed, dim_degree_to_coeff_len_cache[(dim, degree)] - fixed)
    return RegisterStage(polynomial_range_function(dtype, dim, degree), (layout,), None)
