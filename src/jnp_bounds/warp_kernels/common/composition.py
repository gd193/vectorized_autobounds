"""Reusable polynomial composition, independent of primitive scalar formulas."""

from functools import cache

import warp as wp

from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)

from ..protocols import (
    NATIVE_DTYPES,
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    RegisterStage,
    TransferStages,
)
from .degree_reduction import monomial_function, polynomial_range_function, reduction_layout
from .interval_arithmetic import corrected_interval_arithmetic
from .types import dtype_to_vec2_map, enclosure_coefficient_functions, get_enclosure_types


@cache
def reduced_product_function(dtype: type, dim: int, degree: int):
    """Multiply two mixed polynomials and reduce to degree in registers.

    Fixed terms below degree use native scalar arithmetic. Other product terms
    are summed by monomial using checked interval arithmetic, then reduced with
    the common factoring rule. Scalar accumulators avoid materializing the full
    degree-2d coefficient vector; box factors are shared across monomials.
    """
    exponents = tuple(tuple(e) for e in dim_degree_to_exponents_cache.static[dim, degree][0])
    doubled = tuple(tuple(e) for e in dim_degree_to_exponents_cache.static[dim, 2 * degree][0])
    lookup = {e: i for i, e in enumerate(doubled)}
    reduction = {
        source: (target, residual)
        for target, source, residual in reduction_layout(dim, 2 * degree, degree)
    }
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    count = len(exponents) - fixed
    # TODO: Specialize product plans for known zero coefficients in powers of P-P(0).
    pairs = [[] for _ in doubled]
    for i, left in enumerate(exponents):
        for j, right in enumerate(exponents):
            pairs[lookup[tuple(a + b for a, b in zip(left, right, strict=True))]].append((i, j))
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


@cache
def product_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    """Elementwise enclosure product reduced to degree, as an array stage."""
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    layout = (fixed, dim_degree_to_coeff_len_cache[(dim, degree)] - fixed)
    return RegisterStage(reduced_product_function(dtype, dim, degree), (layout, layout), layout)


@cache
def generic_composition_functions(dtype: type, dim: int, degree: int, enclose: wp.Function):
    """Compose an elemental enclosure with a mixed polynomial in registers.

    Powers of P-P(0) are multiplied and reduced after each step. Reduction
    preserves pointwise enclosure in real arithmetic, but repeated truncation
    can widen compared with the JAX compose-then-reduce algorithm. Fixed lower
    coefficients use native arithmetic, with the same floating-point limitation
    as the specialized paths. The common path has checked stages only.
    """
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    count = dim_degree_to_coeff_len_cache[(dim, degree)] - fixed
    real = wp.types.vector(length=fixed, dtype=dtype)
    top = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    outer_type = get_enclosure_types(dtype)[degree - 1]
    to_coefficients = enclosure_coefficient_functions(dtype, degree)[0]
    range_function = polynomial_range_function(dtype, dim, degree)
    product = reduced_product_function(dtype, dim, degree) if degree > 1 else None
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)

    @wp.struct
    class Context:
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region) -> Context:
        domain = range_function(r, a, lo, hi)
        if wp.isnan(domain[0]) or wp.isnan(domain[1]):
            domain = interval(dtype(wp.nan), dtype(wp.nan))
        else:
            domain = interval(wp.min(domain[0], r[0]), wp.max(domain[1], r[0]))
        return Context(domain, domain[0] + domain[1])

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, outer: outer_type, ctx: Context):
        outer_r, outer_a = to_coefficients(outer)
        delta = r
        delta[0] = dtype(0)
        power_r, power_a = delta, a
        result_r, result_a = real(), top()
        result_r[0] = outer_r[0]
        for k in range(wp.static(degree)):
            if wp.static(k < degree - 1):
                factor = interval(outer_r[k + 1], outer_r[k + 1])
                for i in range(wp.static(fixed)):
                    if i > 0:
                        result_r[i] = result_r[i] + outer_r[k + 1] * power_r[i]
            else:
                factor = outer_a
            for i in range(wp.static(count)):
                value = add(
                    interval(result_a[2 * i], result_a[2 * i + 1]),
                    mul(factor, interval(power_a[2 * i], power_a[2 * i + 1])),
                )
                result_a[2 * i] = value[0]
                result_a[2 * i + 1] = value[1]
            if wp.static(k < degree - 1):
                power_r, power_a = product(power_r, power_a, delta, a, lo, hi)
        probe = ctx.probe
        for i in range(wp.static(2 * count)):
            probe = probe + result_a[i]
        return result_r, result_a, probe

    # TODO: Track 3D cubic f32/f64 registers, local bytes and device calls in GPU regressions.
    return CompositionFunctions(enclose, TransferStages(prepare, compose))


def generic_composition_algorithm(*, degrees=(1, 2, 3), dimensions=(1, 2, 3), dtypes=NATIVE_DTYPES):
    """Attach reusable composition to any compatible scalar enclosure provider."""
    return CompositionAlgorithm(
        "generic",
        generic_composition_functions,
        tuple(
            CompositionCapability(degree, tuple(dimensions), tuple(dtypes)) for degree in degrees
        ),
    )
