"""Reusable polynomial composition, independent of primitive scalar formulas."""

from functools import cache, partial

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.utils.bilinear import bilinear_exponents_cache
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

from ..protocols import (
    NATIVE_DTYPES,
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    RegisterStage,
    TransferStages,
)
from .degree_reduction import monomial_function, polynomial_range_function, reduction_layout
from .interval_arithmetic import (
    corrected_interval_arithmetic,
    normal_interval_arithmetic,
    normal_product_function,
    value_range_intersection,
)
from .primitive import WarpPrimitive
from .types import dtype_to_vec2_map, enclosure_type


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


@cache
def product_stage(dtype: type, dim: int, degree: int) -> RegisterStage:
    """Elementwise enclosure product reduced to degree, as an array stage."""
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    layout = (fixed, dim_degree_to_coeff_len_cache[(dim, degree)] - fixed)
    return RegisterStage(reduced_product_function(dtype, dim, degree), (layout, layout), layout)


@cache
def composition_domain(dtype, dim, degree):
    """Register-local context and stages for the admitted polynomial range."""
    fixed = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    count = dim_degree_to_coeff_len_cache[(dim, degree)] - fixed
    real = wp.types.vector(length=fixed, dtype=dtype)
    top = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    range_function = polynomial_range_function(dtype, dim, degree)
    intersect = value_range_intersection(dtype)

    @wp.struct
    class Context:
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region) -> Context:
        full = range_function(r, a, lo, hi)
        if wp.isnan(full[0]) or wp.isnan(full[1]):
            domain = interval(dtype(wp.nan), dtype(wp.nan))
        else:
            domain = interval(wp.min(full[0], r[0]), wp.max(full[1], r[0]))
        return Context(full, domain, domain[0] + domain[1])

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        domain = intersect(ctx.domain, actual)
        ctx.domain = domain
        ctx.probe = domain[0] + domain[1]
        return ctx

    return Context, prepare, restrict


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
    outer_type = enclosure_type(dtype, degree)
    Context, prepare, restrict = composition_domain(dtype, dim, degree)
    product = reduced_product_function(dtype, dim, degree) if degree > 1 else None
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, outer: outer_type, ctx: Context):
        outer_r, outer_a = outer.fixed, outer.top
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
    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


def generic_composition_algorithm(*, degrees=(1, 2, 3), dimensions=(1, 2, 3), dtypes=NATIVE_DTYPES):
    """Attach reusable composition to any compatible scalar enclosure provider."""
    return CompositionAlgorithm(
        "generic",
        generic_composition_functions,
        tuple(
            CompositionCapability(degree, tuple(dimensions), tuple(dtypes)) for degree in degrees
        ),
    )


def _quadratic_layout_types(dtype: type, dim: int, degree: int):
    if degree != 2 or dim not in (1, 2, 3):
        raise ValueError("Quadratic transfer supports degree 2 in dimensions 1, 2, 3")
    axes, pairs = quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    n = len(pairs)
    real_t = wp.types.vector(length=dim + 1, dtype=dtype)
    top_t = wp.types.vector(length=2 * n, dtype=dtype)
    region_t = wp.types.vector(length=dim, dtype=dtype)
    return indices, pairs, real_t, top_t, region_t


@cache
def quadratic_transfer_functions(
    dtype: type,
    dim: int,
    degree: int,
    enclose: wp.Function,
    slope_range: wp.Function,
    secant_range: wp.Function | None = None,
) -> CompositionFunctions:
    """Degree-2 transfer for u = c + l + q, in thread-local registers.

    B_ij = gamma_ij*Q*g_i*g_j + D*A_ij. Q encloses the outer quadratic
    ratio on hull({c}, range(c+l)); D bounds the secant between the linear
    and full paths, initially using f' on their interval hull. Thus inherited
    quadratic coefficients enter once, linearly, without forming their squares.
    ``slope_range(lo, hi)`` supplies the primitive's checked derivative range.
    Optional ``secant_range(linear, full)`` bounds the same divided difference;
    intersecting the bounds preserves their shared scalar interpretation.
    """
    indices, pairs, real_t, top_t, region_t = _quadratic_layout_types(dtype, dim, degree)
    n = len(pairs)
    interval = dtype_to_vec2_map[dtype]
    intersect = value_range_intersection(dtype)
    add, _, point, mul, square, mul_nonneg, _, _ = corrected_interval_arithmetic(dtype)
    outer_t = enclosure_type(dtype, 2)

    @wp.struct
    class Context:
        linear: interval
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        linear = interval(dtype(0), dtype(0))
        quadratic = interval(dtype(0), dtype(0))
        for i in range(wp.static(dim)):
            linear = add(linear, point(interval(lo[i], hi[i]), r[wp.static(indices[i])]))
        linear = add(interval(r[0], r[0]), linear)
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            ak = interval(a[2 * k], a[2 * k + 1])
            if wp.static(i == j):
                # square() returns 0 <= lower <= upper.
                quadratic = add(quadratic, mul_nonneg(ak, square(interval(lo[i], hi[i]))))
            else:
                quadratic = add(
                    quadratic, mul(ak, mul(interval(lo[i], hi[i]), interval(lo[j], hi[j])))
                )
        full = add(linear, quadratic)
        probe = linear[0] + linear[1] + full[0] + full[1]
        domain = interval(wp.min(r[0], linear[0]), wp.max(r[0], linear[1]))
        return Context(linear, full, domain, probe)

    @wp.func(module="unique")
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result = real_t()
        result[0] = outer.fixed[0]
        for i in range(wp.static(dim)):
            result[i + 1] = outer.fixed[1] * r[i + 1]
        span_lo = wp.min(ctx.linear[0], ctx.full[0])
        span_hi = wp.max(ctx.linear[1], ctx.full[1])
        d = slope_range(span_lo, span_hi)
        if wp.static(secant_range is not None):
            cap = secant_range(ctx.linear, ctx.full)
            lower = wp.max(d[0], cap[0])
            upper = wp.min(d[1], cap[1])
            if (
                wp.isnan(d[0])
                or wp.isnan(d[1])
                or wp.isnan(cap[0])
                or wp.isnan(cap[1])
                or lower > upper
            ):
                d = interval(dtype(wp.nan), dtype(wp.nan))
            else:
                d = interval(lower, upper)
        top = top_t()
        # NaN reaches this sum before any min/max could drop it.
        probe = ctx.probe
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            value = mul(d, interval(a[2 * k], a[2 * k + 1]))
            curve = point(point(outer.top, r[wp.static(indices[i])]), r[wp.static(indices[j])])
            if wp.static(i != j):
                curve = point(curve, dtype(2))
            value = add(curve, value)
            probe += value[0] + value[1]
            top[2 * k] = value[0]
            top[2 * k + 1] = value[1]
        return result, top, probe

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        ctx.full = intersect(ctx.full, actual)
        ctx.probe = ctx.linear[0] + ctx.linear[1] + ctx.full[0] + ctx.full[1]
        return ctx

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


@cache
def monotone_quadratic_transfer_functions(
    dtype: type,
    dim: int,
    degree: int,
    enclose: wp.Function,
    *,
    primitive: WarpPrimitive,
    positive_domain: bool = False,
) -> CompositionFunctions:
    """Degree-2 transfer with scalar secants and finite-normal arithmetic."""
    indices, pairs, real_t, top_t, region_t = _quadratic_layout_types(dtype, dim, degree)
    n = len(pairs)
    interval = dtype_to_vec2_map[dtype]
    intersect = value_range_intersection(dtype)
    native = primitive.functions(dtype, 2)["native"]
    ratio, top1 = primitive.ratio(dtype, 1), primitive.functions(dtype, 1)["top"]
    normal, add, _, point, mul, _, _, _ = normal_interval_arithmetic(dtype)
    normal_product = normal_product_function(dtype)
    range_fn = polynomial_range_function(dtype, dim, degree)
    outer_t = enclosure_type(dtype, 2)

    @wp.struct
    class Context:
        linear: interval
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        linear = interval(dtype(0), dtype(0))
        for i in range(wp.static(dim)):
            linear = add(linear, point(interval(lo[i], hi[i]), r[wp.static(indices[i])]))
        linear = add(interval(r[0], r[0]), linear)
        full = range_fn(r, a, lo, hi)
        valid = True
        for k in range(wp.static(dim)):
            valid = (
                valid and normal(interval(lo[k], hi[k])) and lo[k] <= dtype(0) and hi[k] >= dtype(0)
            )
        for k in range(wp.static(dim + 1)):
            valid = valid and normal(interval(r[k], r[k]))
        for k in range(wp.static(n)):
            valid = valid and normal(interval(a[2 * k], a[2 * k + 1])) and a[2 * k] <= a[2 * k + 1]
        probe = dtype(0)
        if not valid:
            probe = dtype(wp.nan)
        domain = interval(wp.min(r[0], linear[0]), wp.max(r[0], linear[1]))
        return Context(linear, full, domain, probe)

    @wp.func(module="unique")
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result = real_t()
        native_value, native_slope, _ = native(r[0])
        result[0] = native_value
        zero_gradient = True
        valid = wp.isfinite(ctx.probe) and normal(ctx.full) and ctx.full[0] <= ctx.full[1]
        valid = valid and normal(interval(native_value, native_value))
        valid = valid and normal(interval(native_slope, native_slope)) and native_slope > dtype(0)
        if wp.static(positive_domain):
            valid = valid and ctx.full[0] > dtype(0) and ctx.linear[0] > dtype(0)
        for k in range(wp.static(dim)):
            result[k + 1] = native_slope * r[k + 1]
            valid = valid and normal_product(native_slope, r[k + 1])
            zero_gradient = zero_gradient and r[k + 1] == dtype(0)
        d = interval(dtype(0), dtype(0))
        if zero_gradient:
            d = top1(r[0], ctx.full[0], ctx.full[1])
        else:
            left = ratio(ctx.linear[0], ctx.full[0])
            right = ratio(ctx.linear[1], ctx.full[1])
            if wp.static(positive_domain):
                d = interval(right[0], left[1])
            else:
                d = interval(left[0], right[1])
        top = top_t()
        # NaN reaches this sum before any min/max could drop it.
        probe = ctx.probe
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            value = mul(d, interval(a[2 * k], a[2 * k + 1]))
            if not zero_gradient:
                curve = point(point(outer.top, r[wp.static(indices[i])]), r[wp.static(indices[j])])
                if wp.static(i != j):
                    curve = point(curve, dtype(2))
                value = add(curve, value)
            if not valid:
                value = interval(dtype(wp.nan), dtype(wp.nan))
            probe += value[0] + value[1]
            top[2 * k] = value[0]
            top[2 * k + 1] = value[1]
        return result, top, probe

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        ctx.full = intersect(ctx.full, actual)
        return ctx

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


@cache
def bounded_gate_secant_range_function(dtype: type, derivative_upper: float) -> wp.Function:
    """Secant cap for f(x)=x*h(x), 0<=h<=1 and 0<=h'<=K.

    For full path u and linear path v, D(u,v)=h(u)+v*sec_h(u,v).
    Thus D lies in [0,1]+linear*[0,K], including coincident arguments.
    """
    interval = dtype_to_vec2_map[dtype]
    add, _, _, _, _, mul_nonneg, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def secant_range(linear: interval, full: interval) -> interval:
        return add(
            interval(dtype(0), dtype(1)),
            mul_nonneg(linear, interval(dtype(0), dtype(wp.static(derivative_upper)))),
        )

    return secant_range


def quadratic_transfer_algorithms(slope_factory, *, secant_factory=None):
    """Register the shared transfer aliases and their generic fallback once."""

    def factory(dtype, dim, degree, enclose):
        return quadratic_transfer_functions(
            dtype,
            dim,
            degree,
            enclose,
            slope_factory(dtype),
            None if secant_factory is None else secant_factory(dtype),
        )

    return (
        *(
            CompositionAlgorithm(algorithm, factory, (CompositionCapability(2, (1, 2, 3)),))
            for algorithm in ("softplus_cheap", "specialized")
        ),
        generic_composition_algorithm(),
    )


def monotone_quadratic_algorithms(primitive, *, positive_domain=False):
    return (
        generic_composition_algorithm(),
        CompositionAlgorithm(
            "specialized",
            partial(
                monotone_quadratic_transfer_functions,
                primitive=primitive,
                positive_domain=positive_domain,
            ),
            (CompositionCapability(2, (1, 2, 3)),),
        ),
    )
