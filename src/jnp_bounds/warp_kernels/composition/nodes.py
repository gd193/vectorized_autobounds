"""Register-local composition nodes. Factories bind types before kernel tracing."""

from dataclasses import dataclass
from functools import cache
from typing import Any

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.primitives.composition import (
    range_rule,
    supports_warp_register_degree,
    working_coefficient_layout,
)
from jnp_bounds.warp_kernels.common.composition import reduced_product_function
from jnp_bounds.warp_kernels.common.degree_reduction import polynomial_range_function
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    interval_power_functions,
    normal_interval_arithmetic,
    value_range_intersection,
)
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.scalar_math import inverse_extent_scale
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.composition.ranges import quadratic_range
from jnp_bounds.warp_kernels.protocols import as_warp_dtype


@dataclass(frozen=True)
class Layout:
    real: type
    top: type
    region: type
    interval: type
    enclosure: type
    box: type
    weights: type
    prepared: type
    gradient_rows: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    count: int


@cache
def layout(dtype, dim, degree):
    """Working register types shared by composition functions and I/O."""
    if not supports_warp_register_degree(degree):
        raise ValueError("Warp composition supports degrees one through three")
    nr, count = working_coefficient_layout(dim, degree)
    real = wp.types.vector(length=nr, dtype=dtype)
    top = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    weights_t = wp.types.vector(length=count, dtype=dtype)
    axes, pairs = quadratic_layout(dim)

    @wp.struct
    class Enclosure:
        fixed: real
        remainder: top

    @wp.struct
    class Box:
        lower: region
        upper: region

    @wp.struct
    class Prepared:
        r: real
        a: top
        lo: region
        hi: region
        offset: interval
        V: interval
        U: interval
        restriction: interval

    return Layout(
        real,
        top,
        region,
        interval,
        Enclosure,
        Box,
        weights_t,
        Prepared,
        tuple(1 + axes.index(i) for i in range(dim)),
        pairs,
        count,
    )


@cache
def hull(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def include_center(c: dtype, u: interval) -> interval:
        if wp.isnan(u[0]) or wp.isnan(u[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(wp.min(c, u[0]), wp.max(c, u[1]))

    return include_center


@cache
def _range_evaluation(dtype, dim, degree):
    """Bind the natural range rule and its shared linear-offset calculation."""
    types = layout(dtype, dim, degree)
    real, top, region, interval = types.real, types.top, types.region, types.interval
    rows, pairs, count = types.gradient_rows, types.pairs, types.count
    add, _, point, mul, square, mul_nonneg, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def linear_offset(r: real, lo: region, hi: region) -> interval:
        offset = interval()
        if wp.static(degree > 1):
            for i in range(wp.static(dim)):
                offset = add(offset, point(interval(lo[i], hi[i]), r[wp.static(rows[i])]))
        return offset

    rule = range_rule(dim, degree)
    if rule == "quadratic_extrema":
        family = quadratic_range(dtype)

        @wp.func
        def evaluate(r: real, a: top, lo: region, hi: region) -> interval:
            return family(r[0], r[1], interval(a[0], a[1]), interval(lo[0], hi[0]))

    elif rule == "quadratic_box":

        @wp.func
        def evaluate(r: real, a: top, lo: region, hi: region) -> interval:
            quadratic = interval()
            for k in range(wp.static(count)):
                i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
                coefficient = interval(a[2 * k], a[2 * k + 1])
                if wp.static(i == j):
                    term = mul_nonneg(coefficient, square(interval(lo[i], hi[i])))
                else:
                    term = mul(coefficient, mul(interval(lo[i], hi[i]), interval(lo[j], hi[j])))
                quadratic = add(quadratic, term)
            v = add(interval(r[0], r[0]), linear_offset(r, lo, hi))
            return add(v, quadratic)

    elif rule == "scalar_cubic":
        (cube,) = interval_power_functions(dtype)

        @wp.func
        def evaluate(r: real, a: top, lo: region, hi: region) -> interval:
            z = interval(lo[0], hi[0])
            offset = linear_offset(r, lo, hi)
            return add(
                interval(r[0], r[0]),
                add(offset, add(point(square(z), r[2]), mul(interval(a[0], a[1]), cube(z)))),
            )

    else:
        polynomial_range = polynomial_range_function(dtype, dim, degree)

        @wp.func
        def evaluate(r: real, a: top, lo: region, hi: region) -> interval:
            return polynomial_range(r, a, lo, hi)

    return linear_offset, evaluate


def enclosure_range(dtype, dim, degree):
    """Evaluate the natural range directly from enclosure coefficients and box."""
    return _range_evaluation(as_warp_dtype(dtype), int(dim), int(degree))[1]


def parts(dtype, dim, degree):
    return _parts(as_warp_dtype(dtype), int(dim), int(degree))


@cache
def _parts(dtype, dim, degree):
    """Compute the working ranges and apply the supplied range once."""
    types = layout(dtype, dim, degree)
    real, top, region, interval = types.real, types.top, types.region, types.interval
    prepared = types.prepared
    linear_offset, evaluate = _range_evaluation(dtype, dim, degree)
    add, *_ = corrected_interval_arithmetic(dtype)
    intersect = value_range_intersection(dtype)

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region, admitted: interval) -> prepared:
        offset = linear_offset(r, lo, hi)
        v = add(interval(r[0], r[0]), offset)
        u = evaluate(r, a, lo, hi)
        natural_range = u
        # Only endpoints tightened by the caller introduce clipping levels.
        restriction = interval(dtype(-wp.inf), dtype(wp.inf))
        if admitted[0] != dtype(-wp.inf) or admitted[1] != dtype(wp.inf):
            u = intersect(u, admitted)
            restriction = interval(
                wp.where(u[0] <= natural_range[0], dtype(-wp.inf), u[0]),
                wp.where(u[1] >= natural_range[1], dtype(wp.inf), u[1]),
            )
        return prepared(r, a, lo, hi, offset, v, u, restriction)

    return prepare


def _require_score_layout(dim, degree):
    if degree != 2 and (dim, degree) != (1, 3):
        raise ValueError("Scored selection requires a quadratic or scalar cubic")


@cache
def extents(dtype, dim, degree):
    """Compute monomial extents once, when they first enter selection."""
    _require_score_layout(dim, degree)
    types = layout(dtype, dim, degree)
    region, weights_t = types.region, types.weights
    pairs, count = types.pairs, types.count
    scaling = inverse_extent_scale(dtype)

    @wp.func(module="unique")
    def evaluate(lo: region, hi: region) -> weights_t:
        extent = region()
        scale = dtype(0)
        for i in range(wp.static(dim)):
            extent[i] = wp.max(wp.abs(lo[i]), wp.abs(hi[i]))
            scale = wp.max(scale, extent[i])
        if scale == dtype(0):
            scale = dtype(1)
        factor = scaling(scale)
        for i in range(wp.static(dim)):
            if factor != dtype(0):
                extent[i] = extent[i] * factor
            else:
                extent[i] = extent[i] / scale
        weights = weights_t()
        for k in range(wp.static(count)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            weights[k] = extent[i] * extent[j]
            if wp.static(degree == 3):
                weights[k] = weights[k] * extent[0]
        return weights

    return evaluate


@cache
def select_scored(dtype, dim, degree):
    """Choose a whole box, checking endpoint finiteness only for unusual scores."""
    _require_score_layout(dim, degree)
    types = layout(dtype, dim, degree)
    top, count = types.top, types.count

    @wp.func(module="unique")
    def finite(box: top) -> bool:
        result = True
        for i in range(wp.static(2 * count)):
            result = result and wp.isfinite(box[i])
        return result

    @wp.func(module="unique")
    def choose(base: top, candidate: top, base_score: dtype, candidate_score: dtype) -> top:
        if wp.isfinite(base_score) and wp.isfinite(candidate_score):
            # Nonnegative extents cannot turn a non-finite interval width
            # into a finite contribution, even when the extent is zero.
            if candidate_score < base_score:
                return candidate
            return base
        if finite(candidate) and (not finite(base) or candidate_score < base_score):
            return candidate
        return base

    return choose


@cache
def select(dtype, dim, degree):
    """Accept a finite whole box of strictly smaller extent-weighted width."""
    _require_score_layout(dim, degree)
    types = layout(dtype, dim, degree)
    top, weights, count = types.top, types.weights, types.count
    choose = select_scored(dtype, dim, degree)
    mul, add, _, _ = native_jax(dtype)

    @wp.func(module="unique")
    def select_box(base: top, candidate: top, region: weights) -> top:
        base_score = dtype(0)
        candidate_score = dtype(0)
        for k in range(wp.static(count)):
            base_score = add(base_score, mul(base[2 * k + 1] - base[2 * k], region[k]))
            candidate_score = add(
                candidate_score, mul(candidate[2 * k + 1] - candidate[2 * k], region[k])
            )
        return choose(base, candidate, base_score, candidate_score)

    return select_box


@cache
def fixed(dtype, dim, degree):
    """Assemble lower-degree coefficients from the native scalar Taylor terms."""
    types = layout(dtype, dim, degree)
    real = types.real
    rows, pairs = types.gradient_rows, types.pairs
    mul, add, _, _ = native_jax(dtype)

    @wp.func(module="unique")
    def assemble(r: real, f: dtype, s: dtype, k: dtype) -> real:
        result = real()
        result[0] = f
        if wp.static(degree > 1):
            for i in range(wp.static(dim)):
                row = wp.static(rows[i])
                result[row] = s * r[row]
        if wp.static(degree > 2):
            for i in range(wp.static(len(pairs))):
                left, right = wp.static(pairs[i][0]), wp.static(pairs[i][1])
                g0, g1 = r[wp.static(rows[left])], r[wp.static(rows[right])]
                curvature = mul(mul(k, g0), g1)
                if wp.static(left != right):
                    curvature = mul(curvature, dtype(2))
                row = wp.static(dim + 1) + i
                result[row] = add(mul(s, r[row]), curvature)
        return result

    return assemble


@cache
def generic(dtype, dim, degree):
    """Compose by repeatedly reducing powers of the centered input."""
    types = layout(dtype, dim, degree)
    real, top, interval, prepared = types.real, types.top, types.interval, types.prepared
    count = types.count
    product = reduced_product_function(dtype, dim, degree) if degree > 1 else None
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def transfer(p: prepared, scalar_top: interval, slope: dtype, curvature: dtype) -> top:
        delta = real(p.r)
        delta[0] = dtype(0)
        power_r, power_a = delta, top(p.a)
        result = top()
        for k in range(wp.static(degree)):
            factor = scalar_top
            if wp.static(k < degree - 1):
                coefficient = slope
                if wp.static(k == 1):
                    coefficient = curvature
                factor = interval(coefficient, coefficient)
            for i in range(wp.static(count)):
                value = add(
                    interval(result[2 * i], result[2 * i + 1]),
                    mul(factor, interval(power_a[2 * i], power_a[2 * i + 1])),
                )
                result[2 * i] = value[0]
                result[2 * i + 1] = value[1]
            if wp.static(k < degree - 1):
                power_r, power_a = product(power_r, power_a, delta, p.a, p.lo, p.hi)
        return result

    return transfer


@wp.func
def unchanged_curve(curve: Any):
    return curve


@wp.func
def unchanged_top(p: Any, slope: Any, output: Any, top: Any):
    return top


@dataclass(frozen=True)
class PathHooks:
    slope: wp.Function
    point_product: wp.Function
    product: wp.Function
    add: wp.Function
    curvature: wp.Function = unchanged_curve
    finish: wp.Function = unchanged_top


def _path_coefficients(dtype, dim, hooks, observe):
    """Visit each packed coefficient while its products are still in registers."""
    types = layout(dtype, dim, 2)
    prepared, interval, top = types.prepared, types.interval, types.top
    pairs, rows, count = types.pairs, types.gradient_rows, types.count
    point, product, add = hooks.point_product, hooks.product, hooks.add
    curvature = hooks.curvature

    @wp.func(module="unique")
    def evaluate(p: prepared, scalar_top: interval, factor: interval, slope: dtype, state: Any):
        curve = curvature(scalar_top)
        result, first = top(), interval()
        for k in range(wp.static(count)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            if wp.static(k == 0 or pairs[k][0] != pairs[k - 1][0]):
                first = point(curve, p.r[wp.static(rows[i])])
            q = point(first, p.r[wp.static(rows[j])])
            if wp.static(i != j):
                q = point(q, dtype(2))
            a = interval(p.a[2 * k], p.a[2 * k + 1])
            value = add(q, product(factor, a))
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
            state = observe(state, k, wp.static(i == j), slope, a, value)
        return result, state

    return evaluate


@wp.func
def _keep_output(output: Any, k: int, diagonal: bool, slope: Any, a: Any, value: Any):
    return output


@cache
def path(dtype, dim, hooks):
    types = layout(dtype, dim, 2)
    real, interval, prepared = types.real, types.interval, types.prepared
    coefficients, finish = _path_coefficients(dtype, dim, hooks, _keep_output), hooks.finish

    @wp.func(module="unique")
    def transfer(
        p: prepared, scalar_top: interval, factor: interval, native_slope: dtype, output: real
    ):
        result, fixed = coefficients(p, scalar_top, factor, native_slope, output)
        return finish(p, native_slope, fixed, result)

    return transfer


@cache
def path_convex(dtype, dim, hooks, candidate):
    types = layout(dtype, dim, 2)
    top, interval, prepared, weights = types.top, types.interval, types.prepared, types.weights
    score_mul, score_add, _, _ = native_jax(dtype)
    evaluate_extents = extents(dtype, dim, 2)
    choose = select_scored(dtype, dim, 2)

    @wp.struct
    class Scores:
        region: weights
        alternative: top
        base: dtype
        candidate: dtype
        failed: bool

    @wp.func(module="unique")
    def score(s: Scores, k: int, diagonal: bool, slope: dtype, a: interval, value: interval):
        proposed, failed = candidate(a, slope, value, diagonal)
        s.failed = s.failed or failed
        s.alternative[2 * k] = proposed[0]
        s.alternative[2 * k + 1] = proposed[1]
        width = score_mul(value[1] - value[0], s.region[k])
        proposed_width = score_mul(proposed[1] - proposed[0], s.region[k])
        if k == 0:
            s.base = width
            s.candidate = proposed_width
        else:
            s.base = score_add(s.base, width)
            s.candidate = score_add(s.candidate, proposed_width)
        return s

    coefficients = _path_coefficients(dtype, dim, hooks, score)

    @wp.func(module="unique")
    def transfer(p: prepared, scalar_top: interval, factor: interval, native_slope: dtype):
        initial = Scores(evaluate_extents(p.lo, p.hi), top(), dtype(0), dtype(0), False)
        result, scores = coefficients(p, scalar_top, factor, native_slope, initial)
        if scores.failed:
            return result
        return choose(result, scores.alternative, scores.base, scores.candidate)

    return transfer


@dataclass(frozen=True)
class CenteredHooks:
    ratios: wp.Function
    offset: wp.Function
    product: wp.Function
    add: wp.Function
    points_product: wp.Function
    point_product: wp.Function
    active_terms: wp.Function
    valid: wp.Function


@cache
def centered(dtype, dim, hooks):
    """Assemble Q*l² + (S + Q*l)*q from the centered scalar ratios."""
    types = layout(dtype, dim, 2)
    real, top, interval, prepared = types.real, types.top, types.interval, types.prepared
    count, pairs, rows = types.count, types.pairs, types.gradient_rows
    ratios, offset, product, add = hooks.ratios, hooks.offset, hooks.product, hooks.add
    active_terms, valid = hooks.active_terms, hooks.valid
    points, point = hooks.points_product, hooks.point_product

    @wp.func(module="unique")
    def transfer(p: prepared, curve: interval, native_slope: dtype, output: real):
        secant = ratios(p.r[0], p.U, curve)
        factor = add(secant, product(curve, offset(p)))
        good = valid(p, native_slope, output, curve)
        result = top()
        for k in range(wp.static(count)):
            gi = p.r[wp.static(rows[pairs[k][0]])]
            gj = p.r[wp.static(rows[pairs[k][1]])]
            packed = points(gi, gj)
            if wp.static(pairs[k][0] != pairs[k][1]):
                packed = point(packed, dtype(2))
            inherited = interval(p.a[2 * k], p.a[2 * k + 1])
            q, inherited = active_terms(
                p, gi, gj, product(curve, packed), inherited, factor, secant
            )
            value = add(q, inherited)
            if not good:
                value = interval(dtype(wp.nan), dtype(wp.nan))
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
        return result, good

    return transfer


@cache
def reciprocal(dtype, dim, valid):
    """Transport the grouped rational numerator through 1/(c²*u)."""
    types = layout(dtype, dim, 2)
    real, top, interval, prepared = types.real, types.top, types.interval, types.prepared
    count, pairs, rows = types.count, types.pairs, types.gradient_rows
    normal, add, points, point, mul, square, inverse, _ = normal_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def transfer(p: prepared, native_slope: dtype, output: real):
        c = p.r[0]
        inv_c = inverse(interval(c, c))
        inverse_center_square = square(inv_c)
        good = valid(p, native_slope, output) and (
            (c > dtype(0) and p.U[0] > dtype(0)) or (c < dtype(0) and p.U[1] < dtype(0))
        )
        if not good:
            return top(dtype(wp.nan)), inverse_center_square
        inv_u = inverse(p.U)
        zero_gradient = True
        for i in range(wp.static(dim)):
            zero_gradient = zero_gradient and p.r[wp.static(rows[i])] == dtype(0)
        linear_minus_c, scale = interval(), interval()
        if zero_gradient:
            inv = mul(inv_c, inv_u)
            scale = interval(-inv[1], -inv[0])
        else:
            linear_minus_c = add(p.offset, interval(-c, -c))
            scale = mul(inverse_center_square, inv_u)
        result = top()
        for k in range(wp.static(count)):
            ai = interval(p.a[2 * k], p.a[2 * k + 1])
            value = interval(dtype(wp.nan), dtype(wp.nan))
            if zero_gradient:
                value = mul(ai, scale)
            else:
                packed = points(
                    p.r[wp.static(rows[pairs[k][0]])], p.r[wp.static(rows[pairs[k][1]])]
                )
                if wp.static(pairs[k][0] != pairs[k][1]):
                    packed = point(packed, dtype(2))
                value = mul(add(packed, mul(linear_minus_c, ai)), scale)
            if not normal(value):
                value = interval(dtype(wp.nan), dtype(wp.nan))
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
        return result, inverse_center_square

    return transfer


@cache
def cubic(dtype, dim):
    """Signed scalar cubic quotient using the elemental curvature on hull(c,U)."""
    if dim != 1:
        raise ValueError("The cubic transfer requires one dimension")
    types = layout(dtype, dim, 3)
    prepared, top, interval = types.prepared, types.top, types.interval
    add, _, point, mul, square, _, _, _ = corrected_interval_arithmetic(dtype)
    (cube,) = interval_power_functions(dtype)

    @wp.func(module="unique")
    def transfer(p: prepared, elemental: interval, slope: dtype, curvature: dtype) -> top:
        z, a = interval(p.lo[0], p.hi[0]), interval(p.a[0], p.a[1])
        g, h = p.r[1], p.r[2]
        w = add(interval(h, h), mul(a, z))
        v = add(interval(g, g), mul(z, w))
        cross = add(point(w, dtype(2) * g), mul(z, square(w)))
        value = add(add(point(a, slope), point(cross, curvature)), mul(elemental, cube(v)))
        return top(value[0], value[1])

    return transfer
