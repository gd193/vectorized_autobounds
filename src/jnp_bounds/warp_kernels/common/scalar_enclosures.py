"""Shared setup and register-local assembly for scalar primitive enclosures.

Primitive factories supply their own numerical rules. These helpers only round
stored constants, combine turning-point bounds, and select the degree struct
while constructing the device function.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types


def numpy_dtype(dtype: type) -> np.dtype:
    return np.dtype(np.float32 if dtype == wp.float32 else np.float64)


def stored_neighbors(value: float, dtype: type) -> tuple[float, float]:
    """Stored neighbors below and above a rounded constant, as in the JAX guards."""
    v = numpy_dtype(dtype).type(value)
    return float(np.nextafter(v, -np.inf)), float(np.nextafter(v, np.inf))


def padded_constant(value: float, dtype: type) -> tuple[float, float]:
    """The swish/GELU JAX constant guard, rounded in the working dtype."""
    numpy = numpy_dtype(dtype).type
    info = np.finfo(numpy_dtype(dtype))
    v = numpy(value)
    pad = numpy(32) * info.eps * np.abs(v) + numpy(8) * info.tiny
    return float(v - pad), float(v + pad)


@cache
def turning_point_function(dtype: type) -> wp.Function:
    """Fold one turning point and its value bounds into a Corollary 1 range."""

    @wp.func
    def turn(
        lo: dtype,
        hi: dtype,
        below: dtype,
        above: dtype,
        vlo: dtype,
        vhi: dtype,
        low: dtype,
        high: dtype,
        turning: bool,
    ):
        if (lo <= above) and (hi >= below):
            return wp.min(low, vlo), wp.max(high, vhi), True
        return low, high, turning

    return turn


def turning_points(
    dtype: type, turns: tuple[tuple[float, float], ...]
) -> list[tuple[float, float, float, float]]:
    return [
        (*stored_neighbors(point, dtype), *padded_constant(value, dtype)) for point, value in turns
    ]


def with_center(dtype: type, hull_top: wp.Function) -> wp.Function:
    """Apply a top-coefficient rule to the region widened to contain its center."""
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def top(c: dtype, lo: dtype, hi: dtype) -> interval:
        return hull_top(c, wp.min(lo, c), wp.max(hi, c))

    return top


@cache
def slope_extrema_function(
    dtype: type, ratio: wp.Function, point: float, peak_value: float, trough_value: float
) -> wp.Function:
    """Degree-1 swish/GELU rule from two symmetric slope turning points."""
    info = np.finfo(numpy_dtype(dtype))
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]
    a = float(numpy_dtype(dtype).type(point))
    al, au = stored_neighbors(point, dtype)
    _, peak = padded_constant(peak_value, dtype)
    trough, _ = padded_constant(trough_value, dtype)

    @wp.func
    def split(c: dtype, s: dtype, far: dtype, extreme: dtype, maximum: bool) -> dtype:
        # _secant_extreme: E + w*(R(c, s) - E), w = (s - c)/(far - c).
        w = dtype(0)
        if far != c:
            w = wp.clamp((s - c) / (far - c), dtype(0), dtype(1))
        r = ratio(c, s)
        near = r[0]
        if maximum:
            near = r[1]
        value = extreme + w * (near - extreme)
        pad = dtype(wp.static(8 * eps)) * (wp.abs(extreme) + wp.abs(near)) + dtype(
            wp.static(8 * tiny)
        )
        if maximum:
            return value + pad
        return value - pad

    @wp.func
    def hull_top(c: dtype, lo: dtype, hi: dtype) -> interval:
        left = ratio(c, lo)
        right = ratio(c, hi)
        middle = ratio(c, c)
        low = wp.min(wp.min(left[0], right[0]), middle[0])
        high = wp.max(wp.max(left[1], right[1]), middle[1])
        if (lo <= dtype(-al)) and (hi >= dtype(-au)):
            if c < dtype(-a):
                low = wp.min(low, split(c, dtype(-au), hi, dtype(trough), False))
            else:
                low = wp.min(low, split(c, dtype(-al), lo, dtype(trough), False))
        if (lo <= dtype(au)) and (hi >= dtype(al)):
            if c < dtype(a):
                high = wp.max(high, split(c, dtype(al), hi, dtype(peak), True))
            else:
                high = wp.max(high, split(c, dtype(au), lo, dtype(peak), True))
        return interval(wp.max(low, dtype(trough)), wp.min(high, dtype(peak)))

    return with_center(dtype, hull_top)


@cache
def turning_point_range_function(
    dtype: type,
    ratio: wp.Function,
    points: tuple[tuple[float, float], ...],
    symmetric_window: float | None = None,
) -> wp.Function:
    """Endpoint/Corollary 1 rule, with an optional symmetric Theorem 2 window.

    The caller supplies its window policy; e.g. swish uses an inward stored
    neighbor while GELU's window edge is exactly representable. Turning points
    and the primitive ratio are static dependencies of this cached factory.
    """
    interval = dtype_to_vec2_map[dtype]
    turn = turning_point_function(dtype)
    count = len(points)
    # Capture the complete table in Warp's declaration-time function identity.
    # Tuple entries indexed inside an unrolled loop are resolved only later.
    turns = wp.types.vector(length=4 * count, dtype=dtype)(
        *(value for bounds in turning_points(dtype, points) for value in bounds)
    )
    use_window = symmetric_window is not None
    inner = 0.0 if symmetric_window is None else symmetric_window

    @wp.func
    def hull_top(c: dtype, lo: dtype, hi: dtype) -> interval:
        left = ratio(c, lo)
        right = ratio(c, hi)
        if wp.static(use_window):  # noqa: SIM102 - static policy, then runtime branch
            if (lo >= dtype(-inner)) and (hi <= dtype(inner)):
                peak = ratio(c, wp.clamp(-c, lo, hi))
                return interval(wp.min(left[0], right[0]), peak[1])
        at_lo = ratio(lo, lo)
        at_hi = ratio(hi, hi)
        low = wp.min(at_lo[0], at_hi[0])
        high = wp.max(at_lo[1], at_hi[1])
        turning = False
        for i in range(wp.static(count)):
            low, high, turning = turn(
                lo,
                hi,
                dtype(wp.static(turns[4 * i])),
                dtype(wp.static(turns[4 * i + 1])),
                dtype(wp.static(turns[4 * i + 2])),
                dtype(wp.static(turns[4 * i + 3])),
                low,
                high,
                turning,
            )
        if turning:
            return interval(low, high)
        return interval(wp.min(left[0], right[0]), wp.max(left[1], right[1]))

    return with_center(dtype, hull_top)


def enclosure_from(
    dtype: type, degree: int, coefficients: wp.Function, top: wp.Function
) -> wp.Function:
    """Assemble native fixed coefficients and a top interval into a degree struct."""
    enclosure = get_enclosure_types(dtype)[degree - 1]
    if degree == 1:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, _, _ = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, r[0], r[1])

    elif degree == 2:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, p1, _ = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, p1, r[0], r[1])

    else:

        @wp.func
        def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
            p0, p1, p2 = coefficients(c)
            r = top(c, lo, hi)
            return enclosure(p0, p1, p2, r[0], r[1])

    return enclose
