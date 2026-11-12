"""JAX numerics shared by the scalar enclosure modules."""

from collections.abc import Callable

import jax.numpy as jnp

from jnp_bounds.types import Interval, jax_NDArray


def _horner(coeffs: tuple[float, ...], z: jax_NDArray) -> jax_NDArray:
    """sum_j coeffs[j] * z**j, unrolled at trace time into a plain FMA chain."""
    acc = jnp.full_like(z, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * z + c
    return acc


def _guard(dtype) -> jax_NDArray:
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    return 8 * jnp.finfo(dtype).tiny


def _padded_constant(value: float, like: jax_NDArray) -> Interval:
    """A rounded decimal constant, widened to cover its rounding into the working dtype."""
    v = jnp.full_like(like, value)
    pad = 32 * jnp.finfo(like.dtype).eps * jnp.abs(v) + _guard(like.dtype)
    return Interval(v - pad, v + pad)


def _contains(lower: jax_NDArray, upper: jax_NDArray, point: float) -> jax_NDArray:
    """Whether [lower, upper] may contain a rounded turning point."""
    p = jnp.full_like(lower, point)
    return (lower <= jnp.nextafter(p, jnp.full_like(p, jnp.inf))) & (
        upper >= jnp.nextafter(p, jnp.full_like(p, -jnp.inf))
    )


def _derivative_extrema(lower, upper, *, ratio, turns, like):
    """Coincident-ratio endpoint hull and contained turning points, with existing guards."""
    left, right = ratio(lower, lower), ratio(upper, upper)
    lo = jnp.minimum(left.lower, right.lower)
    hi = jnp.maximum(left.upper, right.upper)
    turning = jnp.zeros_like(lower, dtype=bool)
    for point, value in turns:
        inside = _contains(lower, upper, point)
        bounds = _padded_constant(value, like)
        lo = jnp.where(inside, jnp.minimum(lo, bounds.lower), lo)
        hi = jnp.where(inside, jnp.maximum(hi, bounds.upper), hi)
        turning = turning | inside
    return Interval(lo, hi), turning


def derivative_range_from_ratios(lower, upper, *, linear_ratio, turns):
    """Range of f' from coincident degree-one ratios and every stationary point."""
    bounds, _ = _derivative_extrema(lower, upper, ratio=linear_ratio, turns=turns, like=lower)
    return bounds


def _endpoint_or_range(
    ratio_bounds: Callable[[jax_NDArray, jax_NDArray, int], Interval],
    x0: jax_NDArray,
    lower: jax_NDArray,
    upper: jax_NDArray,
    degree: int,
    turns: tuple[tuple[float, float], ...],
) -> Interval:
    """Theorem 1 without turning points of f^(d) in the region, else the range of f^(d)/d!.

    turns lists (point, f^(d)(point)/d!) for every zero of f^(d+1). The range
    comes from the endpoint coefficients R(a, a), R(b, b) and the values at the
    contained turning points (Corollary 1).
    """
    left, right = ratio_bounds(x0, lower, degree), ratio_bounds(x0, upper, degree)
    bounds, turning = _derivative_extrema(
        lower, upper, ratio=lambda a, b: ratio_bounds(a, b, degree), turns=turns, like=x0
    )
    return Interval(
        jnp.where(turning, bounds.lower, jnp.minimum(left.lower, right.lower)),
        jnp.where(turning, bounds.upper, jnp.maximum(left.upper, right.upper)),
    )


def _quadratic_window_bounds(ratio_bounds, x0, lower, upper, *, window, turns):
    """Symmetric quadratic rule inside the caller's window, endpoint/range rule outside."""
    left = ratio_bounds(x0, lower, 2)
    right = ratio_bounds(x0, upper, 2)
    peak = ratio_bounds(x0, jnp.clip(-x0, lower, upper), 2)
    outside = _endpoint_or_range(ratio_bounds, x0, lower, upper, 2, turns)
    return Interval(
        jnp.where(window, jnp.minimum(left.lower, right.lower), outside.lower),
        jnp.where(window, peak.upper, outside.upper),
    )


def _secant_extreme(
    ratio_bounds: Callable[[jax_NDArray, jax_NDArray, int], Interval],
    x0: jax_NDArray,
    lower: jax_NDArray,
    upper: jax_NDArray,
    point: float,
    extreme: jax_NDArray,
    maximum: bool,
) -> jax_NDArray:
    """Bound on the secant slopes R(x0, x) beyond a turning point of f' (P or Q).

    For s between x0 and x, R(x0, x) = w*R(x0, s) + (1 - w)*R(s, x) with
    w = (s - x0)/(x - x0), and every secant slope R(s, x) lies within the
    extreme E of f'. So R(x0, x) lies between E and E + w*(R(x0, s) - E), and
    w is smallest at the far endpoint. s is the turning point rounded toward
    x0; beyond s this covers every x, and between x0 and s R has no interior
    extremum of this kind.
    """
    p = jnp.full_like(x0, point)
    before = x0 < p
    s = jnp.where(
        before,
        jnp.nextafter(p, jnp.full_like(p, -jnp.inf)),
        jnp.nextafter(p, jnp.full_like(p, jnp.inf)),
    )
    far = jnp.where(before, upper, lower)
    span = far - x0
    w = jnp.clip(jnp.where(span != 0, (s - x0) / jnp.where(span != 0, span, 1), 0), 0, 1)
    ratio = ratio_bounds(x0, s, 1)
    near = ratio.upper if maximum else ratio.lower
    value = extreme + w * (near - extreme)
    pad = 8 * jnp.finfo(x0.dtype).eps * (jnp.abs(extreme) + jnp.abs(near)) + _guard(x0.dtype)
    return value + pad if maximum else value - pad


def _linear_coefficient_bounds(
    ratio_bounds: Callable[[jax_NDArray, jax_NDArray, int], Interval],
    x0: jax_NDArray,
    lower: jax_NDArray,
    upper: jax_NDArray,
    turning_point: float,
    slope_peak: float,
    slope_trough: float,
) -> Interval:
    """Secant hull for f'' positive inside +/-turning_point and negative outside.

    slope_peak and slope_trough bound f' globally at those turning points;
    _secant_extreme bounds the possible interior secant extrema.
    """
    left = ratio_bounds(x0, lower, 1)
    right = ratio_bounds(x0, upper, 1)
    center = ratio_bounds(x0, x0, 1)
    peak = _padded_constant(slope_peak, x0).upper
    trough = _padded_constant(slope_trough, x0).lower
    lo = jnp.minimum(jnp.minimum(left.lower, right.lower), center.lower)
    hi = jnp.maximum(jnp.maximum(left.upper, right.upper), center.upper)
    lo = jnp.where(
        _contains(lower, upper, -turning_point),
        jnp.minimum(
            lo,
            _secant_extreme(ratio_bounds, x0, lower, upper, -turning_point, trough, maximum=False),
        ),
        lo,
    )
    hi = jnp.where(
        _contains(lower, upper, turning_point),
        jnp.maximum(
            hi, _secant_extreme(ratio_bounds, x0, lower, upper, turning_point, peak, maximum=True)
        ),
        hi,
    )
    return Interval(jnp.maximum(lo, trough), jnp.minimum(hi, peak))
