"""Scalar swish enclosures with fixed coefficients below the final degree.

swish(x) = x*sigmoid(x). With x = x0 + t, x*sigmoid(x) = x0*sigmoid(x) +
t*sigmoid(x), and the Taylor parts of both terms sum to the swish Taylor
polynomial, so the degree-d remainder ratio is

    R_swish,d(x0, x) = x0*R_sigmoid,d(x0, x) + R_sigmoid,d-1(x0, x),

with R_sigmoid,0(x0, x) = sigmoid(x), exactly. The sigmoid ratios are the stable
tanh-based bounds of ``sigmoid.enclosures``; combining them is one product and
one sum. The swish ratio has genuine zeros where the two terms cancel, so the
padding scales with the summed term magnitudes (as in tanh.enclosures). At
x = x0 the ratio is the Taylor coefficient f^(d)(x0)/d!.

The top coefficient follows Streeter & Dillon on the stored region [a, b]:

* Degree 1: R(x) = R(x0, x) is the mean of f' over [x0, x]. With
  psi = f' - R, R' = psi/(x - x0), and at psi = 0 psi' = f''. f'' is negative
  outside [-alpha, alpha] and positive inside, so following psi away from x0,
  R can have an interior maximum only past alpha and an interior minimum only
  past -alpha, and only if the region contains that point. Each such value is
  f' at the critical point, so at most f'(alpha) = P or at least f'(-alpha) = Q.
  The interval is the hull of R(a), R(b), R(x0) = f'(x0) and, where the
  region contains alpha or -alpha, a bound splitting the secant at that point
  (see _secant_extreme); every secant slope lies in [Q, P]. Without turning
  points R is monotone and this is Theorem 1.
* Degree 2: f'' is even and decreasing on [0, beta]. Inside [-beta, beta],
  Theorem 2 about 0: the minimum at the endpoints, the maximum at
  clip(-x0, a, b). Elsewhere Theorem 1 where f'' is monotone, else the range
  of f''/2 (Corollary 1).
* Degree 3: Theorem 1 where f''' is monotone, else the range of f'''/6.

The budgets are rounding-count estimates checked against high-precision
references; they are not a formal rounding-error proof.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import (
    sigmoid_cubic_ratio_bounds,
    sigmoid_linear_ratio_bounds,
    sigmoid_ratio_bounds,
)
from jnp_bounds.primitive_constants.swish import (
    _K_SWISH_COMBINE,
    _K_SWISH_SIGMOID,
    _SWISH_A,
    _SWISH_B,
    _SWISH_C1,
    _SWISH_C2,
    _SWISH_CUBIC_C1,
    _SWISH_CUBIC_C2,
    _SWISH_HESSIAN_PEAK,
    _SWISH_HESSIAN_TROUGH,
    _SWISH_SLOPE_PEAK,
    _SWISH_SLOPE_TROUGH,
)
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray


def _guard(dtype) -> jax_NDArray:
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    return 8 * jnp.finfo(dtype).tiny


def _sigmoid_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """R_sigmoid,0(x0, x) = sigmoid(x), from exp(-|x|) so neither tail cancels."""
    e = jnp.exp(-jnp.abs(x))
    s = jnp.where(x >= 0, 1 / (1 + e), e / (1 + e))
    pad = _K_SWISH_SIGMOID * jnp.finfo(x.dtype).eps * s + _guard(x.dtype)
    return Interval(s - pad, s + pad)


_SIGMOID_RATIOS = (
    _sigmoid_bounds,
    sigmoid_linear_ratio_bounds,
    sigmoid_ratio_bounds,
    sigmoid_cubic_ratio_bounds,
)


def _swish_ratio(x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    """Outward bound for x0*R_sigmoid,d + R_sigmoid,d-1, d = 1, 2, 3."""
    top = _SIGMOID_RATIOS[degree](x0, x)
    below = _SIGMOID_RATIOS[degree - 1](x0, x)
    p, q = x0 * top.lower, x0 * top.upper
    scale = jnp.maximum(jnp.abs(p), jnp.abs(q)) + jnp.maximum(
        jnp.abs(below.lower), jnp.abs(below.upper)
    )
    pad = _K_SWISH_COMBINE * jnp.finfo(x0.dtype).eps * scale + _guard(x0.dtype)
    return Interval(jnp.minimum(p, q) + below.lower - pad, jnp.maximum(p, q) + below.upper + pad)


def swish_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 swish remainder ratio (secant slope)."""
    return _swish_ratio(x0, x, 1)


def swish_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 swish remainder ratio."""
    return _swish_ratio(x0, x, 2)


def swish_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 swish remainder ratio."""
    return _swish_ratio(x0, x, 3)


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


def _with_center(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> tuple[jax_NDArray, jax_NDArray]:
    """The region widened to contain x0.

    R(x0, x) averages f^(d) over [x0, x], so the turning-point rules hold on the
    hull of the region and x0. Composition may pass an argument range that
    excludes the center; trust regions always contain it, leaving them unchanged.
    """
    return jnp.minimum(lower, x0), jnp.maximum(upper, x0)


def _endpoint_or_range(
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
    left, right = _swish_ratio(x0, lower, degree), _swish_ratio(x0, upper, degree)
    at_lower, at_upper = _swish_ratio(lower, lower, degree), _swish_ratio(upper, upper, degree)
    lo = jnp.minimum(at_lower.lower, at_upper.lower)
    hi = jnp.maximum(at_lower.upper, at_upper.upper)
    turning = jnp.zeros_like(lower, dtype=bool)
    for point, value in turns:
        inside = _contains(lower, upper, point)
        bounds = _padded_constant(value, x0)
        lo = jnp.where(inside, jnp.minimum(lo, bounds.lower), lo)
        hi = jnp.where(inside, jnp.maximum(hi, bounds.upper), hi)
        turning = turning | inside
    return Interval(
        jnp.where(turning, lo, jnp.minimum(left.lower, right.lower)),
        jnp.where(turning, hi, jnp.maximum(left.upper, right.upper)),
    )


def _secant_extreme(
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
    ratio = _swish_ratio(x0, s, 1)
    near = ratio.upper if maximum else ratio.lower
    value = extreme + w * (near - extreme)
    pad = 8 * jnp.finfo(x0.dtype).eps * (jnp.abs(extreme) + jnp.abs(near)) + _guard(x0.dtype)
    return value + pad if maximum else value - pad


def swish_linear_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Hull of R(a), R(b) and R(x0), extended toward P past alpha or Q past -alpha.

    See the module doc and _secant_extreme. Assumes ordered finite endpoints;
    see _with_center.
    """
    lower, upper = _with_center(x0, lower, upper)
    left = _swish_ratio(x0, lower, 1)
    right = _swish_ratio(x0, upper, 1)
    center = _swish_ratio(x0, x0, 1)
    peak = _padded_constant(_SWISH_SLOPE_PEAK, x0).upper
    trough = _padded_constant(_SWISH_SLOPE_TROUGH, x0).lower
    lo = jnp.minimum(jnp.minimum(left.lower, right.lower), center.lower)
    hi = jnp.maximum(jnp.maximum(left.upper, right.upper), center.upper)
    lo = jnp.where(
        _contains(lower, upper, -_SWISH_A),
        jnp.minimum(lo, _secant_extreme(x0, lower, upper, -_SWISH_A, trough, maximum=False)),
        lo,
    )
    hi = jnp.where(
        _contains(lower, upper, _SWISH_A),
        jnp.maximum(hi, _secant_extreme(x0, lower, upper, _SWISH_A, peak, maximum=True)),
        hi,
    )
    return Interval(jnp.maximum(lo, trough), jnp.minimum(hi, peak))


_HESSIAN_TURNS = (
    (-_SWISH_B, _SWISH_HESSIAN_TROUGH),
    (0.0, _SWISH_HESSIAN_PEAK),
    (_SWISH_B, _SWISH_HESSIAN_TROUGH),
)
_CUBIC_TURNS = (
    (-_SWISH_C2, -_SWISH_CUBIC_C2),
    (-_SWISH_C1, _SWISH_CUBIC_C1),
    (_SWISH_C1, -_SWISH_CUBIC_C1),
    (_SWISH_C2, _SWISH_CUBIC_C2),
)


def swish_coefficient_bounds(x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray) -> Interval:
    """Theorem 2 about 0 inside [-beta, beta], else Theorem 1 or Corollary 1.

    Assumes ordered finite endpoints; see _with_center.
    """
    lower, upper = _with_center(x0, lower, upper)
    beta = jnp.full_like(x0, _SWISH_B)
    inner = jnp.nextafter(beta, jnp.full_like(beta, -jnp.inf))
    window = (lower >= -inner) & (upper <= inner)
    left = _swish_ratio(x0, lower, 2)
    right = _swish_ratio(x0, upper, 2)
    peak = _swish_ratio(x0, jnp.clip(-x0, lower, upper), 2)
    outside = _endpoint_or_range(x0, lower, upper, 2, _HESSIAN_TURNS)
    return Interval(
        jnp.where(window, jnp.minimum(left.lower, right.lower), outside.lower),
        jnp.where(window, peak.upper, outside.upper),
    )


def swish_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Theorem 1 where f''' is monotone, else the range of f'''/6.

    Assumes ordered finite endpoints; see _with_center.
    """
    lower, upper = _with_center(x0, lower, upper)
    return _endpoint_or_range(x0, lower, upper, 3, _CUBIC_TURNS)


_validate = functools.partial(_scalar.validate, "swish")
_assemble = functools.partial(_scalar.assemble, jax.nn.silu)


def degree1(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = swish_linear_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 1, bounds.lower, bounds.upper)


def degree2(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = swish_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 2, bounds.lower, bounds.upper)


def degree3(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = swish_cubic_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 3, bounds.lower, bounds.upper)
