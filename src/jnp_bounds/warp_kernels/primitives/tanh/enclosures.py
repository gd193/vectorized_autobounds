"""Tanh scalar device functions; numerics mirror ``jax_enclosures.primitives.tanh.enclosures``.

Series tables, thresholds, turning points and padding come from ``primitive_constants.tanh``.
Real branches replace the JAX selects, so unused arms need no benign arguments.
Fixed coefficients repeat the native JAX JVP chain with XLA's GPU rounding
(``common.native_jax``): T = tanh(c), (1 + T)*(1 - T), and the product rule.
See ``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

import warp as wp

from jnp_bounds.primitive_constants import tanh as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
    lower,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype, stored_neighbors
from jnp_bounds.warp_kernels.common.scalar_math import endpoint_rule, horner_function, reflect
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals

series = bound_in_setup("series")  # Horner over the tanh series table
ALPHA = bound_in_setup("ALPHA")  # stored neighbors (below, above) of the f'' turning point
BETA = bound_in_setup("BETA")  # stored neighbors (below, above) of the f''' turning point
expm1 = bound_in_setup("expm1")
native_tanh = bound_in_setup("native_tanh")
native_mul = bound_in_setup("native_mul")
native_add = bound_in_setup("native_add")


def center(a: Real):
    """For a <= 0: T = tanh(a), S = sech(a)**2 and q = exp(2a), as _center_terms."""
    q = wp.exp(Real(2) * a)
    return (
        expm1(Real(2) * a) / (Real(1) + q),
        Real(4) * q / ((Real(1) + q) * (Real(1) + q)),
        q,
    )


def ratio(x0: Real, x: Real) -> Interval:
    """Outward bound for the degree-D tanh remainder ratio (JAX ``_ratio_bounds``)."""
    c, endpoint, flip = reflect(x0, x)
    t = endpoint - c
    T, S, q = center(c)
    value = Real(0)
    scale = Real(0)
    k = Real(source._K_TANH_SERIES)
    if wp.abs(t) <= Real(source._TANH_T_SERIES):
        t2 = t * t
        pt = series(t2)
        a = t * pt
        g = Real(1) + t * a
        den = Real(1) + T * (t * g)
        if wp.static(D == 1):
            value = S * g / den
            scale = value
        elif wp.static(D == 2):
            value = S * (a - T * g) / den
            scale = S * (wp.abs(a) + wp.abs(T) * g) / den
        else:
            value = S * (pt * (Real(1) - T * t) + T * T * g) / den
            scale = S * (wp.abs(pt) * (Real(1) + wp.abs(T * t)) + T * T * g) / den
    else:
        p = wp.exp(Real(-2) * wp.abs(endpoint))
        m = -expm1(Real(-2) * wp.abs(t))
        weight = q
        if endpoint > Real(0):
            weight = Real(1)
        elif endpoint > c:
            weight = p
        sign = Real(1)
        if t < Real(0):
            sign = Real(-1)
        d = Real(2) * sign * m * weight / ((Real(1) + p) * (Real(1) + q))
        slope = d / t
        if wp.static(D == 1):
            value = slope
            scale = wp.abs(slope)
        else:
            value = (slope - S) / t
            scale = (wp.abs(slope) + S) / wp.abs(t)
            if wp.static(D == 3):
                value = (value + T * S) / t
                scale = (scale + wp.abs(T) * S) / wp.abs(t)
        k = Real(source._K_TANH_DIRECT)
    # Odd degrees are invariant under reflection; degree 2 changes sign.
    if wp.static(D == 2):  # noqa: SIM102 - static degree, then runtime branch
        if flip:
            value = -value
    # The absolute guard is the smallest NORMAL value: arithmetic may flush.
    pad = k * scale * Real(EPS) + Real(wp.static(GUARD))
    low = value - pad
    high = value + pad
    if wp.static(D == 1):
        # Secant slopes of tanh lie in (0, 1].
        low = wp.max(low, Real(0))
        high = wp.min(high, Real(1))
    return Interval(low, high)


def second(x: Real) -> Real:
    """f''(x)/2 = -T*S at x, from the center terms of -|x|."""
    T, S, _ = center(-wp.abs(x))
    if x > Real(0):
        return T * S
    return -T * S


def third(x: Real):
    """f'''(x)/6 and a magnitude bound for its rounding, from -|x|."""
    T, S, _ = center(-wp.abs(x))
    return S * (Real(3) * T * T - Real(1)) / Real(3), S * (Real(3) * T * T + Real(1)) / Real(3)


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """The JAX tanh*_coefficient_bounds rule for degree D.

    D = 1: secant slopes, monotone on each side of 0; the center slope f'(c) and
    the global maximum 1 cover a region across 0. D = 2, 3: Theorem 1 where
    f^(D) is monotone (outside the turning points ALPHA, BETA), else the range of
    f^(D)/D! from the endpoints and the turning-point extremes (Corollary 1).
    """
    left = ratio(c, lo)
    right = ratio(c, hi)
    if wp.static(D == 1):
        if hi <= Real(0):
            return endpoint_rule(left, right, True)
        if lo >= Real(0):
            return endpoint_rule(left, right, False)
        middle = ratio(c, c)
        return Interval(wp.min(wp.min(lower(left), lower(right)), lower(middle)), Real(1))
    elif wp.static(D == 2):
        al = Real(wp.static(ALPHA[0]))
        au = Real(wp.static(ALPHA[1]))
        if (hi <= -au) or (lo >= au):
            return endpoint_rule(left, right, True)
        if (lo >= -al) and (hi <= al):
            return endpoint_rule(left, right, False)
        dl = second(lo)
        du = second(hi)
        low = wp.min(dl, du)
        high = wp.max(dl, du)
        if (lo <= au) and (hi >= al):
            low = Real(-source._TANH_PEAK)
        if (lo <= -al) and (hi >= -au):
            high = Real(source._TANH_PEAK)
        pl = Real(wp.static(32 * EPS)) * wp.abs(low) + Real(wp.static(GUARD))
        pu = Real(wp.static(32 * EPS)) * wp.abs(high) + Real(wp.static(GUARD))
        return Interval(low - pl, high + pu)
    else:
        bl = Real(wp.static(BETA[0]))
        bu = Real(wp.static(BETA[1]))
        if (hi <= -bu) or ((lo >= Real(0)) and (hi <= bl)):
            return endpoint_rule(left, right, True)
        if ((lo >= -bl) and (hi <= Real(0))) or (lo >= bu):
            return endpoint_rule(left, right, False)
        dl, ml = third(lo)
        du, mu = third(hi)
        low = wp.min(dl, du)
        high = wp.max(dl, du)
        if (lo <= Real(0)) and (hi >= Real(0)):
            low = Real(source._TANH_CUBIC_TROUGH)
        if ((lo <= bu) and (hi >= bl)) or ((lo <= -bl) and (hi >= -bu)):
            high = Real(source._TANH_CUBIC_PEAK)
        magnitude = wp.max(ml, mu)
        pl = Real(wp.static(32 * EPS)) * wp.max(wp.abs(low), magnitude) + Real(wp.static(GUARD))
        pu = Real(wp.static(32 * EPS)) * wp.max(wp.abs(high), magnitude) + Real(wp.static(GUARD))
        return Interval(low - pl, high + pu)


def native(c: Real):
    """(p0, p1, p2) = native JAX tanh, its JVP and half its second JVP at c."""
    T = native_tanh(c)
    a = native_add(Real(1), T)
    q = Real(1) - T
    p1 = native_mul(a, q)
    return T, p1, native_mul(native_add(native_mul(p1, q), native_mul(a, -p1)), Real(0.5))


def setup(dtype, degree):
    native_mul, native_add, _, native_tanh = native_jax(dtype)
    return {
        "series": horner_function(dtype, source._series(numpy_dtype(dtype))),
        "ALPHA": stored_neighbors(source._TANH_ALPHA, dtype),
        "BETA": stored_neighbors(source._TANH_BETA, dtype),
        "expm1": transcendentals(dtype)[1],
        "native_tanh": native_tanh,
        "native_mul": native_mul,
        "native_add": native_add,
    }


TANH = WarpPrimitive(
    "tanh",
    (1, 2, 3),
    ratio=ratio,
    native=native,
    top=top,
    helpers=(center, second, third),
    setup=setup,
)


def derivative_range_function(dtype: type) -> wp.Function:
    """Outward f' range for composition, from stable coincident degree-1 ratios."""
    from ...common.scalar_enclosures import derivative_range_function as from_endpoints

    return from_endpoints(dtype, TANH.ratio(dtype, 1), ((0.0, 1.0),), 0.0, 1.0)
