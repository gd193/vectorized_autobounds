"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus).

The same algorithm as the Warp transfer in
``warp_kernels/primitives/softplus/stationary.py``, written lane-parallel.
"""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import bisect, transfer
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import _q_on_form

_INF = jnp.inf


def _sign(x):
    return jnp.copysign(jnp.ones_like(x), x)


def _stationary_sign(c, g, a, e, t, series_cutoff):
    """A sign-equivalent residual for R' on the maximum's arm."""
    h = a * t + g
    q_prime = a * t + h
    reflect = jnp.where(c > 0, -1.0, 1.0).astype(c.dtype)
    d = t * (reflect * h)
    inv_c = 1 / (1 + e)
    series = jnp.abs(d) <= series_cutoff

    # Taylor-expand b and b' through the eighth derivative at the reflected
    # center. Cancel the common positive S''(c) before evaluating H, so even
    # the deep tail preserves the sign. Truncation can flip the residual when
    # |R'| is below its error and skip a maximum that improves the hull by
    # less than one output ULP.
    ds = jnp.where(series, d, 0)
    k = (e * inv_c) * inv_c
    skew = (1 - e) * inv_c
    p4 = -6 * k + 1
    p5 = skew * (-12 * k + 1)
    p6 = k * (120 * k - 30) + 1
    p7 = skew * (k * (360 * k - 60) + 1)
    p8 = k * (k * (-5040 * k + 1680) - 126) + 1
    b = ds * (p8 / 40320) + p7 / 5040
    b = ds * b + p6 / 720
    b = ds * b + p5 / 120
    b = ds * b + p4 / 24
    b = ds * b + skew / 6
    b = ds * b + 0.5
    db = ds * (p8 / 6720) + p7 / 1008
    db = ds * db + p6 / 180
    db = ds * db + p5 / 40
    db = ds * db + p4 / 12
    db = ds * db + skew / 6
    near = _sign(h) * (h * (reflect * db) * q_prime + a * (2 * b))

    # After canceling the linear tails, multiply the residual t²*R' by
    # |t|*(1+e). Both factors are positive outside the center series.
    center = -jnp.abs(c)
    y = t * (reflect * h) + center
    ey = jnp.exp(-jnp.abs(y))
    correction = jnp.log1p((ey - e) * inv_c)
    positive = y >= 0
    side = jnp.where(positive, -reflect, reflect)
    base_slope = jnp.where(positive, inv_c, e * inv_c)
    increment = jnp.where(positive, center + correction, correction)
    one_plus_e = 1 + ey
    slope = q_prime * ey + (one_plus_e * base_slope) * g
    far = _sign(t) * ((side * t) * slope - 2 * one_plus_e * increment)
    return jnp.where(series, near, far)


def _maximum(c, g, a, e, lo, hi, yl, yu, clip, cuts, steps, series_cutoff):
    # The other arm contains the minimum (-g/a). H is nonzero at the vertex
    # and minimum with the same sign at both. The common sign of R' at both
    # tails puts the sole maximum on this arm.
    vertex = -0.5 * g / a
    rising = (g > 0) == (a > 0)
    lo = jnp.where(rising, jnp.maximum(lo, vertex), lo)
    hi = jnp.where(rising, hi, jnp.minimum(hi, vertex))
    flipped = g < 0
    d0 = jnp.where(flipped, yu, yl) - c
    d1 = jnp.where(flipped, yl, yu) - c
    cut_lo = clip & (jnp.abs(lo * (a * lo + g)) > jnp.abs(d0))
    cut_hi = clip & (jnp.abs(hi * (a * hi + g)) > jnp.abs(d1))
    lo = jnp.where(cut_lo, jnp.maximum(lo, jnp.where(flipped, cuts[2], cuts[0])), lo)
    hi = jnp.where(cut_hi, jnp.minimum(hi, jnp.where(flipped, cuts[0], cuts[2])), hi)

    def sign(t):
        return _stationary_sign(c, g, a, e, t, series_cutoff)

    # On this arm q' has a fixed sign. If |q'|² <= 6|a| everywhere, phi''' has
    # a fixed sign, as does its integral R'.
    twice_a = 2 * a
    bmax = jnp.maximum(jnp.abs(twice_a * lo + g), jnp.abs(twice_a * hi + g))
    search = (lo < hi) & (bmax * bmax > 6 * jnp.abs(a))
    search &= (sign(lo) > 0) & (sign(hi) < 0)

    l, u = bisect(sign, lo, hi, steps)
    t = 0.5 * l + 0.5 * u
    # At the root R' = 0. Taylor's theorem bounds the loss by half the
    # supremum of |R''| times the squared distance to the farther bracket
    # endpoint. For h = g+a*t, q' = h+a*t,
    # R'' = 2*a²*b + (4*a*h*q' + 2*a*h²)*b' + h²*q'²*b''.
    # Integrating the softplus derivative bounds gives
    # |b| <= 1/8, |b'| <= 1/24, |b''| <= 1/48.
    h = jnp.maximum(jnp.abs(a * l + g), jnp.abs(a * u + g))
    b = h + jnp.abs(a) * jnp.maximum(jnp.abs(l), jnp.abs(u))
    radius = jnp.maximum(t - l, u - t)
    da, dh, db = jnp.abs(a) * radius, h * radius, b * radius
    error = 0.125 * da * da + ((2 * da * db + da * dh) * h) * 0.042 + (h * db) * (h * db) * 0.011
    # In a common tail |S''|, |S'''| and |S''''| are bounded by exp(-distance),
    # replacing the global derivative bound of 1/4.
    distance = jnp.maximum(yl, -yu)
    error *= jnp.minimum(1, 4 * jnp.exp(-distance))
    return jnp.where(search, t, _INF), jnp.where(search, error, 0)


def _inherited(a, tail, reflect):
    return reflect * a * tail + jnp.where(reflect < 0, a, 0)


def _center(c):
    e = jnp.exp(-jnp.abs(c))
    reflect = jnp.where(c > 0, -1.0, 1.0).astype(c.dtype)
    return e, reflect, e / (1 + e), jnp.log1p(e)


def _linear(state, a):
    _, reflect, tail, _ = state
    return _inherited(a, tail, reflect)


def _ratio(state, delta, y):
    _, reflect, tail, normalizer = state
    return _q_on_form(tail, normalizer, delta * reflect, y * reflect)[0]


def _extrema(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
    inf = jnp.full_like(c, _INF)
    single = c.dtype == jnp.float32
    steps = 15 if single else 30
    series_cutoff = 0.125 if single else 1.0 / 256
    state = _center(c)
    e, _, _, _ = state
    peak, peak_error = _maximum(c, g, au, e, lo, hi, yl, yu, clip, upper_cuts, steps, series_cutoff)
    affine_peak = jnp.where((yl <= -c) & (-c <= yu), -2 * c / g, inf)
    peak = jnp.where(au != 0, peak, affine_peak)
    peak_error = jnp.where(au != 0, peak_error, 0)
    peak = jnp.where(g != 0, peak, inf)
    minimum = -g / al
    lower = jnp.where(
        (g != 0) & (al != 0) & (lo <= minimum) & (minimum <= hi), _linear(state, al), inf
    )
    feasible = (lo <= peak) & (peak <= hi)
    tp = jnp.where(feasible, peak, 0)
    h = au * tp + g
    r = _ratio(state, tp * h, tp * h + c)
    upper = jnp.where(feasible, r * h * h + _linear(state, au) + peak_error, -inf)
    return lower, upper, state


def _cap(g, au, upper):
    # Split off the affine input (S'' <= 1/4) and use the 1-Lipschitz bound
    # on the quadratic increment. This keeps coarse brackets useful.
    return jnp.minimum(upper, (0.125 * g) * g + jnp.maximum(au, 0))


def stationary(p):
    return transfer(p, _linear, _ratio, _extrema, cap=_cap)
