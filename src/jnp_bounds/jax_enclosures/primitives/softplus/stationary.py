"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus).

The same algorithm as the Warp transfer in
``warp_kernels/primitives/softplus/stationary.py``, written lane-parallel.
"""

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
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
    # the deep tail preserves the sign.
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


def _preimages(g, a, delta):
    """Offsets t with t*(g+a*t) = delta; absent roots are +inf."""
    inf = jnp.full_like(g, _INF)
    disc = 4 * a * delta + g * g
    # The far root uses a sum of like signs. Use the root product for the near root.
    q = 0.5 * (g + jnp.copysign(jnp.sqrt(jnp.maximum(disc, 0)), g))
    near = jnp.where(delta == 0, 0, delta / q)
    far = -q / a
    near = jnp.where(disc < 0, inf, near)
    far = jnp.where(disc < 0, inf, far)
    linear = jnp.where(g == 0, inf, delta / g)
    near = jnp.where(a == 0, linear, near)
    far = jnp.where(a == 0, inf, far)
    return near, far


def _clip_cuts(g, a, c, yl, yu):
    lower = _preimages(g, a, yl - c)
    upper = _preimages(g, a, yu - c)
    return (*lower, *upper)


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

    def bisect(_, bracket):
        l, u = bracket
        mid = 0.5 * l + 0.5 * u
        positive = sign(mid) >= 0
        return jnp.where(positive, mid, l), jnp.where(positive, u, mid)

    l, u = jax.lax.fori_loop(0, steps, bisect, (lo, hi))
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


def _coefficient(a, h, r, tail, reflect):
    return r * h * h + _inherited(a, tail, reflect)


def _candidate_hull(c, g, au, al, e, lo, hi, yl, yu, clip, steps, series_cutoff):
    inf = jnp.full_like(c, _INF)
    upper_cuts = _clip_cuts(g, au, c, yl, yu)
    upper_cuts = tuple(jnp.where(clip, x, inf) for x in upper_cuts)
    peak, peak_error = _maximum(c, g, au, e, lo, hi, yl, yu, clip, upper_cuts, steps, series_cutoff)
    affine_peak = jnp.where((yl <= -c) & (-c <= yu), -2 * c / g, inf)
    peak = jnp.where(au != 0, peak, affine_peak)
    peak_error = jnp.where(au != 0, peak_error, 0)
    peak = jnp.where(g != 0, peak, inf)
    reflect = jnp.where(c > 0, -1.0, 1.0).astype(c.dtype)
    tail = e / (1 + e)
    normalizer = jnp.log1p(e)

    def ratio(delta, y):
        return _q_on_form(tail, normalizer, delta, y)[0]

    minimum = -g / al
    lower = jnp.where(
        (g != 0) & (al != 0) & (lo <= minimum) & (minimum <= hi), _inherited(al, tail, reflect), inf
    )
    feasible = (lo <= peak) & (peak <= hi)
    tp = jnp.where(feasible, peak, 0)
    h = au * tp + g
    y = tp * (h * reflect) - jnp.abs(c)
    r = ratio((tp * h) * reflect, y)
    upper = jnp.where(feasible, _coefficient(au, h, r, tail, reflect) + peak_error, -inf)

    lower_cuts = _clip_cuts(g, al, c, yl, yu)
    lower_cuts = tuple(jnp.where(clip, x, inf) for x in lower_cuts)
    # Evaluate the center, box endpoints, clip cuts and stationary points of
    # the constant clip branches, mirroring the Warp slot stream.
    for i in range(16):
        slot = i // 2
        is_upper = (i & 1) != 0
        a = au if is_upper else al
        t = jnp.zeros_like(c)
        level = yu if is_upper else yl
        constant = jnp.asarray(slot == 7)
        active = jnp.asarray(True) if slot != 7 else g != 0
        cut = 3 <= slot < 7
        low_level = slot < 5
        if slot == 0:
            # The center limit must be approached through feasible offsets.
            limit = clip & (lo != hi)
            flat = ((yl < c) | (au >= 0)) & ((yu > c) | (al <= 0))
            pinned = (yu == c) & (a > 0) if is_upper else (yl == c) & (a < 0)
            left_rises = g < 0
            sloped = ((lo < 0) & jnp.where(left_rises, c < yu, c > yl)) | (
                (hi > 0) & jnp.where(left_rises, c > yl, c < yu)
            )
            active = jnp.where(limit, jnp.where(g == 0, flat, sloped), active)
            a = jnp.where(limit & (g == 0) & pinned, 0, a)
        elif slot < 3:
            t = lo if slot == 1 else hi
            active = t != 0
            dl, du = yl - c, yu - c
            ql = t * (al * t + g)
            qu = t * (au * t + g)
            active = active & (~clip | ((ql <= du) & (qu >= dl)))
            constant = clip & ((qu > du) if is_upper else (ql < dl))
        elif cut:
            cuts = upper_cuts if is_upper else lower_cuts
            near = (slot & 1) != 0
            t = (cuts[0] if low_level else cuts[2]) if near else (cuts[1] if low_level else cuts[3])
            level = yl if low_level else yu
            active = t != 0
        if i >= 6:
            active = active & clip
        active = active & (lo <= t) & (t <= hi)
        t = jnp.where(active, t, 1)
        h = a * t + g
        delta = t * h
        y = t * (h * reflect) - jnp.abs(c)
        if cut:
            delta = level - c
            y = level * reflect
        else:
            delta = jnp.where(constant, level - c, delta)
            y = jnp.where(constant, level * reflect, y)
        r = ratio(delta * reflect, y)
        if slot == 7:
            # The derivative vanishes at 2*(S(level)-S(c))/(S'(c)*g).
            slope = _inherited(jnp.ones_like(c), tail, reflect)
            linear = slope * g
            t = (2 * delta) * (delta * r + slope) / linear
            active = (
                active & (t != 0) & (lo <= t) & (t <= hi)
                & (t * (al * t + g) <= delta) & (delta <= t * (au * t + g))
            )
            t = jnp.where(active, t, 1)
        if cut or slot == 7 or 0 < slot < 3:
            inverse = 1 / t
            fixed_h = delta * inverse
            on_level = jnp.asarray(cut) | constant
            h = jnp.where(on_level, fixed_h, h)
            a = jnp.where(constant, ((-t * g + delta) * inverse) * inverse, a)
        bound = _coefficient(a, h, r, tail, reflect)
        # At an opposite-branch cut, the admitted value is a singleton.
        if is_upper or (cut and not low_level):
            upper = jnp.where(active, jnp.maximum(upper, bound), upper)
        if not is_upper or (cut and low_level):
            lower = jnp.where(active, jnp.minimum(lower, bound), lower)
    return lower, upper


def stationary(p):
    """Sharp quadratic coefficient interval of softplus composed with a scalar quadratic."""
    if p.inner.dim != 1 or p.c.dtype not in (jnp.float32, jnp.float64):
        raise ValueError("Sharp Softplus requires one-dimensional float32 or float64 quadratics")
    single = p.c.dtype == jnp.float32
    steps = 15 if single else 30
    series_cutoff = 0.125 if single else 1.0 / 256
    c, g = p.c, p.g[0]
    al, au = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.a[0]))
    lo, hi = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.region[0]))
    yl, yu = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.U))
    nl, nu = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.natural_range))
    valid = (al <= au) & (lo <= 0) & (0 <= hi) & (yl <= c) & (c <= yu)
    clip = (yl > nl) | (yu < nu)
    e = jnp.exp(-jnp.abs(c))
    lower, upper = _candidate_hull(c, g, au, al, e, lo, hi, yl, yu, clip, steps, series_cutoff)
    # Independently cap the maximum by splitting off the affine input
    # (S'' <= 1/4) and using the 1-Lipschitz bound on the quadratic increment.
    # This keeps coarse brackets useful at large scales.
    upper = jnp.minimum(upper, (0.125 * g) * g + jnp.maximum(au, 0))
    return jnp.where(valid, lower, jnp.nan), jnp.where(valid, upper, jnp.nan)
