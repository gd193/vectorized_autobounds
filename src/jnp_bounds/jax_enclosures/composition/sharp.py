"""Shared degree-two scalar composition geometry and candidate hull."""

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia

_INF = jnp.inf


def bisect(residual, lo, hi, steps, left_positive=True):
    """Keep the sign-changing bracket, including a zero at either end."""
    def halve(_, bracket):
        l, u = bracket
        mid = 0.5 * l + 0.5 * u
        left = (residual(mid) >= 0) == left_positive
        return jnp.where(left, mid, l), jnp.where(left, u, mid)

    return jax.lax.fori_loop(0, steps, halve, (lo, hi))


def everywhere(c, lower, upper):
    return jnp.ones_like(c, dtype=bool)


def uncapped(g, au, upper):
    return upper


def preimages(g, a, delta):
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
    lower = preimages(g, a, yl - c)
    upper = preimages(g, a, yu - c)
    return (*lower, *upper)



def _candidate_hull(
    state, c, g, al, au, lo, hi, yl, yu, clip, lower_cuts, upper_cuts, lower, upper,
    linear, ratio, evaluate, cap, increasing, valid,
):
    # Evaluate the center, box endpoints, clip cuts and stationary points of
    # the constant clip branches, mirroring the Warp slot stream.
    for i in range(16):
        slot = i // 2
        upper_argument = (i & 1) != 0
        a = au if upper_argument else al
        t = jnp.zeros_like(c)
        level = yu if upper_argument else yl
        constant = jnp.asarray(slot == 7)
        active = jnp.asarray(True) if slot != 7 else g != 0
        cut = 3 <= slot < 7
        low_level = slot < 5
        if slot == 0:
            # The center limit must be approached through feasible offsets.
            limit = clip & (lo != hi)
            flat = ((yl < c) | (au >= 0)) & ((yu > c) | (al <= 0))
            pinned = (yu == c) & (a > 0) if upper_argument else (yl == c) & (a < 0)
            left_rises = g < 0
            sloped = ((lo < 0) & jnp.where(left_rises, c < yu, c > yl)) | (
                (hi > 0) & jnp.where(left_rises, c > yl, c < yu)
            )
            active = (yl <= c) & (c <= yu) & jnp.where(limit, jnp.where(g == 0, flat, sloped), active)
            a = jnp.where(limit & (g == 0) & pinned, 0, a)
        elif slot < 3:
            t = lo if slot == 1 else hi
            active = t != 0
            dl, du = yl - c, yu - c
            ql = t * (al * t + g)
            qu = t * (au * t + g)
            active = active & (~clip | ((ql <= du) & (qu >= dl)))
            constant = clip & ((qu > du) if upper_argument else (ql < dl))
        elif cut:
            cuts = upper_cuts if upper_argument else lower_cuts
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
        y = t * h + c
        if cut:
            delta = level - c
            y = level
        else:
            delta = jnp.where(constant, level - c, delta)
            y = jnp.where(constant, level, y)
        if slot == 7:
            r = ratio(state, delta, y)
            # The derivative vanishes at 2*(f(level)-f(c))/(f'(c)*g).
            slope = linear(state, jnp.ones_like(c))
            prefix_slope = slope * g
            t = (2 * delta) * (delta * r + slope) / prefix_slope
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
        bound = evaluate(state, g, a, h, t, delta, y)
        # At an opposite-branch cut, the admitted value is a singleton.
        upper_bound = upper_argument == increasing
        singleton = cut and (upper_argument == low_level)
        upper = jnp.where(active & (upper_bound | singleton), jnp.maximum(upper, bound), upper)
        lower = jnp.where(active & (~jnp.asarray(upper_bound) | singleton), jnp.minimum(lower, bound), lower)
    return jnp.where(valid, lower, jnp.nan), jnp.where(valid, cap(g, au, upper), jnp.nan)


def transfer(
    p, linear, ratio, stationary, *, evaluate=None, cap=uncapped, domain=everywhere,
    increasing=True, argument_scale=1, image_scale=1, bands=1, partition=None,
):
    """Fold private stationary extrema into the admitted endpoint and clip hull.

    The stationary hook returns the two bounds and the primitive's center
    state for linear(state, a) and ratio(state, delta, y). The optional
    evaluation hook computes the composed coefficient at one candidate.
    Positive scales let affinely related primitives use the same hooks.
    A partition supplies monotone bands with shared boundaries at turning levels.
    """
    if evaluate is None:
        def evaluate(state, g, a, h, t, delta, y):
            return ratio(state, delta, y) * h * h + linear(state, a)

    if p.inner.dim != 1 or p.c.dtype not in (jnp.float32, jnp.float64):
        raise ValueError("Sharp scalar composition requires one-dimensional float32 or float64 quadratics")
    c, g = p.c, p.g[0]
    al, au = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.a[0]))
    lo, hi = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.region[0]))
    yl, yu = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.U))
    nl, nu = (jnp.broadcast_to(x, c.shape) for x in ia.endpoints(p.natural_range))
    valid = (al <= au) & (lo <= 0) & (0 <= hi) & (yl <= c) & (c <= yu)
    clip = (yl > nl) | (yu < nu)
    c, g, al, au, yl, yu = (argument_scale * x for x in (c, g, al, au, yl, yu))
    valid &= domain(c, yl, yu)
    if partition is None:
        def partition(c, yl, yu, band):
            return yl, yu, increasing

    lower = jnp.full_like(c, _INF)
    upper = jnp.full_like(c, -_INF)
    for band in range(bands):
        bl, bu, rises = partition(c, yl, yu, band)
        restrict = clip | (bl > yl) | (bu < yu)
        lower_cuts = tuple(jnp.where(restrict, t, _INF) for t in _clip_cuts(g, al, c, bl, bu))
        upper_cuts = tuple(jnp.where(restrict, t, _INF) for t in _clip_cuts(g, au, c, bl, bu))
        amin, amax = jnp.where(rises, al, au), jnp.where(rises, au, al)
        high_cuts = tuple(jnp.where(rises, u, l) for l, u in zip(lower_cuts, upper_cuts, strict=True))
        low, high, state = stationary(c, g, amin, amax, lo, hi, bl, bu, restrict, high_cuts)
        low, high = _candidate_hull(
            state, c, g, al, au, lo, hi, bl, bu, restrict, lower_cuts, upper_cuts, low, high,
            linear, ratio, evaluate, cap, rises, bl <= bu,
        )
        lower = jnp.where(bl <= bu, jnp.minimum(lower, low), lower)
        upper = jnp.where(bl <= bu, jnp.maximum(upper, high), upper)
    return jnp.where(valid, image_scale * lower, jnp.nan), jnp.where(valid, image_scale * upper, jnp.nan)
