"""Stationary candidates of a smooth quadratic endpoint branch."""

from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import bisect, preimages


def _crosses(left, right):
    return ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))


def _branch(
    state, c, g, a, lo, hi, yl, yu, upper, linear, ratio, residual, prime,
    curvature_level, derivatives,
):
    steps = 15 if c.dtype == jnp.float32 else 30
    combine = jnp.maximum if upper else jnp.minimum
    direction = 1 if upper else -1
    identity = jnp.full_like(c, -direction * jnp.inf)
    residual = partial(residual, state, c, g, a)
    prime = partial(prime, state, c, g, a)
    vertex = jnp.clip(jnp.where(a != 0, (-0.5 * g) / a, 0), lo, hi)

    def displacement(t):
        return t * (g + a * t)

    def candidate(l, u, active, hull):
        t = 0.5 * l + 0.5 * u
        radius = jnp.maximum(t - l, u - t)
        h = jnp.maximum(jnp.abs(g + a * l), jnp.abs(g + a * u))
        slope = jnp.maximum(jnp.abs(g + (2 * a) * l), jnp.abs(g + (2 * a) * u))
        ml, mu = c + displacement(l), c + displacement(u)
        m2, m3, m4 = derivatives(c, ml, mu)
        da, dh, db = jnp.abs(a) * radius, h * radius, slope * radius
        # b = int_0^1 (1-u) f''(c+u*delta) du. Integrating gives derivative
        # bounds m2/2, m3/6 and m4/12. At any enclosed stationary point
        # R'=0, so half the bound on |R''| times radius² covers its value.
        error = 0.5 * m2 * da * da + ((2 * da * db + da * dh) * h) * (m3 / 6)
        error += (h * db) * (h * db) * (m4 / 24)
        delta = displacement(t)
        h = g + a * t
        value = (ratio(state, delta, c + delta) * h) * h + linear(state, a)
        return combine(hull, jnp.where(active, value + direction * error, identity))

    def solve(l, u, active, hull):
        fl, fu = residual(l), residual(u)
        cross = _crosses(fl, fu)
        left_zero, right_zero = fl == 0, fu == 0
        bl, bu = bisect(residual, l, u, steps, fl >= 0)
        t = jnp.where(left_zero, l, u)
        l = jnp.where(cross, bl, t)
        u = jnp.where(cross, bu, t)
        return candidate(l, u, active & (cross | left_zero | right_zero), hull)

    def isolate(l, u, active, hull):
        fl, fu = prime(l), prime(u)
        cross = _crosses(fl, fu)
        pl, pu = bisect(prime, l, u, steps, fl >= 0)
        pl, pu = jnp.where(cross, pl, u), jnp.where(cross, pu, u)
        # Keep the unresolved N' cut as a band. The surrounding pieces
        # are monotone in N and the band can contain a stationary point.
        hull = candidate(pl, pu, active & cross, hull)
        hull = solve(l, pl, active & (l < pl), hull)
        return solve(pu, u, active & cross & (pu < u), hull)

    def arm(i, hull):
        lo_vertex, hi_vertex = jnp.minimum(vertex, 0), jnp.maximum(vertex, 0)
        left = jnp.where(i == 0, lo, jnp.where(i == 1, lo_vertex, hi_vertex))
        right = jnp.where(i == 0, lo_vertex, jnp.where(i == 1, hi_vertex, hi))
        dl, du = displacement(left), displacement(right)
        rising = dl <= du
        ql, qu = jnp.minimum(dl, du), jnp.maximum(dl, du)
        lower, upper = jnp.maximum(ql, yl - c), jnp.minimum(qu, yu - c)
        active = (left < right) & (lower < upper)
        near = (a == 0) | (rising == ~jnp.signbit(g))

        def offset(delta):
            sl, sr = preimages(g, a, delta)
            t = jnp.where(near, sl, sr)
            return jnp.where(delta == dl, left, jnp.where(delta == du, right, t))

        cut = curvature_level(c, g, a, lower, upper)
        t0, t1, tcut = offset(lower), offset(upper), offset(cut)
        l, u = jnp.minimum(t0, t1), jnp.maximum(t0, t1)
        hull = isolate(l, tcut, active & (l < tcut), hull)
        return isolate(tcut, u, active & (tcut < u), hull)

    return jax.lax.fori_loop(0, 3, arm, identity)


def extrema(center, linear, ratio, residual, prime, curvature_level, derivatives):
    """Bind the smooth branch solver to primitive-local math hooks."""
    def solve(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
        state = center(c)
        hooks = (linear, ratio, residual, prime, curvature_level, derivatives)
        lower = _branch(state, c, g, al, lo, hi, yl, yu, False, *hooks)
        upper = _branch(state, c, g, au, lo, hi, yl, yu, True, *hooks)
        return lower, upper, state

    return solve
