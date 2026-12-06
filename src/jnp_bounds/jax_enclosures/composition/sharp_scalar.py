"""Stationary-point transfer for scalar quadratic enclosures."""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.polynomial_roots import bracketed_root, real_roots
from jnp_bounds.types import Interval, MixedIntervalPolynomial


@dataclass(frozen=True)
class StationaryHooks:
    """Primitive math on the admitted argument domain.

    levels returns the argument roots of (g² + 4a(y-c)) f'''(y) + 6a f''(y).
    jets returns (f'', f''') and small_step selects the local quadrature domain.
    slope_change computes f'(y)-f'(c) outside that domain, and slope returns
    an outward enclosure of f'(c). ratio encloses the quadratic remainder
    ratio using the explicit displacement from c.
    """

    levels: Callable
    jets: Callable
    small_step: Callable
    slope_change: Callable
    slope: Callable
    ratio: Callable


def _divide(x, y):
    return x / jnp.where(y == 0, 1, y)


def curvature_levels(log_curvature):
    """Make a level solver for a decreasing f'''/f'' on the admitted interval."""

    def levels(c, g, a, lo, hi):
        scale = jnp.maximum(jnp.abs(g), jnp.sqrt(jnp.abs(a)))
        a_scaled = _divide(_divide(a, scale), scale)
        g_scaled = _divide(g, scale)

        def equation(y):
            length = jnp.maximum(0, g_scaled**2 / 6 + (2 / 3) * a_scaled * (y - c))
            r = log_curvature(y)
            r = jnp.where(a > 0, jnp.minimum(0, r), jnp.where(a < 0, jnp.maximum(0, r), r))
            weighted = jnp.where(length == 0, 0, length * r)
            return weighted + a_scaled

        left, right, valid = bracketed_root(equation, lo, hi)
        return jnp.where(valid & (scale > 0), 0.5 * left + 0.5 * right, jnp.nan)[None]

    return levels


def _preimages(c, g, a, levels, lo, hi):
    """Two offset slots per level, with NaN for absent preimages."""
    d, e, b = jnp.broadcast_arrays(c - levels, g, a)
    return real_roots(jnp.stack((d, e, b)), domain=(lo, hi)).roots[:2]


def _cuts(lo, hi, *interior):
    # Invalid cuts become duplicate upper boundaries, which never form a piece.
    points = jnp.concatenate((lo[None], hi[None], *interior), axis=0)
    return jnp.sort(jnp.where((lo <= points) & (points <= hi), points, hi), axis=0)


# Four-point Gauss-Legendre on [0,1]. Used for the signs of stationary
# residuals near the center, where the direct formulas lose powers of t.
_NODES = (0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262)
_WEIGHTS = (0.17392742256872693, 0.32607257743127307, 0.32607257743127307, 0.17392742256872693)


def _residual(hooks, c, g, a, t, *, first_derivative):
    """N'/t² or N/t³, extended to zero without canceling the lower jet."""
    h = g + a * t
    delta = t * h
    y = c + delta
    tangent = g + 2 * a * t
    scale = jnp.maximum(jnp.maximum(jnp.abs(tangent), jnp.abs(h)), jnp.sqrt(jnp.abs(a)))
    hs, ts = _divide(h, scale), _divide(tangent, scale)
    a_scaled = _divide(_divide(a, scale), scale)
    small = hooks.small_step(c, delta)
    delta_local = jnp.where(small, delta, 0)
    delta_far = jnp.where(small, 1, delta)
    shape = (-1,) + (1,) * delta.ndim
    u = jnp.asarray(_NODES, c.dtype).reshape(shape)
    w = jnp.asarray(_WEIGHTS, c.dtype).reshape(shape)
    f2, f3 = hooks.jets(c + u * delta_local)
    s = jnp.sum(w * f2, axis=0)
    change = hooks.slope_change(c, y) / delta_far
    if first_derivative:
        # (f''(y)-s)/delta = integral_0^1 u f'''(c+u*delta) du.
        correction = jnp.sum(w * u * f3, axis=0)
        far_f2, _ = hooks.jets(y)
        far = (far_f2 - change) / delta_far
        s = jnp.where(small, s, change)
        return a_scaled * (ts + 2 * hs) * s + ts**2 * hs * jnp.where(small, correction, far)
    # (s-2*ratio)/delta = integral_0^1 u*(1-u) f'''(c+u*delta) du.
    correction = jnp.sum(w * u * (1 - u) * f3, axis=0)
    bounds = hooks.ratio(c, y, delta)
    far = (change - (bounds.lower + bounds.upper)) / delta_far
    s = jnp.where(small, s, change)
    return jnp.sign(h) * (a_scaled * s + hs**2 * jnp.where(small, correction, far))


def _quadratic_values(hooks, c, g, a, lo, hi, yl, yu, clip_roots):
    """Hull candidates for both quadratic endpoint branches in parallel."""
    vertex = jnp.where(a != 0, -0.5 * _divide(g, a), jnp.nan)
    zero = jnp.zeros_like(a)
    levels = hooks.levels(c, g, a, yl, yu)
    critical = _preimages(c, g, a, levels, lo, hi).reshape((-1, *a.shape))
    cuts = _cuts(lo, hi, zero[None], vertex[None], critical, clip_roots)

    def displacement(t):
        return t * (g + a * t)

    left, right = cuts[:-1], cuts[1:]
    middle = 0.5 * left + 0.5 * right
    # Compare offsets in argument space before adding c. This distinguishes
    # motion away from an active clip boundary even when c + delta rounds to c.
    dl, du = yl - c, yu - c
    inside = (dl <= displacement(middle)) & (displacement(middle) <= du) & (left < right)

    boundaries = jnp.concatenate(
        (jnp.where(inside, left, jnp.nan), jnp.where(inside, right, jnp.nan))
    )
    # Include isolated intersections (e.g. a range pinned at a quadratic vertex).
    edges = jnp.stack((lo, hi, vertex))
    delta = displacement(edges)
    edge_valid = (lo <= edges) & (edges <= hi) & (dl <= delta) & (delta <= du)
    point_box = (lo == 0) & (hi == 0) & (dl <= 0) & (du >= 0)
    edge_valid &= (edges != 0) | point_box

    def roots(first_derivative, lower, upper, active):
        def residual(t):
            return _residual(hooks, c, g, a, t, first_derivative=first_derivative)

        l, r, hit = bracketed_root(
            residual, jnp.where(active, lower, 0), jnp.where(active, upper, 0)
        )
        return l, r, hit & active

    dl_root, du_root, hit = roots(True, left, right, inside)
    # A bracket spans at most adjacent floating-point offsets. Keep its two
    # ends as candidates and split the monotone search on either side.
    split_l = jnp.where(hit, dl_root, right)
    split_u = jnp.where(hit, du_root, right)
    l, r, found = roots(
        False,
        jnp.concatenate((left, split_u)),
        jnp.concatenate((split_l, right)),
        jnp.concatenate((inside, inside & (split_u < right))),
    )
    candidates = jnp.concatenate(
        (
            boundaries,
            jnp.where(edge_valid, edges, jnp.nan),
            jnp.where(clip_roots != 0, clip_roots, jnp.nan),
            jnp.where(hit, dl_root, jnp.nan),
            jnp.where(hit, du_root, jnp.nan),
            jnp.where(found, l, jnp.nan),
            jnp.where(found, r, jnp.nan),
        )
    )
    active = jnp.isfinite(candidates)
    t = jnp.where(active, candidates, 0)
    h = ia.add(ia.multiply(ia.from_point(a), t), g)
    delta = displacement(t)
    curve = hooks.ratio(c, jnp.clip(c + delta, yl, yu), delta)
    inherited = ia.multiply(hooks.slope(c), a)
    bound = ia.add(ia.multiply(ia.multiply(curve, h), h), inherited)
    return bound, active


def _constant_values(ratio, slope, c, g, a, lo, hi, yl, yu, levels):
    """Box endpoints and explicit interior stationary offsets of constant levels."""
    delta = levels - c
    curve = ratio(c, levels, delta)
    # f(y)-f(c) = delta*(f'(c)+delta*ratio). The nonzero stationary
    # offset is 2*(f(y)-f(c))/(f'(c)*g).
    mid_ratio = 0.5 * curve.lower + 0.5 * curve.upper
    mid_slope = 0.5 * slope.lower + 0.5 * slope.upper
    lin = mid_slope * g
    root = _divide(2 * delta * (mid_slope + delta * mid_ratio), lin)
    root = jnp.where(lin != 0, root, jnp.nan)
    t = jnp.stack(jnp.broadcast_arrays(lo, hi, root))
    ql = t * (g + a[0] * t)
    qu = t * (g + a[1] * t)
    active = (
        (lo <= t)
        & (t <= hi)
        & (t != 0)
        & (ql <= delta)
        & (delta <= qu)
        & (yl <= levels)
        & (levels <= yu)
    )
    safe = jnp.where(active, t, 1)
    inverse = ia.reciprocal(ia.from_point(safe))
    h = ia.multiply(ia.subtract(ia.from_point(levels), c), inverse)
    coeff = ia.multiply(ia.subtract(h, g), inverse)
    bound = ia.add(ia.multiply(ia.multiply(curve, h), h), ia.multiply(slope, coeff))
    return bound, active


def _hull(values, valid, axes):
    lower = jnp.min(jnp.where(valid, values.lower, jnp.inf), axis=axes)
    upper = jnp.max(jnp.where(valid, values.upper, -jnp.inf), axis=axes)
    return lower, upper


def sharp_scalar(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=Interval)
    hooks = math.hooks.stationary(**math.params)
    fixed = nodes.fixed(native, p, 2)
    c, g = p.c, p.g[0]
    a = jnp.stack(ia.endpoints(p.a[0]))
    lo, hi = jnp.broadcast_arrays(*ia.endpoints(p.region[0]), c)[:2]
    yl, yu = jnp.broadcast_arrays(*ia.endpoints(p.U), c)[:2]
    clip = jnp.stack((yl, yu)) if Y is not None else jnp.empty((0, *c.shape), c.dtype)
    clip_roots = (
        _preimages(c, g, a, clip[:, None], lo, hi).reshape((-1, *a.shape))
        if Y is not None
        else jnp.empty((0, *a.shape), c.dtype)
    )
    values, valid = _quadratic_values(
        hooks,
        c,
        g,
        a,
        jnp.broadcast_to(lo, a.shape),
        jnp.broadcast_to(hi, a.shape),
        yl,
        yu,
        clip_roots,
    )
    lower, upper = _hull(values, valid, (0, 1))
    if Y is not None:
        constant, active = _constant_values(hooks.ratio, hooks.slope(c), c, g, a, lo, hi, yl, yu, clip)
        cl, cu = _hull(constant, active, (0, 1))
        lower, upper = jnp.minimum(lower, cl), jnp.maximum(upper, cu)

    valid = (
        nodes.finite(p.U)
        & (yl <= yu)
        & jnp.isfinite(lo)
        & jnp.isfinite(hi)
        & (lo <= hi)
        & jnp.isfinite(c)
        & jnp.isfinite(g)
        & jnp.all(jnp.isfinite(fixed), axis=0)
        & jnp.all(jnp.isfinite(a), axis=0)
        & (a[0] <= a[1])
        & (lower <= upper)
    )
    top = nodes.mask(Interval(lower[None], upper[None]), valid)
    return MixedIntervalPolynomial(fixed, top, dim=1), p.U
