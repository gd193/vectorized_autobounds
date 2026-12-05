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
    an outward enclosure of f'(c). An analytic offsets hook can supply the
    stationary offsets directly. A quadratic hook can exploit a factored
    branch quotient specific to the primitive.
    """

    levels: Callable
    jets: Callable
    small_step: Callable
    slope_change: Callable
    slope: Callable
    valid: Callable | None = None
    turns: tuple[float, ...] = ()
    ratio: Callable | None = None
    offsets: Callable | None = None
    quadratic: Callable | None = None
    fourth_bound: Callable | None = None


def _divide(x, y):
    return x / jnp.where(y == 0, 1, y)


def curvature_levels(log_curvature, poles=()):
    """Make a level solver from a decreasing f'''/f'' on each curvature interval."""

    def levels(c, g, a, lo, hi):
        bounds = [
            jnp.full_like(c, -jnp.inf),
            *[jnp.full_like(c, x) for x in poles],
            jnp.full_like(c, jnp.inf),
        ]
        bottom, top = jnp.stack(bounds[:-1]), jnp.stack(bounds[1:])
        bottom, top = bottom[:, None], top[:, None]
        lo = jnp.maximum(lo, bottom)
        hi = jnp.minimum(hi, top)
        scale = jnp.maximum(jnp.abs(g), jnp.sqrt(jnp.abs(a)))
        a_scaled = _divide(_divide(a, scale), scale)
        g_scaled = _divide(g, scale)

        def equation(y):
            length = jnp.maximum(0, g_scaled**2 / 6 + (2 / 3) * a_scaled * (y - c))
            r = log_curvature(y)
            # At a simple curvature zero the two intervals use opposite
            # one-sided limits. The stored pole may round to either side.
            r = jnp.where(y == bottom, jnp.inf, jnp.where(y == top, -jnp.inf, r))
            r = jnp.where(a > 0, jnp.minimum(0, r), jnp.where(a < 0, jnp.maximum(0, r), r))
            weighted = jnp.where(length == 0, 0, length * r)
            return weighted + a_scaled

        left, right, valid = bracketed_root(equation, lo, hi)
        return jnp.where(valid & (scale > 0), 0.5 * left + 0.5 * right, jnp.nan)

    return levels


def relative_levels(beta):
    """Closed-form levels when f'''(y)/f''(y) = beta/y."""

    def levels(c, g, a, lo, hi):
        denom = (4 * beta + 6) * a
        # beta=0 is the constant-curvature case; y=0 after clearing
        # denominators is extraneous. An identically zero equation needs no cut.
        level = beta * (4 * a * c - g * g) / jnp.where(denom != 0, denom, 1)
        return jnp.where(
            (beta != 0) & (denom != 0) & (lo <= level) & (level <= hi), level, jnp.nan
        )[None]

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


def _residual(hooks, ratio, c, g, a, t, *, first_derivative):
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
    bounds = ratio(c, y, delta)
    far = (change - (bounds.lower + bounds.upper)) / delta_far
    s = jnp.where(small, s, change)
    return jnp.sign(h) * (a_scaled * s + hs**2 * jnp.where(small, correction, far))


def _curve_from_displacement(hooks, ratio, c, h, t, delta, yl, yu):
    if hooks.fourth_bound is None:
        return ratio(c, jnp.clip(c + delta, yl, yu), delta)

    displacement = ia.multiply(h, t)
    ends = jnp.stack(ia.endpoints(displacement))
    values = ratio(c, c + ends, ends)
    argument = ia.add(displacement, c)
    lower, upper = jnp.minimum(c, argument.lower), jnp.maximum(c, argument.upper)
    fourth = hooks.fourth_bound(lower, upper)
    # rho(c,d)=integral_0^1 (1-u) f''(c+u*d) du gives |rho''|<=M/12.
    # Linear interpolation over a displacement interval of width w then
    # has error at most M*w²/96. Use 1/64 to cover the error-bound arithmetic.
    # Multiplying by the curvature first avoids squaring a large width.
    width = ia.upper(ia.subtract(ia.from_point(displacement.upper), displacement.lower))
    error = ((fourth / 64) * width) * width
    return ia.add(
        Interval(jnp.min(values.lower, axis=0), jnp.max(values.upper, axis=0)),
        Interval(-error, error),
    )


def _quadratic_values(hooks, ratio, c, g, a, lo, hi, yl, yu, clip_levels, turning_levels):
    """Hull candidates for both quadratic endpoint branches in parallel."""
    vertex = jnp.where(a != 0, -0.5 * _divide(g, a), jnp.nan)
    zero = jnp.zeros_like(a)
    if hooks.offsets is None:
        levels = hooks.levels(c, g, a, yl, yu)
        critical = _preimages(c, g, a, levels, lo, hi).reshape((-1, *a.shape))
    else:
        critical = hooks.offsets(c, g, a)
    cuts = _cuts(lo, hi, zero[None], vertex[None], critical, clip_levels, turning_levels)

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

    candidates = (
        boundaries,
        jnp.where(edge_valid, edges, jnp.nan),
        jnp.where(clip_levels != 0, clip_levels, jnp.nan),
        jnp.where(turning_levels != 0, turning_levels, jnp.nan),
    )
    if hooks.offsets is None:

        def roots(first_derivative, lower, upper, active):
            def residual(t):
                return _residual(hooks, ratio, c, g, a, t, first_derivative=first_derivative)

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
        candidates += (
            jnp.where(hit, dl_root, jnp.nan),
            jnp.where(hit, du_root, jnp.nan),
            jnp.where(found, l, jnp.nan),
            jnp.where(found, r, jnp.nan),
        )
    candidates = jnp.concatenate(candidates)
    active = jnp.isfinite(candidates)
    t = jnp.where(active, candidates, 0)
    if hooks.quadratic is not None:
        return hooks.quadratic(c, g, a, t, yl, yu), active
    h = ia.add(ia.multiply(ia.from_point(a), t), g)
    delta = displacement(t)
    curve = _curve_from_displacement(hooks, ratio, c, h, t, delta, yl, yu)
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
    # The spec is the authoritative degree-two ratio; a provider can supply
    # the same evaluator with an explicit displacement when it supports one.
    spec = math.binding.provider.jax.spec(2)

    def ratio(c, y, delta):
        if hooks.ratio is not None:
            return hooks.ratio(c, y, delta)
        return spec.ratio(c, y, **math.params)

    clip = jnp.stack((yl, yu)) if Y is not None else jnp.empty((0, *c.shape), c.dtype)
    turns = jnp.broadcast_to(
        jnp.asarray(hooks.turns, c.dtype).reshape((-1,) + (1,) * c.ndim),
        (len(hooks.turns), *c.shape),
    )
    turns = jnp.where((yl <= turns) & (turns <= yu), turns, jnp.nan)
    clip_roots, turn_roots = (
        _preimages(c, g, a, levels[:, None], lo, hi).reshape((-1, *a.shape))
        if levels.shape[0]
        else jnp.empty((0, *a.shape), c.dtype)
        for levels in (clip, turns)
    )
    values, valid = _quadratic_values(
        hooks,
        ratio,
        c,
        g,
        a,
        jnp.broadcast_to(lo, a.shape),
        jnp.broadcast_to(hi, a.shape),
        yl,
        yu,
        clip_roots,
        turn_roots,
    )
    lower, upper = _hull(values, valid, (0, 1))
    levels = jnp.concatenate((clip, turns))
    if levels.shape[0]:
        constant, active = _constant_values(ratio, hooks.slope(c), c, g, a, lo, hi, yl, yu, levels)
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
    if hooks.valid is not None:
        valid &= hooks.valid(p, native, fixed)
    top = nodes.mask(Interval(lower[None], upper[None]), valid)
    return MixedIntervalPolynomial(fixed, top, dim=1), p.U
