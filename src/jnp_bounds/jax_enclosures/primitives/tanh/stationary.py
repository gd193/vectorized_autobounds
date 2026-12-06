"""Direct sharp scalar quadratic composition for sigmoid and tanh."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import bisect, preimages, transfer
from jnp_bounds.primitive_constants.tanh import _TANH_T_SERIES

from .numerics import change_parts, series_terms


def _center(c):
    e = jnp.exp(-jnp.abs(c))
    den = 1 + e
    return c, e, jnp.copysign((1 - e) / den, -c), e / (den * den)


def _terms(state, d, y):
    """Return b and b' with their common positive tail scale factored out."""
    c, ec, k, m = state
    small = jnp.abs(d) <= 2 * _TANH_T_SERIES
    x = jnp.where(small, 0.5 * d, 0)
    P, A, G = series_terms(x)
    Ap = -G * G - 2 * P
    u = x * G
    den = 1 - k * u
    numerator = A + k * G
    # The tanh addition formula gives b/m=(A+k*G)/(2*(1-k*u)).
    near = 0.5 * numerator / den
    near_prime = 0.25 * ((Ap + k * (A + x * Ap)) * den + numerator * k * (1 - u * u)) / (den * den)

    numerator, scale, denominator = change_parts(0.5 * c, 0.5 * y, 0.5 * d, ec)
    same_tail = (c <= 0) == (y <= 0)
    # Cancel scale analytically, including where both exponentials underflow.
    relative_center = jnp.where(same_tail, jnp.exp(jnp.minimum(jnp.where(c <= 0, -d, d), 0)), ec)
    scaled_slope = relative_center / (1 + ec)**2
    difference = numerator / denominator
    inverse = 1 / jnp.where(small, 1, d)
    secant = difference * inverse
    far = (secant - scaled_slope) * inverse
    far_prime = (secant * (k - scale * difference) - 2 * far) * inverse
    return jnp.where(small, near, far), jnp.where(small, near_prime, far_prime), jnp.where(small, m, scale)


def _ratio(state, d, y):
    b, _, scale = _terms(state, d, y)
    return b * scale


def _linear(state, a):
    return state[3] * a


def _coefficient(state, g, a, h, t, d, y):
    far = jnp.abs(d) > 2 * _TANH_T_SERIES
    c, e, k, p = state
    offset = jnp.where(far, t, 1)
    sign_c = jnp.where(c <= 0, 1, -1)
    sign_y = jnp.where(y <= 0, 1, -1)
    ey = jnp.exp(-jnp.abs(y))
    # Write S(x) as its tail plus its asymptote. At the center the
    # tail is p*(1+e), so combine it with p*g*t before scaling by p.
    factor = (1 + (sign_c * g) * offset) + e
    tail = sign_y * (ey / (1 + ey))
    same = tail - (sign_c * p) * factor
    crosses = ((sign_c - sign_y) * 0.5 - (sign_c * p) * factor) + tail
    direct = (jnp.where(sign_c == sign_y, same, crosses) / offset) / offset

    x = jnp.where(far, 0, 0.5 * d)
    _, A, G = series_terms(x)
    den = 1 - k * x * G
    half_g = 0.5 * g
    half_gh = half_g * h
    # h²/2 - a*x = g*h/2. Split a+k*g*h/2 into
    # a*(1-|k|) + |k|*(a+sign_c*g*h/2), using 1-|k| = 2e/(1+e).
    base = (a + (sign_c * half_g) * g) + (sign_c * half_g) * (a * t)
    base = a * ((2 * e) / (1 + e)) + jnp.abs(k) * base
    near = p * ((base + A * (0.5 * h * h + k * half_gh * x)) / den)
    return jnp.where(far, direct, near)


def _residual(state, g, a, t):
    c = state[0]
    h = g + a * t
    d = t * h
    b, bp, _ = _terms(state, d, c + d)
    return 2 * a * b + h * (h + a * t) * bp


def _tangent(state, y):
    c, e, _, p = state
    w = jnp.exp(y)
    return 1 / (1 + e) - w / (1 + w) - p * (c - y)


def _separator(state, steps):
    """Bracket the unique maximum of M for a positive center."""
    c, e, _, p = state

    def sign(y):
        w = jnp.exp(y)
        B = _tangent(state, y)
        # sign M' = sign((p-S'(y))²*(B+T)-2*B²*S''(y)), T=(c-y)*(p-S'(y)).
        # Divide by exp(-2c) and rescale both terms if y+2c is positive.
        dp = 1 / (1 + e)**2 - jnp.exp(y + c) / (1 + w)**2
        scale = jnp.exp(-jnp.abs(y + 2 * c))
        left = dp * dp * (B + (c - y) * e * dp)
        right = 2 * B * B * (1 - w) / (1 + w)**3
        residual = left * jnp.where(y + 2 * c > 0, scale, 1)
        residual -= right * jnp.where(y + 2 * c > 0, 1, scale)
        return jnp.where(B <= 0, 1, residual)

    # At -2c-5 the sign is positive, including points beyond the tangent
    # intersection. At -c the derivative residual is negative.
    return bisect(sign, -2 * c - 5, -c, steps)


def _select(state, g, a, lo, hi, yl, yu, upper, separator_l, separator_u, steps):
    c = state[0]
    flip = jnp.where(a < 0, -1, 1)
    reverse = g * flip < 0
    state = (c * flip, state[1], state[2] * flip, state[3])
    c = state[0]
    g, a = jnp.abs(g), jnp.abs(a)
    lo, hi = jnp.where(reverse, -hi, lo), jnp.where(reverse, -lo, hi)
    yl, yu = jnp.where(flip < 0, -yu, yl), jnp.where(flip < 0, -yl, yu)
    lo, hi = jnp.where(g == 0, 0, lo), jnp.where(g == 0, jnp.maximum(-lo, hi), hi)
    dl, du = yl - c, yu - c
    quadratic = a != 0
    v = jnp.where(quadratic, -0.5 * g / a, -jnp.inf)
    dv = v * (0.5 * g)
    m = c + dv
    reflected = -2 * c
    right_ref, left_ref = preimages(g, a, reflected)
    vertex_tangent = _tangent(state, m)
    reach_reflected = (m < -c) & quadratic
    low_vertex = (c > 0) & reach_reflected & (vertex_tangent <= 0)
    zero_vertex = (c > 0) & low_vertex & (vertex_tangent == 0) & (g != 0)
    pair = (c > 0) & reach_reflected & ~low_vertex & (g != 0)
    right_split = (c <= 0) | low_vertex | ~quadratic
    left_active = (g != 0) & quadratic & ((c < 0) | low_vertex | pair)

    direction = (1 if upper else -1) * flip
    identity = jnp.full_like(c, -jnp.inf if upper else jnp.inf)
    combine = jnp.maximum if upper else jnp.minimum

    def d(t):
        return t * (g + a * t)

    def update(hull, l, u, take):
        midpoint = 0.5 * l + 0.5 * u
        radius = jnp.maximum(midpoint - l, u - midpoint)
        h = jnp.maximum(jnp.abs(g + a * l), jnp.abs(g + a * u))
        slope = jnp.maximum(jnp.abs(g + 2 * a * l), jnp.abs(g + 2 * a * u))
        da, dh, db = a * radius, h * radius, slope * radius
        y1, y2 = c + d(l), c + d(u)
        distance = jnp.maximum(jnp.minimum(c, jnp.minimum(y1, y2)), -jnp.maximum(c, jnp.maximum(y1, y2)))
        scale = jnp.minimum(0.25, jnp.exp(-distance))
        # |S''|, |S'''|, |S''''| <= scale. Integrating the Taylor ratio
        # and using R'=0 at an omitted root gives the quadratic allowance.
        error = scale * (0.5 * da * da + ((2 * da * db + da * dh) * h) / 6 + (h * db)**2 / 24)
        h = g + a * midpoint
        delta = midpoint * h
        value = _coefficient(state, g, a, h, midpoint, delta, c + delta)
        return combine(hull, jnp.where(take, (value + direction * error) * flip, identity))

    def solve(hull, l, u, active, left_arm):
        l = jnp.where(active, l, 0)
        u = jnp.where(active, u, 0)

        def residual(t):
            return _residual(state, g, a, t)

        fl, fu = residual(l), residual(u)
        fl = jnp.where(zero_vertex & ~left_arm & (l == v), -1, fl)
        fu = jnp.where(zero_vertex & left_arm & (u == v), 1, fu)
        crossed = ((fl > 0) & (fu < 0)) | ((fl < 0) & (fu > 0))
        zl, zu = bisect(residual, l, u, steps, fl >= 0)
        endpoint = jnp.where(fl == 0, l, u)
        return update(
            hull, jnp.where(crossed, zl, endpoint), jnp.where(crossed, zu, endpoint),
            active & (l < u) & (crossed | (fl == 0) | (fu == 0)),
        )

    def clip_arm(l, u, left_arm):
        sl, su = d(l), d(u)
        lo_d, hi_d = (su, sl) if left_arm else (sl, su)
        active = (l <= u) & (lo_d <= du) & (dl <= hi_d)
        if left_arm:
            l = jnp.where(sl > du, preimages(g, a, du)[1], l)
            u = jnp.where(su < dl, preimages(g, a, dl)[1], u)
        else:
            l = jnp.where(sl < dl, preimages(g, a, dl)[0], l)
            u = jnp.where(su > du, preimages(g, a, du)[0], u)
        return l, u, active

    tstar = -g / a
    hull = jnp.where(quadratic & (g != 0) & (lo <= tstar) & (tstar <= hi), _linear(state, a) * flip, identity)
    hull = update(hull, v, v, zero_vertex & (lo <= v) & (v <= hi) & (yl <= m) & (m <= yu))
    ll, lu, active = clip_arm(lo, jnp.minimum(v, hi), True)
    active &= left_active
    # The left arm reverses argument order. The separator band may contain
    # both roots, even if the residual signs at its ends agree.
    near = preimages(g, a, jnp.minimum(jnp.maximum(separator_l - c, dv), reflected))[1]
    far = preimages(g, a, jnp.minimum(jnp.maximum(separator_u - c, dv), reflected))[1]
    ll = jnp.where(pair, jnp.maximum(ll, left_ref), ll)
    left_cut = jnp.where(pair, jnp.clip(far, ll, lu), lu)
    right_cut = jnp.where(pair, jnp.clip(near, ll, lu), lu)
    hull = update(hull, left_cut, right_cut, active & pair & (left_cut < right_cut))
    hull = solve(hull, ll, left_cut, active, jnp.asarray(True))
    hull = solve(hull, right_cut, lu, active & pair, jnp.asarray(True))

    rl, ru, active = clip_arm(jnp.maximum(v, lo), hi, False)
    active &= quadratic | (g != 0)
    cut = jnp.where(right_split, jnp.clip(right_ref, rl, ru), ru)
    hull = solve(hull, rl, cut, active, jnp.asarray(False))
    return solve(hull, cut, ru, active & right_split, jnp.asarray(False))


def _extrema(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
    state = _center(c)
    steps = 15 if c.dtype == jnp.float32 else 30
    sl, su = _separator(_center(jnp.abs(c)), steps)
    lower = _select(state, g, al, lo, hi, yl, yu, False, sl, su, steps)
    upper = _select(state, g, au, lo, hi, yl, yu, True, sl, su, steps)
    return lower, upper, state


def stationary(p, *, argument_scale=1, image_scale=1):
    return transfer(
        p, _linear, _ratio, _extrema, evaluate=_coefficient,
        argument_scale=argument_scale, image_scale=image_scale,
    )
