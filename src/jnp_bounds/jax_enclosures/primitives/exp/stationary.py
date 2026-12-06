"""Sharp scalar quadratic composition for exp."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import transfer
from jnp_bounds.jax_enclosures.composition.sharp_roots import extrema
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants.exp import _EXP_T_SERIES, _series


def _factors(d):
    """b and b' divided by exp(c), or exp(c+d) on the positive direct branch."""
    small = jnp.abs(d) <= _EXP_T_SERIES
    positive = d > _EXP_T_SERIES
    x = jnp.where(small, d, 0)
    b = _horner(_series(2, d.dtype), x)
    bp = b - 2 * _horner(_series(3, d.dtype), x)
    t = jnp.where(small, 2, d)
    scale = jnp.exp(-jnp.abs(t))
    my, mc = jnp.where(positive, 1, scale), jnp.where(positive, scale, 1)
    inverse = 1 / t
    g = (1 - scale) * jnp.abs(inverse)
    far = (g - mc) * inverse
    twice_inv = 2 * inverse
    far_prime = ((my * (1 - twice_inv) + mc * (1 + twice_inv)) * inverse) * inverse
    return jnp.where(small, b, far), jnp.where(small, bp, far_prime)


def _ratio(c, d, y):
    b, _ = _factors(d)
    scale = jnp.exp(0.5 * jnp.where(d > _EXP_T_SERIES, y, c))
    return (scale * b) * scale


def _linear(c, a):
    return jnp.exp(c) * a


def _residual(state, c, g, a, t):
    h = g + a * t
    b, bp = _factors(t * h)
    return h * (2 * a * b + h * (h + a * t) * bp)


def _prime(state, c, g, a, t):
    h = g + a * t
    d = t * h
    backward, _ = _factors(-d)
    # N'/t² = a*(3s+4at)*f''(q) + s*h²*b_{f',q}(c).
    weight = jnp.exp(jnp.minimum(d, 0))
    return (a * (3 * g + (4 * a) * t)) * jnp.where(d < -_EXP_T_SERIES, weight, 1) + g * h * h * backward


def _curvature(c, g, a, lo, hi):
    # r=1, so L(q)=-6a is linear in the argument displacement.
    level = ((-6 * a) - g * g) / (4 * a)
    cut = jnp.where((a < 0) & (lo < level) & (level < hi), level, hi)
    return cut


def _derivatives(c, lo, hi):
    bound = jnp.exp(jnp.maximum(c, jnp.maximum(lo, hi)))
    return bound, bound, bound


_EXTREMA = extrema(lambda c: c, _linear, _ratio, _residual, _prime, _curvature, _derivatives)


def stationary(p):
    return transfer(p, _linear, _ratio, _EXTREMA)
