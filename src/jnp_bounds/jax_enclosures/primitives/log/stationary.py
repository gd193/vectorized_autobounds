"""Sharp scalar quadratic composition for log on the positive branch."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import transfer
from jnp_bounds.jax_enclosures.composition.sharp_roots import extrema
from jnp_bounds.jax_enclosures.primitives.log.enclosures import _atanh_series
from jnp_bounds.primitive_constants.log import _LOG_T_HIGH, _LOG_T_LOW


def _factors(c, delta, y):
    """Dimensionless second remainder ratio and its derivative."""
    x = delta / c
    small = (_LOG_T_LOW <= x) & (x <= _LOG_T_HIGH)
    m, tail = _atanh_series(jnp.where(small, x, 0), 3)
    b = jnp.where(small, x, 0) * tail - m
    # L'_2(x) = 1/(1+x) - 2*L_3(x), and L_3 = m/2 + tail.
    bp = c / y - (m + 2 * tail)
    u = jnp.where(small, 1, x)
    far = (jnp.log(y / c) / u - 1) / u
    far_prime = (-c / y - 2 * far) / u
    return jnp.where(small, b, far), jnp.where(small, bp, far_prime)


def _linear(c, a):
    return a / c


def _ratio(c, delta, y):
    b, _ = _factors(c, delta, y)
    return (b / c) / c


def _residual(state, c, g, a, t):
    h = g + a * t
    delta = t * h
    b, bp = _factors(c, delta, c + delta)
    return h * (2 * a * b + (h / c) * (h + a * t) * bp)


def _prime(state, c, g, a, t):
    h = g + a * t
    # q² N'/t². The reverse second remainder ratio of f' = 1/y is 1/(q² c).
    return g * h * (h / c) - a * (3 * g + (4 * a) * t)


def _curvature(c, g, a, lo, hi):
    # L(q)=3a*q gives the eligible argument displacement 3c-g²/a.
    cut = 3 * c - g * (g / a)
    return jnp.where((a > 0) & (lo < cut) & (cut < hi), cut, hi)


def _derivatives(c, lo, hi):
    # |log^(k)(y)| = (k-1)!/y**k, largest at the smallest argument.
    inverse = 1 / jnp.minimum(c, jnp.minimum(lo, hi))
    squared = inverse * inverse
    return squared, 2 * squared * inverse, 6 * squared * squared


def _domain(c, yl, yu):
    return yl > 0


_EXTREMA = extrema(lambda c: c, _linear, _ratio, _residual, _prime, _curvature, _derivatives)


def stationary(p):
    return transfer(p, _linear, _ratio, _EXTREMA, domain=_domain)
