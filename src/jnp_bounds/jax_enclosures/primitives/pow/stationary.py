"""Sharp scalar quadratic composition for reciprocal on a nonzero branch."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.sharp import transfer


def _linear(c, a):
    return (-a / c) / c


def _ratio(c, delta, y):
    return ((1 / c) / c) / y


def _domain(c, yl, yu):
    return (yl > 0) | (yu < 0)


def _branch(c, g, a, lo, hi, yl, yu, upper):
    identity = -jnp.inf if upper else jnp.inf
    first = -g / a
    first_valid = (a != 0) & (first != 0) & (lo <= first) & (first <= hi) & (yl <= c) & (c <= yu)
    bound = jnp.where(first_valid, _linear(c, a), identity)

    # R'(t) has numerator (at+s)(2ca-s²-sat). The first root has y=c.
    # At the second root R(t)=a*s²/(c²*(4ac-s²)).
    ac2 = (2 * a) * c
    s2 = g * g
    second = ((ac2 - s2) / g) / a
    y = c + second * (g + a * second)
    valid = (a != 0) & (g != 0) & (second != 0)
    valid &= (lo <= second) & (second <= hi) & (yl <= y) & (y <= yu)
    value = ((a / c) / c) * (s2 / (2 * ac2 - s2))
    combine = jnp.maximum if upper else jnp.minimum
    return combine(bound, jnp.where(valid, value, identity))


def _extrema(c, g, al, au, lo, hi, yl, yu, clip, upper_cuts):
    return _branch(c, g, au, lo, hi, yl, yu, False), _branch(c, g, al, lo, hi, yl, yu, True), c


def stationary(p, **params):
    return transfer(p, _linear, _ratio, _extrema, domain=_domain, increasing=False)
