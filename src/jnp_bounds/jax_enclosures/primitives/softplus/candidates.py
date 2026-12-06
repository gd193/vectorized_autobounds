"""Softplus path hooks and convex quadratic candidate."""

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import PathHooks, elemental_remainder
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import softplus_secant


def slope(V, U, *, like):
    vlo, vhi = ia.endpoints(V)
    ulo, uhi = ia.endpoints(U)
    return ia.from_endpoints(softplus_secant(vlo, ulo), softplus_secant(vhi, uhi), like=like)


def curvature(enclose, c, domain):
    raw = elemental_remainder(enclose, c, domain)
    cap = ia.from_endpoints(jnp.zeros_like(c), jnp.full_like(c, 0.125), like=raw)
    return ia.intersect(raw, cap)


PATH = PathHooks(slope, curvature)


def softplus_convex(p, native, top):
    """Use convexity for diagonal lower bounds and hull the signed cross terms."""
    a = p.a
    base = ia.multiply_interval_by_point(a, native[1])
    diag = p.diagonal
    return ia.from_endpoints(
        jnp.where(
            diag,
            jnp.minimum(ia.lower(base), ia.upper(top)),
            jnp.minimum(ia.lower(base), ia.lower(top)),
        ),
        jnp.where(diag, ia.upper(top), jnp.maximum(ia.upper(base), ia.upper(top))),
        like=top,
    )
