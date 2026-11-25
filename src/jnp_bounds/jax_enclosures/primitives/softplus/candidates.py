"""Softplus's scalar and convex quadratic candidates and its cubic transfer."""

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import PathHooks, elemental_remainder
from jnp_bounds.jax_enclosures.composition.parts import _hull, _point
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


def softplus_scalar(prepared, enclose, native, real, base):
    """Evaluate the convex scalar candidate on the admitted input domain."""
    center = _point(prepared.c, like=prepared.a)
    domain = _hull(center, prepared.U)
    remainder = elemental_remainder(enclose, prepared.c, domain)
    g = prepared.g[0]
    a_lower, a_upper = ia.lower(prepared.a)[0], ia.upper(prepared.a)[0]
    s = native[1]
    z = prepared.region[0]
    remainder = ia.intersect(
        remainder,
        ia.from_endpoints(
            jnp.zeros(remainder.shape, remainder.dtype),
            jnp.full(remainder.shape, 0.125, remainder.dtype),
            like=remainder,
        ),
    )
    m, M = ia.lower(remainder), ia.upper(remainder)

    # Batch independent endpoint operations so JAX traces one fixed scalar
    # program rather than duplicating identical correction graphs.
    a = jnp.stack((a_lower, a_upper))
    z_pair = ia.map_structure(lambda x: jnp.broadcast_to(x, a.shape), z)
    affine = ia.add(_point(jnp.stack((g, g)), like=z), ia.multiply_interval_by_point(z_pair, a))
    affine_squares = ia.power(affine, 2)
    point_products = ia.multiply_points(
        jnp.stack((s, m, s, M, M)),
        jnp.stack((a_lower, ia.lower(affine_squares)[0], a_upper, ia.upper(affine_squares)[1], g)),
        like=remainder,
    )
    lower = ia.lower(ia.add(point_products[0], point_products[1]))
    taylor_upper = ia.upper(ia.add(point_products[2], point_products[3]))

    # Apply M before the second factor of g. This avoids a needless g**2
    # intermediate overflow when the final M*g**2 is representable.
    cap_quadratic = ia.multiply_interval_by_point(point_products[4], g)
    cap_upper = ia.upper(ia.add(cap_quadratic, _point(jnp.maximum(a_upper, 0), like=remainder)))
    upper = jnp.minimum(taylor_upper, cap_upper)

    return ia.from_endpoints(lower[None], upper[None], like=prepared.a)


def softplus_cubic(p, enclose, native):
    """Compose the cubic quotient s*A + k*(2*g*w + z*w²) + R3(c,u)*v³."""
    _, g, h = p.inner.real_coeffs
    z, a = p.region[0], p.a[0]
    domain = _hull(p.U, _point(p.c, like=a))
    remainder = elemental_remainder(enclose, p.c, domain, degree=3)
    s, k = native[1:3]
    w = ia.add(_point(h, like=a), ia.multiply(a, z))
    v = ia.add(_point(g, like=a), ia.multiply(z, w))
    cross = ia.add(ia.multiply_interval_by_point(w, 2 * g), ia.multiply(z, ia.power(w, 2)))
    top = ia.add(
        ia.add(ia.multiply_interval_by_point(a, s), ia.multiply_interval_by_point(cross, k)),
        ia.multiply(remainder, ia.power(v, 3)),
    )
    return ia.map_structure(lambda x: x[None], top)


def softplus_convex(p, enclose, native, real, top):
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
