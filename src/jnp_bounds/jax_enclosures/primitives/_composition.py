"""Shared JAX composition plumbing: quadratic layouts and elemental evaluation."""

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import IntervalRep, MixedIntervalPolynomial, ScalarRadius


def _point(x, *, like=None):
    return ia.from_point(x, like=like)


def _hull(a: IntervalRep, b: IntervalRep) -> IntervalRep:
    return ia.from_endpoints(
        jnp.minimum(ia.lower(a), ia.lower(b)), jnp.maximum(ia.upper(a), ia.upper(b)), like=a
    )


def _quadratic_parts(inner, region):
    """Center, linear and packed quadratic coefficients, and the linear/full input ranges."""
    dim = region.shape[0]
    axes, pairs = quadratic_layout(dim)
    if inner.basis != "monomial" or inner.num_real_coeffs != dim + 1:
        raise ValueError("Requires fixed constant/linear monomial coefficients")
    if inner.num_interval_coeffs not in (0, len(pairs)):
        raise ValueError("Requires affine or mixed quadratic input")
    c = inner.real_coeffs[0]
    # Shared box or per-output boxes, broadcast only across trailing batch axes.
    shape = (dim,) + (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
    z = ia.map_structure(lambda x: x.reshape(shape), region)
    g = jnp.stack([inner.real_coeffs[1 + axes.index(i)] for i in range(dim)])
    a = (
        inner.interval_coeffs
        if inner.num_interval_coeffs
        else ia.zeros((len(pairs), *c.shape), dtype=c.dtype, like=inner.interval_coeffs)
    )
    linear = ia.add(
        _point(c, like=inner.interval_coeffs), ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
    )
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    cross, squares = ia.multiply(z[i], z[j]), ia.power(z[i], 2)
    diagonal = (i == j).reshape((-1,) + (1,) * c.ndim)
    monomial = ia.map_structure(lambda sq, cr: jnp.where(diagonal, sq, cr), squares, cross)
    full = ia.add(linear, ia.sum(ia.multiply(a, monomial), axis=0))
    return c, g, a, linear, full, pairs


def _elemental(c, domain, enclosure, degree=2):
    """Production scalar enclosure at centers c over domain, any trailing batch shape."""

    def one(x, lo, hi):
        return enclosure(x, ia.from_endpoints(lo, hi, like=domain), degree)

    out = jax.vmap(one, out_axes=1)(
        c.reshape(-1), ia.lower(domain).reshape(-1), ia.upper(domain).reshape(-1)
    )
    top = ia.map_structure(lambda x: x.reshape(1, *c.shape), out.interval_coeffs)
    if isinstance(top, ScalarRadius):
        top = ia.scalar_radius_compact(
            ia.scalar_radius_expand(top), vector_axis=-1 if c.ndim else None
        )
    return MixedIntervalPolynomial.create(
        out.real_coeffs.reshape(degree, *c.shape),
        top,
        dim=1,
    )
