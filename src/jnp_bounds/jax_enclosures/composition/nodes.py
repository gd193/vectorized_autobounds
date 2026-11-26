"""Shared JAX composition math, operating on prepared polynomial data."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.jax_enclosures.composition.parts import _hull, _point
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import Interval, MixedIntervalPolynomial, ScalarRadius


def choose(condition, yes, no):
    return Interval(
        jnp.where(condition, ia.lower(yes), ia.lower(no)),
        jnp.where(condition, ia.upper(yes), ia.upper(no)),
    )


def finite(box):
    lo, hi = ia.endpoints(box)
    return jnp.isfinite(lo) & jnp.isfinite(hi)


def mask(box, valid):
    return ia.map_structure(lambda x: jnp.where(valid, x, jnp.nan), box)


def select(base, *candidates, region):
    """Select one whole box per lane by strictly decreasing weighted width.

    region holds the precomputed monomial extents from parts. Summing widths
    weighted by max |z**alpha| bounds the top term's pointwise width over X.
    This rewards reductions across the domain while retaining a single valid
    pointwise enclosure per lane. Ties retain the earlier box. A finite
    candidate may replace a non-finite box. A non-finite candidate is never selected.
    """

    def score(box):
        terms = (ia.upper(box) - ia.lower(box)) * region
        total = jnp.zeros_like(terms[0])
        for term in terms:
            total = total + term
        return total

    current = base
    for candidate in candidates:
        accept = jnp.all(finite(candidate), axis=0) & (
            ~jnp.all(finite(current), axis=0) | (score(candidate) < score(current))
        )
        current = ia.map_structure(
            lambda new, old, accept=accept: jnp.where(accept, new, old), candidate, current
        )
    return current


def fixed(native, prepared, degree):
    """Compose the native Taylor terms below degree d, independently of U."""
    if degree == 1:
        return native[:1]
    real = prepared.inner.real_coeffs
    if degree == 2:
        return jnp.concatenate((native[:1], native[1] * real[1:]))
    s, k = native[1:3]
    dim = prepared.inner.dim
    axes, pairs = quadratic_layout(dim)
    g, h = real[1 : dim + 1], real[dim + 1 :]
    left = jnp.asarray(tuple(axes.index(i) for i, _ in pairs))
    right = jnp.asarray(tuple(axes.index(j) for _, j in pairs))
    curvature = (k * g[left]) * g[right]
    multiplicity = jnp.where(left == right, 1, 2).reshape((-1,) + (1,) * (real.ndim - 1))
    curvature = curvature * multiplicity
    return jnp.concatenate((native[:1], s * g, s * h + curvature))


def generic(enclose, native, prepared, degree, inner):
    """Compose the elemental interval polynomial, then reduce over X."""
    region = prepared.region
    elemental = enclose
    for _ in inner.data_shape:
        elemental = jax.vmap(elemental, in_axes=(0, 0, None), out_axes=1)
    admitted = ia.map_structure(lambda x: jnp.broadcast_to(x, inner.data_shape), prepared.U)
    outer = elemental(prepared.c, admitted, degree)
    outer = MixedIntervalPolynomial(native, outer.interval_coeffs, dim=1)
    polynomial = ipoly.compose_polynomials(outer, inner)

    def reduce(poly, box):
        return ipoly.enclose_in_trust_region(poly, box, degree)

    if region.ndim == 1:
        for _ in inner.data_shape:
            reduce = jax.vmap(reduce, in_axes=(1, None), out_axes=1)
    else:
        aligned = (inner.dim,) + (1,) * (len(inner.data_shape) + 1 - region.ndim) + region.shape[1:]
        region = ia.map_structure(
            lambda x: jnp.broadcast_to(x.reshape(aligned), (inner.dim, *inner.data_shape)),
            region,
        )
        for _ in inner.data_shape:
            reduce = jax.vmap(reduce, in_axes=(1, 1), out_axes=1)
    return reduce(polynomial, region)


@dataclass(frozen=True)
class PathHooks:
    slope: Callable
    curvature: Callable
    point_product: Callable = ia.multiply_interval_by_point
    product: Callable = ia.multiply
    add: Callable = ia.add
    finish: Callable | None = None
    representation: type | None = None


def path(hooks, enclose, prepared, native, real):
    """Transfer a quadratic along the linear path and then across to U."""
    g, a = prepared.g, prepared.a
    i, j = prepared.i, prepared.j
    domain = _hull(_point(prepared.c, like=a), prepared.V)
    curve = hooks.curvature(enclose, prepared.c, domain)
    slope = hooks.slope(prepared.V, prepared.U, like=a)
    product = hooks.point_product
    packed = product(product(curve, g[i]), g[j])
    factor = jnp.where(prepared.diagonal, 1, 2)
    top = hooks.add(product(packed, factor), hooks.product(slope, a))
    return top if hooks.finish is None else hooks.finish(prepared, native, real, top)


def elemental_remainder(enclose, c, domain, degree=2):
    """Evaluate only the scalar top coefficient at each independent center."""

    def one(x, lo, hi):
        return enclose(x, ia.from_endpoints(lo, hi, like=domain), degree).interval_coeffs

    out = jax.vmap(one, out_axes=1)(
        c.reshape(-1), ia.lower(domain).reshape(-1), ia.upper(domain).reshape(-1)
    )
    top = ia.map_structure(lambda x: x.reshape(1, *c.shape), out)
    if isinstance(top, ScalarRadius):
        top = ia.scalar_radius_compact(
            ia.scalar_radius_expand(top), vector_axis=-1 if c.ndim else None
        )
    return top[0]


def bounded_gate_secant_range(linear, full, *, derivative_upper):
    """Enclose the secant of x*h(x) for 0<=h<=1 and 0<=h'<=K."""
    lo = ia.lower(linear)
    zero, one = jnp.zeros_like(lo), jnp.ones_like(lo)
    gate = ia.from_endpoints(zero, one, like=linear)
    rate = ia.from_endpoints(zero, jnp.full_like(lo, derivative_upper), like=linear)
    # Constant last avoids an observed XLA simplification.
    return ia.add(ia.multiply(linear, rate), gate)


def derivative_path(derivative, *, gate_derivative_upper=None):
    """Build a derivative-range slope, optionally narrowed by a gate secant."""

    def slope(linear, full, *, like):
        span = _hull(linear, full)
        bound = derivative(*ia.endpoints(span))
        d = ia.from_endpoints(bound.lower, bound.upper, like=like)
        if gate_derivative_upper is None:
            return d
        return ia.intersect(
            d, bounded_gate_secant_range(linear, full, derivative_upper=gate_derivative_upper)
        )

    return PathHooks(slope, elemental_remainder)


def checked_point_product(box, point):
    return ia.multiply_finite_normal(box, _point(jnp.asarray(point, dtype=ia.lower(box).dtype)))


def monotone_fixed_valid(p, native, real):
    """Check the stored fixed terms and reject underflowed native gradients."""
    normal = ia.is_normal_or_zero
    valid = jnp.all(normal(p.inner.real_coeffs), axis=0) & jnp.all(normal(real), axis=0)
    valid &= (native[1] > 0) & normal(native[1])
    return valid & jnp.all(
        (p.g == 0) | (jnp.abs(native[1] * p.g) >= jnp.finfo(p.c.dtype).tiny), axis=0
    )


def monotone_path(coefficient_bounds, slope, domain_valid):
    """Finite-normal arithmetic and zero-gradient secants for monotone primitives.

    The paired secant uses U directly. Actual linear and full values lie in
    V × U, so the secant hook can use U without taking its hull with the center.
    """

    def curvature(enclose, c, domain):
        return coefficient_bounds(c, *ia.endpoints(domain), 2)

    def finish(p, native, real, top):
        admitted = _hull(p.U, _point(p.c))
        center_slope = coefficient_bounds(p.c, *ia.endpoints(admitted), 1)
        zero_top = ia.multiply_finite_normal(center_slope, p.a)
        top = choose(jnp.all(p.g == 0, axis=0), zero_top, top)
        normal = ia.is_normal_or_zero
        valid = monotone_fixed_valid(p, native, real)
        lo, hi = ia.endpoints(p.a)
        valid &= jnp.all(normal(lo) & normal(hi) & (lo <= hi), axis=0)
        zl, zu = ia.endpoints(p.region)
        box = jnp.all(normal(zl) & normal(zu) & (zl <= 0) & (zu >= 0), axis=0)
        valid &= box & finite(admitted) & (admitted.lower <= admitted.upper)
        return mask(top, valid & domain_valid(p.V, admitted))

    return PathHooks(
        slope,
        curvature,
        checked_point_product,
        ia.multiply_finite_normal,
        ia.add_finite_normal,
        finish,
        Interval,
    )


@dataclass(frozen=True)
class CenteredHooks:
    ratios: Callable
    offset: Callable
    product: Callable
    add: Callable
    active_terms: Callable
    valid: Callable


def packed_square(p, product):
    factor = jnp.where(p.diagonal, 1, 2).astype(p.c.dtype)
    return product(product(_point(p.g[p.i]), _point(p.g[p.j])), _point(factor))


def centered(hooks, prepared, native, real):
    """Assemble Q*l² + (S + Q*l)*q from centered scalar ratios."""
    p = prepared
    curve, secant = hooks.ratios(p.c, p.U)
    gg = packed_square(p, hooks.product)
    factor = hooks.add(secant, hooks.product(curve, hooks.offset(p)))
    quadratic = hooks.product(curve, gg)
    quadratic, inherited = hooks.active_terms(p, quadratic, factor, secant)
    valid = hooks.valid(p, native, real, curve)
    return mask(hooks.add(quadratic, inherited), valid), valid


def reciprocal(prepared, valid):
    """Transport the grouped rational numerator through 1/(c²*u)."""
    p = prepared
    mul, add = ia.multiply_finite_normal, ia.add_finite_normal
    gg = packed_square(p, mul)
    cp = _point(p.c)
    invc, invu = (ia.reciprocal_finite_normal(x) for x in (cp, p.U))
    numerator = add(gg, mul(add(p.offset, ia.negative(cp)), p.a))
    top = mul(numerator, mul(ia.square_finite_normal(invc), invu))
    top = choose(jnp.all(p.g == 0, axis=0), mul(p.a, ia.negative(mul(invc, invu))), top)
    same_sign = ((p.c > 0) & (p.U.lower > 0)) | ((p.c < 0) & (p.U.upper < 0))
    return mask(top, valid & same_sign)


def cubic(p, enclose, native):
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


def image(hooks, U, **params):
    """Propagate the provider image using the single prepared range U.

    The specialized parts formula groups range arithmetic differently from
    generic polynomial range evaluation. For example, the Phase 1 exp image
    without Y can differ at rounding scale (up to 1.00000017× in width).
    """
    return hooks.value_range(Interval(*ia.endpoints(U)), **params)
