"""Shared JAX quadratic transfer, registration, layouts and elemental evaluation."""

import functools

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives._numerics import _contains, _padded_constant
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, JaxComposition
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import Interval, IntervalRep, MixedIntervalPolynomial, ScalarRadius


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


def compose_quadratic_transfer(
    inner,
    region,
    *,
    degree,
    dim,
    supplied_range=None,
    elemental_provider,
    derivative_range,
    secant_range=None,
):
    """Transfer a scalar quadratic enclosure through u=c+l+q.

    In exact reals, f(u)=f(c)+f'(c)*l+Q*l²+D*q. Q is enclosed on
    hull({c}, range(c+l)); D is a derivative range on hull(range(c+l),
    range(u)). Packing l² gives B_ij=gamma_ij*Q*g_i*g_j+D*A_ij.
    The derivative callback takes absolute lower/upper endpoints and returns
    an Interval. An optional secant_range(linear, full) callback bounds the
    same D using both path ranges, and is intersected with the derivative
    bound. supplied_range is unnecessary: both path ranges are computed here.
    Unsupported coefficient layouts decline to generic composition.
    """
    if (
        inner.basis != "monomial"
        or degree != 2
        or inner.num_real_coeffs != dim + 1
        or inner.num_interval_coeffs not in (0, dim * (dim + 1) // 2)
    ):
        return None
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    outer = _elemental(c, _hull(_point(c, like=inner.interval_coeffs), linear), elemental_provider)
    span = _hull(linear, full)
    slope = derivative_range(ia.lower(span), ia.upper(span))
    d = ia.from_endpoints(slope.lower, slope.upper, like=a)
    if secant_range is not None:
        d = ia.intersect(d, secant_range(linear, full))
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    curve = ia.multiply_interval_by_point(
        ia.multiply_interval_by_point(outer.interval_coeffs[0], g[i]), g[j]
    )
    factor = jnp.where(i == j, 1, 2).reshape((-1,) + (1,) * c.ndim)
    top = ia.add(ia.multiply_interval_by_point(curve, factor), ia.multiply(d, a))
    fixed = jnp.concatenate((outer.real_coeffs[:1], outer.real_coeffs[1] * inner.real_coeffs[1:]))
    return MixedIntervalPolynomial.create(fixed, top, dim=dim)


def bounded_gate_secant_range(linear, full, *, derivative_upper):
    """Bound secants of f(x)=x*h(x) when 0<=h<=1 and 0<=h'<=K.

    For v on the linear path and u on the full path,
    (f(u)-f(v))/(u-v) = h(u)+v*(h(u)-h(v))/(u-v).
    Thus [0,1]+linear*[0,K] encloses the secant, including its derivative
    limit at u=v. The full range is unrestricted. derivative_upper must be
    an upper bound after conversion to the working dtype.
    """
    lo = ia.lower(linear)
    zero, one = jnp.zeros_like(lo), jnp.ones_like(lo)
    gate = ia.from_endpoints(zero, one, like=linear)
    slope = ia.from_endpoints(zero, jnp.full_like(lo, derivative_upper), like=linear)
    # Constant last avoids an observed XLA simplification of the add residual.
    return ia.add(ia.multiply(linear, slope), gate)


def derivative_range_from_ratios(lower, upper, *, linear_ratio, turns):
    """Derivative endpoints and all possible stationary points on the span.

    A coincident degree-one remainder ratio is f'(x). turns supplies every
    stationary location of f' and its value, using existing scalar-enclosure
    guards for rounded locations and constants.
    """
    left, right = linear_ratio(lower, lower), linear_ratio(upper, upper)
    lo = jnp.minimum(left.lower, right.lower)
    hi = jnp.maximum(left.upper, right.upper)
    for point, value in turns:
        inside = _contains(lower, upper, point)
        bounds = _padded_constant(value, lower)
        lo = jnp.where(inside, jnp.minimum(lo, bounds.lower), lo)
        hi = jnp.where(inside, jnp.maximum(hi, bounds.upper), hi)
    return Interval(lo, hi)


def quadratic_compositions(
    derivative_range, *, gate_derivative_upper: float | None = None
) -> tuple[JaxComposition, ...]:
    """Register the shared transfer under each activation composition selector."""
    secant_range = (
        None
        if gate_derivative_upper is None
        else functools.partial(bounded_gate_secant_range, derivative_upper=gate_derivative_upper)
    )
    compose = functools.partial(
        compose_quadratic_transfer, derivative_range=derivative_range, secant_range=secant_range
    )
    return tuple(
        JaxComposition(algorithm, ((2, ANY_DIMENSION),), compose)
        for algorithm in ("standard", "softplus_cheap", "specialized")
    )
