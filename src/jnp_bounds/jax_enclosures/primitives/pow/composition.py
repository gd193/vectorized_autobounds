"""Degree-two reciprocal composition by fixed-size rational extrema.

For u=c+g*z+a*z², the normalized remainder is
B(a,z)=(g²-c*a+g*a*z)/(c²*u). Its derivative in a is -1/u².
Consequently the lower coefficient uses a_upper and the upper uses a_lower.
For each endpoint a, extrema in z occur at the domain endpoints or at
z1=-g/a and z2=2*c/g-g/a. For c>0 only z1 can minimize B and only z2
can maximize it; c<0 reverses these roles. This gives six candidates.

Interval operations enclose candidate locations and values. A possible root
is included even when its location interval overlaps a domain boundary. If
its location or closed value cannot be resolved numerically, the direct
rational expression over the certified input range supplies a fallback.
These are exact-real formulas with the numerical limitations of the interval
backend, not a floating-point sharpness guarantee. Required nonzero arithmetic
must remain finite and normal. Unsupported intermediate scales return NaN top
coefficients; native fixed coefficients are retained.
"""

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives._composition import (
    _check_dimensions,
    _hull,
    _normalize_quadratic,
    _point,
    _quadratic_parts,
    _restore_quadratic_storage,
)
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import native_function
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, JaxComposition
from jnp_bounds.types import Interval, MixedIntervalPolynomial


def _choose(condition, yes, no):
    return Interval(
        jnp.where(condition, ia.lower(yes), ia.lower(no)),
        jnp.where(condition, ia.upper(yes), ia.upper(no)),
    )


def _finite(value):
    return jnp.isfinite(ia.lower(value)) & jnp.isfinite(ia.upper(value))


def _nonzero(value):
    return (ia.lower(value) > 0) | (ia.upper(value) < 0)


def _scale(a, factor):
    return ia.multiply_finite_normal(a, _point(jnp.full_like(ia.lower(a), factor)))


def _subtract(a, b):
    return ia.add_finite_normal(a, ia.negative(b))


def _divide(numerator, denominator):
    return ia.multiply_finite_normal(numerator, ia.reciprocal_finite_normal(denominator))


def _quadratic(c, g, a, z):
    return ia.add_finite_normal(
        c, ia.multiply_finite_normal(z, ia.add_finite_normal(g, ia.multiply_finite_normal(a, z)))
    )


def _quadratic_family_range(c, g, a, zl, zu):
    """Endpoints and possible vertices; a[0]=a_upper, a[1]=a_lower."""
    result = _hull(_quadratic(c, g, a, zl), _quadratic(c, g, a, zu))
    twice_a = _scale(a, 2)
    dl = ia.add_finite_normal(g, ia.multiply_finite_normal(twice_a, zl))
    du = ia.add_finite_normal(g, ia.multiply_finite_normal(twice_a, zu))
    possible = ((ia.lower(dl) <= 0) & (ia.upper(du) >= 0)) | (
        (ia.upper(dl) >= 0) & (ia.lower(du) <= 0)
    )
    active = ia.lower(a) != 0
    safe_a = _choose(active, a, _point(jnp.ones_like(ia.lower(a))))
    vertex = _subtract(c, _divide(ia.square_finite_normal(g), _scale(safe_a, 4)))
    result = _choose(active & possible, _hull(result, vertex), result)
    # An unresolved derivative sign cannot certify that the vertex is outside.
    result = _choose(
        active & ~(_finite(dl) & _finite(du)),
        _point(jnp.full_like(ia.lower(result), jnp.nan)),
        result,
    )
    return Interval(ia.lower(result)[1], ia.upper(result)[0])


def reciprocal_quadratic_bounds(c, g, a_lower, a_upper, z_lower, z_upper):
    """Top coefficient for a 1D reciprocal of a quadratic coefficient family.

    Arrays broadcast over independent scalar outputs. The full quadratic
    family must stay finite on the center's nonzero sign branch. Otherwise
    return NaN, including a numerically unresolved pole boundary.
    """
    a = _point(jnp.stack((a_upper, a_lower)))
    cp, gp = _point(c), _point(g)
    zl, zu = _point(z_lower), _point(z_upper)
    domain = _quadratic_family_range(cp, gp, a, zl, zu)
    ac = ia.multiply_finite_normal(a, cp)
    info = jnp.finfo(c.dtype)
    square_lower = 2.0 ** (info.minexp // 2)
    square_upper = 2.0 ** (info.maxexp // 2)
    # Exact powers of two classify the raw inputs, independently of fusion/FTZ.
    scale_valid = (
        (jnp.abs(c) >= square_lower)
        & (jnp.abs(c) <= 1 / square_lower)
        & ((g == 0) | ((jnp.abs(g) >= square_lower) & (jnp.abs(g) < square_upper)))
    )
    valid = (
        _finite(domain)
        & jnp.all(_finite(ac), axis=0)
        & scale_valid
        & jnp.isfinite(c)
        & jnp.isfinite(g)
        & jnp.isfinite(a_lower)
        & jnp.isfinite(a_upper)
        & (a_lower <= a_upper)
        & jnp.isfinite(z_lower)
        & jnp.isfinite(z_upper)
        & (z_lower <= z_upper)
        & (((c > 0) & (domain.lower > 0)) | ((c < 0) & (domain.upper < 0)))
    )
    one = _point(jnp.ones_like(c))
    safe_c = _choose(valid, cp, one)
    safe_domain = _choose(valid, domain, one)
    inverse_c2 = ia.square_finite_normal(ia.reciprocal_finite_normal(safe_c))
    g2 = ia.square_finite_normal(gp)

    def quotient(z, argument):
        numerator = ia.add_finite_normal(
            g2, ia.multiply_finite_normal(a, _subtract(ia.multiply_finite_normal(gp, z), cp))
        )
        return ia.multiply_finite_normal(
            ia.multiply_finite_normal(numerator, inverse_c2), ia.reciprocal_finite_normal(argument)
        )

    left = quotient(zl, _choose(valid, _quadratic(cp, gp, a, zl), one))
    right = quotient(zu, _choose(valid, _quadratic(cp, gp, a, zu), one))
    endpoints = _hull(left, right)

    # Row zero minimizes and row one maximizes; the role swaps with c's sign.
    minimize = jnp.arange(2).reshape((2,) + (1,) * c.ndim) == 0
    first_root = (c > 0) == minimize
    active = (ia.lower(a) != 0) & (first_root | (g != 0))
    root_numerator = _choose(first_root, ia.negative(gp), _subtract(_scale(ac, 2), g2))
    root_denominator = _choose(first_root, a, ia.multiply_finite_normal(a, gp))
    root_denominator = _choose(active, root_denominator, one)
    root = _divide(root_numerator, root_denominator)
    possible = active & ~((ia.upper(root) < z_lower) | (ia.lower(root) > z_upper))

    # B(z1)=-a/c²; B(z2)=a*g²/(c²*(4*a*c-g²)).
    numerator = _choose(first_root, ia.negative(a), ia.multiply_finite_normal(a, g2))
    denominator = _choose(first_root, one, _subtract(_scale(ac, 4), g2))
    resolved = _finite(root) & _finite(denominator) & _nonzero(denominator)
    safe_denominator = _choose(resolved, denominator, one)
    critical = ia.multiply_finite_normal(_divide(numerator, safe_denominator), inverse_c2)
    fallback = quotient(Interval(z_lower, z_upper), safe_domain)
    critical = _choose(resolved & _finite(critical), critical, fallback)
    candidates = _choose(possible, _hull(endpoints, critical), endpoints)
    return Interval(
        jnp.where(valid, candidates.lower[0], jnp.nan),
        jnp.where(valid, candidates.upper[1], jnp.nan),
    )


def compose_reciprocal(
    inner, region, *, degree, dim, supplied_range=None, elemental_provider, exponent, native
):
    """Specialize the reciprocal only; other static requests use generic composition."""
    _check_dimensions(inner, region, dim)
    if (
        degree != 2
        or exponent != -1
        or native not in ("pow", "reciprocal")
        or inner.basis != "monomial"
        or inner.degree > 2
        or (
            inner.num_interval_coeffs
            and (
                inner.num_real_coeffs != dim + 1
                or inner.num_interval_coeffs != dim * (dim + 1) // 2
            )
        )
        or region.ndim > inner.real_coeffs[0].ndim + 1
    ):
        return None
    if dim > 1:
        return _compose_multivariate(inner, region, supplied_range, native)
    if not inner.num_interval_coeffs and inner.num_real_coeffs in (1, 3):
        padded = jnp.pad(
            inner.real_coeffs,
            ((0, 3 - inner.num_real_coeffs),) + ((0, 0),) * len(inner.data_shape),
        )
        inner = MixedIntervalPolynomial.create(
            padded[:2], _point(padded[2:3], like=inner.interval_coeffs), dim=1
        )
    if inner.num_real_coeffs != 2 or inner.num_interval_coeffs not in (0, 1):
        return None
    c, g = inner.real_coeffs[:2]
    a_lower, a_upper = (
        (ia.lower(inner.interval_coeffs)[0], ia.upper(inner.interval_coeffs)[0])
        if inner.num_interval_coeffs
        else (jnp.zeros_like(c), jnp.zeros_like(c))
    )
    shape = (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
    zl, zu = (x[0].reshape(shape) for x in ia.endpoints(region))
    top = reciprocal_quadratic_bounds(c, g, a_lower, a_upper, zl, zu)
    fixed = native_coefficients(native_function(exponent, native), c, 2)
    fixed = jnp.stack((fixed[0], fixed[1] * g))
    fixed_valid = (
        ia.is_normal_or_zero(fixed[0])
        & ia.is_normal_or_zero(fixed[1])
        & ((g == 0) | (fixed[1] != 0))
    )
    top = _choose(fixed_valid, top, _point(jnp.full_like(top.lower, jnp.nan)))
    return MixedIntervalPolynomial.create(
        fixed,
        ia.from_endpoints(top.lower[None], top.upper[None], like=inner.interval_coeffs),
        dim=inner.dim,
    )


def _compose_multivariate(inner, region, supplied_range, native):
    """Packed B_ij = [gamma*g_i*g_j + (L-c)*A_ij] / (c²*U).

    L encloses the linear perturbation; U encloses admitted actual values.
    The supplied range may restrict actual values without containing the
    fictitious full coefficient family. All arithmetic uses finite-normal
    interval operations, so an unresolved scale or sign yields NaN tops.
    """
    storage = inner.interval_coeffs
    inner = _normalize_quadratic(inner)
    region = ia.convert(region, Interval)
    c, g, a, _, full, pairs = _quadratic_parts(inner, region)
    if supplied_range is not None:
        full = ia.intersect(full, ia.convert(supplied_range, Interval))
    # Form L directly: subtracting c from the rounded c+L loses cancellation.
    shape = (inner.dim,) + (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
    z = Interval(region.lower.reshape(shape), region.upper.reshape(shape))
    l = ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
    mul, add = ia.multiply_finite_normal, ia.add_finite_normal
    cp = _point(c)
    inverse_c2_u = mul(
        ia.square_finite_normal(ia.reciprocal_finite_normal(cp)),
        ia.reciprocal_finite_normal(full),
    )
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    gamma = jnp.where(i == j, 1, 2).astype(c.dtype).reshape((-1,) + (1,) * c.ndim)
    gg = mul(mul(_point(g[i]), _point(g[j])), _point(gamma))
    numerator = add(gg, mul(_subtract(l, cp), a))
    top = mul(numerator, inverse_c2_u)
    zero_top = mul(
        a,
        ia.negative(mul(ia.reciprocal_finite_normal(cp), ia.reciprocal_finite_normal(full))),
    )
    zero_gradient = jnp.all(g == 0, axis=0)
    top = _choose(zero_gradient, zero_top, top)
    native_fixed = native_coefficients(native_function(-1, native), c, 2)
    fixed = jnp.concatenate((native_fixed[:1], native_fixed[1] * inner.real_coeffs[1:]))
    normal = ia.is_normal_or_zero
    zl, zu = ia.endpoints(region)
    box_valid = jnp.all(normal(zl) & normal(zu) & (zl <= 0) & (zu >= 0), axis=0)
    box_valid = box_valid.reshape((1,) * (c.ndim - box_valid.ndim) + box_valid.shape)
    valid = jnp.all(normal(inner.real_coeffs), axis=0)
    valid &= jnp.all(normal(fixed), axis=0)
    valid &= jnp.all((inner.real_coeffs[1:] == 0) | (fixed[1:] != 0), axis=0)
    valid &= jnp.all(normal(a.lower) & normal(a.upper) & (a.lower <= a.upper), axis=0)
    valid &= box_valid & normal(full.lower) & normal(full.upper) & (full.lower <= full.upper)
    valid &= ((c > 0) & (full.lower > 0)) | ((c < 0) & (full.upper < 0))
    valid &= (full.lower <= c) & (c <= full.upper)
    top = Interval(jnp.where(valid, top.lower, jnp.nan), jnp.where(valid, top.upper, jnp.nan))
    top = _restore_quadratic_storage(top, storage)
    return MixedIntervalPolynomial.create(fixed, top, dim=inner.dim)


COMPOSITION = JaxComposition(
    "specialized", ((2, ANY_DIMENSION),), compose_reciprocal, params=("exponent", "native")
)
