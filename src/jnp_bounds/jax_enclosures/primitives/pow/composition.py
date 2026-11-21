"""Degree-two power composition with fixed native value and linear terms.

The one-dimensional reciprocal uses fixed-size rational extrema.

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
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import (
    native_function,
    pow_coefficient_bounds,
    pow_linear_ratio_bounds,
    pow_ratio_bounds,
    power_image,
)
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, JaxComposition
from jnp_bounds.primitive_constants.pow import inverse_parameters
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


def compose_power(
    inner, region, *, degree, dim, supplied_range=None, elemental_provider, exponent, native
):
    """Route supported quadratic monomials to the reciprocal or centered power transfer."""
    _check_dimensions(inner, region, dim)
    if (
        degree != 2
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
    if exponent != -1 or dim > 1:
        return _compose_centered(inner, region, supplied_range, exponent, native)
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


def _compose_centered(inner, region, supplied_range, exponent, native):
    """Transfer a power using its centered scalar ratios or the direct reciprocal identity.

    L encloses the linear perturbation; U encloses admitted actual values.
    The supplied range may restrict actual values without containing the
    fictitious full coefficient family. Integer and negative powers use checked
    finite-normal operations; positive noninteger powers can also use the
    inverse map on their positive domain.
    """
    storage = inner.interval_coeffs
    inner = _normalize_quadratic(inner)
    region = ia.convert(region, Interval)
    c, g, a, linear, full, pairs = _quadratic_parts(inner, region)
    if supplied_range is not None:
        full = ia.intersect(full, ia.convert(supplied_range, Interval))
    params = {"exponent": exponent, "native": native}
    native_fixed = native_coefficients(native_function(exponent, native), c, 2)
    fixed = jnp.concatenate((native_fixed[:1], native_fixed[1] * inner.real_coeffs[1:]))
    cp = _point(c)
    i, j = (jnp.asarray(x) for x in zip(*pairs, strict=False))
    gamma = jnp.where(i == j, 1, 2).astype(c.dtype).reshape((-1,) + (1,) * c.ndim)
    positive = exponent > 0 and not float(exponent).is_integer()
    if positive:
        offset = ia.subtract(linear, c)
        mul, add = ia.multiply, ia.add
    else:
        # Subtracting c from the rounded c+L loses cancellation.
        shape = (inner.dim,) + (1,) * (c.ndim + 1 - region.ndim) + region.shape[1:]
        z = Interval(region.lower.reshape(shape), region.upper.reshape(shape))
        offset = ia.sum(ia.multiply_interval_by_point(z, g), axis=0)
        mul, add = ia.multiply_finite_normal, ia.add_finite_normal
    gg = mul(mul(_point(g[i]), _point(g[j])), _point(gamma))
    zero_gradient = jnp.all(g == 0, axis=0)
    valid = (full.lower <= c) & (c <= full.upper)
    if exponent == -1:
        invc = ia.reciprocal_finite_normal(cp)
        invu = ia.reciprocal_finite_normal(full)
        numerator = add(gg, mul(_subtract(offset, cp), a))
        top = mul(numerator, mul(ia.square_finite_normal(invc), invu))
        top = _choose(zero_gradient, mul(a, ia.negative(mul(invc, invu))), top)
        valid &= ((c > 0) & (full.lower > 0)) | ((c < 0) & (full.upper < 0))
    elif native == "ipow" and exponent == 2:
        # u² - c² - 2cL = L² + (u + c + L)Q; the affine range encloses c+L.
        top = add(gg, mul(add(full, linear), a))
    else:
        # u=c+l+q: the residual is R*l² + (S+R*l)*q.
        curve = pow_coefficient_bounds(c, full.lower, full.upper, 2, **params)
        try:
            secant = pow_coefficient_bounds(c, full.lower, full.upper, 1, **params)
            has_secant = True
        except NotImplementedError:
            if not positive:
                raise
            has_secant = False
            derivative = mul(
                ia.multiply_interval_by_point(
                    power_image(cp, **params), jnp.full_like(c, exponent)
                ),
                ia.reciprocal(cp),
            )
            secant = add(derivative, mul(curve, ia.subtract(full, c)))
        if native != "ipow" and exponent >= 3 and int(exponent) == exponent and int(exponent) % 2:
            # The degree-one rule may require a single sign across the box.
            derivative = pow_coefficient_bounds(c, c, c, 1, **params)
            secant = _choose(
                _finite(secant), secant, add(derivative, mul(curve, _subtract(full, cp)))
            )
        factor = add(secant, mul(curve, offset))
        quadratic = mul(curve, gg)
        if positive:
            zero = _point(jnp.zeros_like(c))
            active = (g[i] != 0) & (g[j] != 0)
            quadratic = _choose(active, quadratic, zero)
            factor = _choose(zero_gradient, secant, factor)
        inherited = mul(factor, a)
        if positive:
            inherited = _choose((a.lower == 0) & (a.upper == 0), zero, inherited)
        top = add(quadratic, inherited)
        if positive:
            valid &= ~jnp.isnan(curve.lower)
            top = _positive_candidates(top, c, a, offset, full, active, gg, has_secant, **params)
    if not positive:
        valid &= _normal_transfer(inner, region, full, native_fixed, fixed, a, exponent)
    top = _choose(valid, top, _point(jnp.full_like(c, jnp.nan)))
    return MixedIntervalPolynomial.create(
        fixed, _restore_quadratic_storage(top, storage), dim=inner.dim
    )


def _normal_transfer(inner, region, full, native_fixed, fixed, a, exponent):
    c = inner.real_coeffs[0]
    normal = ia.is_normal_or_zero
    zl, zu = ia.endpoints(region)
    box_valid = jnp.all(normal(zl) & normal(zu) & (zl <= 0) & (zu >= 0), axis=0)
    box_valid = box_valid.reshape((1,) * (c.ndim - box_valid.ndim) + box_valid.shape)
    valid = jnp.all(normal(inner.real_coeffs), axis=0)
    valid &= jnp.all(normal(fixed), axis=0) & normal(native_fixed[1])
    valid &= (native_fixed[1] != 0) | (exponent == 0) | ((c == 0) & (exponent > 1))
    valid &= jnp.all(
        (native_fixed[1] == 0) | (inner.real_coeffs[1:] == 0) | (fixed[1:] != 0), axis=0
    )
    valid &= jnp.all(normal(a.lower) & normal(a.upper) & (a.lower <= a.upper), axis=0)
    return valid & box_valid & normal(full.lower) & normal(full.upper) & (full.lower <= full.upper)


def _positive_candidates(top, c, a, offset, full, active, gg, has_secant, *, exponent, native):
    """Try inverse-map and endpoint-curvature bounds on the same packed residual."""
    params = {"exponent": exponent, "native": native}
    constants = inverse_parameters(exponent, native, c.dtype)
    if constants is not None:
        p, k, m, n = constants

        def constant(bounds):
            return Interval(*(jnp.full_like(c, v) for v in bounds))

        # Dimensionless inverse-map residual about w = 1 + p*L/c.
        one = _point(jnp.ones_like(c))
        inv_c = ia.reciprocal(_point(c))
        w = ia.add(one, ia.multiply(ia.multiply(offset, inv_c), constant(p)))
        s = power_image(_point(c), **params)
        y = ia.multiply(power_image(full, **params), ia.reciprocal(s))

        def power_side(x, bounds, upper):
            # x**e is monotone in x with the sign of e and in e as x >= 1 or x < 1.
            low, high = bounds
            if low < 0 < high:
                raise ValueError("Exponent bounds must not straddle zero")
            t = x.upper if (low >= 0) == upper else x.lower
            image = power_image(_point(t), exponent=low, native="pow")
            if low != high:
                at_high = power_image(_point(t), exponent=high, native="pow")
                image = _choose((t >= 1) == upper, at_high, image)
            return image.upper if upper else image.lower

        def positive_power(x, bounds):
            return Interval(power_side(x, bounds, False), power_side(x, bounds, True))

        # Under density 2(1-t), E[t]=1/3. Jensen and the endpoint chord bracket
        # the curvature moment for a convex or concave power, inside its range on [1, w].
        convex = m[1] <= 0 or m[0] >= 1
        concave = m[0] >= 0 and m[1] <= 1
        if m != (0.0, 0.0) and (convex or concave):
            inv3 = ia.reciprocal(_point(jnp.full_like(c, 3)))

            def mean(x):
                return ia.add(one, ia.multiply(ia.subtract(x, one), inv3))

            if convex:
                chord = mean(_point(power_side(w, m, True)))
                weight = Interval(power_side(mean(w), m, False), chord.upper)
            else:
                chord = mean(_point(power_side(w, m, False)))
                weight = Interval(chord.lower, power_side(mean(w), m, True))
        else:
            weight = positive_power(_hull(one, w), m)
        curvature = ia.multiply(ia.multiply(inv_c, weight), constant(k))
        slope = ia.multiply(
            ia.multiply(ia.multiply(s, inv_c), positive_power(_hull(w, y), n)), constant(p)
        )
        alt = ia.multiply(slope, ia.subtract(a, ia.multiply(curvature, gg)))
        use = (w.lower > 0) & (y.lower > 0) & jnp.any(active, axis=0)
        use &= jnp.all(_finite(alt) & ((alt.upper - alt.lower) <= (top.upper - top.lower)), axis=0)
        top = _choose(use, alt, top)
        # Enclose Q between m L² ± d T², T = sum |g_i z_i|.
        # The two endpoint quadratics retain their curvature through f.
        norm = ia.multiply(a, ia.reciprocal(gg))
        low = jnp.min(jnp.where(active, norm.lower, jnp.inf), axis=0)
        high = jnp.max(jnp.where(active, norm.upper, -jnp.inf), axis=0)
        one = _point(jnp.ones_like(c))
        add, mul = ia.add, ia.multiply
        constant_p = constant(p)

        def slope_bound(x, y):
            if has_secant:
                return pow_linear_ratio_bounds(x, y, **params)
            # The derivative bounds the secant on a positive segment.
            segment = _hull(_point(x), _point(y))
            return mul(constant_p, mul(power_image(segment, **params), ia.reciprocal(segment)))

        deriv = slope_bound(c, c)
        # Static signs on x > 0 for noninteger p > 0: f'' has the sign of
        # p(p-1), f‴ that of p(p-1)(p-2). They orient f[x,y], f[c,c,x] and h‴.
        power = 1 / 3 if native == "cbrt" else float(exponent)
        convex_power = power > 1
        ratio_increasing = (power - 1) * (power - 2) > 0

        def endpoint(k, upper):
            """One endpoint of B_k(L) = f'(c)k + f[c,c,v](1+kL)², v = c+L+kL².

            If h‴ has one sign, B_k is monotone and the endpoint comes from one
            end of L. f[c,c,.] is monotone, so one argument bounds it.
            """

            def spine(L):
                w = add(one, mul(k, L))
                return add(_point(c), mul(L, w)), w

            v, w = spine(offset)
            va, wa = spine(_point(offset.lower))
            vb, wb = spine(_point(offset.upper))
            slope = add(one, _scale(mul(k, offset), 2))
            v = _choose((slope.lower >= 0) | (slope.upper <= 0), _hull(va, vb), v)
            sign = mul(
                slope,
                add(
                    mul(ia.subtract(constant_p, _point(jnp.full_like(c, 0.5))), ia.power(slope, 2)),
                    ia.subtract(_scale(mul(k, _point(c)), 6), _point(jnp.full_like(c, 1.5))),
                ),
            )
            # sign(h‴) = sign(p(p-1))·sign; B_k increases where h‴ >= 0.
            monotone = (sign.lower >= 0) | (sign.upper <= 0)
            first = ((sign.lower >= 0) == convex_power) != upper
            span = _choose(monotone, _choose(first, va, vb), v)
            weight = _choose(monotone, _choose(first, wa, wb), w)
            x = span.upper if upper == ratio_increasing else span.lower
            r = pow_ratio_bounds(c, x, **params)
            r = _point(r.upper if upper else r.lower)
            b = add(mul(deriv, k), mul(r, ia.power(weight, 2)))
            return b.upper if upper else b.lower, v

        ql, vl = endpoint(_point(low), False)
        qu, vu = endpoint(_point(high), True)
        # f[x,y] is monotone in both arguments with the sign of f''.
        if convex_power:
            transport = slope_bound(jnp.maximum(vl.upper, vu.upper), full.upper).upper
        else:
            transport = slope_bound(jnp.minimum(vl.lower, vu.lower), full.lower).upper
        span = ia.subtract(_point(high), _point(low))
        demand = mul(span, _point(transport))
        width = ia.subtract(_point(qu), _point(ql))
        pad = _scale(ia.subtract(demand, width), 0.5).upper
        pad = jnp.maximum(pad, 0)
        both = add(Interval(ql, qu), Interval(-pad, pad))
        alt = mul(gg, both)
        use = (vl.lower > 0) & (vu.lower > 0) & (full.lower > 0) & jnp.any(active, axis=0)
        use &= (offset.lower <= 0) & (offset.upper >= 0)
        use &= jnp.isfinite(low) & jnp.isfinite(high) & (low <= high) & jnp.isfinite(demand.upper)
        use &= jnp.isfinite(transport) & jnp.isfinite(ql) & jnp.isfinite(qu) & (ql <= qu)
        use &= jnp.all(active | ((a.lower == 0) & (a.upper == 0)), axis=0)
        use &= jnp.all(_finite(alt) & ((alt.upper - alt.lower) <= (top.upper - top.lower)), axis=0)
        top = _choose(use, alt, top)
    return top


COMPOSITION = JaxComposition(
    "specialized", ((2, ANY_DIMENSION),), compose_power, params=("exponent", "native")
)
