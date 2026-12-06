"""Fixed-degree real roots and interval-polynomial envelope roots in JAX.

These are floating-point approximations, not certified interval root isolation.
Envelope roots need not be roots of the function enclosed by the polynomial.
Coefficients and root candidates use axis zero; data columns are independent.
"""

from enum import IntEnum
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import _top_degree_layout
from jnp_bounds.types import MixedIntervalPolynomial


class RootStatus(IntEnum):
    OK = 0
    IDENTICALLY_ZERO = 1
    INVALID_INPUT = 2
    NUMERICAL_FAILURE = 3


class RootResult(NamedTuple):
    roots: jnp.ndarray
    valid: jnp.ndarray
    status: jnp.ndarray


def bracketed_root(fun, lo, hi):
    """Bisect independent finite monotone brackets in floating-point bit order.

    Returns the final two offsets and a mask for a sign change or endpoint
    equality. The sign of a rounded residual is used as given by the caller.
    """
    unsigned = jnp.uint32 if lo.dtype == jnp.float32 else jnp.uint64
    width = jnp.iinfo(unsigned).bits
    sign = unsigned(1 << (width - 1))

    def key(x):
        bits = lax.bitcast_convert_type(x, unsigned)
        return jnp.where(bits & sign != 0, ~bits, bits ^ sign)

    def offset(bits):
        raw = jnp.where(bits & sign != 0, bits ^ sign, ~bits)
        return lax.bitcast_convert_type(raw, lo.dtype)

    fl, fh = fun(lo), fun(hi)
    rising = fl < 0
    valid = (lo <= hi) & (((fl < 0) & (fh > 0)) | ((fl > 0) & (fh < 0)) | (fl == 0) | (fh == 0))
    a = key(jnp.where(fl == 0, lo, jnp.where(fh == 0, hi, lo)))
    b = key(jnp.where(fl == 0, lo, hi))

    def step(_, bracket):
        left, right = bracket
        mid = left + ((right - left) >> unsigned(1))
        value = fun(offset(mid))
        active = (right - left > unsigned(1)) & valid
        move_left = active & ((value < 0) == rising)
        left = jnp.where(move_left | (active & (value == 0)), mid, left)
        right = jnp.where((active & ~move_left) | (active & (value == 0)), mid, right)
        return left, right

    a, b = lax.fori_loop(0, width, step, (a, b))
    return offset(a), offset(b), valid


def _safe_divide(a, b):
    return a / jnp.where(b != 0, b, jnp.ones_like(b))


def _quadratic_roots(
    d: jnp.ndarray, e: jnp.ndarray, b: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    disc = e * e - 4 * b * d
    q = -0.5 * (e + jnp.copysign(jnp.sqrt(jnp.maximum(disc, 0)), e))
    r0 = _safe_divide(q, b)
    r1 = jnp.where(q != 0, _safe_divide(d, q), r0)
    return jnp.where((disc >= 0)[None], jnp.stack([r0, r1]), jnp.inf), disc


def _polish_roots(
    x: jnp.ndarray, d: jnp.ndarray, e: jnp.ndarray, b: jnp.ndarray, a: jnp.ndarray
) -> jnp.ndarray:
    for _ in range(2):
        finite = jnp.isfinite(x)
        safe_x = jnp.where(finite, x, 0)
        residual = ((a * safe_x + b) * safe_x + e) * safe_x + d
        deriv = (3 * a * safe_x + 2 * b) * safe_x + e
        updated = safe_x - _safe_divide(residual, deriv)
        new_residual = ((a * updated + b) * updated + e) * updated + d
        improve = jnp.isfinite(updated) & (deriv != 0) & (jnp.abs(new_residual) < jnp.abs(residual))
        x = jnp.where(finite & improve, updated, x)
    return x


def _small_residual(
    x: jnp.ndarray, d: jnp.ndarray, e: jnp.ndarray, b: jnp.ndarray, a: jnp.ndarray
) -> jnp.ndarray:
    # For |x|>1 evaluate P(x)/x^3 to avoid overflowing powers of a large root.
    large = jnp.abs(x) > 1
    t = jnp.where(large, _safe_divide(1, x), x)
    c0, c1, c2, c3 = (jnp.where(large, v, w) for v, w in ((d, a), (e, b), (b, e), (a, d)))
    residual = ((c0 * t + c1) * t + c2) * t + c3
    magnitude = ((jnp.abs(c0) * jnp.abs(t) + jnp.abs(c1)) * jnp.abs(t) + jnp.abs(c2)) * jnp.abs(
        t
    ) + jnp.abs(c3)
    # Backward-residual guard with room for the Horner arithmetic and root
    # rounding; this is not a root-distance or completeness certificate.
    return (
        jnp.isfinite(residual)
        & jnp.isfinite(magnitude)
        & (jnp.abs(residual) <= 16 * jnp.finfo(x.dtype).eps * magnitude)
    )


def real_roots(
    coefficients: jnp.ndarray,
    *,
    domain: tuple = (-jnp.inf, jnp.inf),
    lower_open: bool = False,
) -> RootResult:
    """Real-root candidates of a degree <=3 polynomial in increasing powers.

    Return three sorted slots per data column, NaN in invalid slots, and status.
    Leading coefficients equal to zero reduce degree exactly; no absolute degree
    cutoff is imposed. Domain endpoints are inclusive unless lower_open=True.
    Normalization underflow, internal overflow, or unresolved cubic candidates
    report numerical failure.
    """
    coefficients = jnp.asarray(coefficients)
    if coefficients.ndim < 1 or not 1 <= coefficients.shape[0] <= 4:
        raise ValueError("Expected 1 to 4 coefficients on axis zero")
    if not jnp.issubdtype(coefficients.dtype, jnp.floating):
        raise TypeError("Root coefficients must have a floating dtype")
    if coefficients.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("Root solving supports float32 and float64")
    c = jnp.pad(
        coefficients, ((0, 4 - coefficients.shape[0]),) + ((0, 0),) * (coefficients.ndim - 1)
    )
    scale = jnp.max(jnp.abs(c), axis=0)
    # Power-of-two scaling avoids perturbing exact repeated-root relationships.
    # Read the exponent directly; frexp/ldexp lower to costly general-purpose
    # special-value/subnormal handling on the GPU. A zero exponent uses scale 1.
    if coefficients.dtype == jnp.float32:
        bits = lax.bitcast_convert_type(scale, jnp.uint32)
        power = lax.bitcast_convert_type(bits & jnp.uint32(0x7F800000), jnp.float32)
    else:
        bits = lax.bitcast_convert_type(scale, jnp.uint64)
        power = lax.bitcast_convert_type(bits & jnp.uint64(0x7FF0000000000000), jnp.float64)
    # Compare before division: an inexact subnormal can round up to tiny.
    threshold = power * jnp.finfo(c.dtype).tiny
    normalization_failed = jnp.any((c != 0) & (jnp.abs(c) < threshold), axis=0)
    d, e, b, a = _safe_divide(c, power)
    linear = _safe_divide(-d, e)
    quadratic, disc = _quadratic_roots(d, e, b)
    infinity = jnp.full_like(a, jnp.inf)
    quadratic = jnp.concatenate([quadratic, infinity[None]], axis=0)
    fallback = jnp.where((b != 0)[None], quadratic, jnp.stack([linear, infinity, infinity]))
    fallback = jnp.where(((b != 0) | (e != 0))[None], fallback, jnp.inf)

    # The coefficient-axis length is static. Do not trace cubic machinery for
    # the common quadratic query, even when input finiteness is only known later.
    if coefficients.shape[0] == 4:
        # Depressed cubic y^3+p*y+q3=0. Cardano for one root; trig for three.
        B, C, D = (_safe_divide(v, a) for v in (b, e, d))
        p = C - B * B / 3
        q3 = 2 * B**3 / 27 - B * C / 3 + D
        delta = (q3 / 2) ** 2 + (p / 3) ** 3
        # Classify multiplicity using the homogeneous discriminant. In particular,
        # exact dyadic double roots must not disappear when p/3 rounds before cubing.
        cubic_disc = (
            b * b * e * e - 4 * a * e**3 - 4 * b**3 * d - 27 * a * a * d * d + 18 * a * b * e * d
        )
        repeated_case = cubic_disc == 0
        delta = jnp.where(repeated_case & jnp.isfinite(delta), 0, delta)
        u = jnp.cbrt(-q3 / 2 - jnp.copysign(jnp.sqrt(jnp.maximum(delta, 0)), q3))
        v = _safe_divide(-p / 3, u)
        single = u + v - B / 3
        # At delta=0 include the second (possibly repeated) real root.
        repeated = -(u + v) / 2 - B / 3
        cardano = jnp.stack([single, jnp.where(delta == 0, repeated, infinity), infinity])
        radius = jnp.sqrt(jnp.maximum(-p / 3, 0))
        angle = jnp.arccos(jnp.clip(_safe_divide(-q3 / 2, radius**3), -1, 1))
        trig = jnp.stack(
            [2 * radius * jnp.cos((angle + 2 * k * jnp.pi) / 3) - B / 3 for k in range(3)]
        )
        cubic = jnp.where(((cubic_disc > 0) & (p < 0))[None], trig, cardano)
        # Small roots can lose every significant digit in the shift by B/3.
        # Retain only the largest-magnitude candidate, then recover the other
        # roots by deflation (Kahan, To Solve a Real Cubic Equation, Sec. 3).
        index = jnp.argmax(jnp.where(jnp.isfinite(cubic), jnp.abs(cubic), -jnp.inf), axis=0)
        root = jnp.take_along_axis(cubic, index[None], axis=0)[0]
        root = _polish_roots(root, d, e, b, a)
        root = jnp.where(d == 0, 0, root)
        forward_b = a * root + b
        forward_c = forward_b * root + e
        reverse_c = _safe_divide(-d, root)
        reverse_b = _safe_divide(reverse_c - e, root)
        # Equivalent to |a*root^3|>|d| without forming root^3.
        reverse = (root != 0) & (
            jnp.abs(a) > jnp.abs(_safe_divide(_safe_divide(reverse_c, root), root))
        )
        factor_b = jnp.where(reverse, reverse_b, forward_b)
        factor_c = jnp.where(reverse, reverse_c, forward_c)
        remaining, factor_disc = _quadratic_roots(factor_c, factor_b, a)
        cubic = jnp.concatenate([root[None], remaining], axis=0)
        candidates = jnp.where((a != 0)[None], cubic, fallback)
    else:
        candidates = fallback
    candidates = _polish_roots(candidates, d, e, b, a)

    lo, hi = (jnp.asarray(x, coefficients.dtype) for x in domain)
    finite_input = jnp.all(jnp.isfinite(coefficients), axis=0) & (lo <= hi)
    zero = scale == 0
    failure = normalization_failed
    if coefficients.shape[0] == 4:
        failure |= (a != 0) & (
            ((d != 0) & (~jnp.isfinite(p) | ~jnp.isfinite(q3) | ~jnp.isfinite(delta)))
            | ~jnp.isfinite(root)
            | ~jnp.isfinite(factor_disc)
            | ((factor_disc >= 0) & ~jnp.all(jnp.isfinite(candidates), axis=0))
            | ((cubic_disc > 0) & (factor_disc < 0))
            | jnp.any(jnp.isfinite(candidates) & ~_small_residual(candidates, d, e, b, a), axis=0)
        )
    failure |= (a == 0) & (b != 0) & ~jnp.isfinite(disc)
    failure |= (a == 0) & (b == 0) & (e != 0) & ~jnp.isfinite(linear)
    status = jnp.where(
        ~finite_input,
        RootStatus.INVALID_INPUT,
        jnp.where(
            zero,
            RootStatus.IDENTICALLY_ZERO,
            jnp.where(failure, RootStatus.NUMERICAL_FAILURE, RootStatus.OK),
        ),
    )
    in_lower = candidates > lo if lower_open else candidates >= lo
    valid = (
        jnp.isfinite(candidates) & in_lower & (candidates <= hi) & (status == RootStatus.OK)[None]
    )
    roots = jnp.sort(jnp.where(valid, candidates, jnp.inf), axis=0)
    valid = jnp.isfinite(roots)
    return RootResult(jnp.where(valid, roots, jnp.nan), valid, status)


def first_root(result: RootResult) -> tuple[jnp.ndarray, jnp.ndarray]:
    """First admissible root, with (hit, -inf) for no usable candidate."""
    hit = jnp.any(result.valid, axis=0)
    return hit, jnp.where(hit, result.roots[0], -jnp.inf)


def envelope_roots(
    poly: MixedIntervalPolynomial,
    *,
    side: jnp.ndarray,
    domain: tuple = (0.0, jnp.inf),
    lower_open: bool = True,
    level: jnp.ndarray = 0.0,
) -> RootResult:
    """Roots of a selected envelope on t>=0 (side +1 upper, -1 lower).

    Only fixed lower-degree coefficients and an interval top degree, or all-fixed
    polynomials, are supported. Negative domains are rejected via INVALID_INPUT.
    """
    if poly.dim != 1:
        raise ValueError("Envelope roots require a univariate polynomial")
    _top_degree_layout(poly)
    lower, upper = ia.endpoints(poly.interval_coeffs)
    top = jnp.where(jnp.asarray(side) == 1, upper, lower)
    coefficients = jnp.concatenate([poly.real_coeffs, top], axis=0)
    coefficients = coefficients.at[0].add(-jnp.asarray(level, poly.dtype))
    result = real_roots(coefficients, domain=domain, lower_open=lower_open)
    allowed = (jnp.asarray(domain[0]) >= 0) & ((jnp.asarray(side) == 1) | (jnp.asarray(side) == -1))
    return RootResult(
        jnp.where(allowed, result.roots, jnp.nan),
        result.valid & allowed,
        jnp.where(allowed, result.status, RootStatus.INVALID_INPUT),
    )


def solve_3rd_order_bound(
    K0: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    K3: jnp.ndarray,
    steps: int = 6,
    *,
    implementation: str = "jax",
) -> jnp.ndarray:
    """Approximate nonnegative root of K1*r+K2*r^2+K3*r^3=K0, all K>=0.

    Newton starts at an upper bound; final residual scaling makes the returned
    radius feasible in real arithmetic. This is not a rounding-certified bound.
    The default six steps make exact-arithmetic iteration error smaller than
    float64 precision; rounding and arithmetic range remain separate limits.
    Return 0 for K0=0, +inf for positive K0 with no nonconstant terms, and NaN
    for invalid coefficients. Iteration count is static and must be nonnegative.
    Warp keeps the fixed-budget solve in each thread's registers. Subnormal
    inputs are outside the expected accuracy domain for both implementations.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    K0, K1, K2, K3 = jnp.broadcast_arrays(K0, K1, K2, K3)
    if implementation == "warp":
        from jnp_bounds.warp_kernels.api import solve_3rd_order_bound as warp_bound

        if jnp.result_type(K0, K1, K2, K3) not in (jnp.float32, jnp.float64):
            raise TypeError("Warp cubic bound solving supports float32 and float64")
        return warp_bound(K0, K1, K2, K3, steps=steps)
    if implementation != "jax":
        raise ValueError(f"Unknown cubic bound implementation {implementation!r}")
    # Write r = 2**shift * t and divide the equation by 2**e0.
    # For each active term i, ei + i*shift <= e0, with equality to
    # within i-1 for the limiting term. Thus Newton works at unit scale.
    dtype = jnp.result_type(K0, K1, K2, K3, 0.0)
    m0, e0 = jnp.frexp(K0.astype(dtype))
    terms = tuple(k.astype(dtype) for k in (K1, K2, K3))
    # A finite sentinel larger than any difference of two float exponents.
    s1, s2, s3 = (
        jnp.where(k > 0, (e0 - jnp.frexp(k)[1]) // i, 4096) for i, k in enumerate(terms, 1)
    )
    shift = jnp.minimum(s1, jnp.minimum(s2, s3))
    # Normalize the bounded coefficients by m0 so the right-hand side is one.
    a, b, c = (_safe_divide(jnp.ldexp(k, i * shift - e0), m0) for i, k in enumerate(terms, 1))
    # The first monomial to reach one supplies the starting upper bound.
    inverse = jnp.maximum(a, jnp.maximum(jnp.sqrt(b), jnp.cbrt(c)))
    t = _safe_divide(1, inverse)
    for _ in range(steps):
        value = t * (a + t * (b + t * c))
        derivative = a + t * (2 * b + t * 3 * c)
        t = jnp.maximum(0, t - _safe_divide(value - 1, derivative))
    value = t * (a + t * (b + t * c))
    t = t * jnp.minimum(1, _safe_divide(1, value))
    r = jnp.ldexp(t, shift)
    active = (K1 > 0) | (K2 > 0) | (K3 > 0)
    valid = (
        jnp.isfinite(K0)
        & jnp.isfinite(K1)
        & jnp.isfinite(K2)
        & jnp.isfinite(K3)
        & (K0 >= 0)
        & (K1 >= 0)
        & (K2 >= 0)
        & (K3 >= 0)
    )
    return jnp.where(valid, jnp.where(K0 == 0, 0, jnp.where(active, r, jnp.inf)), jnp.nan)


def quadratic_distance_root(
    constant: jnp.ndarray,
    projected_gradient: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    error_radius: jnp.ndarray,
    *,
    steps: int = 24,
    implementation: str = "jax",
) -> jnp.ndarray:
    """Distance to c + v.x + sum((eigenvalues-error_radius)*x**2) = 0.

    c and error_radius must be finite and nonnegative; invalid inputs return NaN.
    Gradient and eigenvalues have shape [D, *batch]; scalar inputs broadcast over
    the batch. Return zero at c=0 and infinity when the quadratic has no zero.
    Warp supports D=1,2,3 and keeps the solve in one thread's registers.
    Subnormal values may flush to zero; accuracy is not expected for subnormal inputs.

    Safeguarded Newton stays on mu >= max(0, -min(eigenvalues-error_radius)).
    At any positive mu on this branch, (c-sum(v**2/(4*(a+mu))))/mu is a lower
    bound on squared distance in real arithmetic. Maximize this dual quantity,
    rather than returning the norm of an unconverged stationary point. Handle
    its singular boundary (the trust-region hard case) separately. The fixed
    iteration budget and floating arithmetic do not certify rounding or accuracy.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    v, lam = jnp.asarray(projected_gradient), jnp.asarray(eigenvalues)
    if v.ndim < 1 or lam.ndim < 1 or v.shape[0] != lam.shape[0] or not v.shape[0]:
        raise ValueError("Gradient and eigenvalues require the same nonempty dimension axis")
    if v.dtype not in (jnp.float32, jnp.float64) or lam.dtype != v.dtype:
        raise TypeError("Gradient and eigenvalues must share a float32/float64 dtype")
    c, error = (jnp.asarray(x, v.dtype) for x in (constant, error_radius))
    shape = jnp.broadcast_shapes(v.shape[1:], lam.shape[1:], c.shape, error.shape)
    v, lam = (
        jnp.broadcast_to(
            x.reshape((x.shape[0],) + (1,) * (len(shape) + 1 - x.ndim) + x.shape[1:]),
            (x.shape[0], *shape),
        )
        for x in (v, lam)
    )
    c, error = (jnp.broadcast_to(x, shape) for x in (c, error))
    if implementation == "warp":
        from jnp_bounds.warp_kernels.api import quadratic_distance_root as warp_distance

        return warp_distance(c, v, lam, error, steps=steps)
    if implementation != "jax":
        raise ValueError(f"Unknown distance implementation {implementation!r}")

    a = lam - error
    mu0 = jnp.maximum(0, -jnp.min(a, axis=0))
    z = a + mu0
    boundary_x = _safe_divide(v / 2, z)
    boundary_x = jnp.where(z != 0, boundary_x, 0)
    boundary_value = c - jnp.sum(((z + mu0) * boundary_x) * boundary_x, axis=0)
    singular = jnp.any((z == 0) & (v != 0), axis=0)
    boundary = ~singular & (boundary_value >= 0)
    boundary_radius = jnp.sqrt(
        jnp.maximum(0, jnp.sum(boundary_x**2, axis=0) + _safe_divide(boundary_value, mu0))
    )
    boundary_radius = jnp.where((mu0 == 0) & (boundary_value > 0), jnp.inf, boundary_radius)

    vscale = jnp.max(jnp.abs(v), axis=0)
    norm = vscale * jnp.sqrt(jnp.sum(_safe_divide(v, vscale) ** 2, axis=0))
    # Twice a root of the upper estimate
    # sum((z+mu0+2*delta)*v**2/(4*(z+delta)**2))
    # <= ||v||**2/(2*delta) + mu0*||v||**2/(4*delta**2).
    hi = _safe_divide(norm, c) * (norm / 2 + jnp.hypot(norm / 2, jnp.sqrt(c) * jnp.sqrt(mu0)))
    lo = jnp.zeros_like(c)
    delta = hi
    best = jnp.zeros_like(c)
    for _ in range(steps):
        denom = z + delta
        x = _safe_divide(v / 2, denom)
        value = c - jnp.sum(((z + mu0 + 2 * delta) * x) * x, axis=0)
        derivative = jnp.sum(2 * _safe_divide(mu0 + delta, denom) * x * x, axis=0)
        dual = _safe_divide(c - jnp.sum((v / 2) * x, axis=0), mu0 + delta)
        best = jnp.maximum(best, dual)
        lo = jnp.where(value < 0, delta, lo)
        hi = jnp.where(value < 0, hi, delta)
        newton = delta - _safe_divide(value, derivative)
        delta = jnp.where(
            jnp.isfinite(newton) & (derivative > 0) & (newton > lo) & (newton < hi),
            newton,
            lo + (hi - lo) / 2,
        )
    x = _safe_divide(v / 2, z + delta)
    dual = _safe_divide(c - jnp.sum((v / 2) * x, axis=0), mu0 + delta)
    radius = jnp.sqrt(jnp.maximum(best, dual))
    radius = jnp.where(boundary, boundary_radius, radius)
    valid = (
        jnp.isfinite(c)
        & (c >= 0)
        & jnp.isfinite(error)
        & (error >= 0)
        & jnp.all(jnp.isfinite(v) & jnp.isfinite(lam) & jnp.isfinite(a), axis=0)
    )
    return jnp.where(valid, jnp.where(c == 0, 0, radius), jnp.nan)


def ray_envelope_roots(
    poly: MixedIntervalPolynomial,
    direction: jnp.ndarray,
    *,
    side: jnp.ndarray,
    domain: tuple = (0.0, jnp.inf),
    lower_open: bool = True,
    level: jnp.ndarray = 0.0,
    implementation: str = "jax",
) -> RootResult:
    """Envelope roots after z=t*direction; Warp fuses degree 1/2/3 queries.

    The JAX path is the readable reference. Warp uses native directed interval
    arithmetic, so endpoint widths and near-boundary root decisions can differ.
    Neither path certifies root isolation. Domain parameters broadcast over the
    coefficient data shape; direction uses [D] or [D, *data_shape].
    """
    match implementation:
        case "jax":
            from jnp_bounds.mixed_polynomials_arithmetic import restrict_to_line

            return envelope_roots(
                restrict_to_line(poly, direction),
                side=side,
                domain=domain,
                lower_open=lower_open,
                level=level,
            )
        case "warp":
            from jnp_bounds.warp_kernels.api import ray_envelope_roots as warp_roots

            return warp_roots(
                poly, direction, side=side, domain=domain, lower_open=lower_open, level=level
            )
        case _:
            raise ValueError(f"Unknown ray-root implementation {implementation!r}")
