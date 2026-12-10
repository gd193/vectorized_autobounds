"""Register-local ray restriction and degree <=3 envelope roots.

Factories contain no array I/O: callers may fuse them into enclosure kernels.
Roots are floating-point candidates, not certified interval root isolation.
"""

from functools import cache

import warp as wp

from jnp_bounds.polynomial_roots import RootStatus
from jnp_bounds.utils.dim_degree_coefficients import (
    dim_degree_to_coeff_len_cache,
    dim_degree_to_exponents_cache,
)

from ..protocols import as_warp_dtype
from .interval_arithmetic import corrected_interval_arithmetic
from .scalar_math import binary_scaling_functions
from .trigonometry import HEADERS, cos_small
from .types import dtype_to_vec2_map


def restriction_function(dtype, dim: int, degree: int, interval_top: bool):
    """Substitute z=t*direction; fixed prefix and endpoint top remain in registers."""
    return _restriction_function(as_warp_dtype(dtype), int(dim), int(degree), bool(interval_top))


@cache
def _restriction_function(dtype, dim: int, degree: int, interval_top: bool):
    if degree not in (1, 2, 3):
        raise NotImplementedError("Warp ray restriction supports degrees 1, 2 and 3")
    fixed = dim_degree_to_coeff_len_cache[dim, degree - 1]
    count = dim_degree_to_coeff_len_cache[dim, degree] - fixed
    exponents = tuple(
        tuple(int(p) for p in row) for row in dim_degree_to_exponents_cache.static[dim, degree][0]
    )
    real_t = wp.types.vector(length=fixed, dtype=dtype)
    top_t = wp.types.vector(length=2 * count, dtype=dtype)
    direction_t = wp.types.vector(length=dim, dtype=dtype)
    line_t = wp.types.vector(length=degree, dtype=dtype)
    interval = dtype_to_vec2_map[dtype]
    add, _, point, _, _, _, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func
    def restrict(real: real_t, top: top_t, direction: direction_t):
        line = line_t()
        result = interval(dtype(0), dtype(0))
        for i in range(wp.static(fixed + count)):
            scale = dtype(1)
            for axis in range(wp.static(dim)):
                for _power in range(wp.static(exponents[i][axis])):
                    scale = scale * direction[axis]
            if wp.static(i < fixed):
                order = wp.static(sum(exponents[i]))
                line[order] = line[order] + real[i] * scale
            else:
                k = wp.static(i - fixed)
                if wp.static(interval_top):
                    result = add(result, point(interval(top[2 * k], top[2 * k + 1]), scale))
                else:
                    # All-fixed polynomials retain a fixed top coefficient.
                    value = result[0] + top[2 * k] * scale
                    result = interval(value, value)
        return line, result

    return restrict


def real_root_function(dtype, degree: int, lower_open: bool):
    """Degree-specialized JAX root semantics, with cubic deflation in registers."""
    return _real_root_function(as_warp_dtype(dtype), int(degree), bool(lower_open))


@cache
def _real_root_function(dtype, degree: int, lower_open: bool):
    roots_t = wp.types.vector(length=3, dtype=dtype)
    ok = int(RootStatus.OK)
    zero = int(RootStatus.IDENTICALLY_ZERO)
    invalid = int(RootStatus.INVALID_INPUT)
    failure = int(RootStatus.NUMERICAL_FAILURE)
    ctype, uint, mask = (
        ("float", "unsigned int", "0x7F800000u")
        if dtype == wp.float32
        else ("double", "unsigned long long", "0x7FF0000000000000ull")
    )

    @wp.func_native(f"union {{ {ctype} f; {uint} u; }} x; x.f = a; x.u &= {mask}; return x.f;")
    def exponent_scale(a: dtype) -> dtype: ...

    @wp.func
    def divide(a: dtype, b: dtype):
        divisor = b
        if divisor == dtype(0):
            divisor = dtype(1)
        return a / divisor

    @wp.func
    def quadratic(d: dtype, e: dtype, b: dtype):
        roots = roots_t(dtype(wp.inf))
        disc = e * e - dtype(4) * b * d
        if disc >= dtype(0):
            q = -dtype(0.5) * (e + wp.copysign(wp.sqrt(disc), e))
            roots[0] = divide(q, b)
            roots[1] = roots[0]
            if q != dtype(0):
                roots[1] = d / q
        return roots, disc

    @wp.func
    def polish(x0: dtype, d: dtype, e: dtype, b: dtype, a: dtype):
        x = x0
        if wp.isfinite(x):
            for _iteration in range(2):
                residual = ((a * x + b) * x + e) * x + d
                derivative = (dtype(3) * a * x + dtype(2) * b) * x + e
                if derivative != dtype(0):
                    updated = x - residual / derivative
                    new_residual = ((a * updated + b) * updated + e) * updated + d
                    if wp.isfinite(updated) and wp.abs(new_residual) < wp.abs(residual):
                        x = updated
        return x

    @wp.func
    def small_residual(x: dtype, d: dtype, e: dtype, b: dtype, a: dtype):
        t, c0, c1, c2, c3 = x, a, b, e, d
        if wp.abs(x) > dtype(1):
            t, c0, c1, c2, c3 = dtype(1) / x, d, e, b, a
        residual = ((c0 * t + c1) * t + c2) * t + c3
        magnitude = ((wp.abs(c0) * wp.abs(t) + wp.abs(c1)) * wp.abs(t) + wp.abs(c2)) * wp.abs(
            t
        ) + wp.abs(c3)
        eps = dtype(wp.static(2.0**-23 if dtype == wp.float32 else 2.0**-52))
        return (
            wp.isfinite(residual)
            and wp.isfinite(magnitude)
            and wp.abs(residual) <= dtype(16) * eps * magnitude
        )

    @wp.func(module="unique")
    def solve(d0: dtype, e0: dtype, b0: dtype, a0: dtype, lo: dtype, hi: dtype):
        roots = roots_t(dtype(wp.inf))
        status = wp.int32(wp.static(ok))
        scale = wp.max(wp.abs(d0), wp.max(wp.abs(e0), wp.max(wp.abs(b0), wp.abs(a0))))
        # Zero coefficients impose no lower limit on the normalization scale.
        smallest = wp.min(
            wp.min(
                wp.where(d0 == dtype(0), dtype(wp.inf), wp.abs(d0)),
                wp.where(e0 == dtype(0), dtype(wp.inf), wp.abs(e0)),
            ),
            wp.min(
                wp.where(b0 == dtype(0), dtype(wp.inf), wp.abs(b0)),
                wp.where(a0 == dtype(0), dtype(wp.inf), wp.abs(a0)),
            ),
        )
        tiny = dtype(wp.static(2.0 ** (-126 if dtype == wp.float32 else -1022)))
        power = exponent_scale(scale)
        if not (
            wp.isfinite(d0) and wp.isfinite(e0) and wp.isfinite(b0) and wp.isfinite(a0) and lo <= hi
        ):
            status = wp.int32(wp.static(invalid))
        elif scale == dtype(0):
            status = wp.int32(wp.static(zero))
        elif smallest < power * tiny:
            status = wp.int32(wp.static(failure))
        else:
            if power == dtype(0):
                power = dtype(1)
            d, e, b, a = d0 / power, e0 / power, b0 / power, a0 / power
            if wp.static(degree == 3) and a != dtype(0):
                cubic_disc = dtype(0)
                root = dtype(0)
                if d != dtype(0):
                    inverse = dtype(1) / a
                    B, C, D = b * inverse, e * inverse, d * inverse
                    p = C - B * B / dtype(3)
                    q = dtype(2) * B * B * B / dtype(27) - B * C / dtype(3) + D
                    delta = q * q / dtype(4) + p * p * p / dtype(27)
                    cubic_disc = (
                        b * b * e * e
                        - dtype(4) * a * e * e * e
                        - dtype(4) * b * b * b * d
                        - dtype(27) * a * a * d * d
                        + dtype(18) * a * b * e * d
                    )
                    if cubic_disc == dtype(0) and wp.isfinite(delta):
                        delta = dtype(0)
                    if cubic_disc > dtype(0) and p < dtype(0):
                        radius = wp.sqrt(-p / dtype(3))
                        angle = wp.acos(
                            wp.clamp(
                                divide(-q / dtype(2), radius * radius * radius), dtype(-1), dtype(1)
                            )
                        )
                        root = dtype(2) * radius * cos_small(angle / dtype(3)) - B / dtype(3)
                        for k in range(1, 3):
                            candidate = dtype(2) * radius * cos_small(
                                (angle + dtype(2) * dtype(k) * dtype(wp.pi)) / dtype(3)
                            ) - B / dtype(3)
                            if wp.abs(candidate) > wp.abs(root):
                                root = candidate
                    else:
                        u = wp.cbrt(
                            -q / dtype(2) - wp.copysign(wp.sqrt(wp.max(delta, dtype(0))), q)
                        )
                        v = divide(-p / dtype(3), u)
                        root = u + v - B / dtype(3)
                        repeated = -(u + v) / dtype(2) - B / dtype(3)
                        if delta == dtype(0) and wp.abs(repeated) > wp.abs(root):
                            root = repeated
                    if not (wp.isfinite(p) and wp.isfinite(q) and wp.isfinite(delta)):
                        status = wp.int32(wp.static(failure))
                    root = polish(root, d, e, b, a)
                # Recover small roots after selecting the largest-magnitude root
                # (Kahan's forward/reverse deflation, also used by the JAX path).
                factor_b = a * root + b
                factor_c = factor_b * root + e
                reverse_c = divide(-d, root)
                if root != dtype(0) and wp.abs(a) > wp.abs(divide(divide(reverse_c, root), root)):
                    factor_b = (reverse_c - e) / root
                    factor_c = reverse_c
                remaining, disc = quadratic(factor_c, factor_b, a)
                roots = roots_t(root, remaining[0], remaining[1])
                if (
                    not wp.isfinite(root)
                    or not wp.isfinite(disc)
                    or (disc >= dtype(0) and not (wp.isfinite(roots[1]) and wp.isfinite(roots[2])))
                    or (cubic_disc > dtype(0) and disc < dtype(0))
                ):
                    status = wp.int32(wp.static(failure))
            elif b != dtype(0):
                roots, disc = quadratic(d, e, b)
                if not wp.isfinite(disc):
                    status = wp.int32(wp.static(failure))
            elif e != dtype(0):
                roots[0] = -d / e
                if not wp.isfinite(roots[0]):
                    status = wp.int32(wp.static(failure))
            for i in range(3):
                roots[i] = polish(roots[i], d, e, b, a)
                if (
                    wp.static(degree == 3)
                    and a != dtype(0)
                    and wp.isfinite(roots[i])
                    and not small_residual(roots[i], d, e, b, a)
                ):
                    status = wp.int32(wp.static(failure))
        for i in range(3):
            x = roots[i]
            allowed = x >= lo
            if wp.static(lower_open):
                allowed = x > lo
            if not (wp.isfinite(x) and allowed and x <= hi and status == wp.static(ok)):
                roots[i] = dtype(wp.inf)
        # Three fixed slots; no array sort or dynamic allocation.
        a, b, c = roots[0], roots[1], roots[2]
        roots[0] = wp.min(a, wp.min(b, c))
        roots[2] = wp.max(a, wp.max(b, c))
        roots[1] = wp.max(wp.min(a, b), wp.min(wp.max(a, b), c))
        for i in range(3):
            if not wp.isfinite(roots[i]):
                roots[i] = dtype(wp.nan)
        return roots, status

    if dtype == wp.float32:
        wp.set_module_options({"extra_build_options": HEADERS.to_build_options()}, module=solve.module)
    return solve


def cubic_bound_function(dtype, steps: int):
    """Nonnegative cubic radius equation, with the JAX fixed-budget correction."""
    return _cubic_bound_function(as_warp_dtype(dtype), int(steps))


@cache
def _cubic_bound_function(dtype, steps: int):
    fraction, exponent, scale = binary_scaling_functions(dtype)

    @wp.func
    def solve(k0: dtype, k1: dtype, k2: dtype, k3: dtype):
        if not (
            wp.isfinite(k0)
            and wp.isfinite(k1)
            and wp.isfinite(k2)
            and wp.isfinite(k3)
            and k0 >= dtype(0)
            and k1 >= dtype(0)
            and k2 >= dtype(0)
            and k3 >= dtype(0)
        ):
            return dtype(wp.nan)
        if k0 == dtype(0):
            return dtype(0)
        e0 = exponent(k0)
        shift = 4096
        if k1 > dtype(0):
            shift = e0 - exponent(k1)
        if k2 > dtype(0):
            shift = wp.min(shift, (e0 - exponent(k2)) // 2)
        if k3 > dtype(0):
            shift = wp.min(shift, (e0 - exponent(k3)) // 3)
        if shift == 4096:
            return dtype(wp.inf)
        # Solve for t = r / 2**shift in the equation divided by 2**e0.
        m0 = fraction(k0)
        a = scale(k1, shift - e0) / m0
        b = scale(k2, 2 * shift - e0) / m0
        c = scale(k3, 3 * shift - e0) / m0
        t = dtype(1) / wp.max(a, wp.max(wp.sqrt(b), wp.cbrt(c)))
        for _iteration in range(wp.static(steps)):
            value = t * (a + t * (b + t * c))
            derivative = a + t * (dtype(2) * b + t * dtype(3) * c)
            t = wp.max(dtype(0), t - (value - dtype(1)) / derivative)
        value = t * (a + t * (b + t * c))
        return scale(t * wp.min(dtype(1), dtype(1) / value), shift)

    return solve


def quadratic_distance_function(dtype, dim: int, steps: int):
    """Register-local dual distance solve; see polynomial_roots.quadratic_distance_root."""
    return _quadratic_distance_function(as_warp_dtype(dtype), int(dim), int(steps))


@cache
def _quadratic_distance_function(dtype, dim: int, steps: int):
    vector = wp.types.vector(length=dim, dtype=dtype)

    @wp.func
    def evaluate(delta: dtype, c: dtype, v: vector, z: vector, mu0: dtype):
        value, derivative, numerator = c, dtype(0), c
        for i in range(wp.static(dim)):
            denom = z[i] + delta
            if denom == dtype(0):
                denom = dtype(1)
            inverse = dtype(1) / denom
            x = (v[i] / dtype(2)) * inverse
            ratio = (mu0 + delta) * inverse
            value = value - ((z[i] + mu0 + dtype(2) * delta) * x) * x
            derivative = derivative + dtype(2) * ratio * x * x
            numerator = numerator - (v[i] / dtype(2)) * x
        divisor = mu0 + delta
        if divisor == dtype(0):
            divisor = dtype(1)
        return value, derivative, numerator / divisor

    @wp.func
    def solve(c: dtype, v: vector, lam: vector, error: dtype):
        valid = wp.isfinite(c) and c >= dtype(0) and wp.isfinite(error) and error >= dtype(0)
        a = vector()
        amin, vscale = dtype(wp.inf), dtype(0)
        for i in range(wp.static(dim)):
            a[i] = lam[i] - error
            valid = valid and wp.isfinite(v[i]) and wp.isfinite(lam[i]) and wp.isfinite(a[i])
            amin = wp.min(amin, a[i])
            vscale = wp.max(vscale, wp.abs(v[i]))
        if not valid:
            return dtype(wp.nan)
        if c == dtype(0):
            return dtype(0)
        mu0 = wp.max(dtype(0), -amin)
        z = vector()
        singular = False
        boundary_value, boundary_norm, norm_sq = c, dtype(0), dtype(0)
        for i in range(wp.static(dim)):
            z[i] = a[i] + mu0
            if z[i] == dtype(0):
                singular = singular or v[i] != dtype(0)
            else:
                x = (v[i] / dtype(2)) / z[i]
                boundary_value = boundary_value - ((z[i] + mu0) * x) * x
                boundary_norm = boundary_norm + x * x
            if vscale != dtype(0):
                scaled = v[i] / vscale
                norm_sq = norm_sq + scaled * scaled
        if not singular and boundary_value >= dtype(0):
            if mu0 == dtype(0):
                if boundary_value > dtype(0):
                    return dtype(wp.inf)
                return wp.sqrt(boundary_norm)
            return wp.sqrt(wp.max(dtype(0), boundary_norm + boundary_value / mu0))
        norm = vscale * wp.sqrt(norm_sq)
        half = norm / dtype(2)
        # hypot(half, sqrt(c)*sqrt(mu0)), scaled to avoid squaring large values.
        other = wp.sqrt(c) * wp.sqrt(mu0)
        scale = wp.max(half, other)
        hyp = dtype(0)
        if scale != dtype(0):
            u, w = half / scale, other / scale
            hyp = scale * wp.sqrt(u * u + w * w)
        hi = (norm / c) * (half + hyp)
        lo, best = dtype(0), dtype(0)
        # Distinct loop-carried variables: plain delta=hi aliases their Warp SSA
        # storage when the iteration budget exceeds its loop-unrolling limit.
        delta = hi + dtype(0)
        for _iteration in range(wp.static(steps)):
            value, derivative, dual = evaluate(delta, c, v, z, mu0)
            best = wp.max(best, dual)
            if value < dtype(0):
                lo = delta
            else:
                hi = delta
            divisor = derivative
            if divisor == dtype(0):
                divisor = dtype(1)
            newton = delta - value / divisor
            delta = lo + (hi - lo) / dtype(2)
            if wp.isfinite(newton) and derivative > dtype(0) and newton > lo and newton < hi:
                delta = newton
        value, derivative, dual = evaluate(delta, c, v, z, mu0)
        return wp.sqrt(wp.max(best, dual))

    return solve
