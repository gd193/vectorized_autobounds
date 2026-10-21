"""Register-local ray restriction and degree <=2 envelope roots.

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

from .interval_arithmetic import corrected_interval_arithmetic
from .types import dtype_to_vec2_map


@cache
def restriction_function(dtype, dim: int, degree: int, interval_top: bool):
    """Substitute z=t*direction; fixed prefix and endpoint top remain in registers."""
    if degree not in (1, 2):
        raise NotImplementedError("Warp ray restriction currently supports degrees 1 and 2")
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


@cache
def quadratic_root_function(dtype, lower_open: bool):
    """Match JAX quadratic/linear statuses, stable q formula and guarded polishing."""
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
    def solve(d0: dtype, e0: dtype, b0: dtype, lo: dtype, hi: dtype):
        roots = roots_t(dtype(wp.inf))
        status = wp.int32(wp.static(ok))
        scale = wp.max(wp.abs(d0), wp.max(wp.abs(e0), wp.abs(b0)))
        if not (wp.isfinite(d0) and wp.isfinite(e0) and wp.isfinite(b0) and lo <= hi):
            status = wp.int32(wp.static(invalid))
        elif scale == dtype(0):
            status = wp.int32(wp.static(zero))
        else:
            power = exponent_scale(scale)
            if power == dtype(0):
                power = dtype(1)
            d, e, b = d0 / power, e0 / power, b0 / power
            if b != dtype(0):
                disc = e * e - dtype(4) * b * d
                if not wp.isfinite(disc):
                    status = wp.int32(wp.static(failure))
                elif disc >= dtype(0):
                    q = -dtype(0.5) * (e + wp.copysign(wp.sqrt(disc), e))
                    roots[0] = q / b
                    roots[1] = roots[0]
                    if q != dtype(0):
                        roots[1] = d / q
            elif e != dtype(0):
                roots[0] = -d / e
                if not wp.isfinite(roots[0]):
                    status = wp.int32(wp.static(failure))
            for i in range(3):
                x = roots[i]
                if wp.isfinite(x):
                    for _iteration in range(2):
                        residual = (b * x + e) * x + d
                        derivative = dtype(2) * b * x + e
                        if derivative != dtype(0):
                            updated = x - residual / derivative
                            new_residual = (b * updated + e) * updated + d
                            if wp.isfinite(updated) and wp.abs(new_residual) < wp.abs(residual):
                                x = updated
                    roots[i] = x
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

    return solve
