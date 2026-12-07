from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map


@cache
def interval_negative_function(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def negative(value: interval) -> interval:
        return interval(-value[1], -value[0])

    return negative


@cache
def interval_hull_function(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def join(a: interval, b: interval) -> interval:
        if wp.isnan(a) or wp.isnan(b):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(wp.min(a[0], b[0]), wp.max(a[1], b[1]))

    return join


@cache
def outward_step_function(dtype):
    """Widen each endpoint by one representable step, like JAX's nextafter."""
    ctype, suffix = ("float", "f") if dtype == wp.float32 else ("double", "")
    interval = dtype_to_vec2_map[dtype]

    @wp.func_native(
        f"""
        {ctype} target = static_cast<{ctype}>(upper ? INFINITY : -INFINITY);
        #ifdef __CUDA_ARCH__
        return nextafter{suffix}(x, target);
        #else
        return __builtin_nextafter{suffix}(x, target);
        #endif
        """
    )
    def step(x: dtype, upper: bool) -> dtype: ...

    @wp.func(module="unique")
    def outward(value: interval) -> interval:
        return interval(step(value[0], False), step(value[1], True))

    return outward


@cache
def upper_fma_function(dtype):
    """Upper bound on a*b+c with one directed instruction on CUDA."""
    scalar, op, suffix = ("float", "__fmaf_ru", "f") if dtype == wp.float32 else ("double", "__fma_ru", "")

    @wp.func_native(f"""
        #ifdef __CUDA_ARCH__
        return {op}(a, b, c);
        #else
        return __builtin_nextafter{suffix}(__builtin_fma{suffix}(a, b, c), static_cast<{scalar}>(INFINITY));
        #endif
    """)
    def upper_fma(a: dtype, b: dtype, c: dtype) -> dtype: ...

    return upper_fma


@cache
def corrected_interval_arithmetic(dtype):
    """Directed endpoint operations; no final-enclosure padding.

    CUDA uses hardware round-down/up add and multiply (default non-fast-math
    compilation). This avoids residual/nextafter emulation and can be narrower
    than JAX's product bounds. Fixed real coefficients are untouched.
    CPU retains JAX-style residual addition and one-step product bounds.
    Transcendental/derivative underflow errors remain separate limitations.
    See CUDA Programming Guide, Floating-Point Computation, intrinsic functions.

    Checked products use directed multiplies with a predicated 0*inf repair.
    Keeping that repair inside each endpoint avoids expanding a raw operation
    plus its checked retry at every term of an unrolled polynomial product.
    This contract concerns interval operations, not the surrounding ordinary
    arithmetic, whose FMA contraction may vary by kernel.
    Returns (add, points, point, mul, square, mul_nonneg, nonneg_mul,
    point_nonneg); the *nonneg operations require the named operand >= 0.

    """
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Corrected interval arithmetic requires float32/float64")
    ctype, suffix = ("float", "f") if dtype == wp.float32 else ("double", "")
    prefix = "__f" if dtype == wp.float32 else "__d"
    # These two cases exclude NaNs without separate isnan tests. Bitwise bool
    # operations avoid short-circuit branches; fabs also avoids libdevice's
    # expanded double-precision isinf classification.
    zero_inf = "(((a == 0) & (fabs(b) == INFINITY)) | ((b == 0) & (fabs(a) == INFINITY)))"
    interval = dtype_to_vec2_map[dtype]

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        return upper ? {prefix}add_ru(a, b) : {prefix}add_rd(a, b);
        #else
        volatile {ctype} h = a + b;
        volatile {ctype} v = h - a;
        volatile {ctype} hv = h - v;
        volatile {ctype} av = a - hv;
        volatile {ctype} bv = b - v;
        {ctype} error = av + bv;
        bool inward = upper ? error > 0 : error < 0;
        bool overflow = upper ? h == -INFINITY : h == INFINITY;
        bool adjust = inward || (isfinite(a) && isfinite(b) && (overflow || isnan(error)));
        return adjust ? __builtin_nextafter{suffix}(h, static_cast<{ctype}>(upper ? INFINITY : -INFINITY)) : static_cast<{ctype}>(h);
        #endif
    """
    )
    def add_endpoint(a: dtype, b: dtype, upper: bool) -> dtype: ...

    # Both CUDA variants share the CPU fallback; no raw-product shortcut there.
    cpu_product = f"""
        {ctype} h = a * b;
        bool zero = a == 0 || b == 0;
        if (zero && (isinf(a) || isinf(b)) && !isnan(a) && !isnan(b)) h = 0;
        bool exact = zero || fabs(a) == 1 || fabs(b) == 1 || !(isfinite(a) && isfinite(b));
        return exact ? h : __builtin_nextafter{suffix}(h, static_cast<{ctype}>(upper ? INFINITY : -INFINITY));
    """

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        if {zero_inf}
            return static_cast<{ctype}>(0);
        return upper ? {prefix}mul_ru(a, b) : {prefix}mul_rd(a, b);
        #else
        {cpu_product}
        #endif
    """
    )
    def mul_endpoint(a: dtype, b: dtype, upper: bool) -> dtype: ...

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        return upper ? {prefix}mul_ru(a, b) : {prefix}mul_rd(a, b);
        #else
        {cpu_product}
        #endif
    """
    )
    def mul_raw(a: dtype, b: dtype, upper: bool) -> dtype: ...

    @wp.func
    def add(a: interval, b: interval) -> interval:
        return interval(add_endpoint(a[0], b[0], False), add_endpoint(a[1], b[1], True))

    @wp.func
    def points(a: dtype, b: dtype) -> interval:
        return interval(mul_endpoint(a, b, False), mul_endpoint(a, b, True))

    @wp.func
    def point(a: interval, b: dtype) -> interval:
        # Preserve the original min/max behavior for invalid NaN endpoints.
        if wp.isnan(a[0]) or wp.isnan(a[1]):
            l = points(a[0], b)
            u = points(a[1], b)
            return interval(wp.min(l[0], u[0]), wp.max(l[1], u[1]))
        lo = wp.where(b >= dtype(0), a[0], a[1])
        hi = wp.where(b >= dtype(0), a[1], a[0])
        return interval(mul_endpoint(lo, b, False), mul_endpoint(hi, b, True))

    @wp.func
    def mul(a: interval, b: interval) -> interval:
        a0, a1, b0, b1 = a[0], a[1], b[0], b[1]
        # A strictly signed multiplier needs only the two monotone extrema.
        # The four-corner form uses fewer registers in float64.
        # Keep zero endpoints on the four-corner path to preserve signed zeros.
        if wp.static(dtype == wp.float32):
            if a0 <= a1 and b0 <= b1 and b0 != dtype(0) and b1 != dtype(0):
                positive = a0 > dtype(0)
                if positive or a1 < dtype(0):
                    left = wp.where(positive, b0, b1)
                    right = wp.where(positive, b1, b0)
                    return interval(
                        mul_endpoint(wp.where(left >= dtype(0), a0, a1), left, False),
                        mul_endpoint(wp.where(right >= dtype(0), a1, a0), right, True),
                    )
        l = point(a, b0)
        u = point(a, b1)
        return interval(wp.min(l[0], u[0]), wp.max(l[1], u[1]))

    @wp.func
    def nonneg_products(a: interval, m: interval) -> interval:
        # a*m for 0 <= m[0] <= m[1]: each endpoint product is monotone in m.
        lo = mul_raw(a[0], wp.where(a[0] >= dtype(0), m[0], m[1]), False)
        hi = mul_raw(a[1], wp.where(a[1] >= dtype(0), m[1], m[0]), True)
        return interval(lo, hi)

    # Equal to mul(a, m) / mul(m, a) for valid intervals up to the sign of a
    # zero endpoint; the NaN fallback keeps the corresponding operand order.
    @wp.func
    def mul_nonneg(a: interval, m: interval) -> interval:
        r = nonneg_products(a, m)
        if wp.isnan(r[0]) or wp.isnan(r[1]):
            return mul(a, m)
        return r

    @wp.func
    def nonneg_mul(m: interval, a: interval) -> interval:
        r = nonneg_products(a, m)
        if wp.isnan(r[0]) or wp.isnan(r[1]):
            return mul(m, a)
        return r

    @wp.func
    def point_nonneg(a: interval, b: dtype) -> interval:
        # Requires b >= 0; equals point(a, b) bitwise. A NaN b is caught below.
        lo = mul_raw(a[0], b, False)
        hi = mul_raw(a[1], b, True)
        if wp.isnan(lo) or wp.isnan(hi):
            return point(a, b)
        return interval(lo, hi)

    @wp.func
    def square(a: interval) -> interval:
        near = wp.min(wp.abs(a[0]), wp.abs(a[1]))
        far = wp.max(wp.abs(a[0]), wp.abs(a[1]))
        # near, far >= 0 (or NaN), so 0*inf cannot occur: raw products are exact.
        lo = wp.max(dtype(0), mul_raw(near, near, False))
        if a[0] <= dtype(0) and a[1] >= dtype(0):
            lo = dtype(0)
        hi = mul_raw(far, far, True)
        return interval(lo, hi)

    return add, points, point, mul, square, mul_nonneg, nonneg_mul, point_nonneg


@cache
def interval_power_functions(dtype: type) -> tuple:
    """Return a directed endpoint cube; the real map is monotone on R."""
    _, points, point, _, _, _, _, _ = corrected_interval_arithmetic(dtype)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def cube(a: interval) -> interval:
        left = point(points(a[0], a[0]), a[0])
        right = point(points(a[1], a[1]), a[1])
        return interval(left[0], right[1])

    return (cube,)


@cache
def midpoint_radius_functions(dtype):
    """Register-local endpoint conversion, sharing CUDA directed additions."""
    interval = dtype_to_vec2_map[dtype]
    add = corrected_interval_arithmetic(dtype)[0]

    @wp.func
    def unpack(value: interval) -> interval:
        return add(interval(value[0], value[0]), interval(-value[1], value[1]))

    @wp.func
    def pack(value: interval) -> interval:
        lo, hi = value[0], value[1]
        if wp.isnan(lo) or wp.isnan(hi) or lo > hi:
            return interval(dtype(wp.nan), dtype(wp.nan))
        if lo == hi:
            return interval(lo, dtype(0))
        if wp.isinf(lo) or wp.isinf(hi):
            return interval(dtype(0), dtype(wp.inf))
        m = lo * dtype(0.5) + hi * dtype(0.5)
        dl = add(interval(m, m), interval(-lo, -lo))
        du = add(interval(hi, hi), interval(-m, -m))
        return interval(m, wp.max(dl[1], du[1]))

    return pack, unpack


@cache
def integer_power_function(dtype: type, exponent: int):
    """Checked interval hull of x**exponent; exponent selected in Python."""
    if exponent < 0:
        raise ValueError("Interval integer powers require nonnegative exponents")
    interval = dtype_to_vec2_map[dtype]
    _, _, _, mul, square, _, _, _ = corrected_interval_arithmetic(dtype)
    bits = tuple(int(bit) for bit in bin(exponent)[3:])

    @wp.func(module="unique")
    def power(a: interval) -> interval:
        if wp.static(exponent == 0):
            return interval(dtype(1), dtype(1))
        elif wp.static(exponent == 1):
            return a
        elif wp.static(exponent == 2):
            return square(a)
        else:
            if wp.isnan(a[0]) or wp.isnan(a[1]):
                return interval(dtype(wp.nan), dtype(wp.nan))
            lo, hi = interval(a[0], a[0]), interval(a[1], a[1])
            left, right = lo, hi
            for i in range(wp.static(len(bits))):
                left, right = square(left), square(right)
                if wp.static(bits[i] != 0):
                    left, right = mul(left, lo), mul(right, hi)
            if wp.static(exponent % 2 == 1):
                return interval(left[0], right[1])
            lower = wp.min(left[0], right[0])
            if a[0] <= dtype(0) and a[1] >= dtype(0):
                lower = dtype(0)
            return interval(lower, wp.max(left[1], right[1]))

    return power


@cache
def reciprocal_interval_function(dtype: type):
    """Outward reciprocal on a nonzero interval; unbounded across zero."""
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Interval reciprocal requires float32/float64")
    ctype, suffix, prefix = ("float", "f", "__f") if dtype == wp.float32 else ("double", "", "__d")
    interval = dtype_to_vec2_map[dtype]

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        return upper ? {prefix}div_ru(static_cast<{ctype}>(1), x)
                     : {prefix}div_rd(static_cast<{ctype}>(1), x);
        #else
        {ctype} h = static_cast<{ctype}>(1) / x;
        if (isinf(x) || fabs(x) == 1) return h;
        return __builtin_nextafter{suffix}(h, static_cast<{ctype}>(upper ? INFINITY : -INFINITY));
        #endif
        """
    )
    def endpoint(x: dtype, upper: bool) -> dtype: ...

    @wp.func(module="unique")
    def reciprocal(value: interval) -> interval:
        if wp.isnan(value[0]) or wp.isnan(value[1]) or value[0] > value[1]:
            return interval(dtype(wp.nan), dtype(wp.nan))
        if value[0] <= dtype(0) and value[1] >= dtype(0):
            return interval(dtype(-wp.inf), dtype(wp.inf))
        return interval(endpoint(value[1], False), endpoint(value[0], True))

    return reciprocal


@cache
def normal_product_function(dtype: type):
    """Whether a scalar product stays in the finite normal-or-zero domain.

    Check the original operands before multiplication: a flushed nonzero product
    must not masquerade as an exact zero in later checked interval operations.
    """
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Normal-product checking requires float32/float64")
    tiny = 2.0**-126 if dtype == wp.float32 else 2.0**-1022

    @wp.func(module="unique")
    def normal_product(a: dtype, b: dtype) -> bool:
        if not wp.isfinite(a) or not wp.isfinite(b):
            return False
        if a == dtype(0) or b == dtype(0):
            return True
        value = a * b
        return wp.isfinite(value) and wp.abs(value) >= dtype(wp.static(tiny))

    return normal_product


@cache
def normal_interval_arithmetic(dtype: type):
    """Checked products/quotients for formulas restricted to normal intermediates.

    Returns (normal, add, points, point, multiply, square, reciprocal, divide). Nonzero
    underflow, overflow, or unresolved quotients produce NaN. This eligibility
    layer preserves the directed rounding of corrected_interval_arithmetic.
    """
    interval = dtype_to_vec2_map[dtype]
    add, points, point, mul, square, _, _, _ = corrected_interval_arithmetic(dtype)
    reciprocal = reciprocal_interval_function(dtype)
    normal_product = normal_product_function(dtype)
    tiny = 2.0**-126 if dtype == wp.float32 else 2.0**-1022

    @wp.func(module="unique")
    def normal(value: interval) -> bool:
        return (
            wp.isfinite(value[0])
            and wp.isfinite(value[1])
            and (value[0] == dtype(0) or wp.abs(value[0]) >= dtype(wp.static(tiny)))
            and (value[1] == dtype(0) or wp.abs(value[1]) >= dtype(wp.static(tiny)))
        )

    @wp.func(module="unique")
    def safe_add(a: interval, b: interval) -> interval:
        value = add(a, b)
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        if value[0] == dtype(0) and value[1] == dtype(0) and (a[0] != -b[0] or a[1] != -b[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def safe_square(a: interval) -> interval:
        if not normal_product(a[0], a[0]) or not normal_product(a[1], a[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        value = square(a)
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def safe_reciprocal(a: interval) -> interval:
        value = reciprocal(a)
        if not normal(value) or value[0] == dtype(0) or value[1] == dtype(0):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def safe_mul(a: interval, b: interval) -> interval:
        if not (
            normal_product(a[0], b[0])
            and normal_product(a[0], b[1])
            and normal_product(a[1], b[0])
            and normal_product(a[1], b[1])
        ):
            return interval(dtype(wp.nan), dtype(wp.nan))
        value = mul(a, b)
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def safe_point(a: interval, b: dtype) -> interval:
        if not normal_product(a[0], b) or not normal_product(a[1], b):
            return interval(dtype(wp.nan), dtype(wp.nan))
        value = point(a, b)
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def safe_points(a: dtype, b: dtype) -> interval:
        if not normal_product(a, b):
            return interval(dtype(wp.nan), dtype(wp.nan))
        value = points(a, b)
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def divide(a: interval, b: interval) -> interval:
        return safe_mul(a, safe_reciprocal(b))

    return normal, safe_add, safe_points, safe_point, safe_mul, safe_square, safe_reciprocal, divide


@cache
def value_range_intersection(dtype):
    """Intersect independently valid scalar ranges, preserving invalid inputs."""
    interval = dtype_to_vec2_map[dtype]

    @wp.func(module="unique")
    def intersect(a: interval, b: interval) -> interval:
        lo, hi = wp.max(a[0], b[0]), wp.min(a[1], b[1])
        if wp.isnan(a[0]) or wp.isnan(a[1]) or wp.isnan(b[0]) or wp.isnan(b[1]) or lo > hi:
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(lo, hi)

    return intersect
