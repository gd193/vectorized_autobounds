from functools import cache
from typing import Any

import warp as wp

from jnp_bounds.warp_kernels.utils.types import dtype_to_vec2_map


class IntervalArithmetic:
    """
    Standardized Interval Arithmetic for Warp Kernels.
    Provides register-optimized operations for scalar and interval types.
    """

    def __init__(self, dtype: Any):
        self.dtype = dtype
        self.Interval = dtype_to_vec2_map[dtype]
        self._generate_functions()

    def _generate_functions(self):
        dtype = self.dtype
        Interval = self.Interval

        # --- Addition ---
        @wp.func
        def add_ss(a: dtype, b: dtype) -> dtype:
            return a + b

        @wp.func
        def add_si(a: dtype, b: Interval) -> Interval:
            return Interval(a + b[0], a + b[1])

        @wp.func
        def add_is(a: Interval, b: dtype) -> Interval:
            return Interval(a[0] + b, a[1] + b)

        @wp.func
        def add_ii(a: Interval, b: Interval) -> Interval:
            return Interval(a[0] + b[0], a[1] + b[1])

        self.add = add_ss
        self.add_si = add_si
        self.add_is = add_is
        self.add_ii = add_ii

        # --- Subtraction ---
        @wp.func
        def sub_ss(a: dtype, b: dtype) -> dtype:
            return a - b

        @wp.func
        def sub_si(a: dtype, b: Interval) -> Interval:
            return Interval(a - b[1], a - b[0])

        @wp.func
        def sub_is(a: Interval, b: dtype) -> Interval:
            return Interval(a[0] - b, a[1] - b)

        @wp.func
        def sub_ii(a: Interval, b: Interval) -> Interval:
            return Interval(a[0] - b[1], a[1] - b[0])

        self.sub = sub_ss
        self.sub_si = sub_si
        self.sub_is = sub_is
        self.sub_ii = sub_ii

        # --- Multiplication ---
        @wp.func
        def mul_ss(a: dtype, b: dtype) -> dtype:
            return a * b

        @wp.func
        def mul_si(s: dtype, a: Interval) -> Interval:
            v1, v2 = a[0] * s, a[1] * s
            return Interval(wp.min(v1, v2), wp.max(v1, v2))

        @wp.func
        def mul_is(a: Interval, s: dtype) -> Interval:
            v1, v2 = a[0] * s, a[1] * s
            return Interval(wp.min(v1, v2), wp.max(v1, v2))

        @wp.func
        def mul_ii(a: Interval, b: Interval) -> Interval:
            v1, v2, v3, v4 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
            return Interval(
                wp.min(wp.min(v1, v2), wp.min(v3, v4)), wp.max(wp.max(v1, v2), wp.max(v3, v4))
            )

        self.mul = mul_ss
        self.mul_si = mul_si
        self.mul_is = mul_is
        self.mul_ii = mul_ii

        # --- Square ---
        @wp.func
        def square_s(a: dtype) -> dtype:
            return a * a

        @wp.func
        def square_i(a: Interval) -> Interval:
            sq_l, sq_u = a[0] * a[0], a[1] * a[1]
            is_crossing = (a[0] < dtype(0)) and (a[1] > dtype(0))
            return Interval(wp.where(is_crossing, dtype(0), wp.min(sq_l, sq_u)), wp.max(sq_l, sq_u))

        self.square = square_s
        self.square_i = square_i

        # --- Power (Discrete exponents) ---
        @wp.func
        def pow_s(base: dtype, exp: wp.int32) -> dtype:
            return wp.pow(base, dtype(exp))

        @wp.func
        def pow_i(base: Interval, exp: wp.int32) -> Interval:
            if exp == wp.int32(0):
                return Interval(dtype(1), dtype(1))
            elif exp == wp.int32(1):
                return base
            elif exp == wp.int32(2):
                return square_i(base)

            # General case for even/odd
            if wp.mod(exp, wp.int32(2)) == wp.int32(0):
                p_l, p_u = wp.pow(base[0], dtype(exp)), wp.pow(base[1], dtype(exp))
                is_crossing = (base[0] < dtype(0)) and (base[1] > dtype(0))
                return Interval(wp.where(is_crossing, dtype(0), wp.min(p_l, p_u)), wp.max(p_l, p_u))
            else:
                p_l, p_u = wp.pow(base[0], dtype(exp)), wp.pow(base[1], dtype(exp))
                return Interval(wp.min(p_l, p_u), wp.max(p_l, p_u))

        self.pow = pow_s
        self.pow_i = pow_i


@cache
def corrected_interval_arithmetic(dtype, *, predicate_products=False, unchecked=False):
    """Quadratic-path endpoint operations; no final-enclosure padding.

    CUDA uses hardware round-down/up add and multiply (default non-fast-math
    compilation). This avoids residual/nextafter emulation and can be narrower
    than JAX's product bounds. Fixed real coefficients are untouched.
    CPU retains JAX-style residual addition and one-step product bounds.
    Transcendental/derivative underflow errors remain separate limitations.
    See CUDA Programming Guide, Floating-Point Computation, intrinsic functions.

    Products first use raw directed multiplies. These differ from mul_endpoint
    only by producing NaN (a NaN operand or 0*inf); any NaN defers to the
    checked operation. This contract concerns interval operations, not the
    surrounding ordinary arithmetic, whose FMA contraction may vary by kernel.
    Returns (add, points, point, mul, square, mul_nonneg, nonneg_mul,
    point_nonneg); the *nonneg operations require the named operand >= 0.

    unchecked=True returns the same operations without the per-operation NaN
    branch: a result contains NaN exactly when the checked operation would
    have taken its checked fallback (min/max inside mul propagate NaN). Callers
    must detect NaN before any NaN-dropping min/max and redo the work checked.
    """
    if dtype not in (wp.float32, wp.float64):
        raise ValueError("Corrected interval arithmetic requires float32/float64")
    ctype, suffix = ("float", "f") if dtype == wp.float32 else ("double", "")
    prefix = "__f" if dtype == wp.float32 else "__d"
    # The f32/3D Softplus specialization opts into boolean predicates to avoid
    # short-circuit control flow. Other kernels retain their generated code.
    zero_inf = (
        "(((a == 0) & isinf(b)) | ((b == 0) & isinf(a)))"
        if predicate_products and dtype == wp.float32
        else "((a == 0 || b == 0) && (isinf(a) || isinf(b)) && !isnan(a) && !isnan(b))"
    )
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

    # NaN-propagating min/max; identical to wp.min/wp.max for non-NaN inputs.
    nan_minmax = (
        (
            'float r; asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;',
            'float r; asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;',
        )
        if dtype == wp.float32
        else (
            "return (a != a || b != b) ? a + b : fmin(a, b);",
            "return (a != a || b != b) ? a + b : fmax(a, b);",
        )
    )

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        {nan_minmax[0]}
        #else
        return (a != a || b != b) ? a + b : ((a <= b) ? a : b);
        #endif
    """
    )
    def min_nan(a: dtype, b: dtype) -> dtype: ...

    @wp.func_native(
        f"""
        #ifdef __CUDA_ARCH__
        {nan_minmax[1]}
        #else
        return (a != a || b != b) ? a + b : ((a >= b) ? a : b);
        #endif
    """
    )
    def max_nan(a: dtype, b: dtype) -> dtype: ...

    @wp.func
    def add(a: interval, b: interval) -> interval:
        return interval(add_endpoint(a[0], b[0], False), add_endpoint(a[1], b[1], True))

    @wp.func
    def points(a: dtype, b: dtype) -> interval:
        return interval(mul_endpoint(a, b, False), mul_endpoint(a, b, True))

    @wp.func
    def point_checked(a: interval, b: dtype) -> interval:
        # Preserve the original min/max behavior for invalid NaN endpoints.
        if wp.isnan(a[0]) or wp.isnan(a[1]):
            l = points(a[0], b)
            u = points(a[1], b)
            return interval(wp.min(l[0], u[0]), wp.max(l[1], u[1]))
        lo = wp.where(b >= dtype(0), a[0], a[1])
        hi = wp.where(b >= dtype(0), a[1], a[0])
        return interval(mul_endpoint(lo, b, False), mul_endpoint(hi, b, True))

    @wp.func
    def point(a: interval, b: dtype) -> interval:
        # Both endpoints enter the products, so a NaN endpoint is also caught.
        lo = mul_raw(wp.where(b >= dtype(0), a[0], a[1]), b, False)
        hi = mul_raw(wp.where(b >= dtype(0), a[1], a[0]), b, True)
        if wp.static(not unchecked):  # noqa: SIM102 (compile-time pruning)
            if wp.isnan(lo) or wp.isnan(hi):
                return point_checked(a, b)
        return interval(lo, hi)

    product_min = min_nan if unchecked else wp.min
    product_max = max_nan if unchecked else wp.max

    @wp.func
    def mul(a: interval, b: interval) -> interval:
        l = point(a, b[0])
        u = point(a, b[1])
        return interval(product_min(l[0], u[0]), product_max(l[1], u[1]))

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
        if wp.static(not unchecked):  # noqa: SIM102 (compile-time pruning)
            if wp.isnan(r[0]) or wp.isnan(r[1]):
                return mul(a, m)
        return r

    @wp.func
    def nonneg_mul(m: interval, a: interval) -> interval:
        r = nonneg_products(a, m)
        if wp.static(not unchecked):  # noqa: SIM102 (compile-time pruning)
            if wp.isnan(r[0]) or wp.isnan(r[1]):
                return mul(m, a)
        return r

    @wp.func
    def point_nonneg(a: interval, b: dtype) -> interval:
        # Requires b >= 0; equals point(a, b) bitwise. A NaN b is caught below.
        lo = mul_raw(a[0], b, False)
        hi = mul_raw(a[1], b, True)
        if wp.static(not unchecked):  # noqa: SIM102 (compile-time pruning)
            if wp.isnan(lo) or wp.isnan(hi):
                return point_checked(a, b)
        return interval(lo, hi)

    @wp.func
    def square(a: interval) -> interval:
        near = wp.min(wp.abs(a[0]), wp.abs(a[1]))
        far = wp.max(wp.abs(a[0]), wp.abs(a[1]))
        # near, far >= 0 (or NaN), so 0*inf cannot occur: raw products are exact.
        lo = wp.max(dtype(0), mul_raw(near, near, False))
        if a[0] <= dtype(0) and a[1] >= dtype(0):
            lo = dtype(0)
        return interval(lo, mul_raw(far, far, True))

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
