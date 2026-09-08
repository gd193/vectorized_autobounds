import math

import warp as wp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.warp_kernels.utils.types import get_enclosure_types


def get_elementwise_enclosures(wp_dtype, degree):
    """
    Returns a dictionary of Warp enclosure functions for various elementwise functions.
    The functions are specialized for the given wp_dtype and Taylor degree.
    """

    ia = IntervalArithmetic(wp_dtype)
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    # --- Mathematical Constants (Precomputed at Python Level) ---
    INV_SQRT_2PI = wp_dtype(1.0 / math.sqrt(2.0 * math.pi))
    SQRT_2 = wp_dtype(math.sqrt(2.0))
    SIGMOID_HESSIAN_EXTREMA = wp_dtype(math.acosh(2.0))
    SIGMOID_D3_EXTREMA = wp_dtype(2.292431)
    SWISH_D1_EXTREMA = wp_dtype(2.399357)
    SWISH_HESSIAN_EXTREMA = wp_dtype(3.435841)
    SWISH_D3_EXTREMA_A = wp_dtype(1.031958)
    SWISH_D3_EXTREMA_B = wp_dtype(4.429235)
    GELU_HESSIAN_EXTREMA = wp_dtype(2.0)
    _GELU_D3_CRIT_U1 = (7.0 - math.sqrt(33.0)) / 2.0
    _GELU_D3_CRIT_U2 = (7.0 + math.sqrt(33.0)) / 2.0
    GELU_D3_CRIT_X1 = wp_dtype(math.sqrt(_GELU_D3_CRIT_U1))
    GELU_D3_CRIT_X2 = wp_dtype(math.sqrt(_GELU_D3_CRIT_U2))
    HARD_SILU_KINK = wp_dtype(3.0)
    HARD_SILU_WIDTH = wp_dtype(6.0)
    EPS_RATIO = wp_dtype(1e-7)
    EPS_OS = wp_dtype(1e-12)
    LEAKY_ALPHA = wp_dtype(0.01)
    MAX_EXP_ARG = wp_dtype(700.0)
    OVERFLOW_THRESHOLD = wp_dtype(709.0)
    LOG_SAFE_MIN = wp_dtype(1e-9)
    LOG_PAD = wp_dtype(1e-10)
    LOG_PAD_CONST = wp_dtype(1e-13)
    QUAD_EPS = wp_dtype(1e-4)
    _machine_eps = 2.220446049250313e-16 if wp_dtype == wp.float64 else 1.1920928955078125e-07
    MACHINE_EPS_X8 = wp_dtype(_machine_eps * 8.0)

    vec9_t = wp.types.vector(length=9, dtype=wp_dtype)
    vec4_probe_t = wp.types.vector(length=4, dtype=wp_dtype)

    LinearEnclosure, QuadraticEnclosure, CubicEnclosure = get_enclosure_types(wp_dtype)

    if degree == 1:
        enc_res_t = LinearEnclosure
    elif degree == 2:
        enc_res_t = QuadraticEnclosure
    else:
        enc_res_t = CubicEnclosure

    # --- Sigmoid ---
    @wp.func
    def sigmoid(x: wp_dtype) -> wp_dtype:
        return wp.where(
            x >= wp_dtype(0),
            wp_dtype(1) / (wp_dtype(1) + wp.exp(-x)),
            wp.exp(x) / (wp_dtype(1) + wp.exp(x)),
        )

    @wp.func
    def sigmoid_d1(x: wp_dtype) -> wp_dtype:
        s = sigmoid(x)
        return s * (wp_dtype(1) - s)

    @wp.func
    def sigmoid_d2(x: wp_dtype) -> wp_dtype:
        s = sigmoid(x)
        s1 = s * (wp_dtype(1) - s)
        return s1 * (wp_dtype(1) - wp_dtype(2) * s)

    @wp.func
    def sigmoid_d3(x: wp_dtype) -> wp_dtype:
        s = sigmoid(x)
        s1 = s * (wp_dtype(1) - s)
        s2 = s1 * (wp_dtype(1) - wp_dtype(2) * s)
        return s2 * (wp_dtype(1) - wp_dtype(2) * s) - wp_dtype(2) * s1 * s1

    @wp.func
    def taylor_remainder_ratio_sigmoid(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return sigmoid_d1(x0)
            if wp.static(degree == 2):
                return sigmoid_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return sigmoid_d3(x0) * wp_dtype(1.0 / 6.0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (sigmoid(x) - p0) / delta
        if wp.static(degree == 2):
            return (sigmoid(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (sigmoid(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_sigmoid(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = sigmoid(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = sigmoid_d1(x0)
        if wp.static(degree >= 3):
            p2 = sigmoid_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 2):
            # Per-index monotonicity: σ'' has extrema at ±C where C = arccosh(2) ≈ 1.317
            # σ'' is monotone on (-∞,-C), (-C,C), (C,∞)
            C = SIGMOID_HESSIAN_EXTREMA
            r_l = taylor_remainder_ratio_sigmoid(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_sigmoid(arg_u, x0, p0, p1, p2)

            # Sharp bounds (valid when σ'' monotone over [arg_l, arg_u])
            sharp_l = wp.min(r_l, r_u)
            sharp_u = wp.max(r_l, r_u)

            # Lagrange fallback (range of σ''/2 over [arg_l, arg_u])
            d2_l = sigmoid_d2(arg_l) * wp_dtype(0.5)
            d2_u = sigmoid_d2(arg_u) * wp_dtype(0.5)
            lag_l = wp.min(d2_l, d2_u)
            lag_u = wp.max(d2_l, d2_u)
            if arg_l <= -C and arg_u >= -C:
                v = sigmoid_d2(-C) * wp_dtype(0.5)
                lag_l = wp.min(lag_l, v)
                lag_u = wp.max(lag_u, v)
            if arg_l <= C and arg_u >= C:
                v = sigmoid_d2(C) * wp_dtype(0.5)
                lag_l = wp.min(lag_l, v)
                lag_u = wp.max(lag_u, v)

            is_monotone = (arg_u <= -C) or (arg_l >= C) or ((arg_l >= -C) and (arg_u <= C))
            pk_l = wp.where(is_monotone, sharp_l, lag_l)
            pk_u = wp.where(is_monotone, sharp_u, lag_u)

            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            # deg1 and deg3: Lagrange/MVT
            r_l = taylor_remainder_ratio_sigmoid(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_sigmoid(arg_u, x0, p0, p1, p2)

            r_0 = wp_dtype(0)
            if wp.static(degree == 1):
                r_0 = sigmoid_d1(x0)
            if wp.static(degree == 3):
                r_0 = sigmoid_d3(x0) * wp_dtype(1.0 / 6.0)

            h_l = wp_dtype(0)
            h_u = wp_dtype(0)
            if wp.static(degree == 1):
                h_l = sigmoid_d1(arg_l)
                h_u = sigmoid_d1(arg_u)
            elif wp.static(degree == 3):
                h_l = sigmoid_d3(arg_l) * wp_dtype(1.0 / 6.0)
                h_u = sigmoid_d3(arg_u) * wp_dtype(1.0 / 6.0)

            hp_l = wp.min(wp.min(h_l, h_u), r_0)
            hp_u = wp.max(wp.max(h_u, h_l), r_0)

            if wp.static(degree == 1):
                if arg_l <= wp_dtype(0) and arg_u >= wp_dtype(0):
                    v = sigmoid_d1(wp_dtype(0))
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)
            elif wp.static(degree == 3):
                if arg_l <= wp_dtype(0) and arg_u >= wp_dtype(0):
                    v = sigmoid_d3(wp_dtype(0)) * wp_dtype(1.0 / 6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)
                c2 = -SIGMOID_D3_EXTREMA
                if arg_l <= c2 and arg_u >= c2:
                    v = sigmoid_d3(c2) * wp_dtype(1.0 / 6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)
                c3 = SIGMOID_D3_EXTREMA
                if arg_l <= c3 and arg_u >= c3:
                    v = sigmoid_d3(c3) * wp_dtype(1.0 / 6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)

            pk_l = hp_l
            pk_u = hp_u

            if wp.static(degree == 1):
                res = LinearEnclosure()
                res.p0 = p0
                res.p1_l = pk_l
                res.p1_u = pk_u
                return res
            else:
                res = CubicEnclosure()
                res.p0 = p0
                res.p1 = p1
                res.p2 = p2
                res.p3_l = pk_l
                res.p3_u = pk_u
                return res

    # --- Softplus ---
    @wp.func
    def softplus(x: wp_dtype) -> wp_dtype:
        return wp.log(wp_dtype(1.0) + wp.exp(-wp.abs(x))) + wp.max(x, wp_dtype(0))

    @wp.func
    def taylor_remainder_ratio_softplus(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return sigmoid(x0)
            if wp.static(degree == 2):
                return sigmoid_d1(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return sigmoid_d2(x0) * wp_dtype(1.0 / 6.0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (softplus(x) - p0) / delta
        if wp.static(degree == 2):
            return (softplus(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (softplus(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def softplus_r2(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, limit_val: wp_dtype
    ) -> wp_dtype:
        dx = x - x0
        fx = softplus(x)
        P = p0 + p1 * dx
        ratio = (fx - P) / (dx * dx)
        return wp.where(wp.abs(dx) < EPS_RATIO, limit_val, ratio)

    @wp.func
    def enclosure_softplus(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        if wp.static(degree == 2):
            p0_c = softplus(x0)
            p1_c = sigmoid(x0)
            limit_c = sigmoid_d1(x0) * wp_dtype(0.5)

            r_l = softplus_r2(arg_l, x0, p0_c, p1_c, limit_c)
            r_u = softplus_r2(arg_u, x0, p0_c, p1_c, limit_c)
            pk_l = wp.min(r_l, r_u)

            c_c = wp.clamp(-x0, arg_l, arg_u)
            pk_u = softplus_r2(c_c, x0, p0_c, p1_c, limit_c)

            res = QuadraticEnclosure()
            res.p0 = p0_c
            res.p1 = p1_c
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            p0 = softplus(x0)
            p1 = wp_dtype(0)
            p2 = wp_dtype(0)
            if wp.static(degree >= 2):
                p1 = sigmoid(x0)
            if wp.static(degree >= 3):
                p2 = sigmoid_d1(x0) * wp_dtype(0.5)

            r_l = taylor_remainder_ratio_softplus(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_softplus(arg_u, x0, p0, p1, p2)

            c = wp.clamp(-x0, arg_l, arg_u)
            r_c = taylor_remainder_ratio_softplus(c, x0, p0, p1, p2)

            h_l = wp_dtype(0)
            h_u = wp_dtype(0)
            if wp.static(degree == 1):
                h_l = sigmoid(arg_l)
                h_u = sigmoid(arg_u)
            elif wp.static(degree == 3):
                h_l = sigmoid_d2(arg_l) * wp_dtype(1.0 / 6.0)
                h_u = sigmoid_d2(arg_u) * wp_dtype(1.0 / 6.0)

            hp_l = wp.min(wp.min(h_l, h_u), r_c)
            hp_u = wp.max(wp.max(h_l, h_u), r_c)

            if wp.static(degree == 3):
                c2 = -SIGMOID_HESSIAN_EXTREMA
                if arg_l <= c2 and arg_u >= c2:
                    v = sigmoid_d2(c2) * wp_dtype(1.0 / 6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)
                c3 = SIGMOID_HESSIAN_EXTREMA
                if arg_l <= c3 and arg_u >= c3:
                    v = sigmoid_d2(c3) * wp_dtype(1.0 / 6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)

            r_0 = wp_dtype(0)
            if wp.static(degree == 1):
                r_0 = sigmoid(x0)
            if wp.static(degree == 3):
                r_0 = sigmoid_d2(x0) * wp_dtype(1.0 / 6.0)

            pk_l = wp.min(wp.min(wp.min(r_l, r_u), r_0), hp_l)
            pk_u = wp.max(wp.max(wp.max(r_l, r_u), r_0), hp_u)

            if wp.static(degree == 1):
                res = LinearEnclosure()
                res.p0 = p0
                res.p1_l = pk_l
                res.p1_u = pk_u
                return res
            else:
                res = CubicEnclosure()
                res.p0 = p0
                res.p1 = p1
                res.p2 = p2
                res.p3_l = pk_l
                res.p3_u = pk_u
                return res

    # --- Exp ---
    @wp.func
    def taylor_remainder_ratio_exp(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return wp.exp(x0)
            if wp.static(degree == 2):
                return wp.exp(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return wp.exp(x0) * wp_dtype(1.0 / 6.0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (wp.exp(x) - p0) / delta
        if wp.static(degree == 2):
            return (wp.exp(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (wp.exp(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_exp(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        causes_overflow = arg_u > OVERFLOW_THRESHOLD

        x0_safe = wp.clamp(x0, -MAX_EXP_ARG, MAX_EXP_ARG)
        p0 = wp.exp(x0_safe)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = wp.exp(x0_safe)
        if wp.static(degree >= 3):
            p2 = wp.exp(x0_safe) * wp_dtype(0.5)

        arg_l_safe = wp.clamp(arg_l, -MAX_EXP_ARG, MAX_EXP_ARG)
        arg_u_safe = wp.clamp(arg_u, -MAX_EXP_ARG, MAX_EXP_ARG)
        exp_l = wp.exp(arg_l_safe)
        exp_u = wp.exp(arg_u_safe)

        if wp.static(degree == 1):
            pk_l = wp.min(wp.min(exp_l, exp_u), p0)
            pk_u = wp.max(wp.max(exp_l, exp_u), p0)
        elif wp.static(degree == 2):
            # Sharp ratio at endpoints + ULP padding for floating-point reconstruction error
            limit_c = p0 * wp_dtype(0.5)
            dx_l = arg_l_safe - x0_safe
            r_l = wp.where(
                wp.abs(dx_l) < EPS_RATIO, limit_c, (exp_l - p0 - p1 * dx_l) / (dx_l * dx_l)
            )
            dx_u = arg_u_safe - x0_safe
            r_u = wp.where(
                wp.abs(dx_u) < EPS_RATIO, limit_c, (exp_u - p0 - p1 * dx_u) / (dx_u * dx_u)
            )
            pk_l = wp.min(r_l, r_u)
            pk_u = wp.max(r_l, r_u)
            # Guard against IEEE 754 reconstruction error: pad by 8 ULPs
            pad = wp.max(wp.abs(pk_l), wp.abs(pk_u)) * MACHINE_EPS_X8
            pk_l = pk_l - pad
            pk_u = pk_u + pad
        else:
            pk_l = wp.min(wp.min(exp_l, exp_u), p0) * wp_dtype(1.0 / 6.0)
            pk_u = wp.max(wp.max(exp_l, exp_u), p0) * wp_dtype(1.0 / 6.0)

        pk_u = wp.where(causes_overflow, wp_dtype(wp.inf), pk_u)

        if wp.static(degree == 1):
            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res
        elif wp.static(degree == 2):
            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- Swish ---
    @wp.func
    def swish(x: wp_dtype) -> wp_dtype:
        return x * sigmoid(x)

    @wp.func
    def swish_d1(x: wp_dtype) -> wp_dtype:
        s = sigmoid(x)
        return s + x * s * (wp_dtype(1) - s)

    @wp.func
    def swish_d2(x: wp_dtype) -> wp_dtype:
        s1 = sigmoid_d1(x)
        s2 = sigmoid_d2(x)
        return wp_dtype(2) * s1 + x * s2

    @wp.func
    def swish_d3(x: wp_dtype) -> wp_dtype:
        s2 = sigmoid_d2(x)
        s3 = sigmoid_d3(x)
        return wp_dtype(3) * s2 + x * s3

    @wp.func
    def taylor_remainder_ratio_swish(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return swish_d1(x0)
            if wp.static(degree == 2):
                return swish_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return swish_d3(x0) * wp_dtype(1.0 / 6.0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (swish(x) - p0) / delta
        if wp.static(degree == 2):
            return (swish(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (swish(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def swish_r2(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, limit_val: wp_dtype
    ) -> wp_dtype:
        dx = x - x0
        fx = swish(x)
        P = p0 + p1 * dx
        ratio = (fx - P) / (dx * dx)
        return wp.where(wp.abs(dx) < EPS_RATIO, limit_val, ratio)

    @wp.func
    def enclosure_swish(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        if wp.static(degree == 1):
            p0 = swish(x0)
            d1_l = swish_d1(arg_l)
            d1_u = swish_d1(arg_u)
            d1_x0 = swish_d1(x0)
            pk_l = wp.min(wp.min(d1_l, d1_u), d1_x0)
            pk_u = wp.max(wp.max(d1_l, d1_u), d1_x0)

            c2 = -SWISH_D1_EXTREMA
            if arg_l <= c2 and arg_u >= c2:
                v = swish_d1(c2)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)
            c3 = SWISH_D1_EXTREMA
            if arg_l <= c3 and arg_u >= c3:
                v = swish_d1(c3)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)

            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res

        elif wp.static(degree == 2):
            p0_c = swish(x0)
            p1_c = swish_d1(x0)
            limit_c = swish_d2(x0) * wp_dtype(0.5)

            c_c = wp.clamp(-x0, arg_l, arg_u)
            r_c = swish_r2(c_c, x0, p0_c, p1_c, limit_c)
            r_l = swish_r2(arg_l, x0, p0_c, p1_c, limit_c)
            r_u = swish_r2(arg_u, x0, p0_c, p1_c, limit_c)

            # pk_u: always max(r_l, r_u, r_c) for Theorem 2 sharpness
            pk_u = wp.max(wp.max(r_c, r_l), r_u)

            # pk_l: per-index monotonicity
            # swish'' has extrema at -C, 0, +C where C ≈ 3.436
            # Monotone on each of (-∞,-C), (-C,0), (0,C), (C,∞)
            C = SWISH_HESSIAN_EXTREMA
            sharp_l = wp.min(r_l, r_u)

            # Lagrange fallback
            d2_l = swish_d2(arg_l) * wp_dtype(0.5)
            d2_u = swish_d2(arg_u) * wp_dtype(0.5)
            d2_x0 = swish_d2(x0) * wp_dtype(0.5)
            lag_l = wp.min(wp.min(d2_l, d2_u), d2_x0)
            if arg_l <= -C and arg_u >= -C:
                v = swish_d2(-C) * wp_dtype(0.5)
                lag_l = wp.min(lag_l, v)
            if arg_l <= wp_dtype(0) and arg_u >= wp_dtype(0):
                v = swish_d2(wp_dtype(0)) * wp_dtype(0.5)
                lag_l = wp.min(lag_l, v)
            if arg_l <= C and arg_u >= C:
                v = swish_d2(C) * wp_dtype(0.5)
                lag_l = wp.min(lag_l, v)

            is_monotone = (
                (arg_u <= -C)
                or ((arg_l >= -C) and (arg_u <= wp_dtype(0)))
                or ((arg_l >= wp_dtype(0)) and (arg_u <= C))
                or (arg_l >= C)
            )
            pk_l = wp.where(is_monotone, sharp_l, lag_l)

            res = QuadraticEnclosure()
            res.p0 = p0_c
            res.p1 = p1_c
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res

        else:
            p0 = swish(x0)
            p1 = swish_d1(x0)
            p2 = swish_d2(x0) * wp_dtype(0.5)

            d3_l = swish_d3(arg_l) * wp_dtype(1.0 / 6.0)
            d3_u = swish_d3(arg_u) * wp_dtype(1.0 / 6.0)
            d3_x0 = swish_d3(x0) * wp_dtype(1.0 / 6.0)
            pk_l = wp.min(wp.min(d3_l, d3_u), d3_x0)
            pk_u = wp.max(wp.max(d3_l, d3_u), d3_x0)

            if arg_l <= -SWISH_D3_EXTREMA_B and arg_u >= -SWISH_D3_EXTREMA_B:
                v = swish_d3(-SWISH_D3_EXTREMA_B) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)
            if arg_l <= -SWISH_D3_EXTREMA_A and arg_u >= -SWISH_D3_EXTREMA_A:
                v = swish_d3(-SWISH_D3_EXTREMA_A) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)
            if arg_l <= SWISH_D3_EXTREMA_A and arg_u >= SWISH_D3_EXTREMA_A:
                v = swish_d3(SWISH_D3_EXTREMA_A) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)
            if arg_l <= SWISH_D3_EXTREMA_B and arg_u >= SWISH_D3_EXTREMA_B:
                v = swish_d3(SWISH_D3_EXTREMA_B) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, v)
                pk_u = wp.max(pk_u, v)

            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- Abs ---
    @wp.func
    def taylor_remainder_ratio_abs(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (wp.abs(x) - p0) / delta
        if wp.static(degree == 2):
            return (wp.abs(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (wp.abs(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_abs(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = wp.abs(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = wp.where(
                x0 > wp_dtype(0), wp_dtype(1), wp.where(x0 < wp_dtype(0), wp_dtype(-1), wp_dtype(0))
            )

        r_l = taylor_remainder_ratio_abs(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_abs(arg_u, x0, p0, p1, p2)
        r_k = taylor_remainder_ratio_abs(wp.clamp(wp_dtype(0), arg_l, arg_u), x0, p0, p1, p2)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1):
            r_0 = wp.where(
                x0 > wp_dtype(0), wp_dtype(1), wp.where(x0 < wp_dtype(0), wp_dtype(-1), wp_dtype(0))
            )
        r_refl = taylor_remainder_ratio_abs(wp.clamp(-x0, arg_l, arg_u), x0, p0, p1, p2)

        is_kink = (arg_l < wp_dtype(0)) and (arg_u > wp_dtype(0))
        r_near_pos = wp.where(
            is_kink,
            taylor_remainder_ratio_abs(wp.clamp(EPS_RATIO, arg_l, arg_u), x0, p0, p1, p2),
            r_0,
        )
        r_near_neg = wp.where(
            is_kink,
            taylor_remainder_ratio_abs(wp.clamp(-EPS_RATIO, arg_l, arg_u), x0, p0, p1, p2),
            r_0,
        )

        cp3 = wp.clamp(-wp_dtype(0.5) * x0, arg_l, arg_u)
        r_cp3 = taylor_remainder_ratio_abs(cp3, x0, p0, p1, p2)
        r_cp3 = wp.where(wp.static(degree == 3), r_cp3, r_0)

        pk_l = wp.min(
            wp.min(
                wp.min(wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_k), r_0), r_refl), r_near_pos),
                r_near_neg,
            ),
            r_cp3,
        )
        pk_u = wp.max(
            wp.max(
                wp.max(wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_k), r_0), r_refl), r_near_pos),
                r_near_neg,
            ),
            r_cp3,
        )

        if wp.static(degree == 1):
            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res
        elif wp.static(degree == 2):
            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- Log ---
    @wp.func
    def taylor_remainder_ratio_log(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        safe_x = wp.max(x, LOG_SAFE_MIN)
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return wp_dtype(1.0) / x0
            if wp.static(degree == 2):
                return wp_dtype(-0.5) / (x0 * x0)
            if wp.static(degree == 3):
                return wp_dtype(1.0 / 3.0) / (x0 * x0 * x0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (wp.log(safe_x) - p0) / delta
        if wp.static(degree == 2):
            return (wp.log(safe_x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (wp.log(safe_x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_log(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        safe_x0 = wp.max(x0, LOG_SAFE_MIN)
        p0 = wp.log(safe_x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = wp_dtype(1.0) / safe_x0
        if wp.static(degree >= 3):
            p2 = wp_dtype(-0.5) / (safe_x0 * safe_x0)

        arg_l_safe = wp.max(arg_l, wp_dtype(1e-10))
        arg_u_safe = wp.max(arg_u, wp_dtype(1e-10))
        r_l = taylor_remainder_ratio_log(arg_l_safe, safe_x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_log(arg_u_safe, safe_x0, p0, p1, p2)

        r_0 = wp_dtype(0)
        if wp.static(degree == 1):
            r_0 = wp_dtype(1.0) / safe_x0
        if wp.static(degree == 2):
            r_0 = wp_dtype(-0.5) / (safe_x0 * safe_x0)
        if wp.static(degree == 3):
            r_0 = wp_dtype(1.0 / 3.0) / (safe_x0 * safe_x0 * safe_x0)

        pk_l = wp.min(wp.min(r_l, r_u), r_0)
        pk_u = wp.max(wp.max(r_l, r_u), r_0)

        pad = LOG_PAD * (wp.abs(p1) + wp.abs(p2)) + LOG_PAD_CONST
        pk_l = pk_l - pad
        pk_u = pk_u + pad

        if wp.static(degree == 1):
            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res
        elif wp.static(degree == 2):
            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- ReLU ---
    @wp.func
    def relu(x: wp_dtype) -> wp_dtype:
        return wp.max(wp_dtype(0), x)

    @wp.func
    def taylor_remainder_ratio_relu(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (relu(x) - p0) / delta
        if wp.static(degree == 2):
            return (relu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (relu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_relu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = relu(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = wp.where(x0 > wp_dtype(0), wp_dtype(1), wp_dtype(0))

        r_l = taylor_remainder_ratio_relu(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_relu(arg_u, x0, p0, p1, p2)
        r_k = taylor_remainder_ratio_relu(wp.clamp(wp_dtype(0), arg_l, arg_u), x0, p0, p1, p2)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1):
            r_0 = wp.where(x0 > wp_dtype(0), wp_dtype(1), wp_dtype(0))

        is_kink = (arg_l < wp_dtype(0)) and (arg_u > wp_dtype(0))
        r_near = wp.where(
            is_kink,
            taylor_remainder_ratio_relu(
                wp.clamp(wp_dtype(0), arg_l, arg_u)
                + wp.where(x0 > wp_dtype(0), -EPS_RATIO, EPS_RATIO),
                x0,
                p0,
                p1,
                p2,
            ),
            r_0,
        )
        r_refl = taylor_remainder_ratio_relu(wp.clamp(-x0, arg_l, arg_u), x0, p0, p1, p2)

        cp3 = wp.clamp(-wp_dtype(0.5) * x0, arg_l, arg_u)
        r_cp3 = taylor_remainder_ratio_relu(cp3, x0, p0, p1, p2)
        r_cp3 = wp.where(wp.static(degree == 3), r_cp3, r_0)

        pk_l = wp.min(wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        pk_u = wp.max(wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_k), r_near), r_refl), r_cp3)

        if wp.static(degree == 1):
            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res
        elif wp.static(degree == 2):
            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- LeakyReLU ---
    @wp.func
    def leaky_relu(x: wp_dtype) -> wp_dtype:
        return wp.where(x > wp_dtype(0), x, LEAKY_ALPHA * x)

    @wp.func
    def taylor_remainder_ratio_leaky_relu(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (leaky_relu(x) - p0) / delta
        if wp.static(degree == 2):
            return (leaky_relu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (leaky_relu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_leaky_relu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = leaky_relu(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = wp.where(x0 > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA)

        r_l = taylor_remainder_ratio_leaky_relu(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_leaky_relu(arg_u, x0, p0, p1, p2)
        r_k = taylor_remainder_ratio_leaky_relu(wp.clamp(wp_dtype(0), arg_l, arg_u), x0, p0, p1, p2)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1):
            r_0 = wp.where(x0 > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA)

        is_kink = (arg_l < wp_dtype(0)) and (arg_u > wp_dtype(0))
        r_near = wp.where(
            is_kink,
            taylor_remainder_ratio_leaky_relu(
                wp.clamp(wp_dtype(0), arg_l, arg_u)
                + wp.where(x0 > wp_dtype(0), -EPS_RATIO, EPS_RATIO),
                x0,
                p0,
                p1,
                p2,
            ),
            r_0,
        )
        r_refl = taylor_remainder_ratio_leaky_relu(wp.clamp(-x0, arg_l, arg_u), x0, p0, p1, p2)

        cp3 = wp.clamp(-wp_dtype(0.5) * x0, arg_l, arg_u)
        r_cp3 = taylor_remainder_ratio_leaky_relu(cp3, x0, p0, p1, p2)
        r_cp3 = wp.where(wp.static(degree == 3), r_cp3, r_0)

        pk_l = wp.min(wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        pk_u = wp.max(wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_k), r_near), r_refl), r_cp3)

        if wp.static(degree == 1):
            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res
        elif wp.static(degree == 2):
            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res
        else:
            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- GELU ---
    @wp.func
    def gelu(x: wp_dtype) -> wp_dtype:
        return wp_dtype(0.5) * x * (wp_dtype(1.0) + wp.erf(x / SQRT_2))

    @wp.func
    def gelu_d1(x: wp_dtype) -> wp_dtype:
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        Phi = wp_dtype(0.5) * (wp_dtype(1.0) + wp.erf(x / SQRT_2))
        return Phi + x * phi

    @wp.func
    def gelu_d2(x: wp_dtype) -> wp_dtype:
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        return phi * (wp_dtype(2.0) - x * x)

    @wp.func
    def gelu_d3(x: wp_dtype) -> wp_dtype:
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        return x * phi * (x * x - wp_dtype(4.0))

    @wp.func
    def taylor_remainder_ratio_gelu(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return gelu_d1(x0)
            if wp.static(degree == 2):
                return gelu_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return gelu_d3(x0) * wp_dtype(1.0 / 6.0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (gelu(x) - p0) / delta
        if wp.static(degree == 2):
            return (gelu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (gelu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def gelu_ratio_d1(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype) -> wp_dtype:
        dx = x - x0
        fx = gelu(x)
        ratio = (fx - p0) / dx
        return wp.where(wp.abs(dx) < EPS_RATIO, p1, ratio)

    @wp.func
    def gelu_r2(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, limit_val: wp_dtype
    ) -> wp_dtype:
        dx = x - x0
        fx = gelu(x)
        P = p0 + p1 * dx
        ratio = (fx - P) / (dx * dx)
        return wp.where(wp.abs(dx) < EPS_RATIO, limit_val, ratio)

    @wp.func
    def enclosure_gelu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = gelu(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2):
            p1 = gelu_d1(x0)
        if wp.static(degree >= 3):
            p2 = gelu_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 1):
            r_l = gelu_ratio_d1(arg_l, x0, p0, p1)
            r_u = gelu_ratio_d1(arg_u, x0, p0, p1)
            pk_l = wp.min(r_l, r_u)
            pk_u = wp.max(r_l, r_u)

            c = wp.clamp(-x0, arg_l, arg_u)
            r_c = gelu_ratio_d1(c, x0, p0, p1)
            pk_l = wp.min(pk_l, r_c)
            pk_u = wp.max(pk_u, r_c)

            d1_l = gelu_d1(arg_l)
            d1_u = gelu_d1(arg_u)
            d1_c = gelu_d1(c)
            pk_l = wp.min(pk_l, wp.min(wp.min(d1_l, d1_u), d1_c))
            pk_u = wp.max(pk_u, wp.max(wp.max(d1_l, d1_u), d1_c))

            if arg_l <= -SQRT_2 and arg_u >= -SQRT_2:
                d1_cp = gelu_d1(-SQRT_2)
                pk_l = wp.min(pk_l, d1_cp)
                pk_u = wp.max(pk_u, d1_cp)
            if arg_l <= wp_dtype(0) and arg_u >= wp_dtype(0):
                d1_cp = gelu_d1(wp_dtype(0))
                pk_l = wp.min(pk_l, d1_cp)
                pk_u = wp.max(pk_u, d1_cp)
            if arg_l <= SQRT_2 and arg_u >= SQRT_2:
                d1_cp = gelu_d1(SQRT_2)
                pk_l = wp.min(pk_l, d1_cp)
                pk_u = wp.max(pk_u, d1_cp)

            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res

        elif wp.static(degree == 2):
            # Theorem 2: gelu'' is even-symmetric and decreasing on [0, GHE].
            # Sharp bounds (pk_l = min(r_l, r_u)) are provably valid when
            # [arg_l, arg_u] ⊆ [-GHE, GHE]. Outside that, Lagrange fallback.
            GHE = GELU_HESSIAN_EXTREMA
            limit_val = gelu_d2(x0) * wp_dtype(0.5)
            c = wp.clamp(-x0, arg_l, arg_u)
            r_l = gelu_r2(arg_l, x0, p0, p1, limit_val)
            r_u = gelu_r2(arg_u, x0, p0, p1, limit_val)
            r_c = gelu_r2(c, x0, p0, p1, limit_val)

            # Sharp bounds (Theorem 2)
            sharp_l = wp.min(r_l, r_u)
            pk_u = wp.max(wp.max(r_l, r_u), r_c)

            # Lagrange fallback: range of gelu_d2/2 at endpoints + x0 + critical points
            d2_l = gelu_d2(arg_l) * wp_dtype(0.5)
            d2_u = gelu_d2(arg_u) * wp_dtype(0.5)
            d2_x0 = gelu_d2(x0) * wp_dtype(0.5)
            lag_l = wp.min(wp.min(d2_l, d2_u), d2_x0)
            if arg_l <= -GHE and arg_u >= -GHE:
                lag_l = wp.min(lag_l, gelu_d2(-GHE) * wp_dtype(0.5))
            if arg_l <= wp_dtype(0.0) and arg_u >= wp_dtype(0.0):
                lag_l = wp.min(lag_l, gelu_d2(wp_dtype(0.0)) * wp_dtype(0.5))
            if arg_l <= GHE and arg_u >= GHE:
                lag_l = wp.min(lag_l, gelu_d2(GHE) * wp_dtype(0.5))

            # Sharp pk_l valid iff gelu'' monotone over [arg_l, arg_u].
            # gelu'' extrema at -GHE, 0, +GHE; monotone on each subinterval.
            is_monotone = (
                (arg_u <= -GHE)
                or ((arg_l >= -GHE) and (arg_u <= wp_dtype(0.0)))
                or ((arg_l >= wp_dtype(0.0)) and (arg_u <= GHE))
                or (arg_l >= GHE)
            )
            pk_l = wp.where(is_monotone, sharp_l, lag_l)

            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res

        else:
            pk_l = wp.min(gelu_d3(arg_l), gelu_d3(arg_u)) * wp_dtype(1.0 / 6.0)
            pk_u = wp.max(gelu_d3(arg_l), gelu_d3(arg_u)) * wp_dtype(1.0 / 6.0)

            if arg_l <= wp_dtype(0) and arg_u >= wp_dtype(0):
                val = gelu_d3(wp_dtype(0)) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= GELU_HESSIAN_EXTREMA and arg_u >= GELU_HESSIAN_EXTREMA:
                val = gelu_d3(GELU_HESSIAN_EXTREMA) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= -GELU_HESSIAN_EXTREMA and arg_u >= -GELU_HESSIAN_EXTREMA:
                val = gelu_d3(-GELU_HESSIAN_EXTREMA) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= GELU_D3_CRIT_X1 and arg_u >= GELU_D3_CRIT_X1:
                val = gelu_d3(GELU_D3_CRIT_X1) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= -GELU_D3_CRIT_X1 and arg_u >= -GELU_D3_CRIT_X1:
                val = gelu_d3(-GELU_D3_CRIT_X1) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= GELU_D3_CRIT_X2 and arg_u >= GELU_D3_CRIT_X2:
                val = gelu_d3(GELU_D3_CRIT_X2) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)
            if arg_l <= -GELU_D3_CRIT_X2 and arg_u >= -GELU_D3_CRIT_X2:
                val = gelu_d3(-GELU_D3_CRIT_X2) * wp_dtype(1.0 / 6.0)
                pk_l = wp.min(pk_l, val)
                pk_u = wp.max(pk_u, val)

            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    # --- Hard SiLU ---
    @wp.func
    def hard_silu(x: wp_dtype) -> wp_dtype:
        hs = wp.clamp((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, wp_dtype(0.0), wp_dtype(1.0))
        return x * hs

    @wp.func
    def hard_silu_d1(x: wp_dtype) -> wp_dtype:
        hs = wp.clamp((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, wp_dtype(0.0), wp_dtype(1.0))
        h_prime = wp.where(
            wp.abs(x) < HARD_SILU_KINK, wp_dtype(1.0) / HARD_SILU_WIDTH, wp_dtype(0.0)
        )
        return hs + x * h_prime

    @wp.func
    def hard_silu_d2(x: wp_dtype) -> wp_dtype:
        return wp.where(wp.abs(x) < HARD_SILU_KINK, wp_dtype(2.0) / HARD_SILU_WIDTH, wp_dtype(0.0))

    @wp.func
    def taylor_remainder_ratio_hard_silu(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype
    ) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1):
                return hard_silu_d1(x0)
            if wp.static(degree == 2):
                return hard_silu_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3):
                return wp_dtype(0)
            return wp_dtype(0)
        if wp.static(degree == 1):
            return (hard_silu(x) - p0) / delta
        if wp.static(degree == 2):
            return (hard_silu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (hard_silu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def hard_silu_ratio_d1(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype) -> wp_dtype:
        dx = x - x0
        fx = hard_silu(x)
        ratio = (fx - p0) / dx
        return wp.where(wp.abs(dx) < EPS_RATIO, p1, ratio)

    @wp.func
    def hard_silu_r2(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, limit_val: wp_dtype
    ) -> wp_dtype:
        dx = x - x0
        fx = hard_silu(x)
        P = p0 + p1 * dx
        ratio = (fx - P) / (dx * dx)
        return wp.where(wp.abs(dx) < EPS_RATIO, limit_val, ratio)

    @wp.func
    def hard_silu_r3(
        x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype, limit_val: wp_dtype
    ) -> wp_dtype:
        dx = x - x0
        fx = hard_silu(x)
        P = p0 + p1 * dx + p2 * (dx * dx)
        ratio = (fx - P) / (dx * dx * dx)
        return wp.where(wp.abs(dx) < EPS_RATIO, limit_val, ratio)

    @wp.func
    def enclosure_hard_silu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = hard_silu(x0)
        p1 = hard_silu_d1(x0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 3):
            p2 = hard_silu_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 1):
            r_l = hard_silu_ratio_d1(arg_l, x0, p0, p1)
            r_u = hard_silu_ratio_d1(arg_u, x0, p0, p1)
            pk_l = wp.min(r_l, r_u)
            pk_u = wp.max(r_l, r_u)

            # Kink points — branchless
            r_cp = hard_silu_ratio_d1(-HARD_SILU_KINK, x0, p0, p1)
            in_range = (arg_l <= -HARD_SILU_KINK) and (arg_u >= -HARD_SILU_KINK)
            pk_l = wp.where(in_range, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(in_range, wp.max(pk_u, r_cp), pk_u)
            r_cp = hard_silu_ratio_d1(HARD_SILU_KINK, x0, p0, p1)
            in_range = (arg_l <= HARD_SILU_KINK) and (arg_u >= HARD_SILU_KINK)
            pk_l = wp.where(in_range, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(in_range, wp.max(pk_u, r_cp), pk_u)

            c = wp.clamp(-x0, arg_l, arg_u)
            r_c = hard_silu_ratio_d1(c, x0, p0, p1)
            pk_l = wp.min(pk_l, r_c)
            pk_u = wp.max(pk_u, r_c)

            d1_l = hard_silu_d1(arg_l)
            d1_u = hard_silu_d1(arg_u)
            d1_c = hard_silu_d1(c)
            pk_l = wp.min(pk_l, wp.min(wp.min(d1_l, d1_u), d1_c))
            pk_u = wp.max(pk_u, wp.max(wp.max(d1_l, d1_u), d1_c))

            # 9 probe points — branchless vector loop
            probes = vec9_t(
                wp_dtype(-5.0),
                -HARD_SILU_KINK - wp_dtype(1e-6),
                -HARD_SILU_KINK + wp_dtype(1e-6),
                wp_dtype(-1.0),
                wp_dtype(0.0),
                wp_dtype(1.0),
                HARD_SILU_KINK - wp_dtype(1e-6),
                HARD_SILU_KINK + wp_dtype(1e-6),
                wp_dtype(5.0),
            )
            for i in range(9):
                cp = probes[i]
                r_cp = hard_silu_ratio_d1(cp, x0, p0, p1)
                in_range = (arg_l <= cp) and (arg_u >= cp)
                pk_l = wp.where(in_range, wp.min(pk_l, r_cp), pk_l)
                pk_u = wp.where(in_range, wp.max(pk_u, r_cp), pk_u)

            # Analytical critical points — branchless
            det1 = x0 * x0 + wp_dtype(3.0) * x0 - wp_dtype(6.0) * p0
            has_roots = det1 >= wp_dtype(0)
            sqrt_det = wp.sqrt(wp.where(has_roots, det1, wp_dtype(0)))
            cp_a = x0 + sqrt_det
            r_cp = hard_silu_ratio_d1(cp_a, x0, p0, p1)
            valid = (
                has_roots
                and (arg_l <= cp_a)
                and (arg_u >= cp_a)
                and (cp_a >= -HARD_SILU_KINK)
                and (cp_a <= HARD_SILU_KINK)
            )
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)
            cp_b = x0 - sqrt_det
            r_cp = hard_silu_ratio_d1(cp_b, x0, p0, p1)
            valid = (
                has_roots
                and (arg_l <= cp_b)
                and (arg_u >= cp_b)
                and (cp_b >= -HARD_SILU_KINK)
                and (cp_b <= HARD_SILU_KINK)
            )
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)

            res = LinearEnclosure()
            res.p0 = p0
            res.p1_l = pk_l
            res.p1_u = pk_u
            return res

        elif wp.static(degree == 2):
            # hard_silu is piecewise: f(x) = 0 for x<-3, x(x+3)/6 for |x|<=3, x for x>3.
            limit_val = hard_silu_d2(x0) * wp_dtype(0.5)
            c = wp.clamp(-x0, arg_l, arg_u)
            r_l = hard_silu_r2(arg_l, x0, p0, p1, limit_val)
            r_u = hard_silu_r2(arg_u, x0, p0, p1, limit_val)
            r_c = hard_silu_r2(c, x0, p0, p1, limit_val)
            pk_u = wp.max(wp.max(r_l, r_u), r_c)
            sharp_l = wp.min(r_l, r_u)

            # Safety path: boundary samples + analytical CPs — branchless
            safe_l = sharp_l
            bp_lo = wp.max(arg_l, -HARD_SILU_KINK + QUAD_EPS)
            r_cp = hard_silu_r2(bp_lo, x0, p0, p1, limit_val)
            in_range = (arg_l <= bp_lo) and (arg_u >= bp_lo)
            safe_l = wp.where(in_range, wp.min(safe_l, r_cp), safe_l)
            bp_hi = wp.min(arg_u, HARD_SILU_KINK - QUAD_EPS)
            r_cp = hard_silu_r2(bp_hi, x0, p0, p1, limit_val)
            in_range = (arg_l <= bp_hi) and (arg_u >= bp_hi)
            safe_l = wp.where(in_range, wp.min(safe_l, r_cp), safe_l)

            # Analytical CP in x<-3 region — branchless
            safe_p1 = wp.where(wp.abs(p1) > wp_dtype(1e-12), p1, wp_dtype(1e-12))
            cp_left = x0 - wp_dtype(2.0) * p0 / safe_p1
            r_cp = hard_silu_r2(cp_left, x0, p0, p1, limit_val)
            valid = (
                (arg_l <= cp_left)
                and (arg_u >= cp_left)
                and (cp_left < -HARD_SILU_KINK)
                and (wp.abs(p1) > wp_dtype(1e-12))
            )
            safe_l = wp.where(valid, wp.min(safe_l, r_cp), safe_l)

            # Analytical CP in x>3 region — branchless
            denom_right = wp.where(
                wp.abs(p1 - wp_dtype(1.0)) > wp_dtype(1e-12), p1 - wp_dtype(1.0), -wp_dtype(1e-12)
            )
            cp_right = x0 + wp_dtype(2.0) * (x0 - p0) / denom_right
            r_cp = hard_silu_r2(cp_right, x0, p0, p1, limit_val)
            valid = (
                (arg_l <= cp_right)
                and (arg_u >= cp_right > HARD_SILU_KINK)
                and (wp.abs(p1 - wp_dtype(1.0)) > wp_dtype(1e-12))
            )
            safe_l = wp.where(valid, wp.min(safe_l, r_cp), safe_l)

            # Analytical CP in quadratic region — branchless
            cp3_num = wp_dtype(0.5) * x0 + p1 * x0 - wp_dtype(2.0) * p0
            cp3_den = p1 - wp_dtype(0.5) - x0 / wp_dtype(3.0)
            cp_mid = wp.where(wp.abs(cp3_den) > wp_dtype(1e-12), cp3_num / cp3_den, wp_dtype(0.0))
            r_cp = hard_silu_r2(cp_mid, x0, p0, p1, limit_val)
            valid = (
                (arg_l <= cp_mid)
                and (arg_u >= cp_mid >= -HARD_SILU_KINK)
                and (cp_mid <= HARD_SILU_KINK)
                and (wp.abs(cp3_den) > wp_dtype(1e-12))
            )
            safe_l = wp.where(valid, wp.min(safe_l, r_cp), safe_l)

            # Per-region: sharp when x0 and interval are entirely in the same smooth region
            same_quad = (
                (arg_l >= -HARD_SILU_KINK)
                and (arg_u <= HARD_SILU_KINK)
                and (x0 >= -HARD_SILU_KINK)
                and (x0 <= HARD_SILU_KINK)
            )
            same_left = (arg_u <= -HARD_SILU_KINK) and (x0 <= -HARD_SILU_KINK)
            same_right = (arg_l >= HARD_SILU_KINK) and (x0 >= HARD_SILU_KINK)
            is_same_region = same_quad or same_left or same_right
            pk_l = wp.where(is_same_region, sharp_l, safe_l)

            res = QuadraticEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2_l = pk_l
            res.p2_u = pk_u
            return res

        else:
            limit_val = wp_dtype(0)
            r_l = hard_silu_r3(arg_l, x0, p0, p1, p2, limit_val)
            r_u = hard_silu_r3(arg_u, x0, p0, p1, p2, limit_val)
            pk_l = wp.min(r_l, r_u)
            pk_u = wp.max(r_l, r_u)

            # 4 kink probes — branchless vector loop
            kink_probes = vec4_probe_t(
                -HARD_SILU_KINK - wp_dtype(1e-6),
                -HARD_SILU_KINK + wp_dtype(1e-6),
                HARD_SILU_KINK - wp_dtype(1e-6),
                HARD_SILU_KINK + wp_dtype(1e-6),
            )
            for i in range(4):
                cp = kink_probes[i]
                r_cp = hard_silu_r3(cp, x0, p0, p1, p2, limit_val)
                in_range = (arg_l <= cp) and (arg_u >= cp)
                pk_l = wp.where(in_range, wp.min(pk_l, r_cp), pk_l)
                pk_u = wp.where(in_range, wp.max(pk_u, r_cp), pk_u)

            # Region 1 (x < -3): d/dx[r3]=0 gives p2*dx^2 + 2*p1*dx + 3*p0 = 0
            a1 = p2
            b1 = wp_dtype(2.0) * p1
            c1 = wp_dtype(3.0) * p0
            det1 = b1 * b1 - wp_dtype(4.0) * a1 * c1
            has_r1 = det1 >= wp_dtype(0)
            sqrt_d1 = wp.sqrt(wp.where(has_r1, det1, wp_dtype(0)))
            sa1 = wp.where(wp.abs(a1) > wp_dtype(1e-12), a1, wp_dtype(1.0))
            fb1 = -c1 / wp.where(wp.abs(b1) > wp_dtype(1e-12), b1, wp_dtype(1e-12))
            dx_a = wp.where(
                wp.abs(a1) > wp_dtype(1e-12), (-b1 + sqrt_d1) / (wp_dtype(2.0) * sa1), fb1
            )
            cp_a = x0 + dx_a
            r_cp = hard_silu_r3(cp_a, x0, p0, p1, p2, limit_val)
            valid = has_r1 and (arg_l <= cp_a) and (arg_u >= cp_a) and (cp_a < -HARD_SILU_KINK)
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)
            dx_b = wp.where(
                wp.abs(a1) > wp_dtype(1e-12), (-b1 - sqrt_d1) / (wp_dtype(2.0) * sa1), fb1
            )
            cp_b = x0 + dx_b
            r_cp = hard_silu_r3(cp_b, x0, p0, p1, p2, limit_val)
            valid = has_r1 and (arg_l <= cp_b) and (arg_u >= cp_b) and (cp_b < -HARD_SILU_KINK)
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)

            # Region 2 (x > 3): p2*dx^2 + 2*(p1-1)*dx + 3*(p0-x0) = 0
            a2 = p2
            b2 = wp_dtype(2.0) * (p1 - wp_dtype(1.0))
            c2 = wp_dtype(3.0) * (p0 - x0)
            det2 = b2 * b2 - wp_dtype(4.0) * a2 * c2
            has_r2 = det2 >= wp_dtype(0)
            sqrt_d2 = wp.sqrt(wp.where(has_r2, det2, wp_dtype(0)))
            sa2 = wp.where(wp.abs(a2) > wp_dtype(1e-12), a2, wp_dtype(1.0))
            fb2 = -c2 / wp.where(wp.abs(b2) > wp_dtype(1e-12), b2, wp_dtype(1e-12))
            dx_a = wp.where(
                wp.abs(a2) > wp_dtype(1e-12), (-b2 + sqrt_d2) / (wp_dtype(2.0) * sa2), fb2
            )
            cp_a = x0 + dx_a
            r_cp = hard_silu_r3(cp_a, x0, p0, p1, p2, limit_val)
            valid = has_r2 and (arg_l <= cp_a) and (arg_u >= cp_a) and (cp_a > HARD_SILU_KINK)
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)
            dx_b = wp.where(
                wp.abs(a2) > wp_dtype(1e-12), (-b2 - sqrt_d2) / (wp_dtype(2.0) * sa2), fb2
            )
            cp_b = x0 + dx_b
            r_cp = hard_silu_r3(cp_b, x0, p0, p1, p2, limit_val)
            valid = has_r2 and (arg_l <= cp_b) and (arg_u >= cp_b) and (cp_b > HARD_SILU_KINK)
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)

            # Region 3 (|x| <= 3): quadratic in absolute x — branchless
            A_3 = wp_dtype(1.0 / 6.0) - p2
            B_3 = wp_dtype(0.5) - p1 + wp_dtype(2.0) * p2 * x0
            C_3 = -p0 + p1 * x0 - p2 * x0 * x0
            aq = -A_3
            bq = -(wp_dtype(2.0) * A_3 * x0 + wp_dtype(2.0) * B_3)
            cq = -(B_3 * x0 + wp_dtype(3.0) * C_3)
            det3 = bq * bq - wp_dtype(4.0) * aq * cq
            has_roots3 = det3 >= wp_dtype(0)
            sqrt_det3 = wp.sqrt(wp.where(has_roots3, det3, wp_dtype(0)))
            safe_aq = wp.where(wp.abs(aq) > wp_dtype(1e-12), aq, wp_dtype(1.0))
            cp_a = wp.where(
                wp.abs(aq) > wp_dtype(1e-12),
                (-bq + sqrt_det3) / (wp_dtype(2.0) * safe_aq),
                -cq / wp.where(wp.abs(bq) > wp_dtype(1e-12), bq, wp_dtype(1e-12)),
            )
            r_cp = hard_silu_r3(cp_a, x0, p0, p1, p2, limit_val)
            valid = (
                has_roots3
                and (arg_l <= cp_a)
                and (arg_u >= cp_a)
                and (cp_a >= -HARD_SILU_KINK)
                and (cp_a <= HARD_SILU_KINK)
            )
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)
            cp_b = wp.where(
                wp.abs(aq) > wp_dtype(1e-12), (-bq - sqrt_det3) / (wp_dtype(2.0) * safe_aq), cp_a
            )
            r_cp = hard_silu_r3(cp_b, x0, p0, p1, p2, limit_val)
            valid = (
                has_roots3
                and (arg_l <= cp_b)
                and (arg_u >= cp_b)
                and (cp_b >= -HARD_SILU_KINK)
                and (cp_b <= HARD_SILU_KINK)
            )
            pk_l = wp.where(valid, wp.min(pk_l, r_cp), pk_l)
            pk_u = wp.where(valid, wp.max(pk_u, r_cp), pk_u)

            c = wp.clamp(-x0, arg_l, arg_u)
            r_c = hard_silu_r3(c, x0, p0, p1, p2, limit_val)
            pk_l = wp.min(pk_l, r_c)
            pk_u = wp.max(pk_u, r_c)

            res = CubicEnclosure()
            res.p0 = p0
            res.p1 = p1
            res.p2 = p2
            res.p3_l = pk_l
            res.p3_u = pk_u
            return res

    return {
        FUNCTION_NAME_MAP["sigmoid"]: enclosure_sigmoid,
        FUNCTION_NAME_MAP["softplus"]: enclosure_softplus,
        FUNCTION_NAME_MAP["exp"]: enclosure_exp,
        FUNCTION_NAME_MAP["swish"]: enclosure_swish,
        FUNCTION_NAME_MAP["abs"]: enclosure_abs,
        FUNCTION_NAME_MAP["log"]: enclosure_log,
        FUNCTION_NAME_MAP["relu"]: enclosure_relu,
        FUNCTION_NAME_MAP["leaky_relu"]: enclosure_leaky_relu,
        FUNCTION_NAME_MAP["gelu"]: enclosure_gelu,
        FUNCTION_NAME_MAP["hard_silu"]: enclosure_hard_silu,
    }
