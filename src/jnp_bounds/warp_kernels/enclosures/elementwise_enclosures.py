import warp as wp
import math
from jnp_bounds.warp_kernels.interval_arithmetic import IntervalArithmetic
from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP

def get_elementwise_enclosures(wp_dtype, degree):
    """
    Returns a dictionary of Warp enclosure functions for various elementwise functions.
    The functions are specialized for the given wp_dtype and Taylor degree.
    """
    
    ia = IntervalArithmetic(wp_dtype)
    interval_mul_ii = ia.mul_ii
    interval_square_i = ia.square_i

    # --- Mathematical Constants ---
    # GELU / Gaussian normalization: 1 / sqrt(2 * pi)
    INV_SQRT_2PI = wp_dtype(1.0 / math.sqrt(2.0 * math.pi))
    SQRT_2 = wp_dtype(math.sqrt(2.0))
    
    # Sigmoid Hessian extrema (roots of f'''): argcosh(2) approx 1.3169579
    # These are the points where the second derivative reaches its maximum/minimum.
    SIGMOID_HESSIAN_EXTREMA = wp_dtype(math.acosh(2.0))
    
    # Swish Hessian extrema (numerical roots of f'''): approx 3.435841
    # Swish is x*sigmoid(x), its Hessian has local extrema at these transition points.
    SWISH_HESSIAN_EXTREMA = wp_dtype(3.435841)
    
    # GELU Hessian extrema: f''(x) = phi(x)*(2 - x^2). Extrema are at x=0 and x=+-2.
    GELU_HESSIAN_EXTREMA = wp_dtype(2.0)
    
    # Hard SiLU kinks: transition points for the piecewise linear approximation of sigmoid.
    HARD_SILU_KINK = wp_dtype(3.0)
    HARD_SILU_WIDTH = wp_dtype(6.0) # (3 - (-3))
    
    # Numerical tolerances
    EPS_RATIO = wp_dtype(1e-6)   # For Taylor remainder delta check
    EPS_OS = wp_dtype(1e-12)     # For overshoot denominator safety
    
    # Leaky ReLU slope
    LEAKY_ALPHA = wp_dtype(0.01)

    # Specialized Return Types
    vec3_t = wp.types.vector(length=3, dtype=wp_dtype)
    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)
    
    @wp.struct
    class CubicEnclosure:
        p0: wp_dtype
        p1: wp_dtype
        p2: wp_dtype
        p3_l: wp_dtype
        p3_u: wp_dtype
    
    enc_res_t = vec4_t
    if degree == 1:
        enc_res_t = vec3_t
    elif degree == 3:
        enc_res_t = CubicEnclosure

    # --- Sigmoid ---
    @wp.func
    def sigmoid(x: wp_dtype) -> wp_dtype:
        return wp.where(x >= wp_dtype(0), wp_dtype(1) / (wp_dtype(1) + wp.exp(-x)), wp.exp(x) / (wp_dtype(1) + wp.exp(x)))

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
        return s2 * (wp_dtype(1) - wp_dtype(2) * s) - wp_dtype(2.0) * s1 * s1

    @wp.func
    def taylor_remainder_ratio_sigmoid(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return sigmoid_d1(x0)
            if wp.static(degree == 2): return sigmoid_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3): return sigmoid_d3(x0) * wp_dtype(1.0/6.0)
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
        if wp.static(degree >= 2): p1 = sigmoid_d1(x0)
        if wp.static(degree >= 3): p2 = sigmoid_d2(x0) * wp_dtype(0.5)
        
        # Robust sampling of the ratio
        r_l = taylor_remainder_ratio_sigmoid(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_sigmoid(arg_u, x0, p0, p1, p2)
        
        # Center limit point (k-th derivative / k!)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1): r_0 = sigmoid_d1(x0)
        if wp.static(degree == 2): r_0 = sigmoid_d2(x0) * wp_dtype(0.5)
        if wp.static(degree == 3): r_0 = sigmoid_d3(x0) * wp_dtype(1.0/6.0)
        
        # --- Hessian Safety Net ---
        # f^(k)(x)/k! bounds
        h_l = wp_dtype(0)
        h_u = wp_dtype(0)
        if wp.static(degree == 1):
            h_l = sigmoid_d1(arg_l); h_u = sigmoid_d1(arg_u)
        elif wp.static(degree == 2):
            h_l = sigmoid_d2(arg_l) * wp_dtype(0.5); h_u = sigmoid_d2(arg_u) * wp_dtype(0.5)
        elif wp.static(degree == 3):
            h_l = sigmoid_d3(arg_l) * wp_dtype(1.0/6.0); h_u = sigmoid_d3(arg_u) * wp_dtype(1.0/6.0)
            
        hp_l = wp.min(h_l, h_u)
        hp_u = wp.max(h_l, h_u)
        
        # Critical points of the k-th derivative over [arg_l, arg_u]
        # For d1: extremum at 0
        if wp.static(degree == 1):
            if wp_dtype(0) > arg_l and wp_dtype(0) < arg_u:
                v = sigmoid_d1(wp_dtype(0))
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
        # For d2: extrema at +-SIGMOID_HESSIAN_EXTREMA
        elif wp.static(degree == 2):
            c2 = -SIGMOID_HESSIAN_EXTREMA
            if c2 > arg_l and c2 < arg_u:
                v = sigmoid_d2(c2) * wp_dtype(0.5)
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
            c3 = SIGMOID_HESSIAN_EXTREMA
            if c3 > arg_l and c3 < arg_u:
                v = sigmoid_d2(c3) * wp_dtype(0.5)
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
        # For d3: extremum at 0 (and others, but 0 is the major curvature peak for cubic)
        elif wp.static(degree == 3):
            if wp_dtype(0) > arg_l and wp_dtype(0) < arg_u:
                v = sigmoid_d3(wp_dtype(0)) * wp_dtype(1.0/6.0)
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
            # Add saturation checks for cubic
            c2 = -wp_dtype(2.5) # Heuristic for cubic saturation transition
            if c2 > arg_l and c2 < arg_u:
                v = sigmoid_d3(c2) * wp_dtype(1.0/6.0)
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
            c3 = wp_dtype(2.5)
            if c3 > arg_l and c3 < arg_u:
                v = sigmoid_d3(c3) * wp_dtype(1.0/6.0)
                hp_l = wp.min(hp_l, v)
                hp_u = wp.max(hp_u, v)
            
        # Overshoot points
        # Identity (M=1) and Zero (M=0)
        # For degree k, target slope m: (x0*m - k*pk-1*x0^(k-1)... - p0) / (m - pk-1*...)
        # We'll use the k=2 logic as a robust proxy for overshoot sampling across degrees.
        d1_val = wp_dtype(0)
        if wp.static(degree == 1):
             d_u = wp_dtype(1.0) # Identity
             x_osu = wp.clamp((x0 * wp_dtype(1.0) - p0), arg_l, arg_u) # Just a heuristic
             d_l = wp_dtype(0.0) # Zero
             x_osl = x0 # Center
        else:
             d1_val = sigmoid_d1(x0)
             d_u = d1_val - wp_dtype(1.0)
             x_osu = wp.clamp((x0 * (wp_dtype(1.0) + d1_val) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
             d_l = d1_val
             x_osl = wp.clamp((x0 * d1_val - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
             
        r_osu = taylor_remainder_ratio_sigmoid(x_osu, x0, p0, p1, p2)
        r_osl = taylor_remainder_ratio_sigmoid(x_osl, x0, p0, p1, p2)

        pk_l = wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_0), hp_l), wp.min(r_osu, r_osl))
        pk_u = wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_0), hp_u), wp.max(r_osu, r_osl))
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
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
    def taylor_remainder_ratio_softplus(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            # softplus_d2 is sigmoid_d1
             if wp.static(degree == 1): return sigmoid(x0)
             if wp.static(degree == 2): return sigmoid_d1(x0) * wp_dtype(0.5)
             if wp.static(degree == 3): return sigmoid_d2(x0) * wp_dtype(1.0/6.0)
             return wp_dtype(0)
             
        if wp.static(degree == 1):
            return (softplus(x) - p0) / delta
        if wp.static(degree == 2):
            return (softplus(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (softplus(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_softplus(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = softplus(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = sigmoid(x0)
        if wp.static(degree >= 3): p2 = sigmoid_d1(x0) * wp_dtype(0.5)

        pk_l = wp_dtype(0)
        pk_u = wp_dtype(0)
        if wp.static(degree == 2):
            # Sharp Degree 2 (Theorem 2): 3 evaluations, max of r2 is at clamp(-x0)
            c    = wp.clamp(-x0, arg_l, arg_u)
            r_l  = taylor_remainder_ratio_softplus(arg_l, x0, p0, p1, p2)
            r_u  = taylor_remainder_ratio_softplus(arg_u, x0, p0, p1, p2)
            pk_l = wp.min(r_l, r_u)
            pk_u = taylor_remainder_ratio_softplus(c, x0, p0, p1, p2)
        else:
            # Degree 1 / 3: general multi-point path
            r_l = taylor_remainder_ratio_softplus(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_softplus(arg_u, x0, p0, p1, p2)
            c = wp.clamp(-x0, arg_l, arg_u)
            r_c = taylor_remainder_ratio_softplus(c, x0, p0, p1, p2)

            h_l = wp_dtype(0); h_u = wp_dtype(0)
            if wp.static(degree == 1):
                h_l = sigmoid(arg_l); h_u = sigmoid(arg_u)
            elif wp.static(degree == 3):
                h_l = sigmoid_d2(arg_l) * wp_dtype(1.0/6.0); h_u = sigmoid_d2(arg_u) * wp_dtype(1.0/6.0)

            hp_l = wp.min(h_l, h_u); hp_u = wp.max(h_l, h_u)
            if wp.static(degree == 3):
                c2 = -SIGMOID_HESSIAN_EXTREMA
                if c2 > arg_l and c2 < arg_u:
                    v = sigmoid_d2(c2) * wp_dtype(1.0/6.0)
                    hp_l = wp.min(hp_l, v); hp_u = wp.max(hp_u, v)
                c3 = SIGMOID_HESSIAN_EXTREMA
                if c3 > arg_l and c3 < arg_u:
                    v = sigmoid_d2(c3) * wp_dtype(1.0/6.0)
                    hp_l = wp.min(hp_l, v); hp_u = wp.max(hp_u, v)

            r_0 = wp_dtype(0)
            if wp.static(degree == 1): r_0 = sigmoid(x0)
            if wp.static(degree == 3): r_0 = sigmoid_d2(x0) * wp_dtype(1.0/6.0)

            d1_val = sigmoid(x0)
            d_u = d1_val - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + d1_val) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_softplus(x_osu, x0, p0, p1, p2)

            d_l = d1_val
            x_osl = wp.clamp((x0 * d1_val - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_softplus(x_osl, x0, p0, p1, p2)

            pk_l = wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_0), r_c), wp.min(wp.min(hp_l, r_osu), r_osl))
            pk_u = wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_0), r_c), wp.max(wp.max(hp_u, r_osu), r_osl))

        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
            return res

    # --- Exp ---
    @wp.func
    def taylor_remainder_ratio_exp(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return wp.exp(x0)
            if wp.static(degree == 2): return wp.exp(x0) * wp_dtype(0.5)
            if wp.static(degree == 3): return wp.exp(x0) * wp_dtype(1.0/6.0)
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
        p0 = wp.exp(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = wp.exp(x0)
        if wp.static(degree >= 3): p2 = wp.exp(x0) * wp_dtype(0.5)
        
        # exp is monotonic and convex. Secant slopes at endpoints are enough.
        r_l = taylor_remainder_ratio_exp(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_exp(arg_u, x0, p0, p1, p2)
        r0_val = wp_dtype(0)
        if wp.static(degree == 1): r0_val = wp.exp(x0)
        if wp.static(degree == 2): r0_val = wp.exp(x0) * wp_dtype(0.5)
        if wp.static(degree == 3): r0_val = wp.exp(x0) * wp_dtype(1.0/6.0)

        pk_l = wp.min(wp.min(r_l, r_u), r0_val)
        pk_u = wp.max(wp.max(r_l, r_u), r0_val)
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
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
    def taylor_remainder_ratio_swish(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return swish_d1(x0)
            if wp.static(degree == 2): return swish_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3): return swish_d3(x0) * wp_dtype(1.0/6.0)
            return wp_dtype(0)
            
        if wp.static(degree == 1):
            return (swish(x) - p0) / delta
        if wp.static(degree == 2):
            return (swish(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (swish(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_swish(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = swish(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = swish_d1(x0)
        if wp.static(degree >= 3): p2 = swish_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 2):
            c    = wp.clamp(-x0, arg_l, arg_u)
            r_l  = taylor_remainder_ratio_swish(arg_l, x0, p0, p1, p2)
            r_u  = taylor_remainder_ratio_swish(arg_u, x0, p0, p1, p2)
            pk_l = wp.min(r_l, r_u)
            pk_u = taylor_remainder_ratio_swish(c, x0, p0, p1, p2)
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            # --- Degree 1 / 3: general multi-point path ---
            r_l = taylor_remainder_ratio_swish(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_swish(arg_u, x0, p0, p1, p2)
            r_0 = wp_dtype(0)
            if wp.static(degree == 1): r_0 = swish_d1(x0)
            elif wp.static(degree == 3): r_0 = swish_d3(x0) * wp_dtype(1.0/6.0)

            c_refl = wp.clamp(-x0, arg_l, arg_u)
            r_refl = taylor_remainder_ratio_swish(c_refl, x0, p0, p1, p2)

            h_l = wp_dtype(0); h_u = wp_dtype(0)
            if wp.static(degree == 1):
                h_l = swish_d1(arg_l); h_u = swish_d1(arg_u)
            elif wp.static(degree == 3):
                h_l = swish_d3(arg_l) * wp_dtype(1.0/6.0); h_u = swish_d3(arg_u) * wp_dtype(1.0/6.0)

            hp_l = wp.min(h_l, h_u)
            hp_u = wp.max(h_l, h_u)

            if wp.static(degree == 3):
                if wp_dtype(0.0) > arg_l and wp_dtype(0.0) < arg_u:
                    v = swish_d3(wp_dtype(0.0)) * wp_dtype(1.0/6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)

            d1_val = swish_d1(x0)
            d_u = d1_val - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + d1_val) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_swish(x_osu, x0, p0, p1, p2)

            d_l = d1_val
            x_osl = wp.clamp((x0 * d1_val - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_swish(x_osl, x0, p0, p1, p2)

            pk_l = wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_0), r_refl), wp.min(wp.min(hp_l, r_osu), r_osl))
            pk_u = wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_0), r_refl), wp.max(wp.max(hp_u, r_osu), r_osl))

            if wp.static(degree == 1):
                return vec3_t(p0, pk_l, pk_u)
            else:
                res = CubicEnclosure()
                res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
                return res

    # --- Abs ---
    @wp.func
    def taylor_remainder_ratio_abs(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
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
        if wp.static(degree >= 2): p1 = wp.where(x0 > wp_dtype(0), wp_dtype(1), wp.where(x0 < wp_dtype(0), wp_dtype(-1), wp_dtype(0)))
        
        # ABS is piecewise linear. Remainder ratio is sharpest at endpoints and kink (x=0)
        r_l = taylor_remainder_ratio_abs(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_abs(arg_u, x0, p0, p1, p2)
        r_0 = wp_dtype(0)
        
        c_kink = wp.clamp(wp_dtype(0), arg_l, arg_u)
        r_k = taylor_remainder_ratio_abs(c_kink, x0, p0, p1, p2)
        
        # --- Hessian Safety Net ---
        hp_l = wp_dtype(0); hp_u = wp_dtype(0)
        if wp.static(degree == 1):
            # Range of f' is {-1, 1}
            hp_l = wp.min(wp.where(arg_l > wp_dtype(0), wp_dtype(1), wp_dtype(-1)), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), wp_dtype(-1)))
            hp_u = wp.max(wp.where(arg_l > wp_dtype(0), wp_dtype(1), wp_dtype(-1)), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), wp_dtype(-1)))
            if wp_dtype(0) > arg_l and wp_dtype(0) < arg_u:
                hp_l = wp_dtype(-1); hp_u = wp_dtype(1)

        # Identity and Zero Overshoot
        r_osu = r_l
        r_osl = r_u
        if wp.static(degree >= 2):
            d_u = p1 - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + p1) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_abs(x_osu, x0, p0, p1, p2)
            
            d_l = p1 + wp_dtype(1.0)
            x_osl = wp.clamp((x0 * (p1 - wp_dtype(1.0)) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_abs(x_osl, x0, p0, p1, p2)

        pk_l = wp.min(wp.min(wp.min(r_l, r_u), r_k), wp.min(wp.min(hp_l, r_osu), r_osl))
        pk_u = wp.max(wp.max(wp.max(r_l, r_u), r_k), wp.max(wp.max(hp_u, r_osu), r_osl))
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
            return res

    # --- Log ---
    @wp.func
    def taylor_remainder_ratio_log(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        safe_x = wp.max(x, wp_dtype(1e-9))
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return wp_dtype(1.0) / x0
            if wp.static(degree == 2): return wp_dtype(-0.5) / (x0 * x0)
            if wp.static(degree == 3): return wp_dtype(1.0/3.0) / (x0 * x0 * x0)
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
        safe_x0 = wp.max(x0, wp_dtype(1e-9))
        p0 = wp.log(safe_x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = wp_dtype(1.0) / safe_x0
        if wp.static(degree >= 3): p2 = wp_dtype(-0.5) / (safe_x0 * safe_x0)
        
        # log is monotonic. Remainder ratios are monotonic for each degree.
        r_l = taylor_remainder_ratio_log(arg_l, safe_x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_log(arg_u, safe_x0, p0, p1, p2)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1): r_0 = wp_dtype(1.0) / safe_x0
        if wp.static(degree == 2): r_0 = wp_dtype(-0.5) / (safe_x0 * safe_x0)
        if wp.static(degree == 3): r_0 = wp_dtype(1.0/3.0) / (safe_x0 * safe_x0 * safe_x0)

        pk_l = wp.min(wp.min(r_l, r_u), r_0)
        pk_u = wp.max(wp.max(r_l, r_u), r_0)
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
            return res

    # --- ReLU ---
    @wp.func
    def relu(x: wp_dtype) -> wp_dtype:
        return wp.max(wp_dtype(0), x)

    @wp.func
    def taylor_remainder_ratio_relu(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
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
        if wp.static(degree >= 2): p1 = wp.where(x0 > wp_dtype(0), wp_dtype(1), wp_dtype(0))
        
        r_l = taylor_remainder_ratio_relu(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_relu(arg_u, x0, p0, p1, p2)
        
        # Center limit point (k-th derivative / k!)
        r_0 = wp_dtype(0)
        if wp.static(degree == 1): r_0 = wp.where(x0 > wp_dtype(0), wp_dtype(1), wp_dtype(0))
        
        # --- Hessian Safety Net ---
        hp_l = wp_dtype(0); hp_u = wp_dtype(0)
        if wp.static(degree == 1):
            # For linear, use range of f'
            hp_l = wp.min(wp.where(arg_l > wp_dtype(0), wp_dtype(1), wp_dtype(0)), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), wp_dtype(0)))
            hp_u = wp.max(wp.where(arg_l > wp_dtype(0), wp_dtype(1), wp_dtype(0)), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), wp_dtype(0)))
            if wp_dtype(0) > arg_l and wp_dtype(0) < arg_u:
                hp_l = wp_dtype(0); hp_u = wp_dtype(1)
        
        c_kink = wp.clamp(wp_dtype(0), arg_l, arg_u)
        r_k = taylor_remainder_ratio_relu(c_kink, x0, p0, p1, p2)
        
        # Identity and Zero OS (Only for degree 2)
        r_osu = r_l; r_osl = r_u
        if wp.static(degree == 2):
            d_u = p1 - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + p1) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_relu(x_osu, x0, p0, p1, p2)
            
            d_l = p1
            x_osl = wp.clamp((x0 * p1 - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_relu(x_osl, x0, p0, p1, p2)

        pk_l = wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_0), r_k), wp.min(wp.min(hp_l, r_osu), r_osl))
        pk_u = wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_0), r_k), wp.max(wp.max(hp_u, r_osu), r_osl))
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
            return res

    # --- LeakyReLU ---
    @wp.func
    def leaky_relu(x: wp_dtype) -> wp_dtype:
        return wp.where(x > wp_dtype(0), x, LEAKY_ALPHA * x)

    @wp.func
    def taylor_remainder_ratio_leaky_relu(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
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
        if wp.static(degree >= 2): p1 = wp.where(x0 > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA)
        
        r_l = taylor_remainder_ratio_leaky_relu(arg_l, x0, p0, p1, p2)
        r_u = taylor_remainder_ratio_leaky_relu(arg_u, x0, p0, p1, p2)
        # Center limit point
        r_0 = wp_dtype(0)
        if wp.static(degree == 1): r_0 = wp.where(x0 > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA)

        # --- Hessian Safety Net ---
        hp_l = wp_dtype(0); hp_u = wp_dtype(0)
        if wp.static(degree == 1):
            hp_l = wp.min(wp.where(arg_l > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA))
            hp_u = wp.max(wp.where(arg_l > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA), 
                          wp.where(arg_u > wp_dtype(0), wp_dtype(1), LEAKY_ALPHA))
            if wp_dtype(0) > arg_l and wp_dtype(0) < arg_u:
                hp_l = LEAKY_ALPHA; hp_u = wp_dtype(1)

        c_kink = wp.clamp(wp_dtype(0), arg_l, arg_u)
        r_k = taylor_remainder_ratio_leaky_relu(c_kink, x0, p0, p1, p2)
        
        # Identity OS (Only for degree 2)
        r_osu = r_l; r_osl = r_u
        if wp.static(degree == 2):
            d_u = p1 - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + p1) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_leaky_relu(x_osu, x0, p0, p1, p2)
            
            d_l = p1 - LEAKY_ALPHA
            x_osl = wp.clamp((x0 * (LEAKY_ALPHA + p1) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_leaky_relu(x_osl, x0, p0, p1, p2)

        pk_l = wp.min(wp.min(wp.min(wp.min(r_l, r_u), r_0), r_k), wp.min(wp.min(hp_l, r_osu), r_osl))
        pk_u = wp.max(wp.max(wp.max(wp.max(r_l, r_u), r_0), r_k), wp.max(wp.max(hp_u, r_osu), r_osl))
        
        if wp.static(degree == 1):
            return vec3_t(p0, pk_l, pk_u)
        elif wp.static(degree == 2):
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            res = CubicEnclosure()
            res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
            return res

    # --- GELU ---
    @wp.func
    def gelu(x: wp_dtype) -> wp_dtype:
        return wp_dtype(0.5) * x * (wp_dtype(1.0) + wp.erf(x / SQRT_2))

    @wp.func
    def gelu_d1(x: wp_dtype) -> wp_dtype:
        # Phi(x) + x * phi(x)
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        Phi = wp_dtype(0.5) * (wp_dtype(1.0) + wp.erf(x / SQRT_2))
        return Phi + x * phi

    @wp.func
    def gelu_d2(x: wp_dtype) -> wp_dtype:
        # phi(x) * (2 - x^2)
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        return phi * (wp_dtype(2.0) - x * x)

    @wp.func
    def gelu_d3(x: wp_dtype) -> wp_dtype:
        # x * phi(x) * (x^2 - 4.0)
        phi = wp.exp(-wp_dtype(0.5) * x * x) * INV_SQRT_2PI
        return x * phi * (x * x - wp_dtype(4.0))

    @wp.func
    def taylor_remainder_ratio_gelu(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return gelu_d1(x0)
            if wp.static(degree == 2): return gelu_d2(x0) * wp_dtype(0.5)
            if wp.static(degree == 3): return gelu_d3(x0) * wp_dtype(1.0/6.0)
            return wp_dtype(0)
            
        if wp.static(degree == 1):
            return (gelu(x) - p0) / delta
        if wp.static(degree == 2):
            return (gelu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (gelu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_gelu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = gelu(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = gelu_d1(x0)
        if wp.static(degree >= 3): p2 = gelu_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 2):
            c    = wp.clamp(-x0, arg_l, arg_u)
            r_l  = taylor_remainder_ratio_gelu(arg_l, x0, p0, p1, p2)
            r_u  = taylor_remainder_ratio_gelu(arg_u, x0, p0, p1, p2)
            pk_l = wp.min(r_l, r_u)
            pk_u = taylor_remainder_ratio_gelu(c, x0, p0, p1, p2)
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            # --- Degree 1 / 3: general multi-point path ---
            r_l = taylor_remainder_ratio_gelu(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_gelu(arg_u, x0, p0, p1, p2)
            r_0 = wp_dtype(0)
            if wp.static(degree == 1): r_0 = gelu_d1(x0)
            elif wp.static(degree == 3): r_0 = gelu_d3(x0) * wp_dtype(1.0/6.0)

            h_l = wp_dtype(0); h_u = wp_dtype(0)
            if wp.static(degree == 1):
                h_l = gelu_d1(arg_l); h_u = gelu_d1(arg_u)
            elif wp.static(degree == 3):
                h_l = gelu_d3(arg_l) * wp_dtype(1.0/6.0); h_u = gelu_d3(arg_u) * wp_dtype(1.0/6.0)

            hp_l = wp.min(h_l, h_u)
            hp_u = wp.max(h_l, h_u)

            if wp.static(degree == 3):
                if wp_dtype(0.0) > arg_l and wp_dtype(0.0) < arg_u:
                    v = gelu_d3(wp_dtype(0.0)) * wp_dtype(1.0/6.0)
                    hp_l = wp.min(hp_l, v)
                    hp_u = wp.max(hp_u, v)

            d1_val = gelu_d1(x0)
            d_u = d1_val - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + d1_val) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_gelu(x_osu, x0, p0, p1, p2)

            d_l = d1_val
            x_osl = wp.clamp((x0 * d1_val - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_gelu(x_osl, x0, p0, p1, p2)

            pk_l = wp.min(wp.min(wp.min(r_l, r_u), r_0), wp.min(wp.min(hp_l, r_osu), r_osl))
            pk_u = wp.max(wp.max(wp.max(r_l, r_u), r_0), wp.max(wp.max(hp_u, r_osu), r_osl))

            if wp.static(degree == 1):
                return vec3_t(p0, pk_l, pk_u)
            else:
                res = CubicEnclosure()
                res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
                return res

    # --- Hard SiLU ---
    @wp.func
    def hard_silu(x: wp_dtype) -> wp_dtype:
        hs = wp.clamp((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, wp_dtype(0.0), wp_dtype(1.0))
        return x * hs

    @wp.func
    def hard_silu_d1(x: wp_dtype) -> wp_dtype:
        hs = wp.clamp((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, wp_dtype(0.0), wp_dtype(1.0))
        h_prime = wp.where(wp.abs(x) < HARD_SILU_KINK, wp_dtype(1.0) / HARD_SILU_WIDTH, wp_dtype(0.0))
        return hs + x * h_prime

    @wp.func
    def hard_silu_d2(x: wp_dtype) -> wp_dtype:
        return wp.where(wp.abs(x) < HARD_SILU_KINK, wp_dtype(2.0) / HARD_SILU_WIDTH, wp_dtype(0.0))

    @wp.func
    def taylor_remainder_ratio_hard_silu(x: wp_dtype, x0: wp_dtype, p0: wp_dtype, p1: wp_dtype, p2: wp_dtype) -> wp_dtype:
        delta = x - x0
        if wp.abs(delta) < EPS_RATIO:
            if wp.static(degree == 1): return hard_silu_d1(x0)
            if wp.static(degree == 2): return hard_silu_d2(x0) * wp_dtype(0.5)
            return wp_dtype(0)
            
        if wp.static(degree == 1):
            return (hard_silu(x) - p0) / delta
        if wp.static(degree == 2):
            return (hard_silu(x) - p0 - p1 * delta) / (delta * delta)
        if wp.static(degree == 3):
            return (hard_silu(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
        return wp_dtype(0)

    @wp.func
    def enclosure_hard_silu(x0: wp_dtype, arg_l: wp_dtype, arg_u: wp_dtype) -> enc_res_t:
        p0 = hard_silu(x0)
        p1 = wp_dtype(0)
        p2 = wp_dtype(0)
        if wp.static(degree >= 2): p1 = hard_silu_d1(x0)
        if wp.static(degree >= 3): p2 = hard_silu_d2(x0) * wp_dtype(0.5)

        if wp.static(degree == 2):
            c    = wp.clamp(-x0, arg_l, arg_u)
            r_l  = taylor_remainder_ratio_hard_silu(arg_l, x0, p0, p1, p2)
            r_u  = taylor_remainder_ratio_hard_silu(arg_u, x0, p0, p1, p2)
            pk_l = wp.min(r_l, r_u)
            pk_u = taylor_remainder_ratio_hard_silu(c, x0, p0, p1, p2)
            return vec4_t(p0, p1, pk_l, pk_u)
        else:
            # --- Degree 1 / 3: general multi-point path ---
            r_l = taylor_remainder_ratio_hard_silu(arg_l, x0, p0, p1, p2)
            r_u = taylor_remainder_ratio_hard_silu(arg_u, x0, p0, p1, p2)

            r_0 = wp_dtype(0)
            if wp.static(degree == 1): r_0 = hard_silu_d1(x0)

            # Hessian safety net (degree 1 only — kinks at ±3 matter for linear enclosure)
            hp_l = wp_dtype(0); hp_u = wp_dtype(0)
            if wp.static(degree == 1):
                hp_l = wp.min(hard_silu_d1(arg_l), hard_silu_d1(arg_u))
                hp_u = wp.max(hard_silu_d1(arg_l), hard_silu_d1(arg_u))
                c1 = -HARD_SILU_KINK
                if c1 > arg_l and c1 < arg_u:
                    v = hard_silu_d1(c1)
                    hp_l = wp.min(hp_l, v); hp_u = wp.max(hp_u, v)
                c2 = HARD_SILU_KINK
                if c2 > arg_l and c2 < arg_u:
                    v = hard_silu_d1(c2)
                    hp_l = wp.min(hp_l, v); hp_u = wp.max(hp_u, v)

            # Kink samples (degree 1: piecewise linear transitions; degree 3: cubic near kinks)
            c1 = -HARD_SILU_KINK; c2 = HARD_SILU_KINK
            r_k1 = taylor_remainder_ratio_hard_silu(wp.clamp(c1, arg_l, arg_u), x0, p0, p1, p2)
            r_k2 = taylor_remainder_ratio_hard_silu(wp.clamp(c2, arg_l, arg_u), x0, p0, p1, p2)

            d1_val = hard_silu_d1(x0)
            d_u = d1_val - wp_dtype(1.0)
            x_osu = wp.clamp((x0 * (wp_dtype(1.0) + d1_val) - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_u) < EPS_OS, EPS_OS, d_u), arg_l, arg_u)
            r_osu = taylor_remainder_ratio_hard_silu(x_osu, x0, p0, p1, p2)

            d_l = d1_val
            x_osl = wp.clamp((x0 * d1_val - wp_dtype(2.0) * p0) / wp.where(wp.abs(d_l) < EPS_OS, EPS_OS, d_l), arg_l, arg_u)
            r_osl = taylor_remainder_ratio_hard_silu(x_osl, x0, p0, p1, p2)

            pk_l = wp.min(wp.min(wp.min(r_l, r_u), r_0), wp.min(wp.min(wp.min(r_k1, r_k2), hp_l), wp.min(r_osu, r_osl)))
            pk_u = wp.max(wp.max(wp.max(r_l, r_u), r_0), wp.max(wp.max(wp.max(r_k1, r_k2), hp_u), wp.max(r_osu, r_osl)))

            if wp.static(degree == 1):
                return vec3_t(p0, pk_l, pk_u)
            else:
                res = CubicEnclosure()
                res.p0 = p0; res.p1 = p1; res.p2 = p2; res.p3_l = pk_l; res.p3_u = pk_u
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
