import numpy as np
from scipy.special import erf

def get_elementwise_enclosures(degree):
    """
    Returns a dictionary of elementwise enclosure functions implemented in NumPy.
    Each function takes (x0, arg_l, arg_u) as NumPy arrays and returns a NumPy array
    containing the Taylor coefficients and remainder bounds.
    """

    # --- Mathematical Constants ---
    INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
    SQRT_2 = np.sqrt(2.0)
    SIGMOID_HESSIAN_EXTREMA = np.arccosh(2.0)
    SWISH_D1_EXTREMA = 2.399357        # zeros of swish_d2 (extrema of swish_d1)
    SWISH_HESSIAN_EXTREMA = 3.435841   # zeros of swish_d3 (extrema of swish_d2)
    SWISH_D3_EXTREMA_A = 1.031958      # zeros of swish_d4 (extrema of swish_d3)
    SWISH_D3_EXTREMA_B = 4.429235
    GELU_HESSIAN_EXTREMA = 2.0
    HARD_SILU_KINK = 3.0
    HARD_SILU_WIDTH = 6.0
    
    EPS_RATIO = 1e-7
    EPS_OS = 1e-12
    LEAKY_ALPHA = 0.01

    # --- Helper Functions ---
    def sigmoid(x):
        return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

    def sigmoid_d1(x):
        s = sigmoid(x)
        return s * (1.0 - s)

    def sigmoid_d2(x):
        s = sigmoid(x)
        s1 = s * (1.0 - s)
        return s1 * (1.0 - 2.0 * s)

    def sigmoid_d3(x):
        s = sigmoid(x)
        s1 = s * (1.0 - s)
        s2 = s1 * (1.0 - 2.0 * s)
        return s2 * (1.0 - 2.0 * s) - 2.0 * s1 * s1

    def softplus(x):
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

    def swish(x):
        return x * sigmoid(x)

    def swish_d1(x):
        s = sigmoid(x)
        return s + x * s * (1.0 - s)

    def swish_d2(x):
        s1 = sigmoid_d1(x)
        s2 = sigmoid_d2(x)
        return 2.0 * s1 + x * s2

    def swish_d3(x):
        s2 = sigmoid_d2(x)
        s3 = sigmoid_d3(x)
        return 3.0 * s2 + x * s3

    def relu(x):
        return np.maximum(0.0, x)

    def leaky_relu(x):
        return np.where(x > 0, x, LEAKY_ALPHA * x)

    def gelu(x):
        return 0.5 * x * (1.0 + erf(x / SQRT_2))

    def gelu_d1(x):
        phi = np.exp(-0.5 * x * x) * INV_SQRT_2PI
        Phi = 0.5 * (1.0 + erf(x / SQRT_2))
        return Phi + x * phi

    def gelu_d2(x):
        phi = np.exp(-0.5 * x * x) * INV_SQRT_2PI
        return phi * (2.0 - x * x)

    def gelu_d3(x):
        phi = np.exp(-0.5 * x * x) * INV_SQRT_2PI
        return x * phi * (x * x - 4.0)

    def hard_silu(x):
        hs = np.clip((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, 0.0, 1.0)
        return x * hs

    def hard_silu_d1(x):
        hs = np.clip((x + HARD_SILU_KINK) / HARD_SILU_WIDTH, 0.0, 1.0)
        h_prime = np.where(np.abs(x) < HARD_SILU_KINK, 1.0 / HARD_SILU_WIDTH, 0.0)
        return hs + x * h_prime

    def hard_silu_d2(x):
        return np.where(np.abs(x) < HARD_SILU_KINK, 2.0 / HARD_SILU_WIDTH, 0.0)

    # --- Generic Taylor Remainder Ratio ---
    def ratio_logic(func, func_d1, func_d2, func_d3, x, x0, p0, p1, p2):
        delta = x - x0
        if degree == 1: r0 = func_d1(x0)
        elif degree == 2: r0 = func_d2(x0) * 0.5
        elif degree == 3: r0 = func_d3(x0) * (1.0/6.0)
        else: r0 = 0.0
        
        with np.errstate(divide='ignore', invalid='ignore'):
            if degree == 1:
                res = (func(x) - p0) / delta
            elif degree == 2:
                res = (func(x) - p0 - p1 * delta) / (delta * delta)
            elif degree == 3:
                res = (func(x) - p0 - p1 * delta - p2 * delta * delta) / (delta * delta * delta)
            else:
                res = 0.0
        return np.where(np.abs(delta) < EPS_RATIO, r0, res)

# --- Sigmoid ---
    def enclosure_sigmoid(x0, arg_l, arg_u):
        """Lagrange/MVT for all degrees: r_k(x) = σ^(k)(ξ)/k! for ξ in the interval.
        deg1: σ' unimodal, max 0.25 at x=0. deg2: σ'' extrema at ±arccosh(2)≈±1.317.
        deg3: σ''' extrema at x=0 and ±2.292."""
        # Taylor coefficients at x0
        p0 = sigmoid(x0)
        p1 = sigmoid_d1(x0)        # σ'(x0)
        p2 = sigmoid_d2(x0) * 0.5  # σ''(x0)/2

        if degree == 1:
            # r1(x) = σ'(c) for some c between x and x0  (Lagrange MVT)
            # Bound r1 via range of σ' over [arg_l, arg_u].
            # σ' is unimodal with max at x=0.
            d1_l = sigmoid_d1(arg_l)
            d1_u = sigmoid_d1(arg_u)
            pk_l = np.minimum(np.minimum(d1_l, d1_u), p1)
            pk_u = np.maximum(np.maximum(d1_l, d1_u), p1)
            # x=0 is the global max of σ'; include it if 0 ∈ [arg_l, arg_u]
            is_inside_0 = (arg_l <= 0.0) & (arg_u >= 0.0)
            pk_u = np.where(is_inside_0, np.maximum(pk_u, 0.25), pk_u)
            return np.column_stack([p0, pk_l, pk_u])

        elif degree == 2:
            # σ'' has extrema at ±arccosh(2) ≈ ±1.317 (zeros of σ''').
            # σ'' is monotone on each of (-∞,-C), (-C,+C), (+C,+∞).
            # Use sharp ratio bounds where monotone, Lagrange fallback otherwise.
            C = SIGMOID_HESSIAN_EXTREMA

            def safe_r2_sigmoid(x):
                dx = x - x0
                fx = sigmoid(x)
                P = p0 + p1 * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                limit = sigmoid_d2(x0) * 0.5
                return np.where(np.abs(dx) < EPS_RATIO, limit, ratio)

            r_l = safe_r2_sigmoid(arg_l)
            r_u = safe_r2_sigmoid(arg_u)

            # Sharp bounds (valid when σ'' monotone over [arg_l, arg_u])
            sharp_l = np.minimum(r_l, r_u)
            sharp_u = np.maximum(r_l, r_u)

            # Lagrange fallback (always valid)
            d2_l = sigmoid_d2(arg_l) * 0.5
            d2_u = sigmoid_d2(arg_u) * 0.5
            d2_x0 = sigmoid_d2(x0) * 0.5
            lag_l = np.minimum(np.minimum(d2_l, d2_u), d2_x0)
            lag_u = np.maximum(np.maximum(d2_l, d2_u), d2_x0)
            for cp_val in [-C, C]:
                is_inside = (arg_l <= cp_val) & (arg_u >= cp_val)
                d2_cp = sigmoid_d2(np.full_like(x0, cp_val)) * 0.5
                lag_l = np.where(is_inside, np.minimum(lag_l, d2_cp), lag_l)
                lag_u = np.where(is_inside, np.maximum(lag_u, d2_cp), lag_u)

            # σ'' monotone iff interval doesn't straddle any extremum of σ''
            is_monotone = ((arg_u <= -C) | (arg_l >= C) |
                           ((arg_l >= -C) & (arg_u <= C)))
            pk_l = np.where(is_monotone, sharp_l, lag_l)
            pk_u = np.where(is_monotone, sharp_u, lag_u)
            return np.column_stack([p0, p1, pk_l, pk_u])

        else:  # degree == 3
            # r3(x) = σ'''(c)/6 for some c  (Lagrange)
            # σ''' has extrema at 0 and ±2.292431; include x0 derivative too.
            d3_l = sigmoid_d3(arg_l)
            d3_u = sigmoid_d3(arg_u)
            d3_x0 = sigmoid_d3(x0)
            pk_l = np.minimum(np.minimum(d3_l, d3_u), d3_x0)
            pk_u = np.maximum(np.maximum(d3_l, d3_u), d3_x0)
            for cp_val in [-2.292431, 0.0, 2.292431]:
                is_inside = (arg_l <= cp_val) & (arg_u >= cp_val)
                d3_cp = sigmoid_d3(np.full_like(x0, cp_val))
                pk_l = np.where(is_inside, np.minimum(pk_l, d3_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, d3_cp), pk_u)
            pk_l = pk_l / 6.0
            pk_u = pk_u / 6.0
            return np.column_stack([p0, p1, p2, pk_l, pk_u])


    # --- Softplus ---
    def enclosure_softplus(x0, arg_l, arg_u):
        """deg1: direct ratio sampling at endpoints and clamp(-x0), plus σ (=softplus') bounds.
        deg2: Theorem 2 — pk_u = r2(clamp(-x0)), pk_l = min(r2(endpoints)); float32 upcasted.
        deg3: Lagrange/MVT — r3 = σ''(ξ)/6, extrema of σ'' at ±arccosh(2)."""
        p0 = softplus(x0)
        p1 = sigmoid(x0)
        p2 = sigmoid_d1(x0) * 0.5

        if degree == 1:
            def safe_ratio_d1(x):
                dx = x - x0
                fx = softplus(x)
                ratio = (fx - p0) / dx
                return np.where(np.abs(dx) < EPS_RATIO, p1, ratio)

            r_l = safe_ratio_d1(arg_l)
            r_u = safe_ratio_d1(arg_u)
            
            pk_l = np.minimum(r_l, r_u)
            pk_u = np.maximum(r_l, r_u)
            
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_ratio_d1(c)
            pk_l = np.minimum(pk_l, r_c)
            pk_u = np.maximum(pk_u, r_c)
            
            sig_l = sigmoid(arg_l)
            sig_u = sigmoid(arg_u)
            pk_l = np.minimum(pk_l, np.minimum(sig_l, sig_u))
            pk_u = np.maximum(pk_u, np.maximum(sig_l, sig_u))

            return np.column_stack([p0, pk_l, pk_u])

        elif degree == 2:
            # For float32 inputs, upcast to float64 to avoid cancellation errors for small dx
            is_f32 = (x0.dtype == np.float32)
            x0_c = x0.astype(np.float64) if is_f32 else x0
            al_c = arg_l.astype(np.float64) if is_f32 else arg_l
            au_c = arg_u.astype(np.float64) if is_f32 else arg_u
            p0_c = softplus(x0_c)
            p1_c = sigmoid(x0_c)
            limit_c = sigmoid_d1(x0_c) * 0.5

            def safe_r2_c(x):
                xc = np.asarray(x, dtype=np.float64) if is_f32 else np.asarray(x, dtype=x0.dtype)
                dx = xc - x0_c
                fx = softplus(xc)
                P = p0_c + p1_c * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                return np.where(np.abs(dx) < EPS_RATIO, limit_c, ratio)

            # Theorem 2: pk_u = r2(clamp(-x0)), pk_l = min(r2(arg_l), r2(arg_u))
            r_l = safe_r2_c(al_c)
            r_u = safe_r2_c(au_c)
            pk_l = np.minimum(r_l, r_u)

            c_c = np.clip(-x0_c, al_c, au_c)
            pk_u = safe_r2_c(c_c)

            return np.column_stack([p0_c, p1_c, pk_l, pk_u])

        else:
            # Lagrange/MVT: r3(x) = softplus'''(c)/3! = sigmoid_d2(c)/6 for some c in interval
            # Bound sigmoid_d2/6 over [arg_l, arg_u] ∪ {x0}, including interior extrema at ±SIGMOID_HESSIAN_EXTREMA
            d3_l = sigmoid_d2(arg_l) / 6.0
            d3_u = sigmoid_d2(arg_u) / 6.0
            d3_x0 = sigmoid_d2(x0) / 6.0
            pk_l = np.minimum(np.minimum(d3_l, d3_u), d3_x0)
            pk_u = np.maximum(np.maximum(d3_l, d3_u), d3_x0)
            for cp_val in [-SIGMOID_HESSIAN_EXTREMA, SIGMOID_HESSIAN_EXTREMA]:
                is_inside = (arg_l <= cp_val) & (arg_u >= cp_val)
                d3_cp = sigmoid_d2(np.full_like(x0, cp_val)) / 6.0
                pk_l = np.where(is_inside, np.minimum(pk_l, d3_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, d3_cp), pk_u)

            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Exp ---
    def enclosure_exp(x0, arg_l, arg_u):
        """Lagrange/MVT for all degrees: r_k = exp(ξ)/k! for ξ in [arg_l, arg_u].
        exp is its own derivative and monotone, so pk_l/pk_u = min/max(exp) over interval / k!.
        Float32 upcasted to float64; pk_u = inf when arg_u > 709 (overflow region)."""
        # For exp, r_k(x) = exp(c)/(k+1)! for some c between x and x0
        # Upcast float32 to float64 to avoid cancellation errors from large exp() values
        is_f32 = (x0.dtype == np.float32)
        x0_c = x0.astype(np.float64) if is_f32 else x0
        al_c = arg_l.astype(np.float64) if is_f32 else arg_l
        au_c = arg_u.astype(np.float64) if is_f32 else arg_u

        max_exp_arg = 700.0  # Safe upper bound for float64
        overflow_threshold = 709.0  # Where exp actually overflows

        # Check if interval includes overflow region
        causes_overflow = au_c > overflow_threshold

        x0_safe = np.clip(x0_c, -max_exp_arg, max_exp_arg)
        p0 = np.exp(x0_safe)
        p1 = np.exp(x0_safe) if degree >= 2 else np.zeros_like(x0_c)
        p2 = np.exp(x0_safe) * 0.5 if degree >= 3 else np.zeros_like(x0_c)

        # For valid (non-overflow) cases, compute bounds normally
        arg_l_safe = np.clip(al_c, -max_exp_arg, max_exp_arg)
        arg_u_safe = np.clip(au_c, -max_exp_arg, max_exp_arg)
        exp_l = np.exp(arg_l_safe)
        exp_u = np.exp(arg_u_safe)

        if degree == 1:
            pk_l = np.minimum(np.minimum(exp_l, exp_u), p0)
            pk_u = np.maximum(np.maximum(exp_l, exp_u), p0)
        elif degree == 2:
            # exp'' = exp is monotonically increasing, so use sharp ratio bounds.
            limit_c = p0 * 0.5
            def safe_r2_exp(x):
                xs = np.clip(x, -max_exp_arg, max_exp_arg)
                dx = xs - x0_safe
                fx = np.exp(xs)
                P = p0 + p1 * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                return np.where(np.abs(dx) < EPS_RATIO, limit_c, ratio)
            r_l = safe_r2_exp(arg_l_safe)
            r_u = safe_r2_exp(arg_u_safe)
            pk_l = np.minimum(r_l, r_u)
            pk_u = np.maximum(r_l, r_u)
            # Guard against floating-point reconstruction error: (num/dx²)·dx² ≠ num
            # in IEEE 754. Bump bounds outward by a few ULPs of the ratio magnitude.
            pad = np.spacing(np.maximum(np.abs(pk_l), np.abs(pk_u))) * 8
            pk_l = pk_l - pad
            pk_u = pk_u + pad
        else:  # degree == 3
            pk_l = np.minimum(np.minimum(exp_l, exp_u), p0) / 6.0
            pk_u = np.maximum(np.maximum(exp_l, exp_u), p0) / 6.0

        # When overflow occurs, pk_u must be inf to bound inf
        pk_u = np.where(causes_overflow, np.inf, pk_u)

        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Swish ---
    def enclosure_swish(x0, arg_l, arg_u):
        """Lagrange/MVT for all degrees: r_k = swish^(k)(ξ)/k! for ξ in the interval.
        deg1: extrema of swish' at ±2.399. deg2: Theorem 2 pk_u; Lagrange pk_l via swish''/2, extrema at ±3.436.
        deg3: extrema of swish''' at ±1.032 and ±4.429. Float32 upcasted at deg2."""
        if degree == 1:
            # Lagrange/MVT: r1(x) = swish'(c) for some c in interval
            # swish_d1 extrema at ±SWISH_D1_EXTREMA (zeros of swish_d2)
            p0 = swish(x0)
            d1_l = swish_d1(arg_l)
            d1_u = swish_d1(arg_u)
            d1_x0 = swish_d1(x0)
            pk_l = np.minimum(np.minimum(d1_l, d1_u), d1_x0)
            pk_u = np.maximum(np.maximum(d1_l, d1_u), d1_x0)
            for cp_val in [-SWISH_D1_EXTREMA, SWISH_D1_EXTREMA]:
                is_inside = (arg_l <= cp_val) & (arg_u >= cp_val)
                d1_cp = swish_d1(np.full_like(x0, cp_val))
                pk_l = np.where(is_inside, np.minimum(pk_l, d1_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, d1_cp), pk_u)
            return np.column_stack([p0, pk_l, pk_u])

        elif degree == 2:
            # Per-index monotonicity: swish'' has extrema at -C, 0, +C
            # where C = SWISH_HESSIAN_EXTREMA ≈ 3.436 (zeros of swish''').
            # swish'' is monotone on each of (-∞,-C), (-C,0), (0,C), (C,+∞).
            # Where monotone: sharp ratio bounds at endpoints.
            # Where not: Lagrange fallback.
            # pk_u always includes r2(clamp(-x0)) for Theorem 2 sharpness.
            is_f32 = (x0.dtype == np.float32)
            x0_c = x0.astype(np.float64) if is_f32 else x0
            al_c = arg_l.astype(np.float64) if is_f32 else arg_l
            au_c = arg_u.astype(np.float64) if is_f32 else arg_u
            p0_c = swish(x0_c)
            p1_c = swish_d1(x0_c)
            limit_c = swish_d2(x0_c) * 0.5

            def safe_r2_c(x):
                xc = np.asarray(x, dtype=np.float64) if is_f32 else np.asarray(x, dtype=x0.dtype)
                dx = xc - x0_c
                fx = swish(xc)
                P = p0_c + p1_c * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                return np.where(np.abs(dx) < EPS_RATIO, limit_c, ratio)

            r_l = safe_r2_c(al_c)
            r_u = safe_r2_c(au_c)
            c_c = np.clip(-x0_c, al_c, au_c)
            r_c = safe_r2_c(c_c)

            # Sharp bounds (valid when swish'' monotone over [arg_l, arg_u])
            sharp_l = np.minimum(r_l, r_u)
            sharp_u = np.maximum(np.maximum(r_l, r_u), r_c)

            # Lagrange fallback (always valid)
            d2_l = swish_d2(al_c) * 0.5
            d2_u = swish_d2(au_c) * 0.5
            d2_x0 = swish_d2(x0_c) * 0.5
            lag_l = np.minimum(np.minimum(d2_l, d2_u), d2_x0)
            lag_u = np.maximum(np.maximum(d2_l, d2_u), d2_x0)
            C = SWISH_HESSIAN_EXTREMA
            for cp_val in [-C, 0.0, C]:
                is_inside = (al_c <= cp_val) & (au_c >= cp_val)
                d2_cp = swish_d2(np.full_like(x0_c, cp_val)) * 0.5
                lag_l = np.where(is_inside, np.minimum(lag_l, d2_cp), lag_l)
                lag_u = np.where(is_inside, np.maximum(lag_u, d2_cp), lag_u)

            # Monotonicity check: swish'' monotone iff interval within one region
            is_monotone = ((au_c <= -C) |
                           ((al_c >= -C) & (au_c <= 0.0)) |
                           ((al_c >= 0.0) & (au_c <= C)) |
                           (al_c >= C))
            pk_l = np.where(is_monotone, sharp_l, lag_l)
            # pk_u: always max(r_l, r_u, r_c) for Theorem 2 sharpness
            pk_u = np.maximum(np.maximum(r_l, r_u), r_c)

            return np.column_stack([p0_c, p1_c, pk_l, pk_u])

        else:
            # Lagrange/MVT: r3(x) = swish'''(c)/6 for some c in interval
            # swish_d3 extrema at ±SWISH_D3_EXTREMA_A, ±SWISH_D3_EXTREMA_B (zeros of swish_d4)
            p0 = swish(x0)
            p1 = swish_d1(x0)
            p2 = swish_d2(x0) * 0.5
            d3_l = swish_d3(arg_l) / 6.0
            d3_u = swish_d3(arg_u) / 6.0
            d3_x0 = swish_d3(x0) / 6.0
            pk_l = np.minimum(np.minimum(d3_l, d3_u), d3_x0)
            pk_u = np.maximum(np.maximum(d3_l, d3_u), d3_x0)
            for cp_val in [-SWISH_D3_EXTREMA_B, -SWISH_D3_EXTREMA_A,
                           SWISH_D3_EXTREMA_A, SWISH_D3_EXTREMA_B]:
                is_inside = (arg_l <= cp_val) & (arg_u >= cp_val)
                d3_cp = swish_d3(np.full_like(x0, cp_val)) / 6.0
                pk_l = np.where(is_inside, np.minimum(pk_l, d3_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, d3_cp), pk_u)
            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Abs ---
    def enclosure_abs(x0_in, arg_l_in, arg_u_in):
        """Direct ratio sampling at analytically-derived critical points; Lagrange inapplicable (kink at x=0).
        deg1: endpoints + kink + reflection (-x0). deg2: adds ±EPS near kink when straddled.
        deg3: adds -x0/2 (analytical extremum of r3 for x<0). Float32 upcasted."""
        is_f32 = (x0_in.dtype == np.float32)
        x0 = x0_in.astype(np.float64) if is_f32 else x0_in
        arg_l = arg_l_in.astype(np.float64) if is_f32 else arg_l_in
        arg_u = arg_u_in.astype(np.float64) if is_f32 else arg_u_in
        p0 = np.abs(x0)
        p1 = np.where(x0 > 0, 1.0, np.where(x0 < 0, -1.0, 0.0)) if degree >= 2 else np.zeros_like(x0)
        p2 = np.zeros_like(x0)
        abs_func = np.abs
        abs_d1 = lambda x: np.where(x > 0, 1.0, np.where(x < 0, -1.0, 0.0))
        abs_d2 = lambda x: 0.0
        abs_d3 = lambda x: 0.0
        r_l = ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, arg_l, x0, p0, p1, p2)
        r_u = ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, arg_u, x0, p0, p1, p2)
        r_k = ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, np.clip(0.0, arg_l, arg_u), x0, p0, p1, p2)
        r_0 = abs_d1(x0) if degree == 1 else 0.0
        r_refl = ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, np.clip(-x0, arg_l, arg_u), x0, p0, p1, p2)
        # For degree >= 2: abs ratio diverges near kink from both sides; sample ±EPS when kink in interval
        is_kink = (arg_l < 0.0) & (arg_u > 0.0)
        r_near_pos = np.where(is_kink, ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, np.clip(EPS_RATIO, arg_l, arg_u), x0, p0, p1, p2), r_0)
        r_near_neg = np.where(is_kink, ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, np.clip(-EPS_RATIO, arg_l, arg_u), x0, p0, p1, p2), r_0)
        
        cp3 = np.clip(-0.5 * x0, arg_l, arg_u)
        r_cp3 = ratio_logic(abs_func, abs_d1, abs_d2, abs_d3, cp3, x0, p0, p1, p2)
        r_cp3 = np.where(degree == 3, r_cp3, r_0)
        
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), np.minimum(r_0, r_refl)), np.minimum(r_near_pos, r_near_neg)), r_cp3)
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), np.maximum(r_0, r_refl)), np.maximum(r_near_pos, r_near_neg)), r_cp3)
        
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Log ---
    def enclosure_log(x0_in, arg_l_in, arg_u_in):
        """Direct ratio sampling at endpoints; log derivatives (1/x, -1/x², 2/x³) are monotone so endpoints suffice.
        Small additive pad applied to pk_l/pk_u to cover floating-point rounding. Float32 upcasted."""
        is_f32 = (x0_in.dtype == np.float32)
        x0 = x0_in.astype(np.float64) if is_f32 else x0_in
        arg_l = arg_l_in.astype(np.float64) if is_f32 else arg_l_in
        arg_u = arg_u_in.astype(np.float64) if is_f32 else arg_u_in

        safe_x0 = np.maximum(x0, 1e-9)
        p0 = np.log(safe_x0)
        p1 = 1.0 / safe_x0 if degree >= 2 else np.zeros_like(x0)
        p2 = -0.5 / (safe_x0 * safe_x0) if degree >= 3 else np.zeros_like(x0)
        log_f = np.log
        log_d1 = lambda x: 1.0/x
        log_d2 = lambda x: -1.0/(x*x)
        log_d3 = lambda x: 2.0/(x*x*x)
        r_l = ratio_logic(log_f, log_d1, log_d2, log_d3, np.maximum(arg_l, 1e-10), safe_x0, p0, p1, p2)
        r_u = ratio_logic(log_f, log_d1, log_d2, log_d3, np.maximum(arg_u, 1e-10), safe_x0, p0, p1, p2)
        r_0 = (1.0/safe_x0 if degree == 1 else (-0.5/(safe_x0*safe_x0) if degree == 2 else (1.0/3.0)/(safe_x0**3)))
        pk_l = np.minimum(np.minimum(r_l, r_u), r_0)
        pk_u = np.maximum(np.maximum(r_l, r_u), r_0)
        
        pad = 1e-10 * (np.abs(p1) + np.abs(p2)) + 1e-13
        pk_l = pk_l - pad
        pk_u = pk_u + pad
        
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- ReLU ---
    def enclosure_relu(x0_in, arg_l_in, arg_u_in):
        """Direct ratio sampling at analytically-derived critical points; kink at x=0 non-differentiable.
        deg1: endpoints + kink + reflection (-x0). deg2: adds ±EPS near kink when straddled.
        deg3: adds -x0/2 (analytical extremum of r3 for x<0 via calculus). Float32 upcasted."""
        is_f32 = (x0_in.dtype == np.float32)
        x0 = x0_in.astype(np.float64) if is_f32 else x0_in
        arg_l = arg_l_in.astype(np.float64) if is_f32 else arg_l_in
        arg_u = arg_u_in.astype(np.float64) if is_f32 else arg_u_in
        p0 = np.maximum(0.0, x0)
        p1 = np.where(x0 > 0, 1.0, 0.0) if degree >= 2 else np.zeros_like(x0)
        p2 = np.zeros_like(x0)
        f = lambda x: np.maximum(0.0, x)
        d1 = lambda x: np.where(x > 0, 1.0, 0.0)
        d2 = lambda x: 0.0
        d3 = lambda x: 0.0
        r_l = ratio_logic(f, d1, d2, d3, arg_l, x0, p0, p1, p2)
        r_u = ratio_logic(f, d1, d2, d3, arg_u, x0, p0, p1, p2)
        r_k = ratio_logic(f, d1, d2, d3, np.clip(0.0, arg_l, arg_u), x0, p0, p1, p2)
        r_0 = d1(x0) if degree == 1 else 0.0
        # For degree 2+, sample near x0 if straddling to catch high ratio near kink
        is_kink = (arg_l < 0.0) & (arg_u > 0.0)
        r_near = np.where(is_kink, ratio_logic(f, d1, d2, d3, np.clip(0.0, arg_l, arg_u) + np.where(x0>0, -EPS_RATIO, EPS_RATIO), x0, p0, p1, p2), r_0)
        r_refl = ratio_logic(f, d1, d2, d3, np.clip(-x0, arg_l, arg_u), x0, p0, p1, p2)
        
        cp3 = np.clip(-0.5 * x0, arg_l, arg_u)
        r_cp3 = ratio_logic(f, d1, d2, d3, cp3, x0, p0, p1, p2)
        r_cp3 = np.where(degree == 3, r_cp3, r_0)
        
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- LeakyReLU ---
    def enclosure_leaky_relu(x0_in, arg_l_in, arg_u_in):
        """Identical structure to enclosure_relu with left-side slope LEAKY_ALPHA (0.01) instead of 0.
        deg3 critical point at -x0/2 derived from the same kink-reflection calculus as relu.
        Float32 upcasted."""
        is_f32 = (x0_in.dtype == np.float32)
        x0 = x0_in.astype(np.float64) if is_f32 else x0_in
        arg_l = arg_l_in.astype(np.float64) if is_f32 else arg_l_in
        arg_u = arg_u_in.astype(np.float64) if is_f32 else arg_u_in

        p0 = np.where(x0 > 0, x0, LEAKY_ALPHA * x0)
        p1 = np.where(x0 > 0, 1.0, LEAKY_ALPHA) if degree >= 2 else np.zeros_like(x0)
        p2 = np.zeros_like(x0)
        f = lambda x: np.where(x > 0, x, LEAKY_ALPHA * x)
        d1 = lambda x: np.where(x > 0, 1.0, LEAKY_ALPHA)
        d2 = lambda x: 0.0
        d3 = lambda x: 0.0
        r_l = ratio_logic(f, d1, d2, d3, arg_l, x0, p0, p1, p2)
        r_u = ratio_logic(f, d1, d2, d3, arg_u, x0, p0, p1, p2)
        r_k = ratio_logic(f, d1, d2, d3, np.clip(0.0, arg_l, arg_u), x0, p0, p1, p2)
        r_0 = d1(x0) if degree == 1 else 0.0
        is_kink = (arg_l < 0.0) & (arg_u > 0.0)
        r_near = np.where(is_kink, ratio_logic(f, d1, d2, d3, np.clip(0.0, arg_l, arg_u) + np.where(x0>0, -EPS_RATIO, EPS_RATIO), x0, p0, p1, p2), r_0)
        r_refl = ratio_logic(f, d1, d2, d3, np.clip(-x0, arg_l, arg_u), x0, p0, p1, p2)
        
        cp3 = np.clip(-0.5 * x0, arg_l, arg_u)
        r_cp3 = ratio_logic(f, d1, d2, d3, cp3, x0, p0, p1, p2)
        r_cp3 = np.where(degree == 3, r_cp3, r_0)
        
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), r_near), r_refl), r_cp3)
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- GELU ---
    def enclosure_gelu(x0, arg_l, arg_u):
        """deg1: mixed — direct ratio sampling at endpoints/clamp(-x0) plus Lagrange on gelu_d1, critical points at ±√2.
        deg2: Theorem 2 pk_u; Lagrange pk_l via gelu_d2/2, critical points at 0 and ±2 (only minima of gelu_d2).
        deg3: Lagrange/MVT — r3 = gelu_d3(ξ)/6, critical points at 0, ±2, ±0.792, ±2.524."""
        p0 = gelu(x0)
        p1 = gelu_d1(x0)
        p2 = gelu_d2(x0) * 0.5
        
        if degree == 1:
            def safe_ratio_d1(x):
                dx = x - x0
                fx = gelu(x)
                ratio = (fx - p0) / dx
                return np.where(np.abs(dx) < EPS_RATIO, p1, ratio)
            
            r_l = safe_ratio_d1(arg_l)
            r_u = safe_ratio_d1(arg_u)
            pk_l = np.minimum(r_l, r_u)
            pk_u = np.maximum(r_l, r_u)
            
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_ratio_d1(c)
            pk_l = np.minimum(pk_l, r_c)
            pk_u = np.maximum(pk_u, r_c)
            
            d1_l = gelu_d1(arg_l)
            d1_u = gelu_d1(arg_u)
            d1_c = gelu_d1(c)
            pk_l = np.minimum(pk_l, np.minimum(np.minimum(d1_l, d1_u), d1_c))
            pk_u = np.maximum(pk_u, np.maximum(np.maximum(d1_l, d1_u), d1_c))
            
            SQRT2 = np.sqrt(2.0)
            for cp in [-SQRT2, 0.0, SQRT2]:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                d1_cp = gelu_d1(cp)
                pk_l = np.where(is_inside, np.minimum(pk_l, d1_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, d1_cp), pk_u)
            
            return np.column_stack([p0, pk_l, pk_u])
        
        elif degree == 2:
            # Per-index monotonicity: gelu'' has extrema at -2, 0, +2
            # (zeros of gelu''' = xφ(x)(x²-4)).
            # gelu'' is monotone on each of (-∞,-2), (-2,0), (0,2), (2,+∞).
            # Where monotone: sharp ratio bounds at endpoints.
            # Where not: Lagrange fallback.
            # pk_u always includes r2(clamp(-x0)) for Theorem 2 sharpness.
            def safe_r2(x):
                dx = x - x0
                fx = gelu(x)
                P = p0 + p1 * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                limit_val = gelu_d2(x0) * 0.5
                return np.where(np.abs(dx) < EPS_RATIO, limit_val, ratio)

            r_l = safe_r2(arg_l)
            r_u = safe_r2(arg_u)
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_r2(c)

            # Sharp bounds (valid when gelu'' monotone over [arg_l, arg_u])
            sharp_l = np.minimum(r_l, r_u)
            sharp_u = np.maximum(np.maximum(r_l, r_u), r_c)

            # Lagrange fallback (always valid)
            d2_l = gelu_d2(arg_l) * 0.5
            d2_u = gelu_d2(arg_u) * 0.5
            d2_x0 = gelu_d2(x0) * 0.5
            lag_l = np.minimum(np.minimum(d2_l, d2_u), d2_x0)
            lag_u = np.maximum(np.maximum(d2_l, d2_u), d2_x0)
            GHE = GELU_HESSIAN_EXTREMA  # = 2.0
            for cp in [-GHE, 0.0, GHE]:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                val = gelu_d2(np.full_like(x0, cp)) * 0.5
                lag_l = np.where(is_inside, np.minimum(lag_l, val), lag_l)
                lag_u = np.where(is_inside, np.maximum(lag_u, val), lag_u)

            # gelu'' monotone iff interval within one monotone region
            is_monotone = ((arg_u <= -GHE) |
                           ((arg_l >= -GHE) & (arg_u <= 0.0)) |
                           ((arg_l >= 0.0) & (arg_u <= GHE)) |
                           (arg_l >= GHE))
            pk_l = np.where(is_monotone, sharp_l, lag_l)
            # pk_u: always max(r_l, r_u, r_c) for Theorem 2 sharpness
            pk_u = np.maximum(np.maximum(r_l, r_u), r_c)

            return np.column_stack([p0, p1, pk_l, pk_u])

        else:
            # pk_l and pk_u: Lagrange/MVT bounds via min/max of gelu_d3/6 over the interval.
            # By Taylor's remainder theorem, r3(x) = gelu_d3(xi)/6 for some xi in
            # [min(x0,x), max(x0,x)] ⊆ [arg_l, arg_u], so the range of gelu_d3/6 over
            # [arg_l, arg_u] provably encloses all r3(x) values.
            # gelu_d3(x) = x*phi(x)*(x^2-4); extrema at x=±sqrt((7±sqrt(33))/2)
            # ≈ ±0.7923 (global min/max ≈ ∓0.782) and ±2.5244 (local min/max ≈ ±0.109).
            _u1 = (7.0 - np.sqrt(33.0)) / 2.0
            _u2 = (7.0 + np.sqrt(33.0)) / 2.0
            _x1 = float(np.sqrt(_u1))   # ≈ 0.7923
            _x2 = float(np.sqrt(_u2))   # ≈ 2.5244
            _d3_crit = [0.0, 2.0, -2.0, _x1, -_x1, _x2, -_x2]

            pk_l = np.minimum(gelu_d3(arg_l), gelu_d3(arg_u)) * (1.0 / 6.0)
            pk_u = np.maximum(gelu_d3(arg_l), gelu_d3(arg_u)) * (1.0 / 6.0)
            for cp in _d3_crit:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                val = gelu_d3(np.full_like(x0, cp)) * (1.0 / 6.0)
                pk_l = np.where(is_inside, np.minimum(pk_l, val), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, val), pk_u)

            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Hard SiLU ---
    def enclosure_hard_silu(x0_in, arg_l_in, arg_u_in):
        """Piecewise: 0 for x<-3, x(x+3)/6 for |x|≤3, x for x>3. Direct ratio sampling at kink boundaries (±3±ε).
        Critical points solved analytically per region via quadratic formula (d/dx r_k = 0).
        deg1 also bounds via hard_silu_d1 at endpoints. Float32 upcasted."""
        is_f32 = (x0_in.dtype == np.float32)
        x0 = x0_in.astype(np.float64) if is_f32 else x0_in
        arg_l = arg_l_in.astype(np.float64) if is_f32 else arg_l_in
        arg_u = arg_u_in.astype(np.float64) if is_f32 else arg_u_in

        p0 = hard_silu(x0)
        p1 = hard_silu_d1(x0)
        p2 = hard_silu_d2(x0) * 0.5
        
        if degree == 1:
            def safe_ratio_d1(x):
                dx = x - x0
                fx = hard_silu(x)
                ratio = (fx - p0) / dx
                return np.where(np.abs(dx) < EPS_RATIO, p1, ratio)
            
            r_l = safe_ratio_d1(arg_l)
            r_u = safe_ratio_d1(arg_u)
            pk_l = np.minimum(r_l, r_u)
            pk_u = np.maximum(r_l, r_u)
            
            for cp in [-3.0, 3.0]:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                r_cp = safe_ratio_d1(cp)
                pk_l = np.where(is_inside, np.minimum(pk_l, r_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, r_cp), pk_u)
            
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_ratio_d1(c)
            pk_l = np.minimum(pk_l, r_c)
            pk_u = np.maximum(pk_u, r_c)
            
            d1_l = hard_silu_d1(arg_l)
            d1_u = hard_silu_d1(arg_u)
            d1_c = hard_silu_d1(c)
            pk_l = np.minimum(pk_l, np.minimum(np.minimum(d1_l, d1_u), d1_c))
            pk_u = np.maximum(pk_u, np.maximum(np.maximum(d1_l, d1_u), d1_c))
            
            for cp in [-5.0, -3.0 - 1e-6, -3.0 + 1e-6, -1.0, 0.0, 1.0, 3.0 - 1e-6, 3.0 + 1e-6, 5.0]:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                r_cp = safe_ratio_d1(cp)
                pk_l = np.where(is_inside, np.minimum(pk_l, r_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, r_cp), pk_u)
            
            det1_d1 = x0*x0 + 3.0*x0 - 6.0*p0
            has_roots1_d1 = det1_d1 >= 0
            sqrt_det1_d1 = np.sqrt(np.where(has_roots1_d1, det1_d1, 0.0))
            cp1_a_d1 = x0 + sqrt_det1_d1
            cp1_b_d1 = x0 - sqrt_det1_d1
            for cp in [cp1_a_d1, cp1_b_d1]:
                is_inside_cp = (arg_l <= cp) & (arg_u >= cp) & (cp >= -3.0) & (cp <= 3.0) & has_roots1_d1
                r_cp = safe_ratio_d1(cp)
                pk_l = np.where(is_inside_cp, np.minimum(pk_l, r_cp), pk_l)
                pk_u = np.where(is_inside_cp, np.maximum(pk_u, r_cp), pk_u)
            
            return np.column_stack([p0, pk_l, pk_u])
        
        elif degree == 2:
            # hard_silu is piecewise: f(x) = 0 for x<-3, x(x+3)/6 for |x|≤3, x for x>3.
            # Not C² at ±3, so Lagrange MVT doesn't apply across kinks.
            # pk_u = max(r2(arg_l), r2(arg_u), r2(clamp(-x0))) — Theorem 2 sharpness.
            # pk_l = min over endpoints + analytical critical points in each region.
            # In the quadratic region (-3,3): r2 = 1/6 (exact constant).
            # In x<-3 region (f=0): r2(x) = (-p0-p1*dx)/dx², critical at dx=-2p0/p1.
            # In x>3 region (f=x): r2(x) = ((1-p1)*dx+(x0-p0))/dx², critical at dx=2(x0-p0)/(p1-1).
            def safe_ratio_d2(x):
                dx = x - x0
                fx = hard_silu(x)
                P = p0 + p1 * dx
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = (fx - P) / (dx * dx)
                limit_val = hard_silu_d2(x0) * 0.5
                return np.where(np.abs(dx) < EPS_RATIO, limit_val, ratio)

            r_l = safe_ratio_d2(arg_l)
            r_u = safe_ratio_d2(arg_u)
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_ratio_d2(c)

            # pk_u: Theorem 2 sharpness
            pk_u = np.maximum(np.maximum(r_l, r_u), r_c)
            # pk_l: min over endpoints
            pk_l = np.minimum(r_l, r_u)

            # Sample just inside the quadratic-region boundaries.
            # r2 can be very negative near ±3 when x0 is on the linear side
            # of the kink (e.g. x0 < -3, test point just above -3).
            # These evaluations capture the steep r2 regardless of x0 position.
            K = HARD_SILU_KINK  # 3.0
            quad_eps = 1e-4  # small offset into the quadratic region
            for boundary_pt in [np.maximum(arg_l, -K + quad_eps),
                                np.minimum(arg_u,  K - quad_eps)]:
                is_inside = (arg_l <= boundary_pt) & (arg_u >= boundary_pt)
                r_bp = safe_ratio_d2(boundary_pt)
                pk_l = np.where(is_inside, np.minimum(pk_l, r_bp), pk_l)

            # Analytical critical point in x<-3 region: x_cp = x0 - 2*p0/p1
            safe_p1 = np.where(np.abs(p1) > 1e-12, p1, 1e-12)
            cp_left = x0 - 2.0 * p0 / safe_p1
            in_left = (arg_l <= cp_left) & (cp_left <= arg_u) & (cp_left < -3.0) & (np.abs(p1) > 1e-12)
            r_cp_left = safe_ratio_d2(np.clip(cp_left, arg_l, arg_u))
            pk_l = np.where(in_left, np.minimum(pk_l, r_cp_left), pk_l)

            # Analytical critical point in x>3 region: x_cp = x0 + 2*(x0-p0)/(p1-1)
            denom_right = np.where(np.abs(p1 - 1.0) > 1e-12, p1 - 1.0, -1e-12)
            cp_right = x0 + 2.0 * (x0 - p0) / denom_right
            in_right = (arg_l <= cp_right) & (cp_right <= arg_u) & (cp_right > 3.0) & (np.abs(p1 - 1.0) > 1e-12)
            r_cp_right = safe_ratio_d2(np.clip(cp_right, arg_l, arg_u))
            pk_l = np.where(in_right, np.minimum(pk_l, r_cp_right), pk_l)

            # Analytical critical point in quadratic region (-3, 3):
            # d/dx r2 = 0 gives x = (0.5*x0 + p1*x0 - 2*p0) / (p1 - 0.5 - x0/3)
            cp3_num = 0.5 * x0 + p1 * x0 - 2.0 * p0
            cp3_den = p1 - 0.5 - x0 / 3.0
            safe_cp3_den = np.where(np.abs(cp3_den) > 1e-12, cp3_den, 1.0)
            cp_mid = np.where(np.abs(cp3_den) > 1e-12, cp3_num / safe_cp3_den, 0.0)
            in_mid = (arg_l <= cp_mid) & (cp_mid <= arg_u) & (cp_mid >= -3.0) & (cp_mid <= 3.0) & (np.abs(cp3_den) > 1e-12)
            r_cp_mid = safe_ratio_d2(np.clip(cp_mid, arg_l, arg_u))
            pk_l = np.where(in_mid, np.minimum(pk_l, r_cp_mid), pk_l)

            return np.column_stack([p0, p1, pk_l, pk_u])
        
        else:
            def safe_ratio_d3(x):
                dx = x - x0
                fx = hard_silu(x)
                P = p0 + p1 * dx + p2 * (dx * dx)
                ratio = (fx - P) / (dx * dx * dx)
                limit_val = 0.0
                return np.where(np.abs(dx) < EPS_RATIO, limit_val, ratio)
            
            r_l = safe_ratio_d3(arg_l)
            r_u = safe_ratio_d3(arg_u)
            pk_l = np.minimum(r_l, r_u)
            pk_u = np.maximum(r_l, r_u)
            
            for cp in [-3.0 - 1e-6, -3.0 + 1e-6, 3.0 - 1e-6, 3.0 + 1e-6]:
                is_inside = (arg_l <= cp) & (arg_u >= cp)
                r_cp = safe_ratio_d3(cp)
                pk_l = np.where(is_inside, np.minimum(pk_l, r_cp), pk_l)
                pk_u = np.where(is_inside, np.maximum(pk_u, r_cp), pk_u)
            
            # Roots for x < -3: a=p2, b=2*p1, c=3*p0
            det1 = 4.0 * p1*p1 - 12.0 * p2 * p0
            has_roots1 = det1 >= 0
            sqrt_det1 = np.sqrt(np.where(has_roots1, det1, 0.0))
            safe_p2 = np.where(np.abs(p2) > 1e-12, p2, 1.0)
            dx1_a = np.where(np.abs(p2) > 1e-12, (-2.0*p1 + sqrt_det1) / (2.0*safe_p2), -1.5*p0/np.where(np.abs(p1)>1e-12, p1, 1e-12))
            dx1_b = np.where(np.abs(p2) > 1e-12, (-2.0*p1 - sqrt_det1) / (2.0*safe_p2), dx1_a)
            for dx in [dx1_a, dx1_b]:
                cp = x0 + dx
                valid_cp = (arg_l <= cp) & (arg_u >= cp) & (cp < -3.0) & has_roots1
                pk_l = np.where(valid_cp, np.minimum(pk_l, safe_ratio_d3(cp)), pk_l)
                pk_u = np.where(valid_cp, np.maximum(pk_u, safe_ratio_d3(cp)), pk_u)
            
            # Roots for x > 3: a=p2, b=2*(p1-1), c=3*(p0-x0)
            det2 = 4.0 * (p1-1.0)**2 - 12.0 * p2 * (p0 - x0)
            has_roots2 = det2 >= 0
            sqrt_det2 = np.sqrt(np.where(has_roots2, det2, 0.0))
            b2 = 2.0*(p1-1.0)
            safe_b2 = np.where(np.abs(b2) > 1e-12, b2, 1e-12)
            dx2_a = np.where(np.abs(p2) > 1e-12, (-b2 + sqrt_det2) / (2.0*safe_p2), -3.0*(p0-x0)/safe_b2)
            dx2_b = np.where(np.abs(p2) > 1e-12, (-b2 - sqrt_det2) / (2.0*safe_p2), dx2_a)
            for dx in [dx2_a, dx2_b]:
                cp = x0 + dx
                valid_cp = (arg_l <= cp) & (arg_u >= cp) & (cp > 3.0) & has_roots2
                pk_l = np.where(valid_cp, np.minimum(pk_l, safe_ratio_d3(cp)), pk_l)
                pk_u = np.where(valid_cp, np.maximum(pk_u, safe_ratio_d3(cp)), pk_u)
            
            A_3 = 1.0/6.0 - p2
            B_3 = 0.5 - p1 + 2.0*p2*x0
            C_3 = -p0 + p1*x0 - p2*x0**2
            aq = -A_3
            bq = -(2.0*A_3*x0 + 2.0*B_3)
            cq = -(B_3*x0 + 3.0*C_3)
            det3 = bq**2 - 4.0*aq*cq
            has_roots3 = det3 >= 0
            sqrt_det3 = np.sqrt(np.where(has_roots3, det3, 0.0))
            safe_aq = np.where(np.abs(aq) > 1e-12, aq, 1.0)
            cp3_a = np.where(np.abs(aq) > 1e-12, (-bq + sqrt_det3) / (2.0*safe_aq), -cq / np.where(np.abs(bq) > 1e-12, bq, 1e-12))
            cp3_b = np.where(np.abs(aq) > 1e-12, (-bq - sqrt_det3) / (2.0*safe_aq), cp3_a)
            for cp in [cp3_a, cp3_b]:
                valid_cp = (arg_l <= cp) & (arg_u >= cp) & (cp >= -3.0) & (cp <= 3.0) & has_roots3
                pk_l = np.where(valid_cp, np.minimum(pk_l, safe_ratio_d3(cp)), pk_l)
                pk_u = np.where(valid_cp, np.maximum(pk_u, safe_ratio_d3(cp)), pk_u)

            
            c = np.clip(-x0, arg_l, arg_u)
            r_c = safe_ratio_d3(c)
            pk_l = np.minimum(pk_l, r_c)
            pk_u = np.maximum(pk_u, r_c)
            
            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    return {
        "sigmoid": enclosure_sigmoid,
        "softplus": enclosure_softplus,
        "exp": enclosure_exp,
        "swish": enclosure_swish,
        "abs": enclosure_abs,
        "log": enclosure_log,
        "relu": enclosure_relu,
        "leaky_relu": enclosure_leaky_relu,
        "gelu": enclosure_gelu,
        "hard_silu": enclosure_hard_silu,
    }
