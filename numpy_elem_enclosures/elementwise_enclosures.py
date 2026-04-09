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
    SWISH_HESSIAN_EXTREMA = 3.435841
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
        p0 = sigmoid(x0)
        p1 = sigmoid_d1(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = sigmoid_d2(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)

        r_l = ratio_logic(sigmoid, sigmoid_d1, sigmoid_d2, sigmoid_d3, arg_l, x0, p0, p1, p2)
        r_u = ratio_logic(sigmoid, sigmoid_d1, sigmoid_d2, sigmoid_d3, arg_u, x0, p0, p1, p2)
        r_0 = sigmoid_d1(x0) if degree == 1 else (sigmoid_d2(x0) * 0.5 if degree == 2 else sigmoid_d3(x0) * (1.0/6.0))

        hp_l = 0.0; hp_u = 0.0
        if degree == 1:
            h_l = sigmoid_d1(arg_l); h_u = sigmoid_d1(arg_u)
            hp_l = np.minimum(h_l, h_u); hp_u = np.maximum(h_l, h_u)
            mask = (0.0 > arg_l) & (0.0 < arg_u)
            hp_l = np.where(mask, np.minimum(hp_l, sigmoid_d1(0.0)), hp_l)
            hp_u = np.where(mask, np.maximum(hp_u, sigmoid_d1(0.0)), hp_u)
        elif degree == 2:
            h_l = sigmoid_d2(arg_l) * 0.5; h_u = sigmoid_d2(arg_u) * 0.5
            hp_l = np.minimum(h_l, h_u); hp_u = np.maximum(h_l, h_u)
            c2 = -SIGMOID_HESSIAN_EXTREMA; mask2 = (c2 > arg_l) & (c2 < arg_u)
            hp_l = np.where(mask2, np.minimum(hp_l, sigmoid_d2(c2) * 0.5), hp_l)
            hp_u = np.where(mask2, np.maximum(hp_u, sigmoid_d2(c2) * 0.5), hp_u)
            c3 = SIGMOID_HESSIAN_EXTREMA; mask3 = (c3 > arg_l) & (c3 < arg_u)
            hp_l = np.where(mask3, np.minimum(hp_l, sigmoid_d2(c3) * 0.5), hp_l)
            hp_u = np.where(mask3, np.maximum(hp_u, sigmoid_d2(c3) * 0.5), hp_u)
        elif degree == 3:
            h_l = sigmoid_d3(arg_l) * (1.0/6.0); h_u = sigmoid_d3(arg_u) * (1.0/6.0)
            hp_l = np.minimum(h_l, h_u); hp_u = np.maximum(h_l, h_u)
            for cp in [0.0, -2.5, 2.5]:
                mask = (cp > arg_l) & (cp < arg_u)
                hp_l = np.where(mask, np.minimum(hp_l, sigmoid_d3(cp) * (1.0/6.0)), hp_l)
                hp_u = np.where(mask, np.maximum(hp_u, sigmoid_d3(cp) * (1.0/6.0)), hp_u)

        d1_val = sigmoid_d1(x0)
        x_osu = np.clip((x0 * (1.0 + d1_val) - 2.0 * p0) / np.where(np.abs(d1_val - 1.0) < EPS_OS, EPS_OS, d1_val - 1.0), arg_l, arg_u)
        x_osl = np.clip((x0 * d1_val - 2.0 * p0) / np.where(np.abs(d1_val) < EPS_OS, EPS_OS, d1_val), arg_l, arg_u)
        r_osu = ratio_logic(sigmoid, sigmoid_d1, sigmoid_d2, sigmoid_d3, x_osu, x0, p0, p1, p2)
        r_osl = ratio_logic(sigmoid, sigmoid_d1, sigmoid_d2, sigmoid_d3, x_osl, x0, p0, p1, p2)

        pk_l = np.minimum(np.minimum(np.minimum(r_l, r_u), r_0), np.minimum(hp_l, np.minimum(r_osu, r_osl)))
        pk_u = np.maximum(np.maximum(np.maximum(r_l, r_u), r_0), np.maximum(hp_u, np.maximum(r_osu, r_osl)))

        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Softplus ---
    def enclosure_softplus(x0, arg_l, arg_u):
        p0 = softplus(x0)
        p1 = sigmoid(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = sigmoid_d1(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)
        if degree == 2:
            c = np.clip(-x0, arg_l, arg_u)
            r_l = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, arg_u, x0, p0, p1, p2)
            pk_l = np.minimum(r_l, r_u); pk_u = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, c, x0, p0, p1, p2)
            return np.column_stack([p0, p1, pk_l, pk_u])
        else:
            r_l = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, arg_u, x0, p0, p1, p2)
            r_c = ratio_logic(softplus, sigmoid, sigmoid_d1, sigmoid_d2, np.clip(-x0, arg_l, arg_u), x0, p0, p1, p2)
            r_0 = sigmoid(x0) if degree == 1 else sigmoid_d2(x0) * (1.0/6.0)
            hp_l = np.minimum(r_l, r_u); hp_u = np.maximum(r_l, r_u)
            if degree == 3:
                for cp in [-SIGMOID_HESSIAN_EXTREMA, SIGMOID_HESSIAN_EXTREMA]:
                    mask = (cp > arg_l) & (cp < arg_u)
                    hp_l = np.where(mask, np.minimum(hp_l, sigmoid_d2(cp) * (1.0/6.0)), hp_l)
                    hp_u = np.where(mask, np.maximum(hp_u, sigmoid_d2(cp) * (1.0/6.0)), hp_u)
            pk_l = np.minimum(np.minimum(r_l, r_u), np.minimum(r_0, r_c))
            pk_u = np.maximum(np.maximum(r_l, r_u), np.maximum(r_0, r_c))
            if degree == 1: return np.column_stack([p0, pk_l, pk_u])
            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Exp ---
    def enclosure_exp(x0, arg_l, arg_u):
        p0 = np.exp(x0)
        p1 = np.exp(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = np.exp(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)
        r_l = ratio_logic(np.exp, np.exp, np.exp, np.exp, arg_l, x0, p0, p1, p2)
        r_u = ratio_logic(np.exp, np.exp, np.exp, np.exp, arg_u, x0, p0, p1, p2)
        r_0 = np.exp(x0) * (1.0 if degree == 1 else (0.5 if degree == 2 else 1/6.0))
        pk_l = np.minimum(np.minimum(r_l, r_u), r_0)
        pk_u = np.maximum(np.maximum(r_l, r_u), r_0)
        # For degree 3, add safety margin for numerical precision (float32 needs larger margin)
        if degree == 3:
            eps_factor = np.where(pk_u > 0, 3e-3, 1e-10)
            pk_u = pk_u + pk_u * eps_factor
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Swish ---
    def enclosure_swish(x0, arg_l, arg_u):
        p0 = swish(x0)
        p1 = swish_d1(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = swish_d2(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)
        if degree == 2:
            c = np.clip(-x0, arg_l, arg_u)
            r_l = ratio_logic(swish, swish_d1, swish_d2, swish_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(swish, swish_d1, swish_d2, swish_d3, arg_u, x0, p0, p1, p2)
            pk_l = np.minimum(r_l, r_u); pk_u = ratio_logic(swish, swish_d1, swish_d2, swish_d3, c, x0, p0, p1, p2)
            return np.column_stack([p0, p1, pk_l, pk_u])
        else:
            r_l = ratio_logic(swish, swish_d1, swish_d2, swish_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(swish, swish_d1, swish_d2, swish_d3, arg_u, x0, p0, p1, p2)
            r_refl = ratio_logic(swish, swish_d1, swish_d2, swish_d3, np.clip(-x0, arg_l, arg_u), x0, p0, p1, p2)
            r_0 = swish_d1(x0) if degree == 1 else swish_d3(x0) * (1.0/6.0)
            hp_l = np.minimum(r_l, r_u); hp_u = np.maximum(r_l, r_u)
            if degree == 3:
                mask = (0.0 > arg_l) & (0.0 < arg_u)
                hp_l = np.where(mask, np.minimum(hp_l, swish_d3(0.0) * (1.0/6.0)), hp_l)
                hp_u = np.where(mask, np.maximum(hp_u, swish_d3(0.0) * (1.0/6.0)), hp_u)
            d1_val = swish_d1(x0)
            x_osu = np.clip((x0 * (1.0 + d1_val) - 2.0 * p0) / np.where(np.abs(d1_val - 1.0) < EPS_OS, EPS_OS, d1_val - 1.0), arg_l, arg_u)
            x_osl = np.clip((x0 * d1_val - 2.0 * p0) / np.where(np.abs(d1_val) < EPS_OS, EPS_OS, d1_val), arg_l, arg_u)
            r_osu = ratio_logic(swish, swish_d1, swish_d2, swish_d3, x_osu, x0, p0, p1, p2)
            r_osl = ratio_logic(swish, swish_d1, swish_d2, swish_d3, x_osl, x0, p0, p1, p2)
            pk_l = np.minimum(np.minimum(np.minimum(r_l, r_u), np.minimum(r_0, r_refl)), np.minimum(hp_l, np.minimum(r_osu, r_osl)))
            pk_u = np.maximum(np.maximum(np.maximum(r_l, r_u), np.maximum(r_0, r_refl)), np.maximum(hp_u, np.maximum(r_osu, r_osl)))
            if degree == 1: return np.column_stack([p0, pk_l, pk_u])
            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Abs ---
    def enclosure_abs(x0, arg_l, arg_u):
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
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), np.minimum(r_0, r_refl)), np.minimum(r_near_pos, r_near_neg))
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), np.maximum(r_0, r_refl)), np.maximum(r_near_pos, r_near_neg))
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Log ---
    def enclosure_log(x0, arg_l, arg_u):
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
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- ReLU ---
    def enclosure_relu(x0, arg_l, arg_u):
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
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), r_near), r_refl)
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), r_near), r_refl)
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- LeakyReLU ---
    def enclosure_leaky_relu(x0, arg_l, arg_u):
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
        pk_l = np.minimum(np.minimum(np.minimum(np.minimum(r_l, r_u), r_k), r_near), r_refl)
        pk_u = np.maximum(np.maximum(np.maximum(np.maximum(r_l, r_u), r_k), r_near), r_refl)
        if degree == 1: return np.column_stack([p0, pk_l, pk_u])
        if degree == 2: return np.column_stack([p0, p1, pk_l, pk_u])
        return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- GELU ---
    def enclosure_gelu(x0, arg_l, arg_u):
        p0 = gelu(x0)
        p1 = gelu_d1(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = gelu_d2(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)
        if degree == 2:
            c = np.clip(-x0, arg_l, arg_u)
            r_l = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, arg_u, x0, p0, p1, p2)
            pk_l = np.minimum(r_l, r_u); pk_u = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, c, x0, p0, p1, p2)
            return np.column_stack([p0, p1, pk_l, pk_u])
        else:
            r_l = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, arg_u, x0, p0, p1, p2)
            r_0 = gelu_d1(x0) if degree == 1 else gelu_d3(x0) * (1.0/6.0)
            hp_l = np.minimum(r_l, r_u); hp_u = np.maximum(r_l, r_u)
            if degree == 3:
                mask = (0.0 > arg_l) & (0.0 < arg_u)
                hp_l = np.where(mask, np.minimum(hp_l, gelu_d3(0.0) * (1.0/6.0)), hp_l)
                hp_u = np.where(mask, np.maximum(hp_u, gelu_d3(0.0) * (1.0/6.0)), hp_u)
            d1_val = gelu_d1(x0)
            x_osu = np.clip((x0 * (1.0 + d1_val) - 2.0 * p0) / np.where(np.abs(d1_val - 1.0) < EPS_OS, EPS_OS, d1_val - 1.0), arg_l, arg_u)
            x_osl = np.clip((x0 * d1_val - 2.0 * p0) / np.where(np.abs(d1_val) < EPS_OS, EPS_OS, d1_val), arg_l, arg_u)
            r_osu = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, x_osu, x0, p0, p1, p2)
            r_osl = ratio_logic(gelu, gelu_d1, gelu_d2, gelu_d3, x_osl, x0, p0, p1, p2)
            pk_l = np.minimum(np.minimum(np.minimum(r_l, r_u), r_0), np.minimum(hp_l, np.minimum(r_osu, r_osl)))
            pk_u = np.maximum(np.maximum(np.maximum(r_l, r_u), r_0), np.maximum(hp_u, np.maximum(r_osu, r_osl)))
            if degree == 1: return np.column_stack([p0, pk_l, pk_u])
            return np.column_stack([p0, p1, p2, pk_l, pk_u])

    # --- Hard SiLU ---
    def enclosure_hard_silu(x0, arg_l, arg_u):
        p0 = hard_silu(x0)
        p1 = hard_silu_d1(x0) if degree >= 2 else np.zeros_like(x0)
        p2 = hard_silu_d2(x0) * 0.5 if degree >= 3 else np.zeros_like(x0)
        h_d3 = lambda x: 0.0
        if degree == 2:
            c = np.clip(-x0, arg_l, arg_u)
            r_l = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, arg_u, x0, p0, p1, p2)
            pk_l = np.minimum(r_l, r_u); pk_u = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, c, x0, p0, p1, p2)
            return np.column_stack([p0, p1, pk_l, pk_u])
        else:
            r_l = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, arg_l, x0, p0, p1, p2)
            r_u = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, arg_u, x0, p0, p1, p2)
            r_0 = hard_silu_d1(x0) if degree == 1 else 0.0
            r_k1 = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, np.clip(-3.0, arg_l, arg_u), x0, p0, p1, p2)
            r_k2 = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, np.clip(3.0, arg_l, arg_u), x0, p0, p1, p2)
            hp_l = np.minimum(r_l, r_u); hp_u = np.maximum(r_l, r_u)
            if degree == 1:
                hp_l = np.minimum(hp_l, np.minimum(hard_silu_d1(arg_l), hard_silu_d1(arg_u)))
                hp_u = np.maximum(hp_u, np.maximum(hard_silu_d1(arg_l), hard_silu_d1(arg_u)))
                for cp in [-3.0, 3.0]:
                    mask = (cp > arg_l) & (cp < arg_u)
                    hp_l = np.where(mask, np.minimum(hp_l, hard_silu_d1(cp)), hp_l)
                    hp_u = np.where(mask, np.maximum(hp_u, hard_silu_d1(cp)), hp_u)
            d1_val = hard_silu_d1(x0)
            x_osu = np.clip((x0 * (1.0 + d1_val) - 2.0 * p0) / np.where(np.abs(d1_val - 1.0) < EPS_OS, EPS_OS, d1_val - 1.0), arg_l, arg_u)
            x_osl = np.clip((x0 * d1_val - 2.0 * p0) / np.where(np.abs(d1_val) < EPS_OS, EPS_OS, d1_val), arg_l, arg_u)
            r_osu = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, x_osu, x0, p0, p1, p2)
            r_osl = ratio_logic(hard_silu, hard_silu_d1, hard_silu_d2, h_d3, x_osl, x0, p0, p1, p2)
            pk_l = np.minimum(np.minimum(np.minimum(r_l, r_u), np.minimum(r_0, np.minimum(r_k1, r_k2))), np.minimum(hp_l, np.minimum(r_osu, r_osl)))
            pk_u = np.maximum(np.maximum(np.maximum(r_l, r_u), np.maximum(r_0, np.maximum(r_k1, r_k2))), np.maximum(hp_u, np.maximum(r_osu, r_osl)))
            if degree == 1: return np.column_stack([p0, pk_l, pk_u])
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
