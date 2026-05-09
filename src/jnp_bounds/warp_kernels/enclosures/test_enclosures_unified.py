"""
Unified stress test for elementwise enclosures.

NOTE: Superseded by ``tests/integration/test_warp_enclosures.py``
(pytest-collected, ulp-scaled tolerances). This script is kept as a
diagnostic — useful for ad-hoc runs that print per-cell stats — but
the regression gates live in pytest now. Don't add new coverage here;
extend the pytest version.

Coverage matrix: 10 functions × 2 dtypes (fp32, fp64) × 3 degrees (1, 2, 3)

Per combination:
  1. Random validity test        (n=5000): verify f(x) ∈ [lower(x), upper(x)] ∀x∈[arg_l,arg_u]
  2. Extreme-case validity test  (n=~6):   edge inputs (tiny/huge intervals, domain boundaries)
  3. NaN / Inf detection
  4. JAX vs Warp coefficient comparison + tightness  (degree 2 only)

Pass criteria:
  - max validity violation ≤ 1e-4  (fp32)  / 1e-9  (fp64)
  - no NaNs or Infs in output
  - Warp not looser than JAX by > threshold on more than 1% of cases  (degree 2)
"""

import os
import sys
import math
import numpy as np
import warp as wp
import jax
import jax.numpy as jnp
from scipy.special import erf as scipy_erf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from jnp_bounds.elementwise_functions import (
    ABS, EXP, LOG, SIGMOID, SOFTPLUS, SWISH,
    RELU, LEAKY_RELU, GELU, HARD_SILU,
    FUNCTION_NAME_MAP,
)
from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
from jnp_bounds.types import Interval
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures

# ---------------------------------------------------------------------------
# Function registry
# ---------------------------------------------------------------------------

ALL_FUNCS = [
    (ABS,        "abs"),
    (EXP,        "exp"),
    (LOG,        "log"),
    (SIGMOID,    "sigmoid"),
    (SOFTPLUS,   "softplus"),
    (SWISH,      "swish"),
    (RELU,       "relu"),
    (LEAKY_RELU, "leaky_relu"),
    (GELU,       "gelu"),
    (HARD_SILU,  "hard_silu"),
]

# Safe input domains: (x_center_range, width_range)
DOMAINS = {
    "abs":        ((-5.0,  5.0), (0.01, 2.0)),
    "exp":        ((-4.0,  2.0), (0.01, 1.5)),
    "log":        (( 0.2,  5.0), (0.01, 0.5)),
    "sigmoid":    ((-5.0,  5.0), (0.01, 2.0)),
    "softplus":   ((-5.0,  5.0), (0.01, 2.0)),
    "swish":      ((-5.0,  5.0), (0.01, 2.0)),
    "relu":       ((-3.0,  3.0), (0.01, 2.0)),
    "leaky_relu": ((-3.0,  3.0), (0.01, 2.0)),
    "gelu":       ((-3.0,  3.0), (0.01, 1.5)),
    "hard_silu":  ((-4.0,  4.0), (0.01, 1.5)),
}

PASS_THRESHOLD = {"float32": 1e-4, "float64": 1e-9}

# ---------------------------------------------------------------------------
# Numpy ground-truth functions
# ---------------------------------------------------------------------------

_NP_FUNCS = {
    "abs":        lambda x: np.abs(x),
    "exp":        lambda x: np.exp(x),
    "log":        lambda x: np.log(np.maximum(x, 1e-300)),
    "sigmoid":    lambda x: np.where(x >= 0, 1.0/(1.0+np.exp(-x)), np.exp(x)/(1.0+np.exp(x))),
    "softplus":   lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0),
    "swish":      lambda x: x / (1.0 + np.exp(-x)),
    "relu":       lambda x: np.maximum(0.0, x),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x),
    "gelu":       lambda x: 0.5 * x * (1.0 + scipy_erf(x / math.sqrt(2.0))),
    "hard_silu":  lambda x: x * np.clip((x + 3.0) / 6.0, 0.0, 1.0),
}

# ---------------------------------------------------------------------------
# Extreme edge cases per function
# ---------------------------------------------------------------------------

def make_extreme_cases(func_name, np_dtype):
    """Hand-crafted edge cases: domain boundaries, kinks, large inputs, tiny intervals."""
    cases = {
        "abs":        [(-5.0, 2.0), (-0.1, 0.05), ( 0.0, 0.001), ( 0.0, 5.0), (5.0, 2.0)],
        "exp":        [(-4.0, 0.5), (-1.0, 0.5),  ( 0.0, 0.001), ( 1.0, 0.5), (2.0, 0.3)],
        "log":        [( 0.05, 0.03), (0.5, 0.2), ( 1.0, 0.5),  ( 5.0, 1.0), (10.0, 2.0)],
        "sigmoid":    [(-5.0, 2.0), (-1.0, 0.5),  ( 0.0, 0.001), ( 1.0, 0.5), ( 5.0, 2.0)],
        "softplus":   [(-5.0, 2.0), (-0.5, 0.2),  ( 0.0, 0.001), ( 0.5, 0.2), ( 5.0, 2.0)],
        "swish":      [(-5.0, 2.0), (-1.0, 0.5),  ( 0.0, 0.001), ( 1.0, 0.5), ( 5.0, 2.0)],
        "relu":       [(-3.0, 1.5), (-0.1, 0.05), ( 0.0, 0.001), ( 0.0, 2.0), ( 3.0, 1.5)],
        "leaky_relu": [(-3.0, 1.5), (-0.1, 0.05), ( 0.0, 0.001), ( 0.0, 2.0), ( 3.0, 1.5)],
        "gelu":       [(-3.0, 1.5), (-0.5, 0.2),  ( 0.0, 0.001), ( 0.5, 0.2), ( 3.0, 1.5)],
        "hard_silu":  [(-4.0, 1.5), (-3.0, 0.5),  ( 0.0, 0.001), ( 3.0, 0.5), ( 4.0, 1.5)],
    }
    pts = cases[func_name]
    x0    = np.array([p[0] for p in pts], dtype=np_dtype)
    width = np.array([p[1] for p in pts], dtype=np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-8))
        x0    = np.clip(x0, arg_l + np_dtype(1e-9), None)
    return x0, arg_l, arg_u

# ---------------------------------------------------------------------------
# Warp kernel factory
# ---------------------------------------------------------------------------

def make_warp_kernel(wp_dtype, degree, enc_fn):
    """
    Creates a Warp kernel closure for the given dtype, degree, and enclosure function.
    Returns (kernel, launch_fn) where launch_fn(n, x0_np, l_np, u_np) -> (n,5) ndarray.

    Coefficient layout of the returned array (always 5 columns):
      deg 1: [p0, p1_l, p1_u,  0,    0   ]
      deg 2: [p0, p1,   p2_l,  p2_u, 0   ]
      deg 3: [p0, p1,   p2,    p3_l, p3_u]
    """
    # (vec3_t/vec4_t no longer needed — enclosures use named structs)

    if degree == 1:
        @wp.kernel
        def kern(x0:      wp.array(dtype=wp_dtype),
                 arg_l:   wp.array(dtype=wp_dtype),
                 arg_u:   wp.array(dtype=wp_dtype),
                 out_p0:  wp.array(dtype=wp_dtype),
                 out_p1l: wp.array(dtype=wp_dtype),
                 out_p1u: wp.array(dtype=wp_dtype)):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1l[tid] = res.p1_l
            out_p1u[tid] = res.p1_u

        def launch(n, x0_np, l_np, u_np):
            wp_x0  = wp.from_numpy(x0_np, dtype=wp_dtype)
            wp_l   = wp.from_numpy(l_np,  dtype=wp_dtype)
            wp_u   = wp.from_numpy(u_np,  dtype=wp_dtype)
            p0_out  = wp.zeros(n, dtype=wp_dtype)
            p1l_out = wp.zeros(n, dtype=wp_dtype)
            p1u_out = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u,
                                           p0_out, p1l_out, p1u_out])
            wp.synchronize()
            return np.column_stack([p0_out.numpy(), p1l_out.numpy(), p1u_out.numpy(),
                                    np.zeros((n, 2), dtype=p0_out.numpy().dtype)])

    elif degree == 2:
        @wp.kernel
        def kern(x0:      wp.array(dtype=wp_dtype),
                 arg_l:   wp.array(dtype=wp_dtype),
                 arg_u:   wp.array(dtype=wp_dtype),
                 out_p0:  wp.array(dtype=wp_dtype),
                 out_p1:  wp.array(dtype=wp_dtype),
                 out_p2l: wp.array(dtype=wp_dtype),
                 out_p2u: wp.array(dtype=wp_dtype)):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2l[tid] = res.p2_l
            out_p2u[tid] = res.p2_u

        def launch(n, x0_np, l_np, u_np):
            wp_x0  = wp.from_numpy(x0_np, dtype=wp_dtype)
            wp_l   = wp.from_numpy(l_np,  dtype=wp_dtype)
            wp_u   = wp.from_numpy(u_np,  dtype=wp_dtype)
            p0_out  = wp.zeros(n, dtype=wp_dtype)
            p1_out  = wp.zeros(n, dtype=wp_dtype)
            p2l_out = wp.zeros(n, dtype=wp_dtype)
            p2u_out = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u,
                                           p0_out, p1_out, p2l_out, p2u_out])
            wp.synchronize()
            return np.column_stack([p0_out.numpy(), p1_out.numpy(),
                                    p2l_out.numpy(), p2u_out.numpy(),
                                    np.zeros((n, 1), dtype=p0_out.numpy().dtype)])

    else:  # degree 3
        @wp.kernel
        def kern(x0:     wp.array(dtype=wp_dtype),
                 arg_l:  wp.array(dtype=wp_dtype),
                 arg_u:  wp.array(dtype=wp_dtype),
                 out_p0: wp.array(dtype=wp_dtype),
                 out_p1: wp.array(dtype=wp_dtype),
                 out_p2: wp.array(dtype=wp_dtype),
                 out_p3l:wp.array(dtype=wp_dtype),
                 out_p3u:wp.array(dtype=wp_dtype)):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid]  = res.p0
            out_p1[tid]  = res.p1
            out_p2[tid]  = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u

        def launch(n, x0_np, l_np, u_np):
            wp_x0  = wp.from_numpy(x0_np, dtype=wp_dtype)
            wp_l   = wp.from_numpy(l_np,  dtype=wp_dtype)
            wp_u   = wp.from_numpy(u_np,  dtype=wp_dtype)
            p0_out  = wp.zeros(n, dtype=wp_dtype)
            p1_out  = wp.zeros(n, dtype=wp_dtype)
            p2_out  = wp.zeros(n, dtype=wp_dtype)
            p3l_out = wp.zeros(n, dtype=wp_dtype)
            p3u_out = wp.zeros(n, dtype=wp_dtype)
            wp.launch(kern, dim=n, inputs=[wp_x0, wp_l, wp_u,
                                           p0_out, p1_out, p2_out, p3l_out, p3u_out])
            wp.synchronize()
            return np.column_stack([p0_out.numpy(), p1_out.numpy(), p2_out.numpy(),
                                    p3l_out.numpy(), p3u_out.numpy()])

    return launch

# ---------------------------------------------------------------------------
# JAX reference enclosure (degree 2 only, for coefficient + tightness comparison)
# ---------------------------------------------------------------------------

def get_jax_coeffs_deg2(func_id, x0_np, l_np, u_np, jnp_dtype):
    """
    Returns (n, 4) array [p0, p1, p2_l, p2_u] from the JAX reference enclosure.
    """
    def single(x0v, l, u):
        tr  = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0v]), tr, degree=2)
        p0   = enc.real_coeffs[0, 0]
        p1   = enc.real_coeffs[1, 0]
        p2_l = enc.interval_coeffs.lower[0, 0]
        p2_u = enc.interval_coeffs.upper[0, 0]
        return jnp.array([p0, p1, p2_l, p2_u])

    result = jax.vmap(single)(
        jnp.array(x0_np, dtype=jnp_dtype),
        jnp.array(l_np,  dtype=jnp_dtype),
        jnp.array(u_np,  dtype=jnp_dtype),
    )
    result.block_until_ready()
    return np.array(result)

# ---------------------------------------------------------------------------
# Validity checker
# ---------------------------------------------------------------------------

def check_validity(func_name, x0, arg_l, arg_u, coeffs, degree, n_samples=200):
    """
    Sample f at n_samples points uniformly in [arg_l, arg_u] per row and verify
    that f(x) lies within the enclosure bounds.

    coeffs: (n, 5) — see make_warp_kernel layout comment.
    Returns (max_violation, worst_case_dict_or_None).
    """
    f   = _NP_FUNCS[func_name]
    n   = x0.shape[0]
    ts  = np.linspace(0.0, 1.0, n_samples)           # (n_samples,)
    xs  = arg_l[:, None] + ts[None, :] * (arg_u - arg_l)[:, None]  # (n, n_samples)
    dx  = xs - x0[:, None]
    fv  = f(xs)

    p0 = coeffs[:, 0:1]

    if degree == 1:
        b1 = p0 + coeffs[:, 1:2] * dx          # p1_l branch
        b2 = p0 + coeffs[:, 2:3] * dx          # p1_u branch
    elif degree == 2:
        base = p0 + coeffs[:, 1:2] * dx
        b1   = base + coeffs[:, 2:3] * dx**2   # p2_l branch
        b2   = base + coeffs[:, 3:4] * dx**2   # p2_u branch
    else:  # degree 3
        base = p0 + coeffs[:, 1:2] * dx + coeffs[:, 2:3] * dx**2
        b1   = base + coeffs[:, 3:4] * dx**3   # p3_l branch
        b2   = base + coeffs[:, 4:5] * dx**3   # p3_u branch

    lower = np.minimum(b1, b2)
    upper = np.maximum(b1, b2)

    viol_l = np.maximum(0.0, lower - fv)
    viol_u = np.maximum(0.0, fv    - upper)
    viol   = np.maximum(viol_l, viol_u)

    flat_idx        = np.argmax(viol)
    i, j            = np.unravel_index(flat_idx, viol.shape)
    max_viol        = float(viol[i, j])

    worst = None
    if max_viol > 0.0:
        worst = dict(
            x0=float(x0[i]),   arg_l=float(arg_l[i]), arg_u=float(arg_u[i]),
            x=float(xs[i, j]), f_x=float(fv[i, j]),
            lower=float(lower[i, j]), upper=float(upper[i, j]),
            violation=max_viol,
        )
    return max_viol, worst


def check_validity_per_case(func_name, x0, arg_l, arg_u, coeffs, degree, n_samples=200):
    """
    Returns per-case max violation array of shape (n,).
    """
    f   = _NP_FUNCS[func_name]
    n   = x0.shape[0]
    ts  = np.linspace(0.0, 1.0, n_samples)
    xs  = arg_l[:, None] + ts[None, :] * (arg_u - arg_l)[:, None]
    dx  = xs - x0[:, None]
    fv  = f(xs)

    p0 = coeffs[:, 0:1]
    if degree == 2:
        base = p0 + coeffs[:, 1:2] * dx
        b1   = base + coeffs[:, 2:3] * dx**2
        b2   = base + coeffs[:, 3:4] * dx**2
    else:
        raise ValueError("per-case validity only implemented for degree 2")

    lower = np.minimum(b1, b2)
    upper = np.maximum(b1, b2)
    viol_l = np.maximum(0.0, lower - fv)
    viol_u = np.maximum(0.0, fv    - upper)
    viol   = np.maximum(viol_l, viol_u)
    return viol.max(axis=1)  # (n,)


def _sharp_path_mask(func_name, x0, arg_l, arg_u):
    """Return boolean mask: True where warp uses the sharp (Theorem 2) path.

    For gelu deg2, sharp bounds require gelu_d2 to be monotone over the
    interval. gelu_d2 has extrema at -2, 0, +2, so it is monotone on each of
    (-inf,-2), (-2,0), (0,2), (2,inf).
    """
    if func_name == "gelu":
        GHE = 2.0  # GELU_HESSIAN_EXTREMA
        return ((arg_u <= -GHE)
                | ((arg_l >= -GHE) & (arg_u <= 0.0))
                | ((arg_l >= 0.0) & (arg_u <= GHE))
                | (arg_l >= GHE))
    elif func_name == "hard_silu":
        # Sharp when x0 and interval are entirely in the same smooth region
        K = 3.0
        same_quad  = (arg_l >= -K) & (arg_u <= K) & (x0 >= -K) & (x0 <= K)
        same_left  = (arg_u <= -K) & (x0 <= -K)
        same_right = (arg_l >= K) & (x0 >= K)
        return same_quad | same_left | same_right
    else:
        # All other functions: sharp path everywhere
        return np.ones(len(x0), dtype=bool)


# ---------------------------------------------------------------------------
# Per-combination test runner
# ---------------------------------------------------------------------------

def run_one(func_id, func_name, jnp_dtype, wp_dtype, np_dtype, dtype_str, degree,
            n_random=5000):
    tag = f"{func_name:12} deg{degree} {dtype_str}"

    # --- random inputs ---
    (x_lo, x_hi), (w_lo, w_hi) = DOMAINS[func_name]
    rng   = np.random.default_rng(seed=42)
    x0    = rng.uniform(x_lo, x_hi, n_random).astype(np_dtype)
    width = rng.uniform(w_lo, w_hi, n_random).astype(np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-7))
        x0    = np.clip(x0, arg_l + np_dtype(1e-8), None)

    # --- extreme inputs ---
    x0e, le, ue = make_extreme_cases(func_name, np_dtype)
    n_ext = len(x0e)

    # --- build warp kernel ---
    registry = get_elementwise_enclosures(wp_dtype, degree)
    enc_fn   = registry[FUNCTION_NAME_MAP[func_name]]
    launch   = make_warp_kernel(wp_dtype, degree, enc_fn)

    warp_rand = launch(n_random, x0,  arg_l, arg_u)
    warp_ext  = launch(n_ext,    x0e, le,    ue)

    # --- validity ---
    thresh = PASS_THRESHOLD[dtype_str]
    viol_rand, worst_rand = check_validity(func_name, x0,  arg_l, arg_u, warp_rand, degree)
    viol_ext,  worst_ext  = check_validity(func_name, x0e, le,    ue,    warp_ext,  degree)

    rand_ok = viol_rand <= thresh
    ext_ok  = viol_ext  <= thresh

    # --- NaN / Inf ---
    nan_rand = int(np.isnan(warp_rand).any(axis=1).sum())
    inf_rand = int(np.isinf(warp_rand).any(axis=1).sum())
    nan_ext  = int(np.isnan(warp_ext).any(axis=1).sum())
    inf_ext  = int(np.isinf(warp_ext).any(axis=1).sum())
    clean    = (nan_rand + inf_rand + nan_ext + inf_ext) == 0

    # --- JAX comparison (degree 2 only) ---
    jax_lines = []
    if degree == 2:
        jax_rand = get_jax_coeffs_deg2(func_id, x0, arg_l, arg_u, jnp_dtype)
        warp_w   = warp_rand[:, 3] - warp_rand[:, 2]
        jax_w    = jax_rand[:, 3]  - jax_rand[:, 2]
        diff_w   = warp_w - jax_w
        mean_w   = float(np.mean(diff_w))

        # Determine which cases use the sharp (Theorem 2) path vs Lagrange fallback.
        # Tightness is only checked on the sharp path — Lagrange cases are wider by
        # design (correctness requirement) and logged as info.
        # Additionally, among sharp-path cases, only count those where JAX is valid.
        sharp_mask = _sharp_path_mask(func_name, x0, arg_l, arg_u)
        n_sharp = int(np.sum(sharp_mask))
        n_fallback = n_random - n_sharp

        # JAX validity check over ALL cases
        jax_padded = np.column_stack([jax_rand, np.zeros((len(x0), 1))])
        jax_viol_per = check_validity_per_case(func_name, x0, arg_l, arg_u,
                                                jax_padded, degree)
        jax_valid = jax_viol_per <= thresh
        n_jax_invalid = int(np.sum(~jax_valid))
        jax_max_viol = float(np.max(jax_viol_per))

        # Tightness: sharp path AND JAX valid
        compare_mask = sharp_mask & jax_valid
        n_compare = int(np.sum(compare_mask))
        diff_w_compare = diff_w[compare_mask]
        max_p0 = float(np.max(np.abs(warp_rand[:, 0] - jax_rand[:, 0])))
        # Width threshold accounts for implementation precision (e.g. warp erf vs JAX erf)
        width_tol = max(thresh, 1e-6, max_p0 * 4)
        looser = int(np.sum(diff_w_compare > width_tol))
        tight_ok = looser <= int(0.01 * max(n_compare, 1))

        # Info: fallback cases where warp is wider
        fallback_wider = int(np.sum(diff_w[~sharp_mask] > width_tol))

        max_p1 = float(np.max(np.abs(warp_rand[:, 1] - jax_rand[:, 1])))
        jax_lines.append(
            f"  Coeff diff   P0={max_p0:.2e}  P1={max_p1:.2e}"
        )
        if n_jax_invalid > 0:
            jax_lines.append(
                f"  !! JAX INVALID: {n_jax_invalid}/{n_random} cases,"
                f" max_violation={jax_max_viol:.2e}"
            )
        jax_lines.append(
            f"  Width(W-JAX) sharp: looser={looser}/{n_compare}"
            + ("" if tight_ok else "  !! LOOSE")
        )
        if n_fallback > 0:
            jax_lines.append(
                f"  Fallback(Lagrange): {n_fallback} cases, wider={fallback_wider}"
            )
    else:
        tight_ok = True

    passed = rand_ok and ext_ok and clean and tight_ok
    status = "PASS" if passed else "FAIL"

    # --- output ---
    print(f"[{status}] {tag}")
    print(f"  Validity     random={viol_rand:.2e}  extreme={viol_ext:.2e}"
          f"  (thresh={thresh:.0e})")
    if not clean:
        print(f"  !! NaN/Inf   random: NaN={nan_rand} Inf={inf_rand}"
              f"  extreme: NaN={nan_ext} Inf={inf_ext}")
    for line in jax_lines:
        print(line)
    if worst_rand and viol_rand > thresh:
        w = worst_rand
        print(f"  Worst rand:  x0={w['x0']:.4f} [{w['arg_l']:.4f},{w['arg_u']:.4f}]"
              f"  x={w['x']:.4f}  f={w['f_x']:.4e}"
              f"  enc=[{w['lower']:.4e},{w['upper']:.4e}]")
    if worst_ext and viol_ext > thresh:
        w = worst_ext
        print(f"  Worst ext:   x0={w['x0']:.4f} [{w['arg_l']:.4f},{w['arg_u']:.4f}]"
              f"  x={w['x']:.4f}  f={w['f_x']:.4e}"
              f"  enc=[{w['lower']:.4e},{w['upper']:.4e}]")

    return passed

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    wp.init()

    dtype_configs = [
        ("float32", jnp.float32, wp.float32, np.float32),
        ("float64", jnp.float64, wp.float64, np.float64),
    ]
    degrees = [1, 2, 3]

    results = {}  # (func_name, dtype_str, degree) -> bool

    for dtype_str, jnp_dtype, wp_dtype, np_dtype in dtype_configs:
        jax.config.update("jax_enable_x64", dtype_str == "float64")
        jax.clear_caches()

        print(f"\n{'='*62}")
        print(f"  DTYPE: {dtype_str}")
        print(f"{'='*62}")

        for degree in degrees:
            print(f"\n  --- Degree {degree} ---")
            for func_id, func_name in ALL_FUNCS:
                key    = (func_name, dtype_str, degree)
                passed = run_one(func_id, func_name,
                                 jnp_dtype, wp_dtype, np_dtype,
                                 dtype_str, degree)
                results[key] = passed

    # --- summary ---
    total      = len(results)
    n_pass     = sum(results.values())
    fails      = [(k, v) for k, v in results.items() if not v]
    successes  = [(k, v) for k, v in results.items() if v]

    print(f"\n{'='*62}")
    print(f"SUMMARY  {n_pass}/{total} passed")
    print(f"{'='*62}")
    
    if successes:
        print("PASSED:")
        for (fn, dt, deg), _ in sorted(successes):
            print(f"  {fn:12} deg{deg} {dt}")
    
    if fails:
        print("\nFAILED:")
        for (fn, dt, deg), _ in sorted(fails):
            print(f"  {fn:12} deg{deg} {dt}")
    else:
        print("\nAll tests passed.")


if __name__ == "__main__":
    main()
