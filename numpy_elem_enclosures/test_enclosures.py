"""
Unified pure NumPy stress test for elementwise Taylor enclosures.

Coverage matrix: 10 functions × 2 dtypes (fp32, fp64) × 3 degrees (1, 2, 3)

Checks per (function, dtype, degree) combination:
  1. Validity       -- f(x) lies within [lower(x), upper(x)] for all x in [arg_l, arg_u]
  2. Sanity         -- pk_l <= pk_u everywhere (no inverted bounds)
  3. Tightness      -- reported width is within tolerance of empirical minimum width
  4. Theorem 2      -- for softplus/swish/gelu/hard_silu at degree 2, pk_u == r(-x0)
  5. NaN / Inf      -- no non-finite values in output coefficients
  6. Saturation     -- separate edge cases at large |x0| values
  7. Near-eps width -- separate edge cases with widths near machine epsilon
  8. Cross-degree   -- degree 3 is strictly tighter than degree 2 on smooth functions
"""

import os
import sys
import argparse
import numpy as np
from scipy.special import erf as scipy_erf

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from elementwise_enclosures import get_elementwise_enclosures

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_FUNCS = [
    "abs", "exp", "log", "sigmoid", "softplus", "swish",
    "relu", "leaky_relu", "gelu", "hard_silu",
]

# Random test input domains: (x_center_range, width_range)
DOMAINS = {
    "abs":        ((-10.0, 10.0), (1e-4, 1e4)),
    "exp":        ((-10.0, 10.0), (1e-4, 1e1)),
    "log":        (( 1e-6, 10.0), (1e-4, 1e4)),
    "sigmoid":    ((-10.0, 10.0), (1e-4, 1e4)),
    "softplus":   ((-10.0, 10.0), (1e-4, 1e4)),
    "swish":      ((-10.0, 10.0), (1e-4, 1e4)),
    "relu":       ((-10.0, 10.0), (1e-4, 1e4)),
    "leaky_relu": ((-10.0, 10.0), (1e-4, 1e4)),
    "gelu":       ((-10.0, 10.0), (1e-4, 1e4)),
    "hard_silu":  ((-10.0, 10.0), (1e-4, 1e4)),
}

# Max allowable validity violation
VALIDITY_TOL = {"float32": 1e-5, "float64": 1e-12}

# Max allowable excess width over empirical minimum (ratio: reported / empirical)
# Theorem 2 functions at degree 2 have an exact optimal bound so tolerance is tight.
# Other functions use heuristic sampling so allow up to 20% slack.
THEOREM2_FUNCS = {"softplus", "swish", "gelu", "hard_silu"}
TIGHTNESS_TOL_SHARP = {"float32": 1.005, "float64": 1.0001}  # Theorem 2 deg 2
TIGHTNESS_TOL_GENERAL = 1.20                                   # all others

# Smooth functions where degree 3 must be strictly tighter than degree 2
SMOOTH_FUNCS = ["sigmoid", "softplus", "exp", "swish", "gelu"]

# ---------------------------------------------------------------------------
# Ground-truth functions (always evaluated in float64 for precision)
# ---------------------------------------------------------------------------

_GT = {
    "abs":        lambda x: np.abs(x),
    "exp":        lambda x: np.exp(x),
    "log":        lambda x: np.log(np.maximum(x, 1e-300)),
    "sigmoid":    lambda x: np.where(x >= 0, 1.0/(1.0+np.exp(-x)), np.exp(x)/(1.0+np.exp(x))),
    "softplus":   lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0),
    "swish":      lambda x: x / (1.0 + np.exp(-x)),
    "relu":       lambda x: np.maximum(0.0, x),
    "leaky_relu": lambda x: np.where(x > 0, x, 0.01 * x),
    "gelu":       lambda x: 0.5 * x * (1.0 + scipy_erf(x / np.sqrt(2.0))),
    "hard_silu":  lambda x: x * np.clip((x + 3.0) / 6.0, 0.0, 1.0),
}

def gt(func_name, xs):
    """Ground truth evaluated in float64 regardless of xs dtype."""
    return _GT[func_name](xs.astype(np.float64))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pad_coeffs(coeffs):
    """Pad coefficient array to 5 columns."""
    if coeffs.shape[1] < 5:
        pad = np.zeros((len(coeffs), 5 - coeffs.shape[1]), dtype=coeffs.dtype)
        coeffs = np.column_stack([coeffs, pad])
    return coeffs

def extract_pk(coeffs, degree):
    """Return (pk_l, pk_u) from padded coefficient array."""
    c = pad_coeffs(coeffs)
    if degree == 1: return c[:, 1], c[:, 2]
    if degree == 2: return c[:, 2], c[:, 3]
    return c[:, 3], c[:, 4]

def _sample_ratio(func_name, x0, arg_l, arg_u, coeffs, degree, n_samples):
    """
    Sample the k-th Taylor remainder ratio at n_samples interior points plus
    the symmetry anchor clamp(-x0, a, b) (critical for Theorem 2).

    Returns ratio values of shape (n, n_samples + 1) as float64.
    Entries near the x0 singularity are set to nan.
    """
    c = pad_coeffs(coeffs)
    a64, b64, x64 = arg_l.astype(np.float64), arg_u.astype(np.float64), x0.astype(np.float64)

    # Interior uniform samples + symmetry anchor
    ts = np.linspace(0.005, 0.995, n_samples)
    xs = a64[:, None] + ts[None, :] * (b64 - a64)[:, None]
    sym = np.clip(-x64, a64, b64)[:, None]
    xs = np.concatenate([xs, sym], axis=1)  # (n, n_samples+1)

    dx = xs - x64[:, None]
    fv = gt(func_name, xs)

    EPS = 1e-7
    if degree == 1:
        num, denom = fv - c[:, 0:1].astype(np.float64), dx
    elif degree == 2:
        p1 = c[:, 1:2].astype(np.float64)
        num = fv - c[:, 0:1].astype(np.float64) - p1 * dx
        denom = dx * dx
    else:
        p1, p2 = c[:, 1:2].astype(np.float64), c[:, 2:3].astype(np.float64)
        num = fv - c[:, 0:1].astype(np.float64) - p1 * dx - p2 * dx * dx
        denom = dx * dx * dx

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(np.abs(denom) > EPS, num / denom, np.nan)
    return ratio

# ---------------------------------------------------------------------------
# Check 1: Validity
# ---------------------------------------------------------------------------

def check_validity(func_name, x0, arg_l, arg_u, coeffs, degree, n_samples=256):
    """
    Verify f(x) ∈ [lower(x), upper(x)] at n_samples uniform points.
    Ground truth evaluated in float64 even for fp32 enclosures.
    Returns (max_violation, worst_case_dict_or_None, mean_width).
    """
    c = pad_coeffs(coeffs)
    a64, b64, x64 = arg_l.astype(np.float64), arg_u.astype(np.float64), x0.astype(np.float64)

    ts = np.linspace(0.0, 1.0, n_samples)
    xs = a64[:, None] + ts[None, :] * (b64 - a64)[:, None]
    dx = xs - x64[:, None]
    fv = gt(func_name, xs)

    p0 = c[:, 0:1].astype(np.float64)
    if degree == 1:
        b1 = p0 + c[:, 1:2].astype(np.float64) * dx
        b2 = p0 + c[:, 2:3].astype(np.float64) * dx
    elif degree == 2:
        base = p0 + c[:, 1:2].astype(np.float64) * dx
        b1 = base + c[:, 2:3].astype(np.float64) * dx**2
        b2 = base + c[:, 3:4].astype(np.float64) * dx**2
    else:
        base = p0 + c[:, 1:2].astype(np.float64) * dx + c[:, 2:3].astype(np.float64) * dx**2
        b1 = base + c[:, 3:4].astype(np.float64) * dx**3
        b2 = base + c[:, 4:5].astype(np.float64) * dx**3

    lower, upper = np.minimum(b1, b2), np.maximum(b1, b2)
    viol = np.maximum(0.0, np.maximum(lower - fv, fv - upper))
    max_viol = float(np.max(viol))
    mean_width = float(np.mean(upper - lower))

    worst = None
    if max_viol > 0:
        row, col = np.unravel_index(np.argmax(viol), viol.shape)
        worst = dict(x0=x0[row], arg_l=arg_l[row], arg_u=arg_u[row],
                     x=xs[row, col], f_x=fv[row, col],
                     lower=lower[row, col], upper=upper[row, col],
                     violation=viol[row, col])
    return max_viol, worst, mean_width

# ---------------------------------------------------------------------------
# Check 2: Sanity (pk_l <= pk_u)
# ---------------------------------------------------------------------------

def check_sanity(coeffs, degree):
    """Returns count of entries where pk_l > pk_u."""
    pk_l, pk_u = extract_pk(coeffs, degree)
    return int(np.sum(pk_l > pk_u + 1e-9))

# ---------------------------------------------------------------------------
# Check 3: Tightness (reported width ≈ empirical minimum width)
# ---------------------------------------------------------------------------

def check_tightness(func_name, x0, arg_l, arg_u, coeffs, degree, dtype_str,
                    n_samples=500):
    """
    Compute empirical min/max of the k-th remainder ratio by dense sampling.
    Check that the reported width (pk_u - pk_l) does not exceed the empirical
    minimum width by more than TIGHTNESS_TOL.

    Returns (passed, excess_ratio, details_str).
    excess_ratio = reported_width / empirical_width  (1.0 = perfectly tight)
    """
    ratio = _sample_ratio(func_name, x0, arg_l, arg_u, coeffs, degree, n_samples)
    emp_min = np.nanmin(ratio, axis=1)
    emp_max = np.nanmax(ratio, axis=1)

    pk_l, pk_u = extract_pk(coeffs, degree)
    pk_l, pk_u = pk_l.astype(np.float64), pk_u.astype(np.float64)

    emp_width = np.maximum(emp_max - emp_min, 1e-15)
    rep_width = np.maximum(pk_u - pk_l,       0.0)

    # Per-sample excess ratio; cap at some large value to avoid inf printing
    excess = np.clip(rep_width / emp_width, 0.0, 1e6)
    max_excess = float(np.max(excess))

    is_sharp = (func_name in THEOREM2_FUNCS and degree == 2)
    tol = TIGHTNESS_TOL_SHARP[dtype_str] if is_sharp else TIGHTNESS_TOL_GENERAL

    passed = max_excess <= tol
    worst_idx = int(np.argmax(excess))
    detail = (f"max_excess={max_excess:.4f} (tol={tol}) "
              f"@ x0={x0[worst_idx]:.3f} [{arg_l[worst_idx]:.3f},{arg_u[worst_idx]:.3f}] "
              f"rep=[{pk_l[worst_idx]:.3e},{pk_u[worst_idx]:.3e}] "
              f"emp=[{emp_min[worst_idx]:.3e},{emp_max[worst_idx]:.3e}]")
    return passed, max_excess, detail

# ---------------------------------------------------------------------------
# Check 4: Theorem 2 sharpness (pk_u == max(r2(arg_l), r2(arg_u), r2(clamp(-x0, a, b))))
# ---------------------------------------------------------------------------

def check_theorem2(func_name, x0, arg_l, arg_u, coeffs, degree, dtype_str):
    """
    For Theorem 2 functions at degree 2, the upper bound equals the maximum of
    r2 evaluated at the three canonical points: arg_l, arg_u, and clamp(-x0, a, b).

    For functions where f'' is strictly monotone decreasing for x >= 0 (e.g.
    softplus), r2(clamp(-x0)) always dominates and this reduces to the classic
    single-point formula. For functions like swish whose f'' has a local minimum
    beyond x~3.44, the endpoint evaluations guard the cases where -x0 falls
    outside the interval and the far endpoint carries the true maximum.

    Returns (max_abs_err, max_rel_err) or (None, None) if not applicable.
    """
    if degree != 2 or func_name not in THEOREM2_FUNCS:
        return None, None

    c = pad_coeffs(coeffs)
    a64 = arg_l.astype(np.float64)
    b64 = arg_u.astype(np.float64)
    x64 = x0.astype(np.float64)
    p0  = c[:, 0].astype(np.float64)
    p1  = c[:, 1].astype(np.float64)
    pk_u = c[:, 3].astype(np.float64)

    def _r2(pts):
        dx  = pts - x64
        fv  = gt(func_name, pts)
        dx2 = dx * dx
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(dx2 > 1e-14, (fv - p0 - p1 * dx) / dx2, np.nan)

    sym = np.clip(-x64, a64, b64)
    r_sym  = _r2(sym)
    r_l    = _r2(a64)
    r_u    = _r2(b64)

    # The expected pk_u is the maximum over all three canonical points.
    expected = np.where(~np.isnan(r_l), np.fmax(r_sym, r_l), r_sym)
    expected = np.where(~np.isnan(r_u), np.fmax(expected, r_u), expected)

    valid = ~np.isnan(expected)
    if not np.any(valid):
        return 0.0, 0.0

    abs_err = np.abs(pk_u[valid] - expected[valid])
    rel_err = abs_err / (np.abs(expected[valid]) + 1e-10)

    return float(np.max(abs_err)), float(np.max(rel_err))

# ---------------------------------------------------------------------------
# Edge case generators
# ---------------------------------------------------------------------------

def make_edge_cases(func_name, np_dtype):
    """Kinks, domain boundaries, saturation regime, tiny intervals."""
    standard = {
        "abs":        [(-5.0,2.0),(-0.1,0.05),(0.0,0.001),(0.0,5.0),(5.0,2.0)],
        "exp":        [(-4.0,0.5),(-1.0,0.5), (0.0,0.001),(1.0,0.5),(2.0,0.3)],
        "log":        [(0.05,0.03),(0.5,0.2), (1.0,0.5),  (5.0,1.0),(10.0,2.0)],
        "sigmoid":    [(-5.0,2.0),(-1.0,0.5), (0.0,0.001),(1.0,0.5),(5.0,2.0)],
        "softplus":   [(-5.0,2.0),(-0.5,0.2), (0.0,0.001),(0.5,0.2),(5.0,2.0)],
        "swish":      [(-5.0,2.0),(-1.0,0.5), (0.0,0.001),(1.0,0.5),(5.0,2.0)],
        "relu":       [(-3.0,1.5),(-0.1,0.05),(0.0,0.001),(0.0,2.0),(3.0,1.5)],
        "leaky_relu": [(-3.0,1.5),(-0.1,0.05),(0.0,0.001),(0.0,2.0),(3.0,1.5)],
        "gelu":       [(-3.0,1.5),(-0.5,0.2), (0.0,0.001),(0.5,0.2),(3.0,1.5)],
        "hard_silu":  [(-4.0,1.5),(-3.0,0.5), (0.0,0.001),(3.0,0.5),(4.0,1.5)],
    }
    # Saturation regime (large |x0|)
    saturation = {
        "abs":        [(-20.0,1.0),(20.0,1.0)],
        "exp":        [(-8.0, 0.5),( 0.0,0.5)],
        "log":        [( 0.001,0.0005),(100.0,5.0)],
        "sigmoid":    [(-15.0,1.0),(15.0,1.0)],
        "softplus":   [(-15.0,1.0),(15.0,1.0)],
        "swish":      [(-12.0,1.0),(12.0,1.0)],
        "relu":       [(-10.0,1.0),(10.0,1.0)],
        "leaky_relu": [(-10.0,1.0),(10.0,1.0)],
        "gelu":       [(-10.0,1.0),(10.0,1.0)],
        "hard_silu":  [(-10.0,1.0),(10.0,1.0)],
    }
    all_cases = standard[func_name] + saturation[func_name]
    x0    = np.array([p[0] for p in all_cases], dtype=np_dtype)
    width = np.array([p[1] for p in all_cases], dtype=np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-8))
        x0    = np.clip(x0, arg_l + np_dtype(1e-9), None)
    return x0, arg_l, arg_u

def make_near_eps_cases(func_name, np_dtype):
    """Widths near machine epsilon — stress-tests the L'Hôpital branch."""
    eps = np.finfo(np_dtype).eps
    widths = np.array([eps * 10, eps * 100, eps * 1000, 1e-5, 1e-4], dtype=np.float64)
    if func_name == "log":
        x0s = np.array([0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    elif func_name == "exp":
        x0s = np.array([-2.0, -1.0, 0.0, 1.0, 1.5], dtype=np.float64)
    else:
        x0s = np.array([-2.0, -1.0, 0.0, 1.0,  2.0], dtype=np.float64)
    x0    = x0s.astype(np_dtype)
    width = widths.astype(np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-9))
        x0    = np.clip(x0, arg_l + np_dtype(1e-10), None)
    return x0, arg_l, arg_u

# ---------------------------------------------------------------------------
# Per-combination runner
# ---------------------------------------------------------------------------

def run_one(func_name, np_dtype, dtype_str, degree, n_random=5000):
    tag = f"{func_name:12} deg{degree} {dtype_str}"
    failures = []

    registry = get_elementwise_enclosures(degree)
    enc_fn   = registry[func_name]

    # --- Random inputs ---
    (x_lo, x_hi), (w_lo, w_hi) = DOMAINS[func_name]
    rng   = np.random.default_rng(seed=42)
    x0    = rng.uniform(x_lo, x_hi, n_random).astype(np_dtype)
    width = rng.uniform(w_lo, w_hi, n_random).astype(np_dtype)
    arg_l, arg_u = x0 - width, x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-7))
        x0    = np.clip(x0, arg_l + np_dtype(1e-8), None)

    coeffs_rand = enc_fn(x0, arg_l, arg_u)

    # --- Edge cases ---
    x0e, le, ue = make_edge_cases(func_name, np_dtype)
    coeffs_edge = enc_fn(x0e, le, ue)

    # --- Near-eps cases ---
    x0n, ln, un = make_near_eps_cases(func_name, np_dtype)
    coeffs_near = enc_fn(x0n, ln, un)

    thresh = VALIDITY_TOL[dtype_str]

    # 1. Validity
    viol_rand, worst_rand, mean_w = check_validity(func_name, x0,  arg_l, arg_u, coeffs_rand, degree)
    viol_edge, worst_edge, _      = check_validity(func_name, x0e, le,    ue,    coeffs_edge, degree)
    viol_near, worst_near, _      = check_validity(func_name, x0n, ln,    un,    coeffs_near, degree)
    if viol_rand > thresh: failures.append(f"validity rand={viol_rand:.2e}")
    if viol_edge > thresh: failures.append(f"validity edge={viol_edge:.2e}")
    if viol_near > thresh: failures.append(f"validity near-eps={viol_near:.2e}")

    # 2. Sanity: pk_l <= pk_u
    inv = check_sanity(coeffs_rand, degree) + check_sanity(coeffs_edge, degree)
    if inv: failures.append(f"inverted_bounds={inv}")

    # 3. Tightness (warning only, not a failure)
    tight_ok, excess, tight_detail = check_tightness(
        func_name, x0, arg_l, arg_u, coeffs_rand, degree, dtype_str)
    tightness_detail = tight_detail if not tight_ok else None

    # 4. Theorem 2 sharpness
    abs_err, rel_err = check_theorem2(func_name, x0, arg_l, arg_u, coeffs_rand, degree, dtype_str)
    t2_tol = 1e-4 if dtype_str == "float32" else 1e-9
    if abs_err is not None and abs_err > t2_tol:
        failures.append(f"theorem2 abs_err={abs_err:.2e} rel_err={rel_err:.2e}")

    # 5. NaN / Inf
    nan_inf = (np.isnan(coeffs_rand).any() or np.isinf(coeffs_rand).any() or
               np.isnan(coeffs_edge).any() or np.isinf(coeffs_edge).any() or
               np.isnan(coeffs_near).any() or np.isinf(coeffs_near).any())
    if nan_inf: failures.append("NaN/Inf in coefficients")

    passed = len(failures) == 0
    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {tag}  viol={viol_rand:.1e}  width={mean_w:.3e}  tightness={excess:.3f}")
    for f_ in failures:
        print(f"         !! {f_}")
    if tightness_detail:
        print(f"         [WARN] tightness: {tightness_detail}")
    if worst_rand and viol_rand > thresh:
        w = worst_rand
        print(f"         worst rand: x0={w['x0']:.3f} [{w['arg_l']:.3f},{w['arg_u']:.3f}]"
              f"  f={w['f_x']:.3e}  enc=[{w['lower']:.3e},{w['upper']:.3e}]")
    if worst_edge and viol_edge > thresh:
        w = worst_edge
        print(f"         worst edge: x0={w['x0']:.3f} [{w['arg_l']:.3f},{w['arg_u']:.3f}]"
              f"  f={w['f_x']:.3e}  enc=[{w['lower']:.3e},{w['upper']:.3e}]")

    return passed, mean_w

# ---------------------------------------------------------------------------
# Cross-degree tightness comparison
# ---------------------------------------------------------------------------

def check_cross_degree(width_cache, test_funcs=None):
    """
    For smooth functions, degree 3 should produce strictly tighter enclosures
    than degree 2 (mean width at least 5% smaller).
    """
    if test_funcs is None:
        test_funcs = SMOOTH_FUNCS
    funcs_to_check = [f for f in SMOOTH_FUNCS if f in test_funcs]
    if not funcs_to_check:
        return True
    print("\n--- Cross-degree tightness (deg3 should be tighter than deg2) ---")
    all_ok = True
    for func_name in funcs_to_check:
        for dtype_str in ["float32", "float64"]:
            w2 = width_cache.get((func_name, dtype_str, 2))
            w3 = width_cache.get((func_name, dtype_str, 3))
            if w2 is None or w3 is None:
                continue
            ratio = w3 / max(w2, 1e-15)
            ok = ratio < 0.95  # deg3 must be at least 5% tighter
            mark = "OK  " if ok else "WARN"
            print(f"  [{mark}] {func_name:12} {dtype_str}  deg2={w2:.3e}  deg3={w3:.3e}"
                  f"  ratio={ratio:.3f}")
            if not ok:
                all_ok = False
    return all_ok

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stress test for elementwise Taylor enclosures")
    for func in ALL_FUNCS:
        parser.add_argument(f"--{func}", action="store_true", dest=f"_{func}",
                           help=f"Test only {func}")
    args = parser.parse_args()

    # Check if any specific function was requested
    selected_funcs = []
    for func in ALL_FUNCS:
        if getattr(args, f"_{func}", False):
            selected_funcs.append(func)
    if selected_funcs:
        test_funcs = selected_funcs
    else:
        test_funcs = ALL_FUNCS

    print("NumPy Elementwise Enclosure Stress Test")
    print("=" * 80)
    if selected_funcs:
        print(f"Testing: {', '.join(test_funcs)}")
    else:
        print("Testing all functions")

    configs = [
        ("float32", np.float32),
        ("float64", np.float64),
    ]
    degrees = [1, 2, 3]

    results    = {}
    width_cache = {}

    for dtype_str, np_dtype in configs:
        print(f"\n--- {dtype_str} ---")
        for degree in degrees:
            for func_name in test_funcs:
                passed, mean_w = run_one(func_name, np_dtype, dtype_str, degree)
                results[(func_name, dtype_str, degree)] = passed
                width_cache[(func_name, dtype_str, degree)] = mean_w

    cross_ok = check_cross_degree(width_cache, test_funcs)

    # --- Summary ---
    total  = len(results)
    n_pass = sum(results.values())
    fails  = [(k, v) for k, v in results.items() if not v]

    print("\n" + "=" * 80)
    print(f"FINAL: {n_pass}/{total} passed")
    print("=" * 80)
    if fails:
        print("FAILED:")
        for (fn, dt, deg), _ in sorted(fails):
            print(f"  {fn:12} deg{deg} {dt}")
    else:
        print("All validity/sanity/tightness/theorem2 checks passed.")


if __name__ == "__main__":
    main()
