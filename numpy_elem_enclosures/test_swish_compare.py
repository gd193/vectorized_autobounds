"""Side-by-side comparison: clean swish_enclosure.py vs. the existing
``elementwise_enclosures.py`` swish, plus a standalone validity / tightness
/ Theorem-2 check on the new implementation.

Run:
    python testing_notebooks/numpy_elem_enclosures/test_swish_compare.py
or from this directory:
    python test_swish_compare.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from swish_enclosure import swish_enclosure as new_swish
from elementwise_enclosures import get_elementwise_enclosures
import test_enclosures as te


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def random_inputs(n_random, np_dtype, seed=42):
    """Mirror test_enclosures.py random domain for swish."""
    (x_lo, x_hi), (w_lo, w_hi) = te.DOMAINS["swish"]
    rng = np.random.default_rng(seed=seed)
    x0 = rng.uniform(x_lo, x_hi, n_random).astype(np_dtype)
    w  = rng.uniform(w_lo, w_hi, n_random).astype(np_dtype)
    return x0, x0 - w, x0 + w


# ---------------------------------------------------------------------------
# Pairwise compare
# ---------------------------------------------------------------------------

def coeff_diffs(c_old, c_new, degree):
    """Return per-column max abs diff and overall max abs diff."""
    assert c_old.shape == c_new.shape, (c_old.shape, c_new.shape)
    diffs = np.abs(c_old.astype(np.float64) - c_new.astype(np.float64))
    cols = ["p0", "p1", "p2"][: degree - 1]
    cols += ["pk_l", "pk_u"]
    per_col = {name: float(np.max(diffs[:, i])) for i, name in enumerate(cols)}
    return per_col, float(np.max(diffs))


# ---------------------------------------------------------------------------
# Pretty printers
# ---------------------------------------------------------------------------

def fmt_diffs(per_col):
    return ", ".join(f"{k}={v:.2e}" for k, v in per_col.items())


def print_header(title):
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}")


# ---------------------------------------------------------------------------
# Section 1 — agreement on random inputs
# ---------------------------------------------------------------------------

def section_random_agreement():
    print_header("1. Random-input agreement (5000 inputs per cell)")
    print(f"{'dtype':8s} {'deg':>3s}  {'max_abs_diff':>13s}  per-coefficient diffs")
    print("-" * 76)

    n = 5000
    fail_any = False
    for dtype_str, np_dtype in [("float32", np.float32),
                                 ("float64", np.float64)]:
        for degree in (1, 2, 3):
            x0, al, au = random_inputs(n, np_dtype)
            old = get_elementwise_enclosures(degree)["swish"](x0, al, au)
            new = new_swish(x0, al, au, degree)
            per_col, max_diff = coeff_diffs(old, new, degree)

            # Accept fp64 → diffs near 0; fp32 → diffs at ulp scale
            tol = 1e-12 if dtype_str == "float64" else 1e-5
            ok = max_diff <= tol
            mark = "OK" if ok else "DIFF"
            print(f"{dtype_str:8s} {degree:>3d}  {max_diff:>13.3e}  "
                  f"{fmt_diffs(per_col)}  [{mark}]")
            if not ok:
                fail_any = True
    return fail_any


# ---------------------------------------------------------------------------
# Section 2 — agreement on edge cases (kinks, saturation, near-eps widths)
# ---------------------------------------------------------------------------

def section_edge_agreement():
    print_header("2. Edge cases (TASK.md kinks + saturation + near-eps widths)")
    print(f"{'dtype':8s} {'deg':>3s} {'set':>9s}  {'max_abs_diff':>13s}  detail")
    print("-" * 76)

    for dtype_str, np_dtype in [("float32", np.float32),
                                 ("float64", np.float64)]:
        for degree in (1, 2, 3):
            for set_name, mk in [("standard", te.make_edge_cases),
                                  ("near-eps", te.make_near_eps_cases)]:
                x0, al, au = mk("swish", np_dtype)
                old = get_elementwise_enclosures(degree)["swish"](x0, al, au)
                new = new_swish(x0, al, au, degree)
                per_col, max_diff = coeff_diffs(old, new, degree)
                print(f"{dtype_str:8s} {degree:>3d} {set_name:>9s}  "
                      f"{max_diff:>13.3e}  {fmt_diffs(per_col)}")


# ---------------------------------------------------------------------------
# Section 3 — standalone validity / tightness / Theorem 2 on the new impl
# ---------------------------------------------------------------------------

def section_standalone_checks():
    """Mirror the pass criteria of test_enclosures.py exactly:
    validity + sanity + Theorem 2 + NaN/Inf are hard failures; tightness is
    informational only (WARN, not FAIL)."""
    print_header("3. Validity / Theorem 2 / NaN-Inf  (HARD)  + tightness  (warn)")
    print(f"{'dtype':8s} {'deg':>3s}  {'viol':>10s}  {'tightness':>10s}  "
          f"{'thm2_abs':>10s}  status")
    print("-" * 76)

    n_random = 5000
    fail_any = False
    for dtype_str, np_dtype in [("float32", np.float32),
                                 ("float64", np.float64)]:
        for degree in (1, 2, 3):
            x0, al, au = random_inputs(n_random, np_dtype)
            coeffs = new_swish(x0, al, au, degree)

            viol, _, _ = te.check_validity("swish", x0, al, au, coeffs, degree)
            inv_count = te.check_sanity(coeffs, degree)
            _ok_t, excess, _ = te.check_tightness(
                "swish", x0, al, au, coeffs, degree, dtype_str)
            abs_err, _ = te.check_theorem2(
                "swish", x0, al, au, coeffs, degree, dtype_str)
            t2_str = f"{abs_err:.2e}" if abs_err is not None else "    n/a"
            nan_inf = bool(np.isnan(coeffs).any() or np.isinf(coeffs).any())

            v_tol = te.VALIDITY_TOL[dtype_str]
            t2_tol = 1e-4 if dtype_str == "float32" else 1e-9
            hard_ok = (viol <= v_tol) and (inv_count == 0) and not nan_inf and (
                abs_err is None or abs_err <= t2_tol)
            mark = "OK" if hard_ok else "FAIL"
            print(f"{dtype_str:8s} {degree:>3d}  {viol:>10.2e}  "
                  f"{excess:>10.4f}  {t2_str:>10s}  [{mark}]")
            if not hard_ok:
                fail_any = True
    return fail_any


# ---------------------------------------------------------------------------
# Section 4 — head-to-head tightness ratio
# ---------------------------------------------------------------------------

def section_tightness_ratio():
    """Compare reported widths between old and new implementations."""
    print_header("4. Width comparison (mean reported width per cell)")
    print(f"{'dtype':8s} {'deg':>3s}  {'old_width':>13s}  {'new_width':>13s}  "
          f"{'new/old':>8s}")
    print("-" * 76)

    n_random = 5000
    for dtype_str, np_dtype in [("float32", np.float32),
                                 ("float64", np.float64)]:
        for degree in (1, 2, 3):
            x0, al, au = random_inputs(n_random, np_dtype)
            old = get_elementwise_enclosures(degree)["swish"](x0, al, au)
            new = new_swish(x0, al, au, degree)
            old_pk_l, old_pk_u = te.extract_pk(old, degree)
            new_pk_l, new_pk_u = te.extract_pk(new, degree)
            old_w = float(np.mean(old_pk_u - old_pk_l))
            new_w = float(np.mean(new_pk_u - new_pk_l))
            ratio = new_w / max(old_w, 1e-30)
            print(f"{dtype_str:8s} {degree:>3d}  {old_w:>13.3e}  "
                  f"{new_w:>13.3e}  {ratio:>8.4f}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    fail = False
    fail |= section_random_agreement()
    section_edge_agreement()                  # informational
    fail |= section_standalone_checks()
    section_tightness_ratio()                 # informational

    print("\n" + "=" * 76)
    print("ALL CHECKS PASS" if not fail else "AT LEAST ONE CHECK FAILED")
    print("=" * 76)
    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()
