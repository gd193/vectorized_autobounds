"""Multi-step compose experiment: does Cheb tighten elementwise -> tighter
end-to-end after K compose steps?

Builds y_k = swish(a_k y_{k-1} + b_k) for k=1..K, runs both backends
(MVT existing, CHEB new), prints per-cell widths, and a verdict.

Usage:
    python experiment_compose_chain.py            # full grid
    python experiment_compose_chain.py --quick    # small grid
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from swish_enclosure import swish_enclosure as swish_mvt
from swish_enclosure_cheb import swish_enclosure_cheb as swish_cheb_raw
from mini_compose_1d import (
    Poly1DBatch, from_x_in, _affine_with_sign_flip, compose_swish,
    output_range, evaluate_bound, width_at_corner,
)


def make_chain_params(K: int, seed: int, sigma: float = 0.7):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, sigma, K)
    b = rng.normal(0.0, sigma, K)
    return a, b


def run_chain(x0: np.ndarray, r: float, degree: int,
              K: int, a: np.ndarray, b: np.ndarray,
              backend_fn) -> Poly1DBatch:
    """Apply K layers of swish(a_k * y + b_k) starting from y=x."""
    p = from_x_in(x0, r, degree)
    n = x0.shape[0]
    for k in range(K):
        a_arr = np.full(n, a[k])
        b_arr = np.full(n, b[k])
        p = _affine_with_sign_flip(p, a_arr, b_arr)
        p = compose_swish(p, backend_fn)
    return p


# ---------------------------------------------------------------------------
# Validity sampler — applies the actual chain in fp64 and checks containment
# ---------------------------------------------------------------------------

def true_chain_value(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ground truth: apply y_k = swish(a_k y_{k-1} + b_k)."""
    y = x.astype(np.float64)
    for k in range(len(a)):
        z = a[k] * y + b[k]
        y = z * (1.0 / (1.0 + np.exp(-z)))
    return y


def check_validity(p: Poly1DBatch, a, b, n_samples=2048, seed=0):
    """Sample x in trust region, compare bound vs true. Returns max viol."""
    rng = np.random.default_rng(seed)
    n = p.x0.shape[0]
    xs = p.arg_l[:, None] + rng.uniform(0, 1, (n, n_samples)) * (p.arg_u - p.arg_l)[:, None]
    # Evaluate bound at each sample
    lo_arr = np.zeros((n, n_samples))
    hi_arr = np.zeros((n, n_samples))
    for s in range(n_samples):
        lo_arr[:, s], hi_arr[:, s] = evaluate_bound(p, xs[:, s])
    # True values
    true_vals = np.zeros((n, n_samples))
    for s in range(n_samples):
        true_vals[:, s] = true_chain_value(xs[:, s], a, b)
    below = np.maximum(lo_arr - true_vals, 0.0)
    above = np.maximum(true_vals - hi_arr, 0.0)
    return float(np.max(below)), float(np.max(above))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        Ks = [1, 5]
        radii = [0.2]
        degrees = [2, 3]
        seeds = [0]
    else:
        Ks = [1, 2, 3, 5, 7, 10]
        radii = [0.05, 0.2, 0.5]
        degrees = [1, 2, 3]
        seeds = [0, 1, 2]

    # Single-x0 batch — picking 1 x0 per cell so we don't average across
    # different starting points (median over seeds covers stochasticity).
    x0_val = 0.0

    # Bind the Cheb backend with reasonable defaults
    def cheb_backend(x0, al, au, deg):
        return swish_cheb_raw(x0, al, au, deg, n_nodes=24, tail_safety=2.0)

    print(f"{'deg':>3s} {'r':>5s} {'K':>3s} {'seed':>4s}  "
          f"{'W_mvt':>10s} {'W_cheb':>10s}  {'ratio':>6s}  "
          f"{'viol_mvt':>10s} {'viol_cheb':>10s}")
    print("-" * 100)

    # Aggregate by (degree, K) for verdict
    agg_ratio = {(deg, K): [] for deg in degrees for K in Ks}
    fail_cells = []

    for degree in degrees:
        for r in radii:
            for K in Ks:
                for seed in seeds:
                    a, b = make_chain_params(K, seed=seed)
                    x0 = np.array([x0_val])

                    p_mvt  = run_chain(x0, r, degree, K, a, b, swish_mvt)
                    p_cheb = run_chain(x0, r, degree, K, a, b, cheb_backend)

                    w_m = float(width_at_corner(p_mvt)[0])
                    w_c = float(width_at_corner(p_cheb)[0])
                    ratio = w_c / max(w_m, 1e-30)

                    vb_m, va_m = check_validity(p_mvt,  a, b, n_samples=512)
                    vb_c, va_c = check_validity(p_cheb, a, b, n_samples=512)
                    viol_m = max(vb_m, va_m)
                    viol_c = max(vb_c, va_c)

                    fail = (viol_m > 1e-9) or (viol_c > 1e-9)
                    if fail:
                        fail_cells.append((degree, r, K, seed, viol_m, viol_c))

                    print(f"{degree:>3d} {r:>5.2f} {K:>3d} {seed:>4d}  "
                          f"{w_m:>10.3e} {w_c:>10.3e}  {ratio:>6.3f}  "
                          f"{viol_m:>10.2e} {viol_c:>10.2e}"
                          + ("  [FAIL]" if fail else ""))

                    if not fail:
                        agg_ratio[(degree, K)].append(ratio)

    # ---- Aggregate trend table ----
    print("\n" + "=" * 100)
    print("Aggregate ratio_cheb / ratio_mvt  (median over seeds × radii)")
    print("=" * 100)
    print(f"{'deg':>3s}  " + "  ".join(f"{('K=' + str(K)):>8s}" for K in Ks))
    for degree in degrees:
        row = []
        for K in Ks:
            vals = agg_ratio[(degree, K)]
            row.append(np.median(vals) if vals else float('nan'))
        print(f"{degree:>3d}  " + "  ".join(f"{v:>8.3f}" for v in row))

    # ---- Verdict ----
    print("\n" + "=" * 100)
    print("VERDICT")
    print("=" * 100)
    for degree in degrees:
        first = agg_ratio[(degree, Ks[0])]
        last = agg_ratio[(degree, Ks[-1])]
        if not first or not last:
            print(f"deg={degree}: insufficient data")
            continue
        med_first = np.median(first)
        med_last = np.median(last)
        ratio_change = med_last / max(med_first, 1e-30)
        if ratio_change < 0.7:
            verdict = "compounding (ship Cheb)"
        elif ratio_change < 1.3:
            verdict = "constant-factor"
        else:
            verdict = "win dilutes"
        print(f"deg={degree}:  K={Ks[0]} ratio={med_first:.3f}  "
              f"K={Ks[-1]} ratio={med_last:.3f}  "
              f"change={ratio_change:.2f}x  →  {verdict}")

    if fail_cells:
        print("\nWARNING: invalid bounds in cells:")
        for d, r, K, s, vm, vc in fail_cells:
            print(f"  deg={d} r={r} K={K} seed={s}  viol_mvt={vm:.2e} viol_cheb={vc:.2e}")


if __name__ == "__main__":
    main()
