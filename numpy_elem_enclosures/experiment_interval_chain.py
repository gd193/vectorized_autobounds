"""Interval-propagation experiment: does tighter elementwise enclosure
compound across K swish(affine(...)) steps?

This is *interval propagation* (not Taylor-polynomial compose). At each
step we maintain the interval [lo, hi] of y_k(x) over x ∈ [x0-r, x0+r].
The elementwise-enclosure step uses MVT or Cheb to bound swish over
[a_k*lo + b_k, a_k*hi + b_k]. The Taylor expansion is evaluated at the
corner of the input interval (where the bound is widest) to extract the
new [lo, hi] for the next layer.

This tests cleanly whether *tighter elementwise* (Cheb's strength)
compounds, dilutes, or saturates across K layers. It's NOT a full
polynomial-compose test — that requires more bookkeeping — but it's the
right starting point for the qualitative question.

Usage:
    python experiment_interval_chain.py            # full grid
    python experiment_interval_chain.py --quick    # small grid
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from swish_enclosure import swish_enclosure as swish_mvt
from swish_enclosure_cheb import swish_enclosure_cheb as swish_cheb_raw


def _swish_scalar(x):
    """True scalar swish for ground truth."""
    return x * (1.0 / (1.0 + np.exp(-x)))


def _evaluate_enclosure_over_interval(coeffs, x0, lo, hi, degree, n_samples=257):
    """Sample the Taylor enclosure at many points in [lo, hi] and return
    the (lo_bound, hi_bound) of the bound itself. Vectorised over x0."""
    n = x0.shape[0]
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = lo[:, None] + ts[None, :] * (hi - lo)[:, None]   # (n, S)
    dx = xs - x0[:, None]
    p0 = coeffs[:, 0:1]
    if degree == 1:
        pk_l, pk_u = coeffs[:, 1:2], coeffs[:, 2:3]
        b1 = p0 + pk_l * dx
        b2 = p0 + pk_u * dx
    elif degree == 2:
        p1 = coeffs[:, 1:2]; pk_l = coeffs[:, 2:3]; pk_u = coeffs[:, 3:4]
        base = p0 + p1 * dx
        b1 = base + pk_l * dx**2
        b2 = base + pk_u * dx**2
    else:  # degree == 3
        p1 = coeffs[:, 1:2]; p2 = coeffs[:, 2:3]
        pk_l = coeffs[:, 3:4]; pk_u = coeffs[:, 4:5]
        base = p0 + p1 * dx + p2 * dx**2
        b1 = base + pk_l * dx**3
        b2 = base + pk_u * dx**3
    lower = np.minimum(b1, b2)
    upper = np.maximum(b1, b2)
    return lower.min(axis=1), upper.max(axis=1)


def propagate_chain(lo: np.ndarray, hi: np.ndarray, a: np.ndarray, b: np.ndarray,
                    degree: int, swish_enc_fn):
    """Apply K layers and return final (lo, hi) intervals."""
    for k in range(len(a)):
        # Affine
        ak, bk = a[k], b[k]
        if ak >= 0:
            lo, hi = ak * lo + bk, ak * hi + bk
        else:
            lo, hi = ak * hi + bk, ak * lo + bk
        # Swish enclosure with x0 at midpoint of [lo, hi]
        x0_mid = 0.5 * (lo + hi)
        # Guard against zero-width intervals (would NaN the ratio)
        is_zero = (hi - lo) < 1e-15
        eps = 1e-15
        lo_safe = np.where(is_zero, lo - eps, lo)
        hi_safe = np.where(is_zero, hi + eps, hi)
        coeffs = swish_enc_fn(x0_mid, lo_safe, hi_safe, degree)
        lo, hi = _evaluate_enclosure_over_interval(coeffs, x0_mid, lo_safe, hi_safe, degree)
    return lo, hi


def true_chain(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64)
    for k in range(len(a)):
        z = a[k] * y + b[k]
        y = _swish_scalar(z)
    return y


def make_chain_params(K: int, seed: int, sigma: float = 0.7):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, sigma, K)
    b = rng.normal(0.0, sigma, K)
    return a, b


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

    x0_val = 0.0

    def cheb_backend(x0, al, au, deg):
        return swish_cheb_raw(x0, al, au, deg, n_nodes=24, tail_safety=2.0)

    print(f"{'deg':>3s} {'r':>5s} {'K':>3s} {'seed':>4s}  "
          f"{'W_mvt':>10s} {'W_cheb':>10s}  {'ratio':>6s}  "
          f"{'viol_mvt':>10s} {'viol_cheb':>10s}")
    print("-" * 100)

    agg_ratio = {(deg, K): [] for deg in degrees for K in Ks}
    fail_cells = []

    for degree in degrees:
        for r in radii:
            for K in Ks:
                for seed in seeds:
                    a, b = make_chain_params(K, seed=seed)
                    x0 = np.array([x0_val])
                    lo0 = np.array([x0_val - r])
                    hi0 = np.array([x0_val + r])

                    lo_m, hi_m = propagate_chain(lo0.copy(), hi0.copy(), a, b, degree, swish_mvt)
                    lo_c, hi_c = propagate_chain(lo0.copy(), hi0.copy(), a, b, degree, cheb_backend)

                    w_m = float(hi_m[0] - lo_m[0])
                    w_c = float(hi_c[0] - lo_c[0])
                    ratio = w_c / max(w_m, 1e-30)

                    # Validity: sample 1024 points, check containment
                    rng = np.random.default_rng(seed * 13 + 7)
                    xs = rng.uniform(x0_val - r, x0_val + r, 1024)
                    y_true = true_chain(xs, a, b)
                    viol_m = max(float(np.max(np.maximum(lo_m[0] - y_true, 0))),
                                 float(np.max(np.maximum(y_true - hi_m[0], 0))))
                    viol_c = max(float(np.max(np.maximum(lo_c[0] - y_true, 0))),
                                 float(np.max(np.maximum(y_true - hi_c[0], 0))))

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
    print("Aggregate width_cheb / width_mvt  (median over seeds × radii)")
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
        print(f"\nWARNING: {len(fail_cells)} invalid bound cells (excluded from verdict)")
        for d, r, K, s, vm, vc in fail_cells[:10]:
            print(f"  deg={d} r={r} K={K} seed={s}  viol_mvt={vm:.2e} viol_cheb={vc:.2e}")
        if len(fail_cells) > 10:
            print(f"  ... and {len(fail_cells) - 10} more")


if __name__ == "__main__":
    main()
