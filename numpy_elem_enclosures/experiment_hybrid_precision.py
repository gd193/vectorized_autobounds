"""Experiment: simulate fp64-compose-inside-fp32-storage and measure
the per-K validity-gap improvement vs pure-fp32 compose.

Three storage/compute modes:
  - "fp32_native": store fp32, compute fp32  (current GPU pipeline)
  - "fp32_hybrid": store fp32, compute fp64  (proposed change)
  - "fp64_native": store fp64, compute fp64  (ground-truth reference)

Runs a multi-layer ``y_k = softplus(a_k y_{k-1} + b_k)`` chain matching the
depth/radius regime of the bunny test (depth 3, r ∈ {0.005, 0.02, 0.05}),
plus deeper variants (K up to 10) to check whether the hybrid mode pushes
the validity-gap cliff out as predicted (~30× per layer).

Headline metric: ``fp32_native_viol / fp32_hybrid_viol`` — the predicted
~30× tightening at small radii and depth.

Usage:
    python experiment_hybrid_precision.py            # full grid (~30s)
    python experiment_hybrid_precision.py --quick    # small grid (~5s)
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from elementwise_enclosures import get_elementwise_enclosures


# ---------------------------------------------------------------------------
# Truth — pure scalar softplus chain in float64
# ---------------------------------------------------------------------------

def _softplus64(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def true_chain(x: np.ndarray, a, b):
    y = x.astype(np.float64)
    for k in range(len(a)):
        y = _softplus64(a[k] * y + b[k])
    return y


# ---------------------------------------------------------------------------
# Polynomial enclosure with separate storage / compute precision
# ---------------------------------------------------------------------------

class P2:
    """Degree-2 enclosure: y(u) ∈ p0 + p1·u + [pk_l, pk_u]·u² over u ∈ [-r, r].

    Storage precision (`dtype`) is what each field is stored as. Compute
    precision (`compute_dtype`) is what arithmetic is done in. Operations
    cast in/out as needed to simulate fp64-compute-inside-fp32-storage.
    """
    __slots__ = ("p0", "p1", "pk_l", "pk_u", "r", "dtype", "compute_dtype")

    def __init__(self, p0, p1, pk_l, pk_u, r, *, dtype, compute_dtype):
        # Cast to storage dtype on construction
        self.p0   = dtype(p0)
        self.p1   = dtype(p1)
        self.pk_l = dtype(pk_l)
        self.pk_u = dtype(pk_u)
        self.r    = dtype(r)
        self.dtype = dtype
        self.compute_dtype = compute_dtype

    @classmethod
    def identity(cls, x0, r, *, dtype, compute_dtype):
        return cls(x0, 1.0, 0.0, 0.0, r, dtype=dtype, compute_dtype=compute_dtype)

    def affine(self, a_val, b_val):
        cd = self.compute_dtype
        a = cd(a_val); b = cd(b_val)
        p0 = cd(self.p0); p1 = cd(self.p1)
        pk_l = cd(self.pk_l); pk_u = cd(self.pk_u)
        new_p0 = a * p0 + b
        new_p1 = a * p1
        if a >= 0:
            new_pk_l = a * pk_l
            new_pk_u = a * pk_u
        else:
            new_pk_l = a * pk_u
            new_pk_u = a * pk_l
        return P2(new_p0, new_p1, new_pk_l, new_pk_u, self.r,
                  dtype=self.dtype, compute_dtype=cd)


def trust_region_tight(p: P2, n_samples: int = 1024):
    """Direct evaluation at many u in [-r, r], min/max sign-aware."""
    cd = p.compute_dtype
    r = cd(p.r)
    us = np.linspace(-r, r, n_samples).astype(cd)
    real_part = cd(p.p0) + cd(p.p1) * us
    u2 = us * us
    lo_arr = real_part + cd(p.pk_l) * u2
    hi_arr = real_part + cd(p.pk_u) * u2
    return float(np.min(lo_arr)), float(np.max(hi_arr))


# ---------------------------------------------------------------------------
# Compose with elementwise softplus, supporting separate compute precision
# ---------------------------------------------------------------------------

def compose_softplus_p2(p: P2, softplus_enc_fn):
    """Substitute inner polynomial p into outer softplus Taylor expansion.

    All polynomial-substitution arithmetic is done in p.compute_dtype.
    The output is cast back to p.dtype for storage. The elementwise enclosure
    is called with arrays in p.compute_dtype.
    """
    cd = p.compute_dtype

    # Trust region in compute precision
    arg_lo, arg_hi = trust_region_tight(p)
    x0_new = cd(p.p0)
    arg_lo = cd(min(arg_lo, float(x0_new) - 1e-15))
    arg_hi = cd(max(arg_hi, float(x0_new) + 1e-15))

    # Call elementwise enclosure with compute-precision arrays
    coeffs = softplus_enc_fn(np.array([x0_new], dtype=cd),
                              np.array([arg_lo], dtype=cd),
                              np.array([arg_hi], dtype=cd))
    m0   = cd(coeffs[0, 0])
    m1   = cd(coeffs[0, 1])
    mk_l = cd(coeffs[0, 2])
    mk_u = cd(coeffs[0, 3])

    # Inner polynomial coefficients in compute precision
    q1 = cd(p.p1)
    ql = cd(p.pk_l)
    qu = cd(p.pk_u)
    r  = cd(p.r)

    out_p0 = m0
    out_p1 = m1 * q1

    # u²-coefficient interval contributions:
    # 1.  m1 * [ql, qu]                       — at u² directly
    a_lo = m1 * ql; a_hi = m1 * qu
    if m1 < 0:
        a_lo, a_hi = a_hi, a_lo

    # 2.  [mk_l, mk_u] * q1²                  — at u² directly
    q1_sq = q1 * q1
    b_lo = mk_l * q1_sq; b_hi = mk_u * q1_sq

    # 3.  [mk_l, mk_u] * 2·q1·[ql, qu]·u³     — fold to u² × ±r
    def interval_mul(al, au, bl, bu):
        cands = [al*bl, al*bu, au*bl, au*bu]
        return min(cands), max(cands)
    inner_l, inner_u = interval_mul(2.0 * q1, 2.0 * q1, ql, qu)
    u3_l, u3_u = interval_mul(mk_l, mk_u, inner_l, inner_u)
    u3_mag = max(abs(u3_l), abs(u3_u))
    c_lo = -u3_mag * r
    c_hi = +u3_mag * r

    # 4.  [mk_l, mk_u] * [ql, qu]² · u⁴       — fold to u² × ±r²
    if ql <= 0 <= qu:
        qsq_l, qsq_u = 0.0, max(ql*ql, qu*qu)
    elif ql > 0:
        qsq_l, qsq_u = ql*ql, qu*qu
    else:
        qsq_l, qsq_u = qu*qu, ql*ql
    u4_l, u4_u = interval_mul(mk_l, mk_u, cd(qsq_l), cd(qsq_u))
    u4_mag = max(abs(u4_l), abs(u4_u))
    d_lo = -u4_mag * r * r
    d_hi = +u4_mag * r * r

    out_pk_l = a_lo + b_lo + c_lo + d_lo
    out_pk_u = a_hi + b_hi + c_hi + d_hi

    # Cast to storage dtype on output
    return P2(out_p0, out_p1, out_pk_l, out_pk_u, p.r,
              dtype=p.dtype, compute_dtype=cd)


# ---------------------------------------------------------------------------
# Run a chain in a given (storage, compute) precision configuration
# ---------------------------------------------------------------------------

def run_chain(x0, r, a, b, *, storage_dtype, compute_dtype, softplus_enc_fn):
    p = P2.identity(x0, r, dtype=storage_dtype, compute_dtype=compute_dtype)
    for k in range(len(a)):
        # Affine cast a, b through storage dtype to mimic GPU read
        # (weights/biases live in storage memory, then get promoted for math)
        a_k = storage_dtype(a[k]); b_k = storage_dtype(b[k])
        p = p.affine(a_k, b_k)
        p = compose_softplus_p2(p, softplus_enc_fn)
    return p


def evaluate_p2(p: P2, x_query, x0):
    """Evaluate the bound at x_query (using compute_dtype for accuracy)."""
    cd = p.compute_dtype
    u = cd(x_query) - cd(x0)
    real_part = cd(p.p0) + cd(p.p1) * u
    u2 = u * u
    lo = real_part + cd(p.pk_l) * u2
    hi = real_part + cd(p.pk_u) * u2
    return float(lo), float(hi)


def measure_validity(p: P2, x0, a, b, n_samples=4096, seed=0):
    rng = np.random.default_rng(seed * 31 + 11)
    xs = rng.uniform(x0 - p.r, x0 + p.r, n_samples)
    y_true = true_chain(xs, a, b)
    los = np.empty(n_samples); his = np.empty(n_samples)
    for i, x in enumerate(xs):
        los[i], his[i] = evaluate_p2(p, x, x0)
    raw_below = float(np.max(np.maximum(los - y_true, 0.0)))
    raw_above = float(np.max(np.maximum(y_true - his, 0.0)))
    return raw_below, raw_above


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def make_chain_params(K: int, seed: int, sigma: float = 0.7):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, sigma, K).astype(np.float64)
    b = rng.normal(0.0, sigma, K).astype(np.float64)
    return a, b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        Ks = [3, 7]
        radii = [0.005, 0.05]
        seeds = [0, 1]
    else:
        Ks = [3, 5, 7, 10]
        radii = [0.005, 0.02, 0.05, 0.2]
        seeds = [0, 1, 2, 3, 4]

    x0 = 0.0
    softplus_enc = get_elementwise_enclosures(degree=2)["softplus"]

    print(f"{'K':>3s} {'r':>6s} {'seed':>4s}  "
          f"{'W_64':>11s} {'W_32n':>11s} {'W_32h':>11s}  "
          f"{'viol_64':>10s} {'viol_32n':>10s} {'viol_32h':>10s}  "
          f"{'speedup_n→h':>11s}")
    print("-" * 110)

    agg = {(K, r): [] for K in Ks for r in radii}
    for K in Ks:
        for r in radii:
            for seed in seeds:
                a, b = make_chain_params(K, seed)

                # Mode A: pure fp64 (reference)
                p64 = run_chain(x0, r, a, b,
                                storage_dtype=np.float64,
                                compute_dtype=np.float64,
                                softplus_enc_fn=softplus_enc)
                # Mode B: fp32 native (current GPU)
                p32n = run_chain(np.float32(x0), np.float32(r), a, b,
                                 storage_dtype=np.float32,
                                 compute_dtype=np.float32,
                                 softplus_enc_fn=softplus_enc)
                # Mode C: fp32 storage, fp64 compute (proposed)
                p32h = run_chain(np.float32(x0), np.float32(r), a, b,
                                 storage_dtype=np.float32,
                                 compute_dtype=np.float64,
                                 softplus_enc_fn=softplus_enc)

                lo64, hi64 = evaluate_p2(p64,  x0 + r, x0)
                lo32n, hi32n = evaluate_p2(p32n, x0 + r, x0)
                lo32h, hi32h = evaluate_p2(p32h, x0 + r, x0)
                w64  = hi64  - lo64
                w32n = hi32n - lo32n
                w32h = hi32h - lo32h

                v64_b, v64_a = measure_validity(p64,  x0, a, b)
                v32n_b, v32n_a = measure_validity(p32n, x0, a, b)
                v32h_b, v32h_a = measure_validity(p32h, x0, a, b)
                v64  = max(v64_b,  v64_a)
                v32n = max(v32n_b, v32n_a)
                v32h = max(v32h_b, v32h_a)

                speedup = v32n / max(v32h, 1e-30)

                print(f"{K:>3d} {r:>6.3f} {seed:>4d}  "
                      f"{w64:>11.3e} {w32n:>11.3e} {w32h:>11.3e}  "
                      f"{v64:>10.2e} {v32n:>10.2e} {v32h:>10.2e}  "
                      f"{speedup:>11.2f}x")

                agg[(K, r)].append((v32n, v32h, v64))

    print("\n" + "=" * 110)
    print("Aggregate (median over seeds): hybrid validity-gap reduction vs native fp32")
    print("=" * 110)
    print(f"{'K':>3s} {'r':>6s}  {'med_v32n':>11s} {'med_v32h':>11s}  "
          f"{'reduction (n/h)':>16s}")
    for K in Ks:
        for r in radii:
            rows = agg[(K, r)]
            v32n_med = np.median([row[0] for row in rows])
            v32h_med = np.median([row[1] for row in rows])
            ratio = v32n_med / max(v32h_med, 1e-30)
            print(f"{K:>3d} {r:>6.3f}  {v32n_med:>11.3e} {v32h_med:>11.3e}  "
                  f"{ratio:>16.2f}x")

    print("\nINTERPRETATION:")
    print("  - reduction (n/h) = how much smaller the validity gap becomes when")
    print("    moving from pure-fp32 compose to hybrid (fp64-compute-inside-fp32-store).")
    print("  - Predicted: ~10-100x at small r and depth K (where the cliff matters).")
    print("  - If <2x: fp64-compute is not actually the bottleneck, look elsewhere.")
    print("  - If >5x: the proposed GPU change would meaningfully tighten bounds.")


if __name__ == "__main__":
    main()
