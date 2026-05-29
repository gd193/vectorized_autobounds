"""Experiment: measure the two slack levers in multi-layer compose chains.

  1. **Trust-region propagation looseness**: for an inner polynomial
     ``p(u) = Σ aᵢ uⁱ`` over ``u ∈ [-r, r]``, the two ways to bound its range
     are (a) the independent-coefficient bound ``Σ |aᵢ| rⁱ`` and (b) the
     analytical / sampled bound that respects sign correlation between
     coefficients. (b) is tighter; the question is by how much, and how it
     compounds across K layers.

  2. **Round-to-nearest compose drift**: fp32 round-to-nearest interval
     arithmetic shrinks intervals by O(ulp) per op. We measure how much
     the fp32 bound has drifted *into* the true range as a function of
     chain depth K, vs an fp64 reference.

Hand-coded N=2 (degree-2 Taylor) polynomial compose engine for a 1-D
``y_k = swish(a_k y_{k-1} + b_k)`` chain — single trial at a time, no
batching, so the code is transparent.

Usage:
    python experiment_loose_levers.py            # full grid
    python experiment_loose_levers.py --quick    # small grid
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from swish_enclosure import swish_enclosure as swish_mvt


# ---------------------------------------------------------------------------
# Truth — pure scalar swish chain in float64
# ---------------------------------------------------------------------------

def true_chain(x: np.ndarray, a, b):
    y = x.astype(np.float64)
    for k in range(len(a)):
        z = a[k] * y + b[k]
        y = z * (1.0 / (1.0 + np.exp(-z)))
    return y


# ---------------------------------------------------------------------------
# N=2 polynomial enclosure: y(u) ∈ p0 + p1·u + [pk_l, pk_u]·u² for u ∈ [-r, r]
# ---------------------------------------------------------------------------

class P2:
    """Single-trial degree-2 polynomial enclosure in u = x - x0."""
    __slots__ = ("p0", "p1", "pk_l", "pk_u", "r", "dtype")

    def __init__(self, p0, p1, pk_l, pk_u, r, dtype=np.float64):
        self.p0   = dtype(p0)
        self.p1   = dtype(p1)
        self.pk_l = dtype(pk_l)
        self.pk_u = dtype(pk_u)
        self.r    = dtype(r)
        self.dtype = dtype

    @classmethod
    def identity(cls, x0, r, dtype=np.float64):
        """y = x.  In u-form: y(u) = x0 + 1·u + 0·u²."""
        return cls(p0=x0, p1=dtype(1.0), pk_l=dtype(0.0), pk_u=dtype(0.0),
                   r=r, dtype=dtype)

    def affine(self, a, b):
        """y → a·y + b. Sign-aware swap on pk_l/pk_u when a < 0."""
        a = self.dtype(a); b = self.dtype(b)
        new_p0 = a * self.p0 + b
        new_p1 = a * self.p1
        if a >= 0:
            return P2(new_p0, new_p1, a * self.pk_l, a * self.pk_u, self.r, self.dtype)
        return P2(new_p0, new_p1, a * self.pk_u, a * self.pk_l, self.r, self.dtype)


# ---------------------------------------------------------------------------
# Trust-region computation: two methods
# ---------------------------------------------------------------------------

def trust_region_loose(p: P2):
    """Σ |coef_i| · r^i — treats every coefficient as independently worst-case.

    For p(u) = p0 + p1·u + [pk_l, pk_u]·u² over u ∈ [-r, r]:
      width = 2·|p1|·r + (max(|pk_l|, |pk_u|) - min(pk_l, pk_u))·r² + ...

    We compute lo/hi separately:
      lo = p0 - |p1|·r + min(pk_l, 0)·r² + max(pk_u, 0)·??  -- actually
    The tightest "independent" bound treats each term's range:
      term0: [p0, p0]
      term1: [-|p1|·r, +|p1|·r]
      term2: [min(pk_l·r², 0), max(pk_u·r², 0)] when r²≥0 (always)
             = [pk_l·r², pk_u·r²]   (since r²≥0)
    Then independent sum:
      lo = p0 - |p1|·r + pk_l·r²
      hi = p0 + |p1|·r + pk_u·r²
    """
    r = p.r
    a1 = abs(p.p1)
    return p.p0 - a1 * r + p.pk_l * r * r, p.p0 + a1 * r + p.pk_u * r * r


def trust_region_tight(p: P2, n_samples: int = 1024):
    """Direct evaluation at uniform samples, taking min/max sign-aware on
    the interval portion.

    For each u in a dense grid, evaluate
      lo(u) = p0 + p1·u + (pk_l if u²·... else pk_u)·u²
      hi(u) = p0 + p1·u + (pk_u if u²·... else pk_l)·u²
    take min(lo) over u for tight lo, max(hi) over u for tight hi.
    """
    r = p.r
    us = np.linspace(-r, r, n_samples).astype(p.dtype)
    real_part = p.p0 + p.p1 * us
    u2 = us * us
    # u² ≥ 0 always, so: lo contribution = pk_l·u², hi contribution = pk_u·u²
    lo_arr = real_part + p.pk_l * u2
    hi_arr = real_part + p.pk_u * u2
    return float(np.min(lo_arr)), float(np.max(hi_arr))


# ---------------------------------------------------------------------------
# Compose: substitute inner P2 q(u) into outer swish Taylor (m0, m1, mk_l, mk_u)
# anchored at v = y - x0_new where x0_new = q(0) = q.p0 (so q(u) - q.p0 has
# zero constant term).
# ---------------------------------------------------------------------------

def compose_swish_p2(p: P2, swish_enc_fn, trust_region_fn):
    """Apply swish elementwise enclosure on top of inner polynomial p.

    Steps:
      1. arg_range = trust_region_fn(p)  — the input range to swish
      2. x0_new = p.p0 = p evaluated at u=0
      3. (m0, m1, mk_l, mk_u) = swish enclosure at (x0_new, lo, hi, deg=2)
      4. q(u) = p(u) - x0_new = p1·u + [pk_l, pk_u]·u²
      5. swish(p(u)) = m0 + m1·q(u) + [mk_l, mk_u]·q(u)²
      6. expand q² explicitly, fold u³, u⁴ contributions into the u² interval
         using the same trust_region_fn-style bound (here we just use ±r for
         fold radius — that's the input trust region of u itself).
    """
    arg_lo, arg_hi = trust_region_fn(p)
    x0_new = float(p.p0)
    arg_lo = min(arg_lo, x0_new - 1e-15)
    arg_hi = max(arg_hi, x0_new + 1e-15)

    coeffs = swish_enc_fn(np.array([x0_new]),
                          np.array([arg_lo]), np.array([arg_hi]),
                          2)
    m0   = float(coeffs[0, 0])
    m1   = float(coeffs[0, 1])
    mk_l = float(coeffs[0, 2])
    mk_u = float(coeffs[0, 3])

    dt = p.dtype
    q1 = float(p.p1)
    ql = float(p.pk_l)
    qu = float(p.pk_u)
    r  = float(p.r)

    # Output coefficients (deterministic):
    out_p0 = dt(m0)
    out_p1 = dt(m1 * q1)

    # Output u² interval: accumulate from m0, m1·q, and [mk_l, mk_u]·q²
    # (m0 contributes nothing at deg≥1; constant only.)
    # m1·q at u²: m1·[ql, qu]
    a_lo = m1 * ql; a_hi = m1 * qu
    if m1 < 0:
        a_lo, a_hi = a_hi, a_lo

    # [mk_l, mk_u]·q1² at u²: interval × scalar (q1² always ≥0)
    q1_sq = q1 * q1
    b_lo = mk_l * q1_sq; b_hi = mk_u * q1_sq

    # [mk_l, mk_u] · 2·q1·[ql, qu] at u³ → fold to u² using factor r
    # Compute the u³ coefficient interval:
    #   c = [mk_l, mk_u] × 2·q1 × [ql, qu]
    # Worst-case interval product:
    def interval_mul(al, au, bl, bu):
        cands = [al*bl, al*bu, au*bl, au*bu]
        return min(cands), max(cands)
    inner_l, inner_u = interval_mul(2.0 * q1, 2.0 * q1, ql, qu)   # 2q1 is scalar
    u3_l, u3_u = interval_mul(mk_l, mk_u, inner_l, inner_u)
    # u³ over u ∈ [-r, r]: u³ ranges in [-r³, +r³]. As a coefficient on u²,
    # bounded by ± max(|u3_l|, |u3_u|) · r.
    u3_mag = max(abs(u3_l), abs(u3_u))
    c_lo = -u3_mag * r
    c_hi = +u3_mag * r

    # [mk_l, mk_u] · [ql, qu]² at u⁴ → fold to u² using factor r²
    # [ql, qu]² = [min(ql², qu², 0 if straddle else min...), max(...)]
    # Conservative bound: [-max(|ql|,|qu|)², +max(|ql|,|qu|)²]
    qmag = max(abs(ql), abs(qu))
    qsq_l, qsq_u = (0.0, qmag * qmag) if (ql >= 0 or qu <= 0) else (-qmag*qmag, qmag*qmag)
    # Actually [ql, qu]² when interval includes 0: range is [0, max(ql², qu²)]
    if ql <= 0 <= qu:
        qsq_l, qsq_u = 0.0, max(ql*ql, qu*qu)
    elif ql > 0:
        qsq_l, qsq_u = ql*ql, qu*qu
    else:  # qu < 0
        qsq_l, qsq_u = qu*qu, ql*ql
    u4_l, u4_u = interval_mul(mk_l, mk_u, qsq_l, qsq_u)
    u4_mag = max(abs(u4_l), abs(u4_u))
    d_lo = -u4_mag * r * r
    d_hi = +u4_mag * r * r

    out_pk_l = dt(a_lo + b_lo + c_lo + d_lo)
    out_pk_u = dt(a_hi + b_hi + c_hi + d_hi)

    return P2(out_p0, out_p1, out_pk_l, out_pk_u, p.r, dt)


# ---------------------------------------------------------------------------
# Sample the bound at points in trust region
# ---------------------------------------------------------------------------

def evaluate_p2(p: P2, x_query, x0):
    u = x_query - x0
    real_part = p.p0 + p.p1 * u
    u2 = u * u
    lo = real_part + p.pk_l * u2
    hi = real_part + p.pk_u * u2
    return lo, hi


# ---------------------------------------------------------------------------
# Run a chain in a given dtype with a given trust-region method
# ---------------------------------------------------------------------------

def run_chain(x0, r, a, b, *, dtype, trust_region_fn):
    p = P2.identity(x0=dtype(x0), r=dtype(r), dtype=dtype)
    tr_widths_per_layer = []
    for k in range(len(a)):
        p = p.affine(a[k], b[k])
        tr_lo, tr_hi = trust_region_fn(p)
        tr_widths_per_layer.append(tr_hi - tr_lo)
        p = compose_swish_p2(p, swish_mvt, trust_region_fn)
    return p, tr_widths_per_layer


def make_chain(K, seed, sigma=0.7):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, sigma, K)
    b = rng.normal(0.0, sigma, K)
    return a, b


def measure_validity(p: P2, x0, a, b, n_samples=2048, seed=0):
    rng = np.random.default_rng(seed * 31 + 11)
    xs = rng.uniform(x0 - p.r, x0 + p.r, n_samples)
    y_true = true_chain(xs, a, b)
    los, his = evaluate_p2(p, xs, x0)
    raw_below = float(np.max(np.maximum(los - y_true, 0.0)))
    raw_above = float(np.max(np.maximum(y_true - his, 0.0)))
    return raw_below, raw_above


# ---------------------------------------------------------------------------
# Section 1 — compose-induced widening: bound width vs *true* range of chain
# ---------------------------------------------------------------------------

def true_chain_range(x0, r, a, b, n_samples=4096):
    """Tight oracle for the true range of the chain over [x0-r, x0+r]."""
    xs = np.linspace(x0 - r, x0 + r, n_samples)
    ys = true_chain(xs, a, b)
    return float(ys.max() - ys.min())


def section1_compose_widening_vs_truth(Ks, seeds, x0, r):
    """For each K: ratio of (bound width at corner) to (true range over
    trust region). If this ratio grows with K, compose math is widening
    bounds faster than truth; if it stays constant, compose is approximately
    tight per-step. The comparison uses the *tight* trust-region method
    (sampled), so this isolates the compose-induced widening from
    trust-region looseness."""
    print("\n" + "=" * 96)
    print("SECTION 1: compose-induced widening — bound width / true chain range vs depth K")
    print("=" * 96)
    print(f"{'K':>3s} {'seed':>4s}  {'true_range':>11s} {'bound_width':>11s}  "
          f"{'ratio (loose factor)':>22s}")
    print("-" * 96)

    agg_per_K = {K: [] for K in Ks}
    for K in Ks:
        for seed in seeds:
            a, b = make_chain(K, seed)
            p, _ = run_chain(x0, r, a, b,
                             dtype=np.float64,
                             trust_region_fn=trust_region_tight)
            # Bound width at the boundary (worst case)
            lo, hi = evaluate_p2(p, x0 + r, x0)
            bound_w = float(hi - lo)
            # True range of the chain over the input trust region
            true_w = true_chain_range(x0, r, a, b)
            ratio = bound_w / max(true_w, 1e-30)
            print(f"{K:>3d} {seed:>4d}  {true_w:>11.3e} {bound_w:>11.3e}  "
                  f"{ratio:>22.4f}")
            agg_per_K[K].append(ratio)

    print("\nAggregate loose-factor (bound_w / true_range, median over seeds):")
    print(f"{'K':>3s}  {'median ratio':>14s}  {'min ratio':>10s}  {'max ratio':>10s}")
    for K in Ks:
        rs = agg_per_K[K]
        print(f"{K:>3d}  {np.median(rs):>14.3f}  {np.min(rs):>10.3f}  {np.max(rs):>10.3f}")

    print("\nINTERPRETATION:")
    print("  - ratio = 1.000 means the bound is exactly the true range (no slack).")
    print("  - ratio growing with K means compose math is widening bounds super-")
    print("    linearly relative to the truth (cumulative compose slack).")
    print("  - ratio shrinking with K means the chain is contracting and the")
    print("    bound 'catches up' (depth-dependent, not depth-amplified).")


# ---------------------------------------------------------------------------
# Section 2: fp32 round-to-nearest drift vs depth
# ---------------------------------------------------------------------------

def section2_rounding_drift(Ks, seeds, x0, r):
    print("\n" + "=" * 96)
    print("SECTION 2: fp32 round-to-nearest drift — validity gap as function of depth K")
    print("=" * 96)
    print(f"{'K':>3s} {'seed':>4s}  "
          f"{'W_64':>11s} {'W_32':>11s}  {'fp32_viol_abs':>13s} {'fp32_viol/W64':>14s}  "
          f"{'fp64_viol_abs':>13s}")
    print("-" * 96)

    agg_per_K = {K: [] for K in Ks}
    for K in Ks:
        for seed in seeds:
            a, b = make_chain(K, seed)
            p_64, _ = run_chain(x0, r, a, b,
                                dtype=np.float64,
                                trust_region_fn=trust_region_tight)
            p_32, _ = run_chain(np.float32(x0), np.float32(r),
                                a.astype(np.float32), b.astype(np.float32),
                                dtype=np.float32,
                                trust_region_fn=trust_region_tight)

            l64, h64 = evaluate_p2(p_64, x0 + r, x0)
            l32, h32 = evaluate_p2(p_32, x0 + r, x0)
            w64 = float(h64 - l64)
            w32 = float(h32 - l32)

            below_32, above_32 = measure_validity(p_32, np.float32(x0), a, b)
            below_64, above_64 = measure_validity(p_64, x0, a, b)
            v32 = max(below_32, above_32)
            v64 = max(below_64, above_64)
            v32_rel = v32 / max(w64, 1e-30)

            print(f"{K:>3d} {seed:>4d}  "
                  f"{w64:>11.3e} {w32:>11.3e}  "
                  f"{v32:>13.3e} {v32_rel:>14.4f}  "
                  f"{v64:>13.3e}")
            agg_per_K[K].append((v32, v64, v32_rel))

    print("\nAggregate (median over seeds):")
    print(f"{'K':>3s}  {'fp32_viol_abs':>14s}  {'fp32_viol/W64':>14s}  {'fp64_viol_abs':>14s}")
    for K in Ks:
        rows = agg_per_K[K]
        v32 = np.median([r[0] for r in rows])
        v64 = np.median([r[1] for r in rows])
        rel = np.median([r[2] for r in rows])
        print(f"{K:>3d}  {v32:>14.3e}  {rel:>14.4f}  {v64:>14.3e}")

    print("\nINTERPRETATION:")
    print("  - fp32_viol_abs is the worst-case validity violation in fp32.")
    print("  - fp32_viol/W64 is that violation as a fraction of the (true-scale)")
    print("    bound width — > 1 means fp32 has 'eaten' more than the bound width's")
    print("    worth of validity slack; < 1 means a fraction of the width.")
    print("  - fp64_viol_abs near 0 confirms fp64 with the same algorithm is valid.")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.quick:
        Ks = [1, 3, 7]; seeds = [0, 1]; r = 0.2
    else:
        Ks = [1, 2, 3, 5, 7, 10]; seeds = [0, 1, 2, 3, 4]; r = 0.2
    x0 = 0.0

    section1_compose_widening_vs_truth(Ks, seeds, x0, r)
    section2_rounding_drift(Ks, seeds, x0, r)


if __name__ == "__main__":
    main()
