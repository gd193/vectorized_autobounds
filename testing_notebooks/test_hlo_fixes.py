"""Correctness harness for the HLO-cleanup fixes.

Strategy: snapshot baselines first, then after applying each fix,
re-run and compare against the snapshot.  We're checking that our
*structural* refactor preserves the pipeline's numeric output
(including any pre-existing Warp-vs-JAX precision drift).

Usage:
    # 1. Before any fix, record baselines:
    python testing_notebooks/test_hlo_fixes.py --record

    # 2. After each fix, verify:
    python testing_notebooks/test_hlo_fixes.py
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from measure_hlo_boundaries import build_jitted_bound_fn, init_params, net  # noqa: E402

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval


SNAPSHOT_DIR = "/tmp/bound_snapshots"


def _run_case(depth: int, d_hidden: int, max_degree: int,
               batch: int, seed: int, use_warp: bool):
    """Run the bound fn once, return (real, lo, hi) as numpy arrays.

    Trust region radius is deliberately small (0.05) to keep compose
    numerically stable across depths without exploding; our fix
    targets structure not math, so this is fine.
    """
    import math
    layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
    key = jax.random.PRNGKey(seed)
    params = init_params(layer_sizes, key)
    tr = Interval(
        lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
        upper=jnp.array([0.05, 0.05, 0.05], jnp.float32),
    )
    x0 = jax.random.uniform(jax.random.PRNGKey(seed + 1000),
                            (batch, 3), jnp.float32, -1.0, 1.0)
    bound = ab.taylor_bounds(lambda x: net(params, x),
                             max_degree, False, use_warp=use_warp)
    jitted = jax.jit(jax.vmap(bound, in_axes=(0, None, None)))
    out = jitted(x0, tr, None)
    jax.block_until_ready(out)
    return (
        np.asarray(out.polynomial_enclosure.real_coeffs),
        np.asarray(out.polynomial_enclosure.interval_coeffs.lower),
        np.asarray(out.polynomial_enclosure.interval_coeffs.upper),
    )


def _tag(depth, d_hidden, max_degree, batch, seed, use_warp):
    warp = "W" if use_warp else "J"
    return f"D{depth}_H{d_hidden}_deg{max_degree}_B{batch}_s{seed}_{warp}"


def record_baseline(cases):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    print(f"Recording {len(cases)} baselines to {SNAPSHOT_DIR}")
    for (depth, d_hidden, max_degree, batch, seed, use_warp) in cases:
        tag = _tag(depth, d_hidden, max_degree, batch, seed, use_warp)
        r, lo, hi = _run_case(depth, d_hidden, max_degree, batch, seed, use_warp)
        path = os.path.join(SNAPSHOT_DIR, tag + ".npz")
        np.savez(path, real=r, lo=lo, hi=hi)
        # quick sanity: any NaN in lo/hi?
        n_nan = int(np.isnan(lo).sum() + np.isnan(hi).sum())
        n_inf = int(np.isinf(lo).sum() + np.isinf(hi).sum())
        print(f"  {tag}  real|max|={np.max(np.abs(r)):.3e}  "
              f"lo|max|={np.nanmax(np.abs(lo)):.3e}  "
              f"NaN={n_nan} Inf={n_inf}  → {path}")


def verify(cases, tol_abs=1e-5, tol_rel=1e-4):
    missing = []
    for (depth, d_hidden, max_degree, batch, seed, use_warp) in cases:
        tag = _tag(depth, d_hidden, max_degree, batch, seed, use_warp)
        path = os.path.join(SNAPSHOT_DIR, tag + ".npz")
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        print("ERROR: no baseline recorded. Run with --record first.")
        for m in missing:
            print(f"  missing: {m}")
        return 1

    print(f"Verifying {len(cases)} cases against baseline "
          f"(atol={tol_abs:.0e}, rtol={tol_rel:.0e})")
    all_ok = True
    for (depth, d_hidden, max_degree, batch, seed, use_warp) in cases:
        tag = _tag(depth, d_hidden, max_degree, batch, seed, use_warp)
        path = os.path.join(SNAPSHOT_DIR, tag + ".npz")
        snap = np.load(path)
        r, lo, hi = _run_case(depth, d_hidden, max_degree, batch, seed, use_warp)

        def _diff(a, b):
            if np.any(np.isnan(a)) or np.any(np.isnan(b)):
                # NaN-to-NaN match is considered ok; diff only non-NaN
                mask = ~(np.isnan(a) | np.isnan(b))
                if not mask.any():
                    return 0.0, 0.0
                a, b = a[mask], b[mask]
            ad = float(np.max(np.abs(a - b)))
            rd = float(np.max(np.abs(a - b) / (np.abs(a) + tol_abs)))
            return ad, rd

        ad_r, rd_r = _diff(snap["real"], r)
        ad_l, rd_l = _diff(snap["lo"],   lo)
        ad_h, rd_h = _diff(snap["hi"],   hi)
        ok = max(ad_r, ad_l, ad_h) < tol_abs or max(rd_r, rd_l, rd_h) < tol_rel
        all_ok = all_ok and ok
        verdict = "[PASS]" if ok else "[FAIL]"
        print(f"  {verdict} {tag}  "
              f"real:abs={ad_r:.2e},rel={rd_r:.2e}  "
              f"lo:abs={ad_l:.2e}  hi:abs={ad_h:.2e}")
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true",
                   help="Record baselines (do this BEFORE applying fixes)")
    p.add_argument("--d-hidden", type=int, default=32)
    p.add_argument("--max-degree", type=int, default=2)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()

    depths = [3, 9]
    seeds = [0, 1, 2]
    use_warps = [False, True]

    cases = [(d, args.d_hidden, args.max_degree, args.batch, s, uw)
             for d in depths for s in seeds for uw in use_warps]

    if args.record:
        record_baseline(cases)
        return 0
    return verify(cases)


if __name__ == "__main__":
    sys.exit(main())
