"""Validity + bench for the @jax.jit'd TinyNN pipeline.

Compares against ab.taylor_bounds(use_warp=True) (today's 71-launch
post-Fix-B baseline) and use_warp=False (pure-JAX SIMT).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

import jax
import jax.numpy as jnp
jax.devices()
import numpy as np
import warp as wp
wp.init()

sys.path.insert(0, os.path.dirname(__file__))
from measure_hlo_boundaries import init_params, net
from test_tinynn_pipeline import validity_check  # reuse the validity sampler

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.warp_kernels.fused_neural_field_tc.tinynn_pipeline_jit import (
    prepare_weights_tinynn_jit, fused_taylor_bounds_tinynn_jit,
)


def bench(fn, iters=20, warmup=3):
    for _ in range(warmup):
        r = fn(); jax.block_until_ready(r)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    jax.block_until_ready(r)
    wp.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depths", type=int, nargs="+", default=[3, 5, 9])
    p.add_argument("--validity-batches", type=int, nargs="+", default=[32])
    p.add_argument("--bench-batches", type=int, nargs="+",
                   default=[1024, 4096, 16384, 65536, 262144])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--skip-validity", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args()

    d_hidden = 32
    tr = Interval(lower=jnp.array([-0.05] * 3, jnp.float32),
                  upper=jnp.array([0.05] * 3, jnp.float32))
    all_ok = True

    if not args.skip_validity:
        print("--- validity (vs sampled MLP outputs) ---")
        print(f"{'case':<14s}  {'max_viol':>10s}  {'viol/total':>14s}  verdict")
        for depth in args.depths:
            layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
            for batch in args.validity_batches:
                for seed in args.seeds:
                    params = init_params(layer_sizes, jax.random.PRNGKey(seed))
                    rng = np.random.default_rng(seed + 1000)
                    x0 = rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32)
                    w = prepare_weights_tinynn_jit(params, depth)
                    tgt = fused_taylor_bounds_tinynn_jit(w, x0, tr, batch, depth)
                    max_viol, n_viol, n_s = validity_check(
                        params, x0, tr, tgt, samples=200,
                        rng_seed=seed * 100 + 1,
                    )
                    ok = n_viol == 0
                    all_ok = all_ok and ok
                    verdict = "[PASS]" if ok else "[FAIL]"
                    tag = f"D{depth}_B{batch}_s{seed}"
                    print(f"  {tag:<12s}  {max_viol:>10.2e}  {n_viol:>4d}/{n_s:<8d}  {verdict}")

    if not args.skip_bench:
        print("\n--- bench ---")
        print(f"{'depth':>5s}  {'batch':>7s}  {'tinynn_jit':>11s}  {'use_warp=T':>11s}  {'speedup':>8s}")
        for depth in args.depths:
            layer_sizes = [3] + [d_hidden] * (depth - 1) + [1]
            params = init_params(layer_sizes, jax.random.PRNGKey(0))
            for batch in args.bench_batches:
                rng = np.random.default_rng(1000)
                x0 = rng.uniform(-1.0, 1.0, (batch, 3)).astype(np.float32)
                w = prepare_weights_tinynn_jit(params, depth)
                def fn_tn():
                    return fused_taylor_bounds_tinynn_jit(w, x0, tr, batch, depth)
                t_tn = bench(fn_tn)

                bound_T = ab.taylor_bounds(lambda x: net(params, x), 2, False, use_warp=True)
                jitted_T = jax.jit(jax.vmap(bound_T, in_axes=(0, None, None)))
                def fn_T():
                    return jitted_T(jnp.asarray(x0), tr, None)
                t_T = bench(fn_T)

                ratio = t_T / t_tn if t_tn > 0 else 0
                tag = f"{batch:>7d}"
                print(f"  {depth:>5d}  {tag}  {t_tn:>9.1f}µs  {t_T:>9.1f}µs  {ratio:>6.2f}x")

    print()
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
