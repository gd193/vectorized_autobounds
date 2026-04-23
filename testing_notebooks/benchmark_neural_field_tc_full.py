"""Full 4-layer MLP forward: TC pipeline vs SIMT-fused vs Option A.

Network: 3→64→64→64→1 swish MLP, max_degree=2 Taylor bounds.

Compare three paths:
    (1) TC pipeline: fused_taylor_bounds_neural_field_tc
        — JAX layer 1 + TC K_B' × 2 + JAX layer 4
    (2) SIMT fused: fused_taylor_bounds_neural_field (fused per-layer SIMT)
    (3) Option A: ab.taylor_bounds(..., use_warp=True)

Reports wall-clock ms/forward across a batch sweep.
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import math
import time
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
import warp as wp

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.warp_kernels.fused_neural_field_tc.neural_field_forward_tc import (
    fused_taylor_bounds_neural_field_tc,
    prepare_weights,
    D_HIDDEN,
)
from jnp_bounds.warp_kernels.fused_neural_field import (
    fused_taylor_bounds_neural_field,
)


class Params(NamedTuple):
    w1: jnp.ndarray; b1: jnp.ndarray
    w2: jnp.ndarray; b2: jnp.ndarray
    w3: jnp.ndarray; b3: jnp.ndarray
    w4: jnp.ndarray; b4: jnp.ndarray


def _build_params(seed: int = 5, d_out: int = 1):
    d_in, d_hid = 3, D_HIDDEN
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 10)
    b_in  = 1.0 / math.sqrt(d_in)
    b_hid = 1.0 / math.sqrt(d_hid)
    return Params(
        w1=jax.random.uniform(keys[0], (d_in, d_hid), jnp.float32, -b_in, b_in),
        b1=jax.random.uniform(keys[1], (d_hid,), jnp.float32, -b_hid, b_hid),
        w2=jax.random.uniform(keys[2], (d_hid, d_hid), jnp.float32, -b_hid, b_hid),
        b2=jax.random.uniform(keys[3], (d_hid,), jnp.float32, -b_hid, b_hid),
        w3=jax.random.uniform(keys[4], (d_hid, d_hid), jnp.float32, -b_hid, b_hid),
        b3=jax.random.uniform(keys[5], (d_hid,), jnp.float32, -b_hid, b_hid),
        w4=jax.random.uniform(keys[6], (d_hid, d_out), jnp.float32, -b_hid, b_hid),
        b4=jax.random.uniform(keys[7], (d_out,), jnp.float32, -1.0, 1.0),
    )


def _net(params, x):
    x = x @ params.w1 + params.b1; x = jax.nn.swish(x)
    x = x @ params.w2 + params.b2; x = jax.nn.swish(x)
    x = x @ params.w3 + params.b3; x = jax.nn.swish(x)
    x = x @ params.w4 + params.b4
    return x


def _bench(fn, warmup=3, iters=20, sync=None):
    for _ in range(warmup):
        r = fn()
    if sync == "warp":
        wp.synchronize()
    else:
        jax.block_until_ready(r)
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    if sync == "warp":
        wp.synchronize()
    else:
        jax.block_until_ready(r)
    return (time.perf_counter() - t0) / iters


def run(batch: int, params, w_tc):
    key = jax.random.PRNGKey(99)
    x0 = jax.random.uniform(key, (batch, 3), jnp.float32, -1.0, 1.0)
    tr_lo = jnp.array([-0.5, -0.5, -0.5], jnp.float32)
    tr_hi = jnp.array([0.5, 0.5, 0.5], jnp.float32)
    trust_region = Interval(lower=tr_lo, upper=tr_hi)

    # ── 1. TC pipeline ──
    def run_tc():
        return fused_taylor_bounds_neural_field_tc(
            w_tc, x0, trust_region, batch_size=batch,
        )
    # TC ends with JAX ops so block_until_ready suffices
    t_tc = _bench(run_tc, sync="jax")

    # ── 2. SIMT fused_neural_field ──
    def run_simt():
        return fused_taylor_bounds_neural_field(
            params, x0, trust_region, batch_size=batch,
        )
    t_simt = _bench(run_simt, sync="jax")

    # ── 3. Option A via ab.taylor_bounds ──
    bound_fn = ab.taylor_bounds(
        lambda x: _net(params, x), 2, False, use_warp=True,
    )
    bound_vmap = jax.jit(jax.vmap(bound_fn, in_axes=(0, None, None)))
    _ = bound_vmap(x0, trust_region, None)  # warmup / compile

    def run_opta():
        return bound_vmap(x0, trust_region, None)
    t_opta = _bench(run_opta, sync="jax")

    v_simt = t_simt / t_tc
    v_opta = t_opta / t_tc
    print(
        f"batch={batch:>7}  "
        f"TC={t_tc*1e3:>7.2f}ms  "
        f"SIMT={t_simt*1e3:>7.2f}ms ({v_simt:>4.2f}×)  "
        f"OptA={t_opta*1e3:>7.2f}ms ({v_opta:>4.2f}×)"
    )
    return t_tc, t_simt, t_opta


if __name__ == "__main__":
    wp.init()
    params = _build_params()
    w_tc = prepare_weights(params)

    print(f"Full 4-layer MLP forward, d_hidden={D_HIDDEN}")
    print("-" * 72)
    for bs in [1024, 4096, 10000, 65536, 262144, 1024 * 1024]:
        run(bs, params, w_tc)
