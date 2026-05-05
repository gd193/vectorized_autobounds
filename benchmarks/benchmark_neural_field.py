"""Performance benchmark: Taylor-bound enclosure arithmetic (Warp vs pure JAX).

Mirrors the neural-field experiment in ``neural_field_test.ipynb``: a
3→256→256→256→1 swish MLP, taylor_bounds of degree 2 over the trust region
[-2, 2]^3, swept across batch sizes.

Three variants compared:
  1. plain forward pass       — floor for the raw NN compute
  2. taylor_bounds(use_warp=False) — our pure-JAX enclosure arithmetic
  3. taylor_bounds(use_warp=True)  — Warp-accelerated enclosure arithmetic

We report ms/iter and ratios so the cost of enclosure arithmetic (vs plain
forward) and the speedup from Warp (vs pure JAX) are both visible.

Usage:
    python benchmark_neural_field.py
    python benchmark_neural_field.py --batch-sizes 1,10,100,1000
    python benchmark_neural_field.py --no-warp      # skip Warp variant
    python benchmark_neural_field.py --no-old       # skip autobound reference
"""

import argparse
import math
import os
import time
from typing import Callable, NamedTuple


def _setup_env() -> None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")


# Must set env before importing JAX.
_setup_env()

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval


# ── model (matches neural_field_test.ipynb) ────────────────────────

class Params(NamedTuple):
    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray
    w3: jnp.ndarray
    b3: jnp.ndarray
    w4: jnp.ndarray
    b4: jnp.ndarray


def init_params(d_in: int, d_hidden: int, d_out: int, key: jax.Array) -> Params:
    keys = jax.random.split(key, 8)
    bound_in = 1.0 / math.sqrt(d_in)
    bound_hid = 1.0 / math.sqrt(d_hidden)
    bound_out = 1.0 / math.sqrt(d_out)
    return Params(
        # first and last layers scaled ×100 (as in the notebook) — forces the
        # enclosure arithmetic to handle larger dynamic range
        w1=jax.random.uniform(keys[0], (d_in, d_hidden), minval=-bound_in, maxval=bound_in) * 100.0,
        b1=jax.random.uniform(keys[1], (d_hidden,), minval=-bound_hid, maxval=bound_hid),
        w2=jax.random.uniform(keys[2], (d_hidden, d_hidden), minval=-bound_hid, maxval=bound_hid),
        b2=jax.random.uniform(keys[3], (d_hidden,), minval=-bound_hid, maxval=bound_hid),
        w3=jax.random.uniform(keys[4], (d_hidden, d_hidden), minval=-bound_hid, maxval=bound_hid),
        b3=jax.random.uniform(keys[5], (d_hidden,), minval=-bound_hid, maxval=bound_hid),
        w4=jax.random.uniform(keys[6], (d_hidden, d_out), minval=-bound_hid, maxval=bound_hid) * 100.0,
        b4=jax.random.uniform(keys[7], (d_out,), minval=-bound_out, maxval=bound_out),
    )


def make_network(params: Params) -> Callable[[jnp.ndarray], jnp.ndarray]:
    def f(x: jnp.ndarray) -> jnp.ndarray:
        x = x @ params.w1 + params.b1
        x = jax.nn.swish(x)
        x = x @ params.w2 + params.b2
        x = jax.nn.swish(x)
        x = x @ params.w3 + params.b3
        x = jax.nn.swish(x)
        x = x @ params.w4 + params.b4
        return x
    return f


# ── timing harness ─────────────────────────────────────────────────

def _time_fn(fn: Callable[[], object], warmup: int, iters: int) -> tuple[float, int]:
    """Return (mean seconds/call, output bytes)."""
    for _ in range(warmup):
        _block(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        result = fn()
    _block(result)
    elapsed = (time.perf_counter() - t0) / iters
    return elapsed, _pytree_nbytes(result)


def _pytree_nbytes(tree) -> int:
    """Sum of .nbytes across array leaves in a pytree."""
    leaves = jax.tree_util.tree_leaves(tree)
    return sum(int(getattr(leaf, "nbytes", 0)) for leaf in leaves)


def _cost_bytes_accessed(fn: Callable, *args) -> int:
    """XLA compile-time estimate of bytes accessed per call.
    Returns 0 if the function can't be lowered (e.g. Warp path via callback)."""
    try:
        analysis = jax.jit(fn).lower(*args).compile().cost_analysis()
        if isinstance(analysis, list):
            analysis = analysis[0] if analysis else {}
        return int(analysis.get("bytes accessed", 0))
    except Exception:
        return 0


def _block(x):
    """Block on any JAX pytree output."""
    jax.block_until_ready(x)


def _print_header(cols: list[str], widths: list[int]) -> None:
    print(" | ".join(f"{c:<{w}}" for c, w in zip(cols, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))


# ── main ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument(
        "--batch-sizes", type=str, default="1,10,100,1000,5000,10000",
        help="Comma-separated batch sizes.")
    parser.add_argument("--d-hidden", type=int, default=256)
    parser.add_argument("--max-degree", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-warp", action="store_true",
                        help="Skip the Warp-accelerated variant.")
    parser.add_argument("--no-jax", action="store_true",
                        help="Skip the pure-JAX enclosure-arithmetic variant.")
    parser.add_argument("--no-forward", action="store_true",
                        help="Skip the plain-forward baseline.")
    parser.add_argument("--fused-layer", action="store_true",
                        help="Also run the fused per-layer Warp kernels "
                             "(fully fused autobound neural field).")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    batch_sizes = [int(b) for b in args.batch_sizes.split(",") if b]
    print(f"Device: {jax.devices()[0]}")
    print(f"Hidden dim: {args.d_hidden} | degree: {args.max_degree} | "
          f"warmup: {args.warmup} | iters: {args.iters}")

    d_in, d_out = 3, 1
    params = init_params(d_in, args.d_hidden, d_out, jax.random.PRNGKey(args.seed))
    net = make_network(params)

    # trust region matches the notebook
    lower = jnp.full((d_in,), -2.0)
    upper = jnp.full((d_in,), 2.0)
    trust_region = Interval(lower=lower, upper=upper)

    # Build the three callables.  Each takes (x0_batch, lower_batch, upper_batch)
    # and returns the per-sample enclosure (or forward output).
    bound_fn_jax = ab.taylor_bounds(net, args.max_degree, False, use_warp=False)
    bound_fn_warp = ab.taylor_bounds(net, args.max_degree, False, use_warp=True) \
        if not args.no_warp else None

    def wrap_jax(x0, lo, hi):
        return bound_fn_jax(x0, Interval(lower=lo, upper=hi), None)

    def wrap_warp(x0, lo, hi):
        return bound_fn_warp(x0, Interval(lower=lo, upper=hi), None)

    fwd_vmap = jax.jit(jax.vmap(net))
    jax_vmap = jax.jit(jax.vmap(wrap_jax))
    warp_vmap = jax.jit(jax.vmap(wrap_warp)) if bound_fn_warp is not None else None

    # Fully-fused per-layer Warp pipeline (K_A → K_B → K_B → K_C).
    # JIT-compile a fresh wrapper per batch size (the kernels are shape-
    # specialized) and cache it in a dict.
    fused_layer_call = None
    if args.fused_layer:
        from jnp_bounds.warp_kernels.fused_neural_field import (
            fused_taylor_bounds_neural_field,
        )

        _jitted_by_bsize = {}

        def _get_fused_layer(bsize):
            if bsize not in _jitted_by_bsize:
                def _call(x0_batch, lo_v, hi_v, _params=params, _b=bsize):
                    return fused_taylor_bounds_neural_field(
                        _params, x0_batch,
                        Interval(lower=lo_v, upper=hi_v),
                        batch_size=_b,
                    )
                _jitted_by_bsize[bsize] = jax.jit(_call)
            return _jitted_by_bsize[bsize]

        fused_layer_call = _get_fused_layer

    # Columns: time (ms) + bytes accessed per call (MB, from XLA) + output size (MB).
    # bytes-accessed is XLA's compile-time estimate of memory traffic — a good
    # proxy for bandwidth pressure.  Warp path goes through a JAX callback and
    # its internals aren't seen by the compiler, so we report 0 there and
    # include the output-size column so memory footprint is still visible.
    cols = ["Batch"]; widths = [6]
    if not args.no_forward:
        cols += ["fwd ms", "fwd accMB", "fwd outMB"]; widths += [8, 10, 10]
    if not args.no_jax:
        cols += ["jax ms", "jax accMB", "jax outMB"]; widths += [8, 11, 10]
    if not args.no_warp:
        cols += ["warp ms", "warp accMB", "warp outMB"]; widths += [9, 11, 11]
    if args.fused_layer:
        cols += ["fusedL ms", "fusedL outMB"]; widths += [10, 13]
    if not args.no_warp and not args.no_jax:
        cols += ["speedup"]; widths += [8]
    if args.fused_layer and not args.no_warp:
        cols += ["fusedL/warp"]; widths += [12]

    print()
    _print_header(cols, widths)

    for b in batch_sizes:
        x0_b = jnp.zeros((b, d_in), dtype=jnp.float32)
        lo_b = jnp.broadcast_to(lower, (b, d_in))
        hi_b = jnp.broadcast_to(upper, (b, d_in))

        row = [f"{b}"]
        t_fwd = t_jax = t_warp = None

        if not args.no_forward:
            t_fwd, out_fwd = _time_fn(
                lambda: fwd_vmap(x0_b), args.warmup, args.iters)
            acc_fwd = _cost_bytes_accessed(jax.vmap(net), x0_b)
            row += [f"{t_fwd * 1e3:.3f}",
                    f"{acc_fwd / (1024 ** 2):.2f}",
                    f"{out_fwd / (1024 ** 2):.3f}"]
        if not args.no_jax:
            t_jax, out_jax = _time_fn(
                lambda: jax_vmap(x0_b, lo_b, hi_b), args.warmup, args.iters)
            acc_jax = _cost_bytes_accessed(
                jax.vmap(wrap_jax), x0_b, lo_b, hi_b)
            row += [f"{t_jax * 1e3:.3f}",
                    f"{acc_jax / (1024 ** 2):.2f}",
                    f"{out_jax / (1024 ** 2):.3f}"]
        if not args.no_warp:
            t_warp, out_warp = _time_fn(
                lambda: warp_vmap(x0_b, lo_b, hi_b), args.warmup, args.iters)
            acc_warp = _cost_bytes_accessed(
                jax.vmap(wrap_warp), x0_b, lo_b, hi_b)
            row += [f"{t_warp * 1e3:.3f}",
                    f"{acc_warp / (1024 ** 2):.2f}",
                    f"{out_warp / (1024 ** 2):.3f}"]
        if args.fused_layer:
            jitted = fused_layer_call(b)
            t_fused, out_fused = _time_fn(
                lambda: jitted(x0_b, lower, upper),
                args.warmup, args.iters,
            )
            row += [f"{t_fused * 1e3:.3f}",
                    f"{out_fused / (1024 ** 2):.3f}"]

        if not args.no_warp and not args.no_jax:
            row.append(f"{t_jax / t_warp:.2f}x")
        if args.fused_layer and not args.no_warp:
            row.append(f"{t_warp / t_fused:.2f}x")

        print(" | ".join(f"{c:<{w}}" for c, w in zip(row, widths)))


if __name__ == "__main__":
    main()
