"""
Massively parallel speed test for warp vs JAX elementwise Taylor enclosures.

Usage:
    conda run -n jax_env bash -c 'PYTHONPATH=src CUDA_VISIBLE_DEVICES=2 python src/jnp_bounds/warp_kernels/enclosures/speed_test_enclosures.py'

Options:
    --funcs         Comma-separated function names (default: all)
    --degrees       Comma-separated degrees (default: 1,2,3)
    --dtypes        Comma-separated dtypes (default: float32,float64)
    --batch-sizes   Comma-separated sizes (default: 1000,10000,100000,1000000,10000000)
    --n-warmup      Warmup iterations (default: 3)
    --n-repeat      Timed iterations (default: 10)
    --csv           Path to output CSV file
    --no-jax        Skip JAX benchmarks
"""

import argparse
import gc
import os
import sys
import time

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

import warp as wp

from jnp_bounds.elementwise_functions import (
    ABS,
    EXP,
    FUNCTION_NAME_MAP,
    GELU,
    HARD_SILU,
    LEAKY_RELU,
    LOG,
    RELU,
    SIGMOID,
    SOFTPLUS,
    SWISH,
)
from jnp_bounds.warp_kernels.enclosures.elementwise_enclosures import get_elementwise_enclosures

ALL_FUNCS = [
    (ABS, "abs"),
    (EXP, "exp"),
    (LOG, "log"),
    (SIGMOID, "sigmoid"),
    (SOFTPLUS, "softplus"),
    (SWISH, "swish"),
    (RELU, "relu"),
    (LEAKY_RELU, "leaky_relu"),
    (GELU, "gelu"),
    (HARD_SILU, "hard_silu"),
]

DOMAINS = {
    "abs": ((-5.0, 5.0), (0.01, 2.0)),
    "exp": ((-4.0, 2.0), (0.01, 1.5)),
    "log": ((0.2, 5.0), (0.01, 0.5)),
    "sigmoid": ((-5.0, 5.0), (0.01, 2.0)),
    "softplus": ((-5.0, 5.0), (0.01, 2.0)),
    "swish": ((-5.0, 5.0), (0.01, 2.0)),
    "relu": ((-3.0, 3.0), (0.01, 2.0)),
    "leaky_relu": ((-3.0, 3.0), (0.01, 2.0)),
    "gelu": ((-3.0, 3.0), (0.01, 1.5)),
    "hard_silu": ((-4.0, 4.0), (0.01, 1.5)),
}


# ---------------------------------------------------------------------------
# Input generation
# ---------------------------------------------------------------------------


def generate_inputs(func_name, n, np_dtype):
    (x_lo, x_hi), (w_lo, w_hi) = DOMAINS[func_name]
    rng = np.random.default_rng(seed=42)
    x0 = rng.uniform(x_lo, x_hi, n).astype(np_dtype)
    width = rng.uniform(w_lo, w_hi, n).astype(np_dtype)
    arg_l = x0 - width
    arg_u = x0 + width
    if func_name == "log":
        arg_l = np.maximum(arg_l, np_dtype(1e-7))
        x0 = np.clip(x0, arg_l + np_dtype(1e-8), None)
    return x0, arg_l, arg_u


# ---------------------------------------------------------------------------
# Warp benchmark helpers
# ---------------------------------------------------------------------------


def make_warp_bench(wp_dtype, degree, enc_fn):
    """Create warp kernel and return (setup, run) callables.

    setup(n, x0, arg_l, arg_u) -> state dict (pre-allocated arrays)
    run(state) -> None  (launch + sync only, no allocation)
    """
    vec3_t = wp.types.vector(length=3, dtype=wp_dtype)
    vec4_t = wp.types.vector(length=4, dtype=wp_dtype)

    if degree == 1:

        @wp.kernel
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out: wp.array(dtype=vec3_t),
        ):
            tid = wp.tid()
            out[tid] = enc_fn(x0[tid], arg_l[tid], arg_u[tid])

        def setup(n, x0_np, l_np, u_np):
            return {
                "kern": kern,
                "n": n,
                "x0": wp.from_numpy(x0_np, dtype=wp_dtype),
                "l": wp.from_numpy(l_np, dtype=wp_dtype),
                "u": wp.from_numpy(u_np, dtype=wp_dtype),
                "out": wp.zeros(n, dtype=vec3_t),
            }

        def run(s):
            wp.launch(s["kern"], dim=s["n"], inputs=[s["x0"], s["l"], s["u"], s["out"]])
            wp.synchronize()

    elif degree == 2:

        @wp.kernel
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out: wp.array(dtype=vec4_t),
        ):
            tid = wp.tid()
            out[tid] = enc_fn(x0[tid], arg_l[tid], arg_u[tid])

        def setup(n, x0_np, l_np, u_np):
            return {
                "kern": kern,
                "n": n,
                "x0": wp.from_numpy(x0_np, dtype=wp_dtype),
                "l": wp.from_numpy(l_np, dtype=wp_dtype),
                "u": wp.from_numpy(u_np, dtype=wp_dtype),
                "out": wp.zeros(n, dtype=vec4_t),
            }

        def run(s):
            wp.launch(s["kern"], dim=s["n"], inputs=[s["x0"], s["l"], s["u"], s["out"]])
            wp.synchronize()

    else:  # degree 3

        @wp.kernel
        def kern(
            x0: wp.array(dtype=wp_dtype),
            arg_l: wp.array(dtype=wp_dtype),
            arg_u: wp.array(dtype=wp_dtype),
            out_p0: wp.array(dtype=wp_dtype),
            out_p1: wp.array(dtype=wp_dtype),
            out_p2: wp.array(dtype=wp_dtype),
            out_p3l: wp.array(dtype=wp_dtype),
            out_p3u: wp.array(dtype=wp_dtype),
        ):
            tid = wp.tid()
            res = enc_fn(x0[tid], arg_l[tid], arg_u[tid])
            out_p0[tid] = res.p0
            out_p1[tid] = res.p1
            out_p2[tid] = res.p2
            out_p3l[tid] = res.p3_l
            out_p3u[tid] = res.p3_u

        def setup(n, x0_np, l_np, u_np):
            return {
                "kern": kern,
                "n": n,
                "x0": wp.from_numpy(x0_np, dtype=wp_dtype),
                "l": wp.from_numpy(l_np, dtype=wp_dtype),
                "u": wp.from_numpy(u_np, dtype=wp_dtype),
                "p0": wp.zeros(n, dtype=wp_dtype),
                "p1": wp.zeros(n, dtype=wp_dtype),
                "p2": wp.zeros(n, dtype=wp_dtype),
                "p3l": wp.zeros(n, dtype=wp_dtype),
                "p3u": wp.zeros(n, dtype=wp_dtype),
            }

        def run(s):
            wp.launch(
                s["kern"],
                dim=s["n"],
                inputs=[s["x0"], s["l"], s["u"], s["p0"], s["p1"], s["p2"], s["p3l"], s["p3u"]],
            )
            wp.synchronize()

    return setup, run


def bench_warp(setup_fn, run_fn, n, x0, arg_l, arg_u, n_warmup, n_repeat):
    """Benchmark warp kernel. Returns median time in seconds."""
    state = setup_fn(n, x0, arg_l, arg_u)

    # Warmup
    for _ in range(n_warmup):
        run_fn(state)

    # Timed runs
    gc.disable()
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        run_fn(state)
        times.append(time.perf_counter() - t0)
    gc.enable()

    # Cleanup
    del state
    wp.synchronize()

    return np.median(times)


# ---------------------------------------------------------------------------
# JAX benchmark helpers
# ---------------------------------------------------------------------------


def make_jax_bench(func_id, degree, jnp_dtype):
    """Create a vmapped+jitted JAX enclosure function for batched inputs.

    The underlying get_elementwise_taylor_enclosure only supports scalar
    (single-element) inputs, so we vmap over the batch dimension.

    Returns run(x0, arg_l, arg_u) callable.
    """
    import jax
    import jax.numpy as jnp

    from jnp_bounds.primitive_enclosures import get_elementwise_taylor_enclosure
    from jnp_bounds.types import Interval

    def single(x0v, l, u):
        tr = Interval(jnp.array([l]), jnp.array([u]))
        enc = get_elementwise_taylor_enclosure(func_id, jnp.array([x0v]), tr, degree=degree)
        # Flatten to a fixed-size vector for vmap compatibility
        return jnp.concatenate(
            [
                enc.real_coeffs[:, 0],
                enc.interval_coeffs.lower[:, 0],
                enc.interval_coeffs.upper[:, 0],
            ]
        )

    vmapped = jax.jit(jax.vmap(single))

    def compute(x0, arg_l, arg_u):
        return vmapped(x0, arg_l, arg_u)

    return compute


def bench_jax(jax_fn, n, x0_np, arg_l_np, arg_u_np, jnp_dtype, n_warmup, n_repeat):
    """Benchmark JAX function. Returns median time in seconds, or None on failure."""
    import jax
    import jax.numpy as jnp

    try:
        x0 = jnp.array(x0_np, dtype=jnp_dtype)
        arg_l = jnp.array(arg_l_np, dtype=jnp_dtype)
        arg_u = jnp.array(arg_u_np, dtype=jnp_dtype)
    except Exception as e:
        return None, str(e)

    # Warmup (includes JIT compilation)
    try:
        for _ in range(n_warmup):
            result = jax_fn(x0, arg_l, arg_u)
            jax.block_until_ready(result)
    except Exception as e:
        return None, str(e)

    # Timed runs
    gc.disable()
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        result = jax_fn(x0, arg_l, arg_u)
        jax.block_until_ready(result)
        times.append(time.perf_counter() - t0)
    gc.enable()

    del x0, arg_l, arg_u, result

    return np.median(times), None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def fmt_size(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.0f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def fmt_rate(n, t):
    rate = n / t
    if rate >= 1e9:
        return f"{rate / 1e9:.1f}G"
    elif rate >= 1e6:
        return f"{rate / 1e6:.1f}M"
    elif rate >= 1e3:
        return f"{rate / 1e3:.1f}K"
    return f"{rate:.1f}"


def main():
    parser = argparse.ArgumentParser(description="Warp vs JAX enclosure speed test")
    parser.add_argument("--funcs", type=str, default=None, help="Comma-separated function names")
    parser.add_argument("--degrees", type=str, default="1,2,3")
    parser.add_argument("--dtypes", type=str, default="float32,float64")
    parser.add_argument("--batch-sizes", type=str, default="1000,10000,100000,1000000,10000000")
    parser.add_argument("--n-warmup", type=int, default=3)
    parser.add_argument("--n-repeat", type=int, default=10)
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--no-jax", action="store_true")
    args = parser.parse_args()

    wp.init()

    # Parse args
    if args.funcs:
        func_names = set(args.funcs.split(","))
        funcs = [(fid, fn) for fid, fn in ALL_FUNCS if fn in func_names]
    else:
        funcs = ALL_FUNCS

    degrees = [int(d) for d in args.degrees.split(",")]
    batch_sizes = [int(s) for s in args.batch_sizes.split(",")]

    dtype_map = {
        "float32": (wp.float32, np.float32),
        "float64": (wp.float64, np.float64),
    }
    dtypes = [(ds, *dtype_map[ds]) for ds in args.dtypes.split(",")]

    run_jax = not args.no_jax
    if run_jax:
        import jax
        import jax.numpy as jnp

        jnp_dtype_map = {"float32": jnp.float32, "float64": jnp.float64}

    results = []

    # --- Pre-compile all warp kernels ---
    print("Pre-compiling warp kernels...")
    warp_bench_cache = {}
    for dtype_str, wp_dt, np_dt in dtypes:
        for degree in degrees:
            registry = get_elementwise_enclosures(wp_dt, degree)
            for func_id, func_name in funcs:
                enc_fn = registry[FUNCTION_NAME_MAP[func_name]]
                setup_fn, run_fn = make_warp_bench(wp_dt, degree, enc_fn)
                # Trigger compilation with a small launch
                s = setup_fn(16, *generate_inputs(func_name, 16, np_dt))
                run_fn(s)
                del s
                warp_bench_cache[(func_name, degree, dtype_str)] = (setup_fn, run_fn)
    wp.synchronize()
    print(f"  {len(warp_bench_cache)} kernels compiled.\n")

    # --- Pre-compile JAX functions ---
    jax_bench_cache = {}
    if run_jax:
        print("Pre-compiling JAX functions...")
        for dtype_str, wp_dt, np_dt in dtypes:
            jnp_dt = jnp_dtype_map[dtype_str]
            if dtype_str == "float64":
                jax.config.update("jax_enable_x64", True)
            else:
                jax.config.update("jax_enable_x64", False)
            jax.clear_caches()

            for degree in degrees:
                for func_id, func_name in funcs:
                    jax_fn = make_jax_bench(func_id, degree, jnp_dt)
                    # Trigger JIT of internal functions with small input
                    x0, al, au = generate_inputs(func_name, 16, np_dt)
                    try:
                        r = jax_fn(
                            jnp.array(x0, dtype=jnp_dt),
                            jnp.array(al, dtype=jnp_dt),
                            jnp.array(au, dtype=jnp_dt),
                        )
                        jax.block_until_ready(r)
                        jax_bench_cache[(func_name, degree, dtype_str)] = jax_fn
                    except Exception as e:
                        print(f"  JAX compile failed: {func_name} deg{degree} {dtype_str}: {e}")
        print(f"  {len(jax_bench_cache)} functions compiled.\n")

    # --- Header ---
    hdr = f"{'func':>12} {'deg':>3} {'dtype':>7} {'batch':>6}"
    hdr += f"  {'warp_ms':>9} {'warp_el/s':>10}"
    if run_jax:
        hdr += f"  {'jax_ms':>9} {'jax_el/s':>10} {'speedup':>8}"
    print("=" * len(hdr))
    print(hdr)
    print("=" * len(hdr))

    # --- Benchmark loop ---
    for dtype_str, wp_dt, np_dt in dtypes:
        if run_jax:
            jnp_dt = jnp_dtype_map[dtype_str]
            if dtype_str == "float64":
                jax.config.update("jax_enable_x64", True)
            else:
                jax.config.update("jax_enable_x64", False)
            jax.clear_caches()

        for degree in degrees:
            for func_id, func_name in funcs:
                for batch_size in batch_sizes:
                    x0, arg_l, arg_u = generate_inputs(func_name, batch_size, np_dt)

                    # --- Warp ---
                    setup_fn, run_fn = warp_bench_cache[(func_name, degree, dtype_str)]
                    try:
                        warp_t = bench_warp(
                            setup_fn,
                            run_fn,
                            batch_size,
                            x0,
                            arg_l,
                            arg_u,
                            args.n_warmup,
                            args.n_repeat,
                        )
                    except RuntimeError as e:
                        if "allocate" in str(e).lower() or "memory" in str(e).lower():
                            print(
                                f"{func_name:>12} {degree:>3} {dtype_str:>7} {fmt_size(batch_size):>6}  OOM (warp)"
                            )
                            wp.synchronize()
                            del x0, arg_l, arg_u
                            continue
                        raise

                    row = {
                        "func": func_name,
                        "degree": degree,
                        "dtype": dtype_str,
                        "batch": batch_size,
                        "warp_ms": warp_t * 1000,
                        "warp_rate": batch_size / warp_t,
                    }

                    line = f"{func_name:>12} {degree:>3} {dtype_str:>7} {fmt_size(batch_size):>6}"
                    line += f"  {warp_t * 1000:9.3f} {fmt_rate(batch_size, warp_t):>10}"

                    # --- JAX ---
                    if run_jax:
                        key = (func_name, degree, dtype_str)
                        if key in jax_bench_cache:
                            jax_fn = jax_bench_cache[key]
                            jax_t, err = bench_jax(
                                jax_fn,
                                batch_size,
                                x0,
                                arg_l,
                                arg_u,
                                jnp_dt,
                                args.n_warmup,
                                args.n_repeat,
                            )
                            if jax_t is not None:
                                speedup = jax_t / warp_t
                                row["jax_ms"] = jax_t * 1000
                                row["jax_rate"] = batch_size / jax_t
                                row["speedup"] = speedup
                                line += f"  {jax_t * 1000:9.3f} {fmt_rate(batch_size, jax_t):>10} {speedup:7.1f}x"
                            else:
                                row["jax_ms"] = None
                                row["jax_rate"] = None
                                row["speedup"] = None
                                line += f"  {'ERR':>9} {'':>10} {'':>8}"
                        else:
                            row["jax_ms"] = None
                            row["jax_rate"] = None
                            row["speedup"] = None
                            line += f"  {'N/A':>9} {'':>10} {'':>8}"

                    results.append(row)
                    print(line)

                    # Free numpy arrays
                    del x0, arg_l, arg_u

            print()  # blank line between degrees

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Peak warp throughput per function
    print(
        f"\n{'func':>12} {'deg':>3} {'dtype':>7}  {'peak_warp_el/s':>14}  {'peak_batch':>10}",
        end="",
    )
    if run_jax:
        print(f"  {'avg_speedup':>11}")
    else:
        print()

    for dtype_str, _, _ in dtypes:
        for degree in degrees:
            for _, func_name in funcs:
                func_results = [
                    r
                    for r in results
                    if r["func"] == func_name and r["degree"] == degree and r["dtype"] == dtype_str
                ]
                if not func_results:
                    continue
                best = max(func_results, key=lambda r: r["warp_rate"])
                line = f"{func_name:>12} {degree:>3} {dtype_str:>7}  {fmt_rate(best['batch'], best['warp_ms'] / 1000):>14}  {fmt_size(best['batch']):>10}"
                if run_jax:
                    speedups = [r["speedup"] for r in func_results if r.get("speedup") is not None]
                    if speedups:
                        line += f"  {np.mean(speedups):10.1f}x"
                    else:
                        line += f"  {'N/A':>11}"
                print(line)

    # --- CSV ---
    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to {args.csv}")


if __name__ == "__main__":
    main()
