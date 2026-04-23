"""Layer 2 of the launch-overhead measurement plan: run the jit'd
taylor-bounds pipeline under ``jax.profiler.trace(...)`` and extract
per-kernel device timings + inter-kernel gaps from the produced
Perfetto proto (saved in XPlane JSON-ish format by JAX).

Usage:
    python testing_notebooks/profile_bound_trace.py --depth 9 --batch 1024
    # then open the saved perfetto JSON in https://ui.perfetto.dev
    # for visual inspection; the script also prints summary stats.

Approach:
    * Warm up the jit (first call compiles & captures CUDA graph).
    * Start ``jax.profiler.trace(...)`` wrapping a block of STEADY-STATE
      forward calls.  Stop the profiler and sync.
    * Parse the resulting proto: JAX writes a ``*.xplane.pb`` file.
      We read it lazily with protobuf if available, else emit the
      raw path so the user can load it in the Perfetto UI.

Current limitations in the XLA 0.9/JAX 0.9 environment:
    * The profiler file format is ``xplane.pb`` (XLA's own format).
      Perfetto UI consumes it natively.  Programmatic parsing from
      Python needs ``tensorboard-plugin-profile`` or ``tensorflow-
      profiler`` which are NOT installed here.  So for programmatic
      gap stats we fall back to per-kernel timing via
      ``cudaEventRecord`` inserted around each forward call — that
      gives us per-forward wall vs. device time, and via multiple
      calls we can estimate per-kernel averaged launch overhead.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax
import jax.numpy as jnp

from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval


# ── model (same factory as measure_hlo_boundaries.py) ─────────────

import sys
sys.path.insert(0, os.path.dirname(__file__))
from measure_hlo_boundaries import (  # noqa: E402
    Params,
    init_params,
    net,
    build_jitted_bound_fn,
)


def _bench_wall(fn, warmup: int, iters: int) -> dict[str, float]:
    """Return per-call wall-clock stats including first-call (capture) time."""
    # Time the FIRST call explicitly — it does graph capture.
    t0 = time.perf_counter()
    r = fn()
    jax.block_until_ready(r)
    t_first = time.perf_counter() - t0

    # Warmup additional calls (should be graph replay, fast).
    for _ in range(warmup):
        r = fn()
    jax.block_until_ready(r)

    # Time N steady-state calls.
    samples = []
    for _ in range(iters):
        t = time.perf_counter()
        r = fn()
        jax.block_until_ready(r)
        samples.append(time.perf_counter() - t)
    return {
        "first_call_s": t_first,
        "steady_mean_s": statistics.fmean(samples),
        "steady_median_s": statistics.median(samples),
        "steady_min_s": min(samples),
        "steady_p95_s": sorted(samples)[max(0, int(0.95 * len(samples)) - 1)],
        "capture_factor": t_first / statistics.fmean(samples),
        "n_samples": len(samples),
    }


def _profile_to_trace(fn, trace_dir: str, iters: int = 5) -> None:
    """Run iters steady-state calls inside a jax.profiler.trace and
    save the XPlane proto to trace_dir."""
    os.makedirs(trace_dir, exist_ok=True)
    # Warm up (capture happens here; we don't want it in the trace)
    for _ in range(3):
        r = fn()
    jax.block_until_ready(r)
    # Steady-state trace
    with jax.profiler.trace(trace_dir, create_perfetto_link=False):
        for _ in range(iters):
            r = fn()
        jax.block_until_ready(r)


def _summarise_trace_dir(trace_dir: str) -> dict:
    """Best-effort summary. If tensorboard_plugin_profile is installed,
    we could parse kernel stats; otherwise just list the XPlane files."""
    pbs = sorted(glob.glob(os.path.join(trace_dir, "**/*.xplane.pb"),
                           recursive=True))
    result = {
        "trace_dir": trace_dir,
        "xplane_files": pbs,
        "parsed": False,
    }
    try:
        # tensorflow / tensorboard-profile carries a Python reader.
        # Not typically present in this env — try anyway.
        from tensorflow.python.profiler import profiler_v2  # noqa: F401
        # Loading and parsing XPlane properly is involved; skip for
        # now and just report the file paths for manual loading.
        result["parsed"] = False
    except Exception:
        pass
    return result


# ── CUDA-event microtiming (per-call device time) ─────────────────

# NOTE: we intentionally do NOT use libcudart events on stream 0 —
# JAX dispatches to its own PJRT-managed streams, so recording on
# stream 0 from ctypes would miss all the work.  Use the scaling
# method (run at several batch sizes; fit a linear model host + b×batch
# to separate overhead from compute) instead.  This is done inline in
# ``main``.


# ── main ──────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=9)
    p.add_argument("--d-hidden", type=int, default=32)
    p.add_argument("--max-degree", type=int, default=2)
    p.add_argument("--batches", type=int, nargs="+", default=[1024, 10000, 65536])
    p.add_argument("--trace-dir", type=str, default="/tmp/bound_trace")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--skip-trace", action="store_true",
                   help="Skip jax.profiler.trace step (trace can be slow).")
    args = p.parse_args()

    # Collect per-batch wall-clock, then fit linear a + b*batch to
    # estimate host overhead (a) separate from per-sample compute (b).
    per_batch: list[tuple[int, float]] = []
    for batch in args.batches:
        tag = f"D{args.depth}_H{args.d_hidden}_B{batch}"
        print("─" * 78)
        print(f"{tag}  max_deg={args.max_degree}")

        jitted, targs = build_jitted_bound_fn(
            args.depth, args.d_hidden, args.max_degree, use_warp=True, batch=batch)

        def _call():
            return jitted(*targs)

        wall = _bench_wall(_call, args.warmup, args.iters)
        print(f"  wall-clock (first call):    {wall['first_call_s'] * 1e3:>8.2f} ms   "
              f"(compile + capture)")
        print(f"  wall-clock (steady median): {wall['steady_median_s'] * 1e3:>8.2f} ms   "
              f"(replay + sync)")
        print(f"  steady p95/min:             {wall['steady_p95_s'] * 1e3:>8.2f} ms / "
              f"{wall['steady_min_s'] * 1e3:>8.2f} ms")
        print(f"  capture / steady:           {wall['capture_factor']:>8.2f}×   "
              f"(larger ⇒ graph capture or JIT dominates first call)")
        per_batch.append((batch, wall["steady_median_s"]))

        if not args.skip_trace:
            tdir = os.path.join(args.trace_dir, tag)
            _profile_to_trace(_call, tdir, iters=5)
            s = _summarise_trace_dir(tdir)
            print(f"  trace → {tdir}")
            for pb in s["xplane_files"]:
                print(f"    xplane: {pb}  ({os.path.getsize(pb) // 1024} KB)")
            print(f"    open in https://ui.perfetto.dev/ for kernel-level timeline")

    # Linear fit: time = a + b × batch, solved via least squares.
    if len(per_batch) >= 2:
        n = len(per_batch)
        xs = [float(b) for b, _ in per_batch]
        ys = [t for _, t in per_batch]
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        den = sum((x - x_mean) ** 2 for x in xs)
        b = num / den if den else 0.0
        a = y_mean - b * x_mean
        print("─" * 78)
        print("Linear fit  time(batch) = a + b × batch")
        print(f"  host-floor  a = {a * 1e6:>8.1f} µs")
        print(f"  per-sample  b = {b * 1e9:>8.2f} ns/sample")
        print("  → At each batch size, host-floor fraction of wall:")
        for batch, t in per_batch:
            frac = a / t if t > 0 else 0.0
            print(f"    batch={batch:>7d}  wall={t*1e3:>7.2f} ms   "
                  f"host={a*1e3:>6.2f} ms ({frac*100:5.1f}%)   "
                  f"compute≈{(t-a)*1e3:>7.2f} ms")


if __name__ == "__main__":
    main()
