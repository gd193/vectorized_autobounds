"""Direct speedup of the compose-polynomial primitive (Warp vs pure JAX).

This isolates the inner hotspot — ``ipoly.compose_polynomials`` vs the
``build_compose_kernel`` FFI kernel — without the JAX tracing, pushforward
machinery, or surrounding autobound pipeline.  Compare against the neural
field benchmark (``benchmark_neural_field.py``) to separate kernel-level
speedup from end-to-end speedup.

Problem setup matches the neural field test (``dim=3``, ``max_degree=2``),
swept over the effective data shape the kernel sees after ``jax.vmap`` —
``(batch, d_hidden)`` with ``d_hidden=256`` by default.

Usage:
    python benchmark_compose_kernel.py
    python benchmark_compose_kernel.py --batch-sizes 1,100,10000
    python benchmark_compose_kernel.py --d-hidden 128
    python benchmark_compose_kernel.py --precision-mode mixed   # fp32 storage, fp64 compute
    python benchmark_compose_kernel.py --precision-mode fp64    # fp64 everywhere
    python benchmark_compose_kernel.py --softplus --dim 3 --batch-sizes 4096 --d-hidden 256
    # Above: 4096 queries x 256 outputs, packed buffers and shared query regions.

Note: ``--precision-mode`` is process-wide (sets ``jax_enable_x64`` for
mixed/fp64). To compare modes side-by-side, run three separate
invocations.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

# Parse precision-mode early so we can set jax_enable_x64 before jax import.
_pm_argv = [a for a in sys.argv if a.startswith("--precision-mode")]
if _pm_argv:
    if "=" in _pm_argv[0]:
        _PRECISION_MODE = _pm_argv[0].split("=", 1)[1]
    else:
        i = sys.argv.index(_pm_argv[0])
        _PRECISION_MODE = sys.argv[i + 1] if i + 1 < len(sys.argv) else "fp32"
else:
    _PRECISION_MODE = "fp32"
if _PRECISION_MODE not in ("fp32", "mixed", "fp64"):
    raise SystemExit(f"--precision-mode must be one of fp32/mixed/fp64; got {_PRECISION_MODE!r}")

import jax

if _PRECISION_MODE in ("mixed", "fp64"):
    jax.config.update("jax_enable_x64", True)
if _PRECISION_MODE == "mixed":
    jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp

from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.interval_arithmetic import Interval
from jnp_bounds.types import MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
from jnp_bounds.warp_kernels.compose_polynomials.builder import build_compose_kernel

DIM = 3
MAX_DEGREE = 2


def _make_inputs(batch: int, d_hidden: int, key: jax.Array, dtype=jnp.float32):
    """Build outer (univariate deg-2) and inner (dim=3 deg-2) polynomials at
    data_shape=(batch, d_hidden).  Values roughly match what the neural field
    produces: small real coefficients, tight interval coefficients."""
    data_shape = (batch, d_hidden)
    num_real_inner = dim_degree_to_coeff_len_cache[(DIM, 1)]  # 4
    num_intv_inner = dim_degree_to_coeff_len_cache[(DIM, 2)] - num_real_inner  # 6
    num_real_outer = dim_degree_to_coeff_len_cache[(1, 1)]  # 2
    num_intv_outer = dim_degree_to_coeff_len_cache[(1, 2)] - num_real_outer  # 1

    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    inner_real = jax.random.normal(k1, (num_real_inner, *data_shape), dtype) * 0.1
    # zero constant term (compose_polynomials re-centers anyway)
    inner_real = inner_real.at[0].set(0.0)
    inner_mid = jax.random.normal(k2, (num_intv_inner, *data_shape), dtype) * 0.1
    inner_hw = jax.random.uniform(k3, (num_intv_inner, *data_shape), dtype) * 0.01

    outer_real = jax.random.normal(k4, (num_real_outer, *data_shape), dtype) * 0.1
    outer_mid = jax.random.normal(k5, (num_intv_outer, *data_shape), dtype) * 0.1
    outer_hw = jax.random.uniform(k6, (num_intv_outer, *data_shape), dtype) * 0.01

    inner = MixedIntervalPolynomial(
        real_coeffs=inner_real, interval_coeffs=Interval(inner_mid - inner_hw, inner_mid + inner_hw)
    )
    outer = MixedIntervalPolynomial(
        real_coeffs=outer_real, interval_coeffs=Interval(outer_mid - outer_hw, outer_mid + outer_hw)
    )

    trust_region = Interval(
        lower=jnp.full((DIM,), -0.5, dtype=dtype),
        upper=jnp.full((DIM,), 0.5, dtype=dtype),
    )
    return outer, inner, trust_region


def _time(fn: Callable[[], object], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        jax.block_until_ready(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        r = fn()
    jax.block_until_ready(r)
    return (time.perf_counter() - t0) / iters


def _bytes_accessed(fn, *args) -> int:
    try:
        a = jax.jit(fn).lower(*args).compile().cost_analysis()
        if isinstance(a, list):
            a = a[0] if a else {}
        return int(a.get("bytes accessed", 0))
    except Exception:
        return 0


def _bench_softplus(args):
    """Device-only throughput; copies reset in-place inputs outside timing.

    Nsight Compute can target regex:softplus_fused with --launch-skip=WARMUP
    --launch-count=1. Block-size experiments here use raw Warp; the installed
    JAX FFI adapter fixes its block size at 256. Use its packed kernel here,
    with coefficient-major (coefficients, queries * hidden features) buffers.
    Cache state and clocks are not controlled: use Nsight for bottleneck data.
    """
    import numpy as np
    import warp as wp

    from jnp_bounds.warp_kernels.compose_polynomials.softplus import build_softplus_kernel

    if args.precision_mode == "mixed":
        raise ValueError("Opt-in Softplus currently supports native precision only")
    dtype = np.float64 if args.precision_mode == "fp64" else np.float32
    wp.init()
    device = wp.get_device("cuda:0")
    rng = np.random.default_rng(174)
    dim = args.dim
    n = dim * (dim + 1) // 2
    features = args.d_hidden
    shared = args.region_layout == "shared"
    if features < 1 or args.iters < 1 or args.warmup < 0:
        raise ValueError("Require positive hidden size/iterations and nonnegative warmup")
    print(
        f"{device.name}: Softplus dim={dim}, {dtype.__name__}, "
        f"block={args.block_dim}, region={args.region_layout}, layout=CBH, FMA=on"
    )
    print(
        "queries,outputs,compile_load_ms,kernel_median_ms,kernel_p10_ms,kernel_p90_ms,outputs_per_s"
    )
    for queries in map(int, args.batch_sizes.split(",")):
        if queries < 1:
            raise ValueError("Batch sizes must be positive")
        batch = queries * features
        radius = rng.choice([0.005, 0.02, 0.5, 2.0], (queries, 1, 1)).astype(dtype)
        columns = 1 if shared else features
        region = np.moveaxis(np.broadcast_to(radius, (queries, dim, columns)), 0, 1)
        region = region.reshape(dim, queries * columns).copy()
        real = rng.uniform(-2, 2, (queries, dim + 1, features)).astype(dtype)
        real[:, 0] = rng.uniform(-40, 40, (queries, features)).astype(dtype)
        arrays = [-region, region] + [
            np.moveaxis(x, 0, 1).reshape(x.shape[1], batch).copy()
            for x in (
                real,
                rng.uniform(-0.2, 0, (queries, n, features)).astype(dtype),
                rng.uniform(0, 0.2, (queries, n, features)).astype(dtype),
            )
        ]
        buffers = [wp.array(x, device=device) for x in arrays]
        originals = [wp.clone(x) for x in buffers[2:]]
        start = time.perf_counter()
        kernel = build_softplus_kernel(
            (batch,), np.dtype(dtype), dim, region_features=features if shared else 1
        ).kernel
        kernel.module.load(device, block_dim=args.block_dim)
        compile_ms = (time.perf_counter() - start) * 1000
        samples = []
        with wp.ScopedDevice(device):
            begin, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
            for i in range(args.warmup + args.iters):
                for dest, source in zip(buffers[2:], originals):
                    wp.copy(dest, source)
                wp.record_event(begin)
                wp.launch(kernel, dim=batch, inputs=buffers, block_dim=args.block_dim)
                wp.record_event(end)
                elapsed = wp.get_event_elapsed_time(begin, end)
                if i >= args.warmup:
                    samples.append(elapsed)
        med = float(np.median(samples))
        print(
            f"{queries},{batch},{compile_ms:.3f},{med:.6f},{np.quantile(samples, 0.1):.6f},"
            f"{np.quantile(samples, 0.9):.6f},{batch / (med * 0.001):.0f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--batch-sizes", type=str, default="1,10,100,1000,5000,10000")
    parser.add_argument("--d-hidden", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--precision-mode",
        type=str,
        default="fp32",
        choices=("fp32", "mixed", "fp64"),
        help="storage/compute dtypes for the warp kernel: fp32=storage+compute fp32, "
        "mixed=fp32 storage with fp64 compute, fp64=both fp64",
    )
    parser.add_argument(
        "--softplus", action="store_true", help="Profile opt-in fused Softplus only"
    )
    parser.add_argument("--dim", type=int, choices=(1, 2, 3), default=3, help="Softplus dimension")
    parser.add_argument("--block-dim", type=int, default=256, help="Raw Softplus Warp launch size")
    parser.add_argument(
        "--region-layout",
        choices=("shared", "per-output"),
        default="shared",
        help="Softplus region storage: one region per query, or expanded per output",
    )
    args = parser.parse_args()
    if args.softplus:
        _bench_softplus(args)
        return

    storage_dt = jnp.float64 if args.precision_mode == "fp64" else jnp.float32
    compute_dt = jnp.float64 if args.precision_mode in ("mixed", "fp64") else jnp.float32

    batch_sizes = [int(b) for b in args.batch_sizes.split(",") if b]
    print(f"Device: {jax.devices()[0]}")
    print(
        f"dim={DIM}  max_degree={MAX_DEGREE}  d_hidden={args.d_hidden}  "
        f"warmup={args.warmup}  iters={args.iters}"
    )
    print(
        f"precision_mode={args.precision_mode}  storage={storage_dt.__name__}  "
        f"compute={compute_dt.__name__}"
    )
    print()

    cols = ["Batch", "N_elem", "jax ms", "warp ms", "speedup", "jax accMB", "warp accMB"]
    widths = [6, 10, 9, 9, 9, 11, 11]
    print(" | ".join(f"{c:<{w}}" for c, w in zip(cols, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    key = jax.random.PRNGKey(0)

    for batch in batch_sizes:
        outer, inner, tr = _make_inputs(batch, args.d_hidden, key, dtype=storage_dt)

        # Build fresh kernel for this data_shape (lru-cached in real usage).
        kernel = build_compose_kernel(
            data_shape=(batch, args.d_hidden),
            jnp_dtype=storage_dt,
            dim=DIM,
            inner_degree=MAX_DEGREE,
            outer_degree=MAX_DEGREE,
            compute_dtype=compute_dt,
        )

        # Both paths are jitted so we compare steady-state kernel cost, not
        # the per-call Python overhead of the Warp FFI wrapper (which is
        # absorbed by XLA when the whole call is jitted — the realistic
        # usage via ``taylor_bounds``).
        def _jax_inner(o_r, o_il, o_iu, i_r, i_il, i_iu):
            return ipoly.compose_polynomials(
                MixedIntervalPolynomial(real_coeffs=o_r, interval_coeffs=Interval(o_il, o_iu)),
                MixedIntervalPolynomial(real_coeffs=i_r, interval_coeffs=Interval(i_il, i_iu)),
                dim_inner=DIM,
            )

        def _warp_inner(lo, up, o_r, o_il, o_iu, i_r, i_il, i_iu):
            return kernel(lo, up, o_r, o_il, o_iu, i_r, i_il, i_iu)

        jit_jax = jax.jit(_jax_inner)
        jit_warp = jax.jit(_warp_inner)

        def jax_call():
            return jit_jax(
                outer.real_coeffs,
                outer.interval_coeffs.lower,
                outer.interval_coeffs.upper,
                inner.real_coeffs,
                inner.interval_coeffs.lower,
                inner.interval_coeffs.upper,
            )

        def warp_call():
            return jit_warp(
                tr.lower,
                tr.upper,
                outer.real_coeffs,
                outer.interval_coeffs.lower,
                outer.interval_coeffs.upper,
                inner.real_coeffs,
                inner.interval_coeffs.lower,
                inner.interval_coeffs.upper,
            )

        t_jax = _time(jax_call, args.warmup, args.iters)
        t_warp = _time(warp_call, args.warmup, args.iters)

        jax_acc = _bytes_accessed(
            _jax_inner,
            outer.real_coeffs,
            outer.interval_coeffs.lower,
            outer.interval_coeffs.upper,
            inner.real_coeffs,
            inner.interval_coeffs.lower,
            inner.interval_coeffs.upper,
        )
        warp_acc = _bytes_accessed(
            _warp_inner,
            tr.lower,
            tr.upper,
            outer.real_coeffs,
            outer.interval_coeffs.lower,
            outer.interval_coeffs.upper,
            inner.real_coeffs,
            inner.interval_coeffs.lower,
            inner.interval_coeffs.upper,
        )

        n_elem = batch * args.d_hidden
        row = [
            f"{batch}",
            f"{n_elem}",
            f"{t_jax * 1e3:.3f}",
            f"{t_warp * 1e3:.3f}",
            f"{t_jax / t_warp:.2f}x",
            f"{jax_acc / (1024**2):.2f}",
            f"{warp_acc / (1024**2):.2f}",
        ]
        print(" | ".join(f"{c:<{w}}" for c, w in zip(row, widths)))


if __name__ == "__main__":
    main()
