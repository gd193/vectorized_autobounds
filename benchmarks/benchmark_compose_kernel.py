"""Device-only benchmark for retained optimized degree-2 Softplus."""

import argparse
import time


def _bench_softplus(args):
    """Device-only throughput; copies reset in-place inputs outside timing.

    Nsight Compute can target regex:compose_kernel with --launch-skip=WARMUP
    --launch-count=1. Block-size experiments here use raw Warp; the installed
    JAX FFI adapter fixes its block size at 256. Use its packed kernel here,
    with coefficient-major (coefficients, queries * hidden features) buffers.
    Cache state and clocks are not controlled: use Nsight for bottleneck data.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    import warp as wp

    from jnp_bounds.primitives import dispatch
    from jnp_bounds.types import Interval, MixedIntervalPolynomial
    from jnp_bounds.warp_kernels import build_composition_kernel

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
    with jax.enable_x64(dtype == np.float64):
        a = jnp.zeros(n, dtype)
        inner = MixedIntervalPolynomial.create(jnp.zeros(dim + 1, dtype), Interval(a, a), dim=dim)
        plan = dispatch.plan(
            "softplus", inner, dispatch.Selection(2, dim, "specialized", "warp_fused")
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
        kernel = build_composition_kernel(
            plan, batch, region_features=features if shared else 1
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
        choices=("fp32", "fp64"),
        help="Native storage and compute dtype",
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
    _bench_softplus(args)


if __name__ == "__main__":
    main()
