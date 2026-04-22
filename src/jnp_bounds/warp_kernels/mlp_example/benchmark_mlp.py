"""Throughput benchmark: Warp tiled MLP vs JAX MLP.

Measures forward-pass and forward+backward throughput for the same
architecture (positional encoding → 4-layer ReLU MLP) on both
frameworks.  Each measurement excludes compilation / warm-up time.

Usage:
    python benchmark_mlp.py [--batch-size N] [--warmup W] [--iters I]
"""

import argparse
import time
from functools import partial

import numpy as np

# ── configuration ───────────────────────────────────────────────────

NUM_FREQ = 8
DIM_IN = 4 * NUM_FREQ
DIM_HID = 32
DIM_OUT = 3
IMG_WIDTH = 512
IMG_HEIGHT = 512


# ── helpers ─────────────────────────────────────────────────────────

def _print_header(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def _report(label: str, n_iters: int, batch_size: int, elapsed: float):
    samples = n_iters * batch_size
    throughput = samples / elapsed
    ms_per_iter = elapsed / n_iters * 1000
    print(f"  {label:30s}  {ms_per_iter:8.3f} ms/iter  "
          f"{throughput / 1e6:8.3f} M samples/s")


# ── JAX benchmark ──────────────────────────────────────────────────

def benchmark_jax(batch_size: int, warmup: int, iters: int):
    import jax
    import jax.numpy as jnp
    import optax

    _print_header("JAX (jit-compiled, XLA)")

    dtype = jnp.float16
    rng = jax.random.PRNGKey(45)

    # init params
    def _layer(rng, fan_in, fan_out):
        k1, k2 = jax.random.split(rng)
        import math
        bound = 1.0 / math.sqrt(fan_in)
        w = jax.random.uniform(k1, (fan_out, fan_in), dtype=dtype,
                               minval=-bound, maxval=bound)
        b = jax.random.uniform(k2, (fan_out, 1), dtype=dtype,
                               minval=-bound, maxval=bound)
        return {"w": w, "b": b}

    keys = jax.random.split(rng, 4)
    params = {
        "layer0": _layer(keys[0], DIM_IN, DIM_HID),
        "layer1": _layer(keys[1], DIM_HID, DIM_HID),
        "layer2": _layer(keys[2], DIM_HID, DIM_HID),
        "layer3": _layer(keys[3], DIM_HID, DIM_OUT),
    }

    # positional encoding
    def positional_encoding(indices):
        row = (indices // IMG_WIDTH).astype(jnp.float32)
        col = (indices % IMG_WIDTH).astype(jnp.float32)
        x = (row / IMG_WIDTH - 0.5) * 2.0
        y = (col / IMG_HEIGHT - 0.5) * 2.0
        freqs = jnp.pow(2.0, jnp.arange(NUM_FREQ, dtype=jnp.float32)) * jnp.pi
        sx = jnp.sin(freqs[:, None] * x[None, :])
        cx = jnp.cos(freqs[:, None] * x[None, :])
        sy = jnp.sin(freqs[:, None] * y[None, :])
        cy = jnp.cos(freqs[:, None] * y[None, :])
        return jnp.stack([sx, cx, sy, cy], axis=1).reshape(DIM_IN, -1).astype(dtype)

    def forward(params, encoding):
        z = encoding
        for name in ("layer0", "layer1", "layer2"):
            p = params[name]
            z = jax.nn.relu(p["w"] @ z + p["b"])
        p = params["layer3"]
        return jax.nn.relu(p["w"] @ z + p["b"])

    def loss_fn(params, encoding, target):
        pred = forward(params, encoding)
        diff = pred.astype(jnp.float32) - target
        return jnp.mean(diff ** 2)

    indices = jnp.arange(batch_size, dtype=jnp.int32)
    encoding = positional_encoding(indices)
    target = jax.random.normal(jax.random.PRNGKey(0), (DIM_OUT, batch_size),
                               dtype=jnp.float32)

    # ── forward only ──
    fwd_jit = jax.jit(partial(forward, encoding=encoding))
    out = fwd_jit(params)
    jax.block_until_ready(out)

    # warm up
    for _ in range(warmup):
        out = fwd_jit(params)
    jax.block_until_ready(out)

    t0 = time.perf_counter()
    for _ in range(iters):
        out = fwd_jit(params)
    jax.block_until_ready(out)
    _report("forward", iters, batch_size, time.perf_counter() - t0)

    # ── forward + backward ──
    grad_fn = jax.jit(jax.grad(loss_fn))
    grads = grad_fn(params, encoding, target)
    jax.block_until_ready(grads)

    for _ in range(warmup):
        grads = grad_fn(params, encoding, target)
    jax.block_until_ready(grads)

    t0 = time.perf_counter()
    for _ in range(iters):
        grads = grad_fn(params, encoding, target)
    jax.block_until_ready(grads)
    _report("forward + backward", iters, batch_size, time.perf_counter() - t0)

    # ── forward + backward + optimizer step ──
    optimizer = optax.adam(learning_rate=0.01)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, encoding, target):
        grads = jax.grad(loss_fn)(params, encoding, target)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state

    params_t, opt_state_t = train_step(params, opt_state, encoding, target)
    jax.block_until_ready(params_t)

    for _ in range(warmup):
        params_t, opt_state_t = train_step(params_t, opt_state_t, encoding, target)
    jax.block_until_ready(params_t)

    t0 = time.perf_counter()
    for _ in range(iters):
        params_t, opt_state_t = train_step(params_t, opt_state_t, encoding, target)
    jax.block_until_ready(params_t)
    _report("train step (fwd+bwd+adam)", iters, batch_size, time.perf_counter() - t0)


# ── Warp benchmark ─────────────────────────────────────────────────

def benchmark_warp(batch_size: int, warmup: int, iters: int):
    import warp as wp

    _print_header("Warp (tiled kernel, CUDA)")

    rng = np.random.default_rng(45)
    dtype = wp.float16
    NUM_THREADS = 32

    def create_layer(dim_in, dim_out):
        bound = 1.0 / np.sqrt(dim_in)
        w = rng.uniform(-bound, bound, (dim_out, dim_in))
        b = rng.uniform(-bound, bound, (dim_out, 1))
        return (
            wp.array(w, dtype=dtype, requires_grad=True),
            wp.array(b, dtype=dtype, requires_grad=True),
        )

    weights_0, bias_0 = create_layer(DIM_IN, DIM_HID)
    weights_1, bias_1 = create_layer(DIM_HID, DIM_HID)
    weights_2, bias_2 = create_layer(DIM_HID, DIM_HID)
    weights_3, bias_3 = create_layer(DIM_HID, DIM_OUT)

    indices = np.arange(batch_size, dtype=np.int32)
    wp_indices = wp.array(indices)
    reference = wp.array(rng.standard_normal((DIM_OUT, batch_size)), dtype=float)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    # import the kernel from the Warp MLP
    from tiled_images_mlp import compute

    # ── forward only (no loss/grad) ──
    # warm up
    for _ in range(warmup):
        wp.launch(
            compute, dim=[batch_size],
            inputs=[
                wp_indices, weights_0, bias_0, weights_1, bias_1,
                weights_2, bias_2, weights_3, bias_3,
                reference, None, None,
            ],
            block_dim=NUM_THREADS,
        )
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        wp.launch(
            compute, dim=[batch_size],
            inputs=[
                wp_indices, weights_0, bias_0, weights_1, bias_1,
                weights_2, bias_2, weights_3, bias_3,
                reference, None, None,
            ],
            block_dim=NUM_THREADS,
        )
    wp.synchronize()
    _report("forward", iters, batch_size, time.perf_counter() - t0)

    # ── forward + backward ──
    for _ in range(warmup):
        loss.zero_()
        with wp.Tape() as tape:
            wp.launch(
                compute, dim=[batch_size],
                inputs=[
                    wp_indices, weights_0, bias_0, weights_1, bias_1,
                    weights_2, bias_2, weights_3, bias_3,
                    reference, loss, None,
                ],
                block_dim=NUM_THREADS,
            )
        tape.backward(loss)
        tape.zero()
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        loss.zero_()
        with wp.Tape() as tape:
            wp.launch(
                compute, dim=[batch_size],
                inputs=[
                    wp_indices, weights_0, bias_0, weights_1, bias_1,
                    weights_2, bias_2, weights_3, bias_3,
                    reference, loss, None,
                ],
                block_dim=NUM_THREADS,
            )
        tape.backward(loss)
        tape.zero()
    wp.synchronize()
    _report("forward + backward", iters, batch_size, time.perf_counter() - t0)

    # ── forward + backward + optimizer step ──
    params = [weights_0, bias_0, weights_1, bias_1,
              weights_2, bias_2, weights_3, bias_3]
    optimizer_grads = [p.grad.flatten() for p in params]
    optimizer_inputs = [p.flatten() for p in params]
    optimizer = wp.optim.Adam(optimizer_inputs, lr=0.01)

    for _ in range(warmup):
        loss.zero_()
        with wp.Tape() as tape:
            wp.launch(
                compute, dim=[batch_size],
                inputs=[
                    wp_indices, weights_0, bias_0, weights_1, bias_1,
                    weights_2, bias_2, weights_3, bias_3,
                    reference, loss, None,
                ],
                block_dim=NUM_THREADS,
            )
        tape.backward(loss)
        optimizer.step(optimizer_grads)
        tape.zero()
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        loss.zero_()
        with wp.Tape() as tape:
            wp.launch(
                compute, dim=[batch_size],
                inputs=[
                    wp_indices, weights_0, bias_0, weights_1, bias_1,
                    weights_2, bias_2, weights_3, bias_3,
                    reference, loss, None,
                ],
                block_dim=NUM_THREADS,
            )
        tape.backward(loss)
        optimizer.step(optimizer_grads)
        tape.zero()
    wp.synchronize()
    _report("train step (fwd+bwd+adam)", iters, batch_size, time.perf_counter() - t0)


# ── Fused-native Warp benchmark (forward only) ─────────────────────

def benchmark_fused_native(batch_size: int, warmup: int, iters: int):
    import warp as wp

    _print_header("Warp fused-native (single kernel, CUDA)")

    rng = np.random.default_rng(45)
    dtype = wp.float16

    def create_layer(dim_in, dim_out):
        bound = 1.0 / np.sqrt(dim_in)
        w = rng.uniform(-bound, bound, (dim_out, dim_in))
        b = rng.uniform(-bound, bound, (dim_out, 1))
        return wp.array(w, dtype=dtype), wp.array(b, dtype=dtype)

    w0, b0 = create_layer(DIM_IN, DIM_HID)
    w1, b1 = create_layer(DIM_HID, DIM_HID)
    w2, b2 = create_layer(DIM_HID, DIM_HID)
    w3, b3 = create_layer(DIM_HID, DIM_OUT)

    indices = wp.array(np.arange(batch_size, dtype=np.int32))
    encoding_scratch = wp.zeros((DIM_IN, batch_size), dtype=dtype)
    out = wp.zeros((DIM_OUT, batch_size), dtype=float)

    from fused_mlp_native import launch_fused_mlp

    def step():
        launch_fused_mlp(
            indices, [w0, b0, w1, b1, w2, b2, w3, b3],
            encoding_scratch, out, batch_size,
        )

    for _ in range(warmup):
        step()
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    wp.synchronize()
    _report("forward (fused)", iters, batch_size, time.perf_counter() - t0)


# ── Fused-tc Warp benchmark (tensor cores, forward only) ──────────

def benchmark_fused_tc_native(batch_size: int, warmup: int, iters: int):
    import warp as wp

    _print_header("Warp fused-native-TC (tensor cores)")

    rng = np.random.default_rng(45)
    dtype = wp.float16

    def create_layer(dim_in, dim_out):
        bound = 1.0 / np.sqrt(dim_in)
        w = rng.uniform(-bound, bound, (dim_out, dim_in))
        b = rng.uniform(-bound, bound, (dim_out, 1))
        return wp.array(w, dtype=dtype), wp.array(b, dtype=dtype)

    w0, b0 = create_layer(DIM_IN, DIM_HID)
    w1, b1 = create_layer(DIM_HID, DIM_HID)
    w2, b2 = create_layer(DIM_HID, DIM_HID)
    w3, b3 = create_layer(DIM_HID, DIM_OUT)

    indices = wp.array(np.arange(batch_size, dtype=np.int32))
    encoding_scratch = wp.zeros((DIM_IN, batch_size), dtype=dtype)
    out = wp.zeros((DIM_OUT, batch_size), dtype=float)

    from fused_mlp_tc_native import launch_fused_mlp_tc

    def step():
        launch_fused_mlp_tc(
            indices, [w0, b0, w1, b1, w2, b2, w3, b3],
            encoding_scratch, out, batch_size,
        )

    for _ in range(warmup):
        step()
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    wp.synchronize()
    _report("forward (fused-tc)", iters, batch_size, time.perf_counter() - t0)


# ── main ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--batch-size", type=int, default=1024,
                        help="Samples per iteration.")
    parser.add_argument("--warmup", type=int, default=50,
                        help="Warm-up iterations (excluded from timing).")
    parser.add_argument("--iters", type=int, default=500,
                        help="Timed iterations.")
    parser.add_argument("--jax-only", action="store_true",
                        help="Only run JAX benchmark.")
    parser.add_argument("--warp-only", action="store_true",
                        help="Only run tiled-Warp benchmark.")
    parser.add_argument("--fused-only", action="store_true",
                        help="Only run fused-native Warp benchmark.")
    parser.add_argument("--no-fused", action="store_true",
                        help="Skip the fused-native Warp benchmark.")
    parser.add_argument("--fused-tc-only", action="store_true",
                        help="Only run tensor-core fused-native benchmark.")
    parser.add_argument("--no-fused-tc", action="store_true",
                        help="Skip the tensor-core fused-native benchmark.")
    args = parser.parse_args()

    print(f"Batch size: {args.batch_size}  |  "
          f"Warmup: {args.warmup}  |  Iters: {args.iters}")
    print(f"Architecture: {DIM_IN}→{DIM_HID}→{DIM_HID}→{DIM_HID}→{DIM_OUT} "
          f"(float16)")

    exclusive = args.warp_only or args.fused_only or args.fused_tc_only or args.jax_only
    run_jax = args.jax_only or (not exclusive)
    run_warp = args.warp_only or (not exclusive)
    run_fused = (args.fused_only or (not exclusive)) and not args.no_fused
    run_fused_tc = (args.fused_tc_only or (not exclusive)) and not args.no_fused_tc

    if run_jax:
        benchmark_jax(args.batch_size, args.warmup, args.iters)
    if run_warp:
        benchmark_warp(args.batch_size, args.warmup, args.iters)
    if run_fused:
        benchmark_fused_native(args.batch_size, args.warmup, args.iters)
    if run_fused_tc:
        benchmark_fused_tc_native(args.batch_size, args.warmup, args.iters)

    if sum([run_jax, run_warp, run_fused, run_fused_tc]) >= 2:
        print(f"\n{'=' * 60}")
        print("  Compare the ms/iter and M samples/s numbers above.")
        print(f"{'=' * 60}")
