"""Layer 3 of the launch-overhead measurement plan.

Three types of jit'd chains, each with N ops of matched GPU work:
  * ``cublas_only`` — N back-to-back ``jnp.einsum`` GEMMs
  * ``warp_only``   — N back-to-back Warp FFI fused-compose calls
  * ``alternating`` — cuBLAS → Warp → cuBLAS → ... for N total ops
  * ``grouped``     — CCCCC WWWWW CCCCC WWWWW (same N, fewer transitions)

For each, we measure wall-clock per-call at several N values and fit
``time(N) = a + b·N``; the slope ``b`` is per-op launch overhead +
compute.  Differences between chain types isolate transition cost.

Usage:
    python testing_notebooks/bench_chain_overhead.py
    python testing_notebooks/bench_chain_overhead.py --batch 4096
    python testing_notebooks/bench_chain_overhead.py --no-jit   # one-shot launches
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from collections.abc import Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax
import jax.numpy as jnp

from jnp_bounds.elementwise_functions import FUNCTION_NAME_MAP
from jnp_bounds.warp_kernels.compose_polynomials.builder import build_compose_kernel

# ── controlled chain factories ────────────────────────────────────


def _make_cublas_op(features: int):
    """Returns a function x -> x @ W that's one cuBLAS SGEMM."""
    W = jnp.asarray(
        jax.random.uniform(jax.random.PRNGKey(0), (features, features), jnp.float32, -0.1, 0.1)
    )

    def op(x):
        return x @ W

    return op


def _make_warp_op(batch: int, features: int, dim: int = 3):
    """Returns a function (real, lo, hi) -> (real', lo', hi') that's one Warp
    fused compose kernel at deg=2.
    """
    compose = build_compose_kernel(
        (batch, features),
        jnp_dtype=jnp.float32,
        dim=dim,
        inner_degree=2,
        outer_degree=2,
        function_index=FUNCTION_NAME_MAP["swish"],
        return_jax_ffi_flag=True,
    )
    tr_lo = jnp.full((dim,), -0.2, jnp.float32)
    tr_hi = jnp.full((dim,), 0.2, jnp.float32)

    def op(real, lo, hi):
        r, il, iu = compose(tr_lo, tr_hi, real, lo, hi)
        return r, il, iu

    return op


def _cublas_chain(N: int, batch: int, features: int) -> Callable:
    op = _make_cublas_op(features)

    def chain(x):
        for _ in range(N):
            x = op(x)
        return x

    return chain


def _warp_chain(N: int, batch: int, features: int) -> Callable:
    op = _make_warp_op(batch, features)

    def chain(real, lo, hi):
        for _ in range(N):
            real, lo, hi = op(real, lo, hi)
        return real, lo, hi

    return chain


def _alternating_chain(N: int, batch: int, features: int) -> Callable:
    """N total ops, cuBLAS → Warp → cuBLAS → Warp → ...

    cuBLAS acts on ``real`` (the first coeff slot) and leaves lo/hi
    intact; Warp acts on all three.  Simulates the real pipeline's
    alternation pattern where each Dense updates the real tensor and
    each swish fuses across all three.
    """
    gemm_op = _make_cublas_op(features)
    warp_op = _make_warp_op(batch, features)

    def chain(real, lo, hi):
        for i in range(N):
            if i % 2 == 0:
                # cuBLAS on real part (broadcasts over slot + batch dims)
                real = real @ gemm_op.__closure__[0].cell_contents  # W
            else:
                real, lo, hi = warp_op(real, lo, hi)
        return real, lo, hi

    return chain


def _grouped_chain(N: int, batch: int, features: int) -> Callable:
    """N total ops, blocks of 5 cuBLAS followed by 5 Warp, etc.

    Same count, fewer transitions — the difference vs alternating gives
    the per-transition cost.
    """
    gemm_op = _make_cublas_op(features)
    warp_op = _make_warp_op(batch, features)
    group_size = 5
    W = gemm_op.__closure__[0].cell_contents

    def chain(real, lo, hi):
        i = 0
        block_is_cublas = True
        while i < N:
            blen = min(group_size, N - i)
            if block_is_cublas:
                for _ in range(blen):
                    real = real @ W
            else:
                for _ in range(blen):
                    real, lo, hi = warp_op(real, lo, hi)
            i += blen
            block_is_cublas = not block_is_cublas
        return real, lo, hi

    return chain


# ── timing ─────────────────────────────────────────────────────────


def _bench(fn, args, warmup=3, iters=30):
    for _ in range(warmup):
        r = fn(*args)
    jax.block_until_ready(r)
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        r = fn(*args)
        jax.block_until_ready(r)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def _linear_fit(points):
    if len(points) < 2:
        return None, None
    n = len(points)
    xs = [float(x) for x, _ in points]
    ys = [y for _, y in points]
    xm = sum(xs) / n
    ym = sum(ys) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) ** 2 for x in xs)
    b = num / den if den else 0.0
    a = ym - b * xm
    return a, b


# ── main ──────────────────────────────────────────────────────────


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--features", type=int, default=32)
    p.add_argument("--Ns", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--no-jit", action="store_true")
    args = p.parse_args()

    B, F = args.batch, args.features
    num_real = 4
    num_intv = 6  # dim=3, deg=2

    # Inputs
    real = jnp.asarray(
        jax.random.normal(jax.random.PRNGKey(0), (num_real, B, F), jnp.float32) * 0.1
    )
    lo = jnp.asarray(jax.random.normal(jax.random.PRNGKey(1), (num_intv, B, F), jnp.float32) * 0.05)
    hi = lo + jnp.asarray(
        jax.random.uniform(jax.random.PRNGKey(2), (num_intv, B, F), jnp.float32) * 0.02
    )
    x = jnp.asarray(jax.random.normal(jax.random.PRNGKey(3), (B, F), jnp.float32) * 0.1)

    def _wrap(fn):
        if args.no_jit:
            return fn
        return jax.jit(fn)

    chains = {
        "cuBLAS only": (_cublas_chain, (x,)),
        "Warp only": (_warp_chain, (real, lo, hi)),
        "alternating": (_alternating_chain, (real, lo, hi)),
        "grouped (b5)": (_grouped_chain, (real, lo, hi)),
    }

    print(f"batch={B} features={F}  (jit={'off' if args.no_jit else 'on'})")
    print("─" * 78)

    per_type: dict[str, list[tuple[int, float]]] = {k: [] for k in chains}
    for name, (factory, inputs) in chains.items():
        for N in args.Ns:
            chain = _wrap(factory(N, B, F))
            t = _bench(chain, inputs)
            per_type[name].append((N, t))
        xs = per_type[name]
        a, b = _linear_fit(xs)
        line = "  ".join(f"N={n:2d}: {t * 1e6:>7.1f}µs" for n, t in xs)
        print(f"  {name:<15s}  {line}")
        print(f"  {'':<15s}  fit: intercept={a * 1e6:>6.1f}µs   slope={b * 1e6:>6.2f}µs/op")

    # Compare slopes
    print("─" * 78)
    slopes = {}
    for name in chains:
        _, b = _linear_fit(per_type[name])
        slopes[name] = b
    print("Per-op slope breakdown:")
    for name, s in slopes.items():
        print(f"  {name:<15s}  {s * 1e6:>7.2f}µs / op")
    # alternating has ~N-1 transitions; grouped has ~N/5 transitions
    if "alternating" in slopes and "grouped (b5)" in slopes:
        # differential:  alt slope  -  grouped slope  ≈  (1 - 1/5) * per-transition
        alt_transitions_per_op = 1.0
        grouped_transitions_per_op = 1.0 / 5.0
        diff = slopes["alternating"] - slopes["grouped (b5)"]
        per_transition = diff / (alt_transitions_per_op - grouped_transitions_per_op)
        print(f"\n  implied per-transition overhead: {per_transition * 1e6:>7.2f}µs")


if __name__ == "__main__":
    main()
