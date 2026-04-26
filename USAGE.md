# Usage

Two public entry points:

| Use case | Entry point |
|---|---|
| Any traced JAX function (general-purpose) | [`taylor_bounds`](#general-purpose--taylor_bounds) |
| Batched MLP, `dim=3` / `d_hidden=32` / `swish` / `deg=2` | [`taylor_bounds_mlp`](#mlp-fast-path--taylor_bounds_mlp) |

---

## General-purpose — `taylor_bounds`

Trace any JAX-traceable function, get a per-sample bound closure. You wrap it with `vmap`/`jit` yourself.

```python
from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
import jax, jax.numpy as jnp

def f(x):                       # any JAX function: scalar / vector / MLP / ...
    return some_jax_expression(x)

per_sample = ab.taylor_bounds(
    f,
    max_degree=2,               # Taylor degree of the returned enclosure
    propagate_trust_regions=False,  # tighter bounds, more memory; rarely needed
    use_warp=True,              # True → fused Warp compose kernels (faster);
                                # False → pure-JAX SIMT compose (slower, no warp dep)
)

# per_sample takes (x0, trust_region) and returns a TaylorBounds for ONE sample.
# Vmap to handle a batch:
batched = jax.jit(jax.vmap(per_sample, in_axes=(0, None, None)))

trust_region = Interval(
    lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
    upper=jnp.array([ 0.05,  0.05,  0.05], jnp.float32),
)
result = batched(x_batch, trust_region, None)
# result.x0                              → (batch, dim)
# result.polynomial_enclosure.real_coeffs            → (batch, n_coef, d_out)
# result.polynomial_enclosure.interval_coeffs.lower  → (batch, n_coef, d_out)
# result.polynomial_enclosure.interval_coeffs.upper  → (batch, n_coef, d_out)
```

`use_warp=True` vs `False`:
- **`True`** — routes elementwise composes through fused Warp FFI kernels. Always faster on GPU; requires Warp + a CUDA device.
- **`False`** — pure-JAX implementation. Useful for CI/CPU tests, JAX-only environments, or debugging numerics divergence.

Trust region: pass either `x_trust_region` (an `Interval` over absolute coords) or `trust_region_size` (a scalar/array, makes a centered interval `±size/2` around `x0`). Exactly one.

Output axis order is `(batch, n_coef, d_out)` (vmap's natural stacking).

---

## MLP fast-path — `taylor_bounds_mlp`

Batched Taylor bounds for an MLP. Two backends, one signature.

```python
from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
import jax.numpy as jnp

bound_fn = ab.taylor_bounds_mlp(
    params,             # Params(weights=..., biases=...) or (weights, biases) tuple
    depth,              # int — number of Dense layers (≥ 3)
    batch_size,         # int — samples per call (static; baked into the jit)
    use_tinynn=True,    # opt into the tinynn fp16-TC / bf16x9 fast path
)

trust_region = Interval(
    lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
    upper=jnp.array([ 0.05,  0.05,  0.05], jnp.float32),
)

result = bound_fn(x_batch, trust_region)
# result.x0                                          → (batch, dim)
# result.polynomial_enclosure.real_coeffs            → (n_coef, batch, d_out)
# result.polynomial_enclosure.interval_coeffs.lower  → (n_coef, batch, d_out)
# result.polynomial_enclosure.interval_coeffs.upper  → (n_coef, batch, d_out)
```

## Fast-path contract (`use_tinynn=True`)
Validated up front; raises with a clear message if violated:
- input `dim = 3`
- `d_hidden ∈ {32, 64, 128}` (auto-detected from `params.weights[1].shape`; uniform across hidden layers)
- `max_degree = 2`
- `activation = "swish"`
- `depth ≥ 3`
- `matmul_kind = "bf16x9_ozaki"` requires `d_hidden ≤ 64` (hardware: Blackwell sm_120 caps static smem at 100 KB; bf16x9 weights at d_hidden=128 need 222 KB). The smem-fit gate raises a clear `ValueError` at build time pointing you to `matmul_kind="fp16_tc"`, which fits at d_hidden=128 (~74 KB).

If your model doesn't fit, pass `use_tinynn=False`. Same return shape; routes through the general-purpose `taylor_bounds(use_warp=True) + jit(vmap(...))` path internally.

## `matmul_kind`
- **`"bf16x9_ozaki"` (default)** — FP32-ulp accuracy via 3-component bf16 splits with 9 cross-product mmas. ~1700× tighter bounds than fp16+widening, ≤21% kernel-cost overhead. Pick this unless you've measured a real reason not to.
- **`"fp16_tc"`** — single fp16 mma per layer + per-layer widening (γ=1.0). Slightly faster, much looser bounds.

## Performance (D=9, sm_120)

| batch     | bf16x9 *(default)* | use_warp=T *(legacy)* | bf16x9 vs use_warp=T |
|-----------|--------:|--------:|-------:|
|     1024  |   743 µs |   417 µs | 1.77× slower |
|     4096  |   488 µs |   423 µs | 1.19× slower |
|    16384  |   874 µs |   671 µs | 1.33× slower |
|    65536  |  2386 µs |  4962 µs | **1.75× faster** |
|   262144  | 13282 µs | 23165 µs | **1.66× faster** |
| 1048576   | 52061 µs | 99890 µs | **1.81× faster** |

Crossover at ~32k samples — below that, the legacy path wins on wall-clock; above, tinynn wins **and** gives FP32-ulp bounds.

## Gotchas
- **Static `batch_size`.** Each unique `(depth, batch_size, matmul_kind)` builds + caches its own jit envelope and FFI. Vary the batch and you pay one compile per shape (~1-3 s). Hold it constant in hot loops.
- **`x_batch.shape[0] == batch_size` exactly** — this isn't a max, it's a static contract.
- **`activation="swish"` only** in the fast path.
- **Result axis order is `(n_coef, batch, d_out)`** for both backends — the dispatcher swaps `vmap`'s natural `(batch, n_coef, d_out)` to match.

## Tests
- `testing_notebooks/test_taylor_bounds_mlp.py` — dispatch-wrapper parity, containment, tree-structure, validity.
- `testing_notebooks/test_tinynn_pipeline_jit.py` — kernel-level validity + bench across batch sweep, `--matmul-kind {fp16_tc,bf16x9_ozaki}`.

---

## Picking between the two entry points

| Question | Pick |
|---|---|
| Is your function a vanilla MLP with `dim=3`, `d_hidden=32`, swish? | `taylor_bounds_mlp(use_tinynn=True)` |
| Is your function any other JAX expression? | `taylor_bounds(f, ..., use_warp=True)` |
| Need bit-equal numerics with the legacy path inside the new wrapper? | `taylor_bounds_mlp(use_tinynn=False)` |
| Want a CPU-friendly / no-warp baseline? | `taylor_bounds(f, ..., use_warp=False)` |
