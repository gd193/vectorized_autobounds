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

`d_hidden = 128` works for both kinds, but with very different perf profiles:
- **fp16_tc**: fits in smem (~74 KB), runs fast — at B=1M, **1.5× faster than `use_warp=T`**.
- **bf16x9_ozaki**: hardware-too-large for static smem (222 KB > 100 KB cap), so the pipeline auto-flips both `W_in_smem=False` and `absW_in_smem=False` — weights stream from L1-cached global per (m, k) iter into a tiny per-warp scratch (37 KB total smem). Functionally correct (bit-equal numerics, FP32-ulp accuracy maintained) but the 9× compute factor + extra memory traffic make it **~3× slower than `use_warp=T`** at B=1M. Use only when FP32-ulp bound tightness at d_hidden=128 is required.

If your model doesn't fit, pass `use_tinynn=False`. Same return shape; routes through the general-purpose `taylor_bounds(use_warp=True) + jit(vmap(...))` path internally.

## `matmul_kind`
- **`"bf16x9_ozaki"` (default)** — FP32-ulp accuracy via 3-component bf16 splits with 9 cross-product mmas. ~1700× tighter bounds than fp16+widening, ≤21% kernel-cost overhead. Pick this unless you've measured a real reason not to.
- **`"fp16_tc"`** — single fp16 mma per layer + per-layer widening (γ=1.0). Slightly faster, much looser bounds.

## Performance (D=9, sm_120, batch sweep)

`bf16x9_ozaki` (default) wall-clock at varying d_hidden vs `use_warp=T`:

| d_hidden | batch     | bf16x9 *(default)* | fp16_tc | use_warp=T | bf16x9 vs uW |
|---|-----------|--------:|--------:|--------:|-------:|
| 32 |     1024  |   779 µs |  741 µs |   396 µs | 1.96× slower |
| 32 |   262144  | 14698 µs |  13633 µs | 23175 µs | **1.58× faster** |
| 32 |  1048576  | 57283 µs | 53163 µs | 99972 µs | **1.75× faster** |
| 64 |     1024  |   778 µs |  763 µs |   399 µs | 1.95× slower |
| 64 |  1048576  | 157578 µs | 116292 µs | 199270 µs | **1.27× faster** |
| 128 |    1024  |  6089 µs |  785 µs |   404 µs | 15.1× slower |
| 128 | 1048576  | 1154632 µs | 261512 µs | 398200 µs | 2.9× slower |

**Crossover for bf16x9 at d_hidden=32**: ~32k samples — below that, the legacy path wins on wall-clock; above, tinynn wins on speed AND gives FP32-ulp bounds.

**At d_hidden=128**: `fp16_tc` is the speed choice (1.5× faster than use_warp=T at B=1M); `bf16x9_ozaki` is functionally available (auto-flips both `W_in_smem` and `absW_in_smem` to False to fit smem) but pays ~3× cost vs use_warp=T due to its 9× compute factor.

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
