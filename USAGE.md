# Usage — `taylor_bounds_mlp`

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
- `d_hidden = 32` for every hidden layer
- `max_degree = 2`
- `activation = "swish"`
- `depth ≥ 3`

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
