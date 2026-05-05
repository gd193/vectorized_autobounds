# Usage

Two public entry points:

| Use case | Entry point |
|---|---|
| Any traced JAX function | [`taylor_bounds`](#taylor_bounds--general-purpose) |
| Batched MLP, `dim=3`, `d_hidden ∈ {32, 64, 128}`, `swish`, `deg=2`, `depth ≥ 3` | [`taylor_bounds_mlp`](#taylor_bounds_mlp--mlp-fast-path) |

---

## `taylor_bounds` — general purpose

Returns a per-sample bound closure over any JAX-traceable function. Wrap with
`vmap` / `jit` yourself.

```python
from jnp_bounds import autobounds as ab
from jnp_bounds.interval_arithmetic import Interval
import jax, jax.numpy as jnp

def f(x):
    return some_jax_expression(x)

per_sample = ab.taylor_bounds(
    f,
    max_degree=2,
    use_warp=True,                # warp-FFI compose (fast); see below
    precision_mode=None,          # None / "fp32" / "mixed" / "fp64"; see below
)
batched = jax.jit(jax.vmap(per_sample, in_axes=(0, None, None)))

trust_region = Interval(
    lower=jnp.array([-0.05, -0.05, -0.05], jnp.float32),
    upper=jnp.array([ 0.05,  0.05,  0.05], jnp.float32),
)
result = batched(x_batch, trust_region, None)
# result.x0                                          : (batch, dim)
# result.polynomial_enclosure.real_coeffs            : (batch, n_coef, d_out)
# result.polynomial_enclosure.interval_coeffs.lower  : ditto
# result.polynomial_enclosure.interval_coeffs.upper  : ditto
```

Trust region: pass either `x_trust_region` (an `Interval` over absolute coords) or
`trust_region_size` (scalar/array → centered `±size/2` interval around `x0`).
Exactly one.

Output axis order under `vmap` is `(batch, n_coef, d_out)`.

### Compose backends — `use_warp`

| value | description |
|---|---|
| `True` *(default for production)* | Routes elementwise enclose+compose through fused warp FFI kernels. ~10× faster than the pure-JAX path on GPU. Requires `warp` + a CUDA device. |
| `False` | Pure-JAX SIMT compose. Slower but no GPU/warp dependency; useful for CPU CI, JAX-only environments, and bit-equal regression baselines. |

Both backends produce the same `MixedIntervalPolynomial` shape: a real-coefficient
polynomial of degree `< max_degree` plus an `Interval` coefficient at degree
`max_degree` that bounds the truncated remainder over the trust region.

### Mixed precision — `precision_mode`

Only meaningful when `use_warp=True`. Selects the storage-vs-compute precision split
inside the warp compose kernels:

| `precision_mode` | storage (in JAX arrays) | compute (per-thread inside the kernel) |
|---|---|---|
| `None` *(default)* | matches input dtype | matches input dtype — current behaviour |
| `"fp32"` | fp32 | fp32 (errors on fp64 input) |
| `"mixed"` | fp32 | fp64 (errors on fp64 input) |
| `"fp64"` | fp64 | fp64 (errors on fp32 input) |

Mode/dtype mismatches raise `ValueError` — no silent demotion.

**When to pick `"mixed"`**: shallow models (depth ≤ 5) where fp32 storage
preserves bandwidth but fp32 round-to-nearest in the per-thread interval
arithmetic accumulates ~ulp drift per layer. On the bunny softplus MLP (depth=3,
d_hidden=32), `precision_mode="mixed"` eliminates fp32 validity violations
entirely — `raw_below: 6.9e-4 → 0` at deg=2 r=0.005, matching fp64 quality with
fp32 storage. Cost: ~30–50 % kernel slowdown on consumer GPUs (much less on
data-center GPUs). At deeper chains the bound width itself shrinks below fp32
storage precision; mixed mode no longer helps past depth ~7.

**Caveat — TF32 matmul.** JAX's default fp32 `dot_general` falls back to TF32
(10-bit mantissa) on Ampere+. With `precision_mode="mixed"` the compose-kernel
fp64 compute is then bottlenecked by the TF32 matmul errors that arrive at its
input. To get the full benefit:

```python
jax.config.update("jax_default_matmul_precision", "highest")
```

This is *not* set automatically — the global setting affects all JAX matmuls
in your process.

### Design choices

- **Polynomial format.** A `MixedIntervalPolynomial` separates exact (real) and
  remainder (interval) coefficients. The first `coeff_len(dim, N-1)` slots hold
  exact Taylor coefficients of degree `< N`; the remaining slots hold an
  Interval over the degree-`N` monomials, valid on `trust_region`. Compose
  preserves this shape.
- **Trust-region propagation.** By default each elementwise compose computes the
  arg range from the inner polynomial's interval evaluation over the input trust
  region. `propagate_trust_regions=True` carries a separately-tracked trust
  region through the jaxpr — tighter bounds, more memory, rarely needed.
- **Activation registration.** Activations (`softplus`, `swish`, `sigmoid`,
  `relu`, …) are hooked via a custom-primitive rewrite at module load time, so
  `f` can use plain `jax.nn.softplus(...)` rather than a special-cased call.
  Adding new activations: extend `intermediate_enclosures._JAXPR_REWRITE_RULES`.
- **Type seams (extension points).** The bound walk operates on objects
  satisfying two `typing.Protocol` declarations in `jnp_bounds.types`:
  `IntervalRep` (any `.lower` / `.upper` accessor object — the default
  `Interval` satisfies it; a future `(center, radius)` storage variant
  would too) and `PolynomialEnclosureRep` (`.real_coeffs`,
  `.interval_coeffs`, `.basis`). `MixedIntervalPolynomial.basis` defaults
  to `"monomial"`; the tag is reserved for future Bernstein/Chebyshev
  parallel implementations registered against the same dispatcher.
  Allocations inside the bound walk go through
  `arithmetic.policy.{empty,zeros,array}` (a `DtypePolicy` that pins
  storage dtype) — kills the `jnp.array([])` → fp64 leak class under
  x64=True. Protocols are mypy-checked only; runtime safety comes from
  `DtypePolicy` discipline, not annotations.

---

## `taylor_bounds_mlp` — MLP fast path

Batched Taylor bounds for a vanilla MLP. Two backends with the same return
signature.

```python
bound_fn = ab.taylor_bounds_mlp(
    params,             # Params(weights=..., biases=...) or (weights, biases) tuple
    depth,              # int — number of Dense layers (≥ 3)
    batch_size,         # int — samples per call (static; baked into the jit)
    use_tinynn=True,    # opt into the fp16-TC / bf16x9 fast path
    matmul_kind="bf16x9_ozaki",   # "bf16x9_ozaki" (default) or "fp16_tc"
)

result = bound_fn(x_batch, trust_region)
# result.polynomial_enclosure.real_coeffs            : (n_coef, batch, d_out)
# result.polynomial_enclosure.interval_coeffs.lower  : ditto
```

### Fast-path contract (`use_tinynn=True`)

Validated up front; raises with a clear message if violated:

- input `dim = 3`
- `d_hidden ∈ {32, 64, 128}` (auto-detected from `params.weights[1].shape`; uniform across hidden layers)
- `max_degree = 2`
- `activation = "swish"`
- `depth ≥ 3`

### `matmul_kind`

| kind | accuracy | speed |
|---|---|---|
| `"bf16x9_ozaki"` *(default)* | FP32-ulp (3-component bf16 split, 9 cross-product mmas) | ~1700× tighter bounds than fp16+widening; ≤21% extra kernel cost. Default. |
| `"fp16_tc"` | fp16 mma + per-layer widening (γ=1.0) | Faster but much looser bounds. |

### Performance (D=9, sm_120, batch sweep)

`bf16x9_ozaki` (default) wall-clock vs `use_warp=True` general path:

| d_hidden | batch | bf16x9 | fp16_tc | use_warp=T | bf16x9 vs uW |
|---|---|---:|---:|---:|---:|
| 32 | 1024 | 779 µs | 741 µs | 396 µs | 1.96× slower |
| 32 | 262144 | 14698 µs | 13633 µs | 23175 µs | **1.58× faster** |
| 32 | 1048576 | 57283 µs | 53163 µs | 99972 µs | **1.75× faster** |
| 64 | 1048576 | 157578 µs | 116292 µs | 199270 µs | **1.27× faster** |
| 128 | 1048576 | 1154632 µs | 261512 µs | 398200 µs | 2.9× slower |

`fp16_tc` is best at d_hidden=128 (fits smem). `bf16x9_ozaki` at d_hidden=128
auto-flips weights/|W| to global+L1 streaming (fits smem) but pays a 9×
compute factor — use only when FP32-ulp tightness is required at that width.

### `precision_mode` and `taylor_bounds_mlp`

The fast path (`use_tinynn=True`) uses `matmul_kind` for precision control;
passing a non-None `precision_mode` raises `ValueError`. The fallback path
(`use_tinynn=False`) routes to `taylor_bounds(use_warp=True)` and forwards
`precision_mode` unchanged.

### Gotchas

- **Static `batch_size`.** Each `(depth, batch_size, matmul_kind)` builds its
  own jit envelope and FFI; varying batch recompiles. Hold it constant in hot loops.
- **`x_batch.shape[0] == batch_size` exactly.** Not a max — a static contract.
- **Output axis order is `(n_coef, batch, d_out)` for both fast-path backends**
  — the dispatcher swaps `vmap`'s natural `(batch, n_coef, d_out)` to match.

---

## Picking between the two entry points

| Question | Pick |
|---|---|
| Vanilla MLP matching the fast-path contract? | `taylor_bounds_mlp(use_tinynn=True)` |
| Any other JAX expression? | `taylor_bounds(..., use_warp=True)` |
| Need bit-equal numerics with the general path inside an MLP wrapper? | `taylor_bounds_mlp(use_tinynn=False)` |
| CPU-friendly / no-warp baseline? | `taylor_bounds(..., use_warp=False)` |
| Tighter validity at fp32 storage cost on a shallow MLP? | `taylor_bounds(..., use_warp=True, precision_mode="mixed")` + `jax_default_matmul_precision="highest"` |
