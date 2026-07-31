# Usage

The public `taylor_bounds` entry point supports any traced JAX function,
including MLPs that use JAX GEMMs and registered Warp enclosure kernels.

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
| --- | --- |
| `True` *(default for production)* | Routes elementwise enclose+compose through fused warp FFI kernels. ~10× faster than the pure-JAX path on GPU. Requires `warp` + a CUDA device. |
| `False` | Pure-JAX SIMT compose. Slower but no GPU/warp dependency; useful for CPU CI, JAX-only environments, and bit-equal regression baselines. |

Both backends produce the same `MixedIntervalPolynomial` shape: a real-coefficient
polynomial of degree `< max_degree` plus an `Interval` coefficient at degree
`max_degree` that bounds the truncated remainder over the trust region.

### Mixed precision — `precision_mode`

Only meaningful when `use_warp=True`. Selects the storage-vs-compute precision split
inside the warp compose kernels:

| `precision_mode` | storage (in JAX arrays) | compute (per-thread inside the kernel) |
| --- | --- | --- |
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
