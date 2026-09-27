# Usage

## Coefficient-major JAX queries

Use `batched=True` for independent queries. The network is traced for one input
`[D]`; the interpreter maps its operations over queries while preserving
coefficient-first arrays between operations.

```python
import jax
import jax.numpy as jnp
from jnp_bounds import autobounds as ab

jax.config.update("jax_default_matmul_precision", "highest")

def f(params, x):
    return jax.nn.softplus(x @ params["weight"] + params["bias"])

build = jax.jit(ab.taylor_bounds(
    f, max_degree=2, batched=True,
    composition_algorithm="softplus_cheap",
    composition_implementation="jax",
))
# params are shared runtime inputs; centers has shape [B, D].
bounds = build(params, centers, trust_region_size=jnp.asarray(0.04, centers.dtype))
values = jax.jit(lambda b, x: b(x))(bounds, points)  # points: [B, D]
# For samples [B, S, D]:
sample_values = jax.jit(lambda b, xs: jax.vmap(b, in_axes=1, out_axes=1)(xs))(
    bounds, samples
)
```

| Array | Shape |
| --- | --- |
| `bounds.x0` | `[B,D]` |
| fixed coefficients | `[C_real,B,*output_shape]` |
| interval storage components | `[C_interval,B,*output_shape]` |
| evaluated interval components | `[B,*output_shape]` |

The coefficient counts may differ, but all coefficient arrays use the same axis
order, including empty blocks. Shared weights have no query axis. Constant-factor
affine operations contract full coefficient blocks using optimized JAX dots and
the existing interval matrix arithmetic; they do not stack individual matmuls.
JAX/XLA chooses physical layouts; logical axis order alone does not guarantee
copy-free code on every backend.

Pass exactly one of:

- `trust_region_size`: full centered width, scalar, `[B,1]`, or `[B,D]`.
- `x_trust_region=Interval(lower, upper)`: absolute endpoints, both `[B,D]`.

Without `batched=True`, centers are `[D]` and coefficients are
`[C,*output_shape]`. A batched bound evaluates one point per query; use ordinary
`vmap` over a sample axis for multiple points.

## Composition backends

`composition_implementation` selects `"jax"` (default), `"warp"`, or
`"warp_fused"`. `composition_algorithm="softplus_cheap"` opts into specialized
quadratic Softplus composition: cheap in 1D and secant transfer in higher
dimensions; other cases use standard composition.

The opt-in degree-2 Warp Softplus path supports `batched=True` with the same
coefficient-major layout. Ordinary outer `vmap` remains supported.

## Interval representation

Select storage at construction/trace time:

```python
build = ab.taylor_bounds(
    f, 2, batched=True, interval_representation="midpoint_radius",
    composition_algorithm="softplus_cheap", composition_implementation="warp_fused",
)
# bounds = build(params, centers, trust_region_size=...)
from jnp_bounds import interval_arithmetic as ia
lo, hi = ia.endpoints(bounds(points))
```

`"endpoints"` selects `Interval(lower, upper)`; `"midpoint_radius"` selects
`MidpointRadius(midpoint, radius)`, representing [m-r, m+r]. The default
(`None`) preserves an explicitly supplied region's representation, or uses
endpoints when a region is constructed from its width. Both retain [C,B,H].
Use `ia.convert(interval, RepresentationClass)` for explicit conversion.

Midpoint/radius has native addition, multiplication, reductions and
interval–point matrix multiplication. The affine path uses three optimized
JAX contractions directly on m/r. Opt-in Warp Softplus loads/stores m/r
and converts to endpoint formulas only in thread-local registers; it does not
materialize endpoint arrays between affine and Softplus layers.

Power, intersection and opaque bilinear algorithms explicitly use the existing
endpoint implementations. Native m/r multiplication recenters to the exact
product hull in real arithmetic; downward shift and upward radius corrections
cover floating-point rounding. Endpoint and m/r paths can still differ by
rounding and conversion, rather than the earlier unshifted-product widening.
This is an opt-in representation, not an accuracy upgrade.

Conversions account for rounding using the existing interval corrections.
Native midpoint/radius addition and multiplication require finite inputs and
intermediates, including rounding corrections. Infinity and overflow recovery
are outside their contract; these hot paths do not repair unusable bounds.

The affine error bound assumes full-precision, finite normal arithmetic without
underflow/overflow; backend flush-to-zero and existing nonlinear numerical
limitations remain. An unbounded one-sided interval widens to the whole real
line in symmetric storage. Separate Warp enclosure/composition calls store an
intermediate interval, so their interval coefficient bits need not match fused
execution. Fixed lower-degree coefficients are unchanged by the representation.

### Mixed precision — `precision_mode`

Only meaningful for Warp implementations. Selects the storage-vs-compute precision split
inside the warp compose kernels:

| `precision_mode` | storage (in JAX arrays) | compute (per-thread inside the kernel) |
| --- | --- | --- |
| `None` *(default)* | matches input dtype | matches input dtype — current behaviour |
| `"fp32"` | fp32 | fp32 (errors on fp64 input) |
| `"mixed"` | fp32 | fp64 (errors on fp64 input) |
| `"fp64"` | fp64 | fp64 (errors on fp32 input) |

Mode/dtype mismatches raise `ValueError` — no silent demotion. The opt-in
Softplus Warp kernels require matching storage/compute dtypes; `mixed` is
not supported on that path.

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

- **Polynomial format.** A `MixedIntervalPolynomial` separates fixed floating-point (real) and
  remainder (interval) coefficients. The first `coeff_len(dim, N-1)` slots hold
  computed Taylor coefficients of degree `< N`; the remaining slots hold an
  Interval over the degree-`N` monomials, valid on `trust_region`. Compose
  preserves this shape.
- **Trust-region propagation.** Each elementwise compose computes the arg range
  from the inner polynomial's interval evaluation over the input trust region.
- **Activation registration.** Activations (`softplus`, `swish`, `sigmoid`,
  `relu`, …) are hooked via a custom-primitive rewrite at module load time, so
  `f` can use plain `jax.nn.softplus(...)` rather than a special-cased call.
  Adding new activations: extend `intermediate_enclosures._JAXPR_REWRITE_RULES`.
- **Type seams (extension points).** The bound walk operates on objects
  satisfying two `typing.Protocol` declarations in `jnp_bounds.types`:
  `IntervalRep` (aligned pytree leaves with shape/dtype metadata; both
  `Interval` and `MidpointRadius` implement it; endpoints are extracted
  through `interval_arithmetic`, not required storage accessors) and `PolynomialEnclosureRep` (`.real_coeffs`,
  `.interval_coeffs`, `.basis`). `MixedIntervalPolynomial.basis` defaults
  to `"monomial"`; the tag is reserved for future Bernstein/Chebyshev
  parallel implementations registered against the same dispatcher.
  Allocations inside the bound walk go through
  `arithmetic.policy.{empty,zeros,array}` (a `DtypePolicy` that pins
  storage dtype) — kills the `jnp.array([])` → fp64 leak class under
  x64=True. Protocols are mypy-checked only; runtime safety comes from
  `DtypePolicy` discipline, not annotations.
