# Usage

## Python and test commands

The supported runtime is Python 3.14. On the lab machines, the shared environment
is `/system/apps/userenv/volkmann/jax_env`; it currently provides Python 3.14.3.
The system `python` is a different interpreter. Make selects the lab's `jax_env`
when present; otherwise it uses `python3.14`. Override `PY` to select another
Python 3.14 environment. Pytest always runs through that interpreter.

```bash
make test-fast
make test-jax PY=/path/to/python3.14
# Optional parallel tests after installing the test extra (includes pytest-xdist):
make test-fast PYTEST_ARGS="-n 2"
```

Install the package and test dependencies with the chosen interpreter:
`python3.14 -m pip install -e './src[test]'`. JAX's accelerator packages must
match the machine's CUDA installation. The lab environment already supplies them.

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
| interval endpoints or midpoints | `[C_interval,B,*output_shape]` |
| compact radius for vector output `[H]` | `[C_interval,B,1]` |
| evaluated logical interval shape | `[B,*output_shape]` |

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

## Function and tracing contract

The last supplied positional argument is the bounded input; preceding arguments
are runtime parameters. Pass `trust_region_size` or `x_trust_region` by keyword.
Configure callable options with a closure or `functools.partial`. Output pytrees
are preserved, with each array leaf replaced by a `TaylorBounds` object.

Ordinary pure nested `jax.jit` and `jax.checkpoint` calls are interpreted
recursively. Effects, general control flow, unknown custom derivative wrappers,
and explicit call execution constraints such as donation are rejected. Registered
semantic composites can handle their custom derivative wrappers atomically.
Bounded inputs remain vectors `[D]` or batches `[B,D]`; degree zero is unsupported.
Type conversions of bounded values (such as `x.astype(...)`) are rejected,
including widening casts. Supply inputs and parameters in the intended dtype
before building bounds.

Composite recognition compares semantic parameters and captures exactly. Known
captures propagate through ordinary JIT/checkpoint arguments and returns;
runtime parameters remain dynamic even when supplied as concrete eager arrays.
An opaque custom-JVP composite can still be rejected under checkpoint: JAX may
rebuild its derivative thunk, whose equivalence the matcher does not assume.
Registration alone does not remove this derivative-metadata restriction.

Graph planning retains the original Jaxpr equations and captured constants.
`optimize=True` enables eligible graph fusion. Set `optimize=False` for unfused
execution; attaching a `trace_hook` does not change the optimization choice.
The hook receives `(operation, inputs, outputs, trust_region)` for each executed
step. `operation.eqns` identifies the original equations, including fused spans;
unavailable fused intermediates are not reconstructed. Hook values under JIT
are tracers and must not be retained outside the trace.

## Composition backends

`composition_implementation` selects `"jax"` (default), `"warp"`, or
`"warp_fused"`. `composition_algorithm` is required: `"generic"` uses generic
composition for every primitive. `composition_algorithm="softplus_cheap"` opts into specialized
Softplus composition: degree 1/2 in dimensions 1–3 and degree 3 in 1D.
`composition_algorithm="specialized"` also selects registered activation transfers
and degree-two exp/log and power composition. Other supported cases use the provider's
generic composition. JAX and Warp resolve the same catalog of primitives;
unsupported providers, degrees and layouts raise explicitly. See the architecture
guide below for the lower-level enclosure and composition interfaces.

These Warp paths support `batched=True` with the same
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

`"scalar_radius"` selects `ScalarRadius(midpoint, radius)`: an equal-width
axis-aligned box with one radius shared across the last feature axis. A midpoint
of shape `[..., H]` has radius shape `[..., 1]`; a scalar midpoint has a scalar
radius. Thus coefficient-major storage is `[C,B,H]` for midpoints and `[C,B,1]`
for radii. Each coefficient and query retains its own radius; radii are never
shared across those axes. A scalar output retains one radius per query.

```python
build = ab.taylor_bounds(
    f, 2, batched=True, interval_representation="scalar_radius",
    composition_algorithm="softplus_cheap", composition_implementation="warp_fused",
)
```

This option works with JAX and both Warp composition modes. Converting a
nonuniform box takes the maximum component radius within each feature vector,
so it can widen the box. Affine and nonlinear operations keep this compact
storage between operations, including Warp launches. Equal-width storage
reduces radius storage; repeated boxing can widen propagated enclosures.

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

### Precision selection — `precision_mode`

The optimized Warp kernels support native f32 and f64:

| `precision_mode` | storage and compute |
| --- | --- |
| `None` | matches input dtype |
| `"fp32"` | fp32; rejects fp64 storage |
| `"fp64"` | fp64; rejects fp32 storage |
| `"mixed"` | unsupported by retained Warp kernels |

For enclosure registration and Warp storage/composition protocols, see
[src/jnp_bounds/warp_kernels/README.md](src/jnp_bounds/warp_kernels/README.md).

### Design choices

- **Polynomial format.** A `MixedIntervalPolynomial` separates fixed floating-point (real) and
  remainder (interval) coefficients. The first `coeff_len(dim, N-1)` slots hold
  computed Taylor coefficients of degree `< N`; the remaining slots hold an
  Interval over the degree-`N` monomials, valid on `trust_region`. Compose
  preserves this shape. Polynomials with entirely fixed coefficients can keep
  that form until degree reduction is required.
- **Trust-region propagation.** Each elementwise compose computes the arg range
  from the inner polynomial's interval evaluation over the input trust region.
- **Activation registration.** Direct primitive bindings and semantic composite
  recognition let `f` use ordinary functions such as `jax.nn.softplus`.
  Register a provider and its graph form in `primitives.bindings` before
  constructing the transform; each transform freezes its binding registry.
  New elementwise providers inherit interpretation and batching without edits
  to those modules. See [Primitive providers](src/jnp_bounds/primitives/README.md).
- **Representation and dtype contracts.** `IntervalRep` in `jnp_bounds.types`
  describes interval pytrees with logical shape/dtype metadata. `Interval`,
  `MidpointRadius` and `ScalarRadius` implement it; endpoints are extracted
  through `interval_arithmetic`. `MixedIntervalPolynomial` requires a positive
  Python integer `dim`, including for constants in their ambient input domain.
  The dimension and basis tag are static JAX pytree metadata; coefficient arrays
  are the only leaves. Arithmetic derives the dimension from the polynomial and
  rejects mismatched domains. Scalar elemental enclosures have `dim=1`; composing
  them preserves the inner polynomial's dimension. The supported basis is `"monomial"`.
  Allocations inside the bound walk use
  `arithmetic.policy.{empty,zeros,array}`. This `DtypePolicy` pins storage dtype,
  including empty coefficient buffers when JAX x64 is enabled.
