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
    interval_representation="endpoints",
    composition_algorithm="specialized",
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

`composition_implementation` selects `"jax"` (default) or `"warp"`.
`composition_algorithm` is required: `"generic"` uses generic
composition for every primitive. `composition_algorithm="specialized"` opts into specialized
Softplus composition and degree-two transfers for `exp`, `log`, powers, `tanh`,
`sigmoid`, `sin`, `cos`, exact `gelu`, and `swish`. With Warp, scalar float32
quadratics can select stationary-candidate providers through
`providers={"swish": "swish/sharp", "gelu": "gelu/sharp", "sin": "sin/sharp", "cos": "cos/sharp"}`.
Omit entries to keep their default providers. Other supported cases use the provider's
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
    composition_algorithm="specialized", composition_implementation="warp",
)
# bounds = build(params, centers, trust_region_size=...)
from jnp_bounds import interval_arithmetic as ia
lo, hi = ia.endpoints(bounds(points))
```

`"endpoints"` selects `Interval(lower, upper)`. `"midpoint_radius"` selects
`MidpointRadius(midpoint, radius)`, representing [m-r, m+r]. The keyword is
required and an explicit region must match it. Use
`ia.convert(interval, RepresentationClass)` to convert a region.

Both affine paths use two JAX contractions. The endpoint path packs the
lower and upper components with outward rounding padding. The midpoint/radius
path contracts the midpoint and a corrected radius. Warp writes the prepared
operands directly and carries supplied ranges and images in the active codec.

Midpoint/radius addition, multiplication, padding, segment and window sums,
and static nonnegative powers work on their native components. Elementwise
multiplication recenters to its exact hull in real arithmetic. Direct
interval-by-interval contractions compute the center and a corrected Rump
radius in native midpoint/radius storage. The symmetric result can be wider
than the exact interval hull.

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
  describes interval pytrees with logical shape/dtype metadata. `Interval` and
  `MidpointRadius` implement it. Endpoints are extracted
  through `interval_arithmetic`. `MixedIntervalPolynomial` requires a positive
  Python integer `dim`, including for constants in their ambient input domain.
  The dimension and basis tag are static JAX pytree metadata; coefficient arrays
  are the only leaves. Arithmetic derives the dimension from the polynomial and
  rejects mismatched domains. Scalar elemental enclosures have `dim=1`; composing
  them preserves the inner polynomial's dimension. The supported basis is `"monomial"`.
