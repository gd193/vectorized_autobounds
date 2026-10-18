# JAX enclosure providers

JAX scalar enclosure providers live in `src/jnp_bounds/jax_enclosures`. Resolve a
provider during Python setup, before tracing array computation:

```python
from jnp_bounds.jax_enclosures.api import get_enclosure

scalar = get_enclosure("softplus", 2, dtype="float32")
enclosure = scalar(center, absolute_region)
```

`absolute_region` contains values of the scalar argument, not offsets from its
center. Scalar providers return `MixedIntervalPolynomial` with coefficient axis
first, fixed floating-point coefficients below the final degree, and one interval
coefficient at that degree. The native scalar interface accepts scalar or
singleton centers; use `jax.vmap` to batch independent scalar calls. Region
endpoints must be scalar or match the center shape and share its dtype. Interval
representations are checked at the Python/trace boundary and preserved through
`interval_arithmetic.endpoints` and `from_endpoints(..., like=region)`.

Composition providers take an inner polynomial and a region of offsets from the
original input center. Their supplied argument range, when present, is absolute.
The composition registry selects an algorithm by primitive identity, degree,
dimension and dtype; the primitive package owns coefficient-layout eligibility.
A missing specialization falls back to existing generic polynomial arithmetic.
Softplus's quadratic specialization supports every positive dimension; its cubic
specialization supports dimension one. This is declared as
`((2, ANY_DIMENSION), (3, 1))`, using the explicit marker from `protocols`.
Capability dimensions reject `None`; actual composition requests require a
positive integer dimension, never a wildcard. Each primitive package keeps its JAX
numerics and per-degree constructors in `enclosures.py` (softplus also its
softplus_cheap algorithm in `composition.py`); constants shared with Warp live in
`jnp_bounds.primitive_constants`.

To add a primitive, put its scalar construction and optional composition adapter
in a primitive package. Create frozen `EnclosureSpec`/`CompositionSpec` records
and call `register_enclosure(spec, default=True)` and
`register_composition(spec)` before tracing. Scalar providers may have explicit
provider names; only one default is allowed per primitive/degree/dtype. Duplicate
registrations and implicit replacement are rejected. Bind its graph primitive to
a `PrimitiveBinding(identity, static_params, provider, jax_provider, warp_provider)`
through the graph registration API, or annotate a supplied callable with
`bind_provider`. The mathematical identity is independent of backend providers.
Other legacy primitives keep their existing callable implementations; there is
no migration routing table. JAX provider imports do not load Warp.

Public scalar dispatch and graph bindings use the registered providers for
Softplus (degrees 0–3), sigmoid (degree 2), and tanh (degree 2), in float32 and
float64. Native logistic and tanh graph primitives use these bindings.
The scalar Softplus provider supports degree 0; the public graph API still
requires a positive degree. Requests for unsupported degrees or dtypes of a migrated
primitive raise explicitly instead of falling back to legacy formulas.
Remaining primitives and derivative identities retain their existing paths.
Selection happens in Python during tracing; this adds no GPU kernel dispatch.
Warp support remains limited to the existing Softplus providers.

Sigmoid and tanh scalar entry points live only in their provider packages
(or resolve them with `get_enclosure`). The legacy `primitive_enclosures`
module does not re-export them. Legacy function/range dispatch no longer
implements sigmoid; shared derivative algebra remains for Softplus and swish.
