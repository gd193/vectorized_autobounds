# JAX enclosure providers

JAX implementations of primitive providers live in `src/jnp_bounds/jax_enclosures`.
Providers are registered and selected in `jnp_bounds.primitives` (see its README).
Resolve a scalar enclosure during Python setup, before tracing array computation:

```python
from jnp_bounds.primitives import catalog

scalar = catalog.jax_enclosure(catalog.get("softplus"), 2, "float32")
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

Composers take an inner polynomial and a region of offsets from the original
input center. Their supplied argument range, when present, is absolute.
`primitives.dispatch` selects a `JaxComposition` by provider, algorithm, degree,
dimension and dtype; the primitive package owns coefficient-layout eligibility.
A missing specialization falls back to existing generic polynomial arithmetic.
Softplus's quadratic specialization supports every positive dimension; its cubic
specialization supports dimension one. This is declared as
`((2, ANY_DIMENSION), (3, 1))`, using the explicit marker from `protocols`.
Sin, cos, tanh, sigmoid, swish and exact GELU register their quadratic transfer
under `"standard"`, `"softplus_cheap"` and `"specialized"` for affine or mixed
quadratic inputs in every positive dimension. Shared assembly lives in
`primitives/_composition.py`; primitives supply derivative ranges and optional
secant refinements. `"specialized"` also enables the degree-two 1D reciprocal
composer in `pow/composition.py`; other pow parameters and layouts decline to
generic composition. See the [chain analysis](../../../docs/nonlinear_chain_composition.md)
for formulas, numerical safeguards and limits on depth stability.
Capability dimensions reject `None`; actual composition requests require a
positive integer dimension, never a wildcard. Each primitive package keeps its JAX
numerics and per-degree constructors in `enclosures.py` (softplus also its
softplus_cheap algorithm in `composition.py`); constants shared with Warp live in
`jnp_bounds.primitive_constants`.
Shared scalar validation/assembly lives in `primitives/_scalar.py`; numerical
guards and reusable turning-point rules live in `primitives/_numerics.py`.

To add a primitive, put its scalar construction and optional composer in a
primitive package exporting `IMPLEMENTATION = JaxImplementation(...)`, then
register and bind it in `jnp_bounds.primitives`. JAX implementations do not
load Warp.

Public scalar dispatch and graph bindings use registered providers for Softplus
(degrees 0–3), exp, log, sigmoid, tanh, swish and exact GELU (degrees 1–3), and
sin and cos (degrees 1–3), in float32 and float64. Native exp, log, logistic,
tanh, sin and cos graph primitives and the `jax.nn.sigmoid`, `jax.nn.softplus`,
`jax.nn.silu` (= `jax.nn.swish`) and exact `jax.nn.gelu(..., approximate=False)`
wrappers use these bindings. The default approximate GELU composes from its
existing tanh and polynomial operations. Sin and cos share one periodic core;
swish uses sigmoid remainder ratios and exact GELU uses Gaussian-CDF ratios.
Log is defined on x > 0: lanes whose center or region lower endpoint is not
positive return NaN in every coefficient, in JAX and Warp alike.

Pow (degrees 1–3) is one provider with static parameters `exponent` and
`native` (the bound JAX function: `sqrt`, `rsqrt`, `cbrt`, `reciprocal` or `pow`, whose
forward/JVP chain the fixed coefficients follow). `sqrt_p`, `rsqrt_p`, `cbrt_p`
(the real cube root) and `pow_p` with a static exponent operand bind it; a
traced exponent raises. Domains: `x > 0` for fractional powers (`sqrt` also
`a = 0` when `c > 0`), sign-consistent regions for the real cube root and
integer powers, and every region where `f^(d+1)` keeps one sign (e.g. `x**2`).
Invalid lanes return NaN top coefficients. `1/x`, `x**-1` and `jnp.reciprocal`
bind to the native reciprocal variant; other `integer_pow_p` operations stay
with polynomial arithmetic.
The `pow` exponent must be finite and exactly representable in the selected
dtype. The real cube root uses exact rational `1/3` in its remainder formulas;
`pow(x, 1/3)` uses its stored binary exponent and the positive-domain series.
General exponents requiring more than 64 binomial terms, or exceeding the
finite setup range, raise `NotImplementedError` during tracing.

These providers retain numerical limitations in the shared containment tests:
native GELU tail rounding, cubic log near a zero output, and cancellation of
rounded fixed coefficients for polynomial powers with exact top coefficients.
The latter can produce large misses on wide regions. Ratio containment and
successful dispatch do not certify enclosure containment; the tests keep these
failures visible under the repository's output-ULP policy.

The scalar Softplus provider supports degree 0; the public graph API still
requires a positive degree. Requests for unsupported degrees or dtypes of a migrated
primitive raise explicitly instead of falling back to legacy formulas.
Legacy primitives in `primitive_enclosures` are not bound.
Selection happens in Python during tracing; this adds no GPU kernel dispatch.
Every migrated primitive also has a Warp provider; see `warp_kernels/README.md`
for algorithm routing.

Scalar entry points are resolved through `primitives.catalog`. The legacy
`primitive_enclosures` module neither re-exports nor routes to them. Legacy function/range dispatch no longer
implements sigmoid; its shared derivative algebra remains as the legacy Softplus
and swish reference.
