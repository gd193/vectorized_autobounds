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
singleton centers; use `jax.vmap(..., out_axes=1)` to batch scalar calls while
keeping coefficients on axis zero. Region
endpoints must be scalar or match the center shape and share its dtype. Interval
representations are checked at the Python/trace boundary and preserved through
`interval_arithmetic.endpoints` and `from_endpoints(..., like=region)`.
Scalar results carry static `dim=1`; composition preserves the inner polynomial's
input dimension, independently of its output shape. Dispatch rejects mismatched
polynomial, selection and region dimensions before device execution.

Composition uses an offset box `X` and an optional absolute argument range
`Y`. `dispatch.plan` binds the same static transfer and candidate rows as Warp
for supported working layouts.

`composition/parts.py` normalizes the layout and prepares `c = P(0)`, the
linear part `l`, the remainder `q = P - c - l`, and the ranges
`V = range_X(c + l)` and `U = range_X(P) ∩ Y` when needed by the working
layout. Without `Y`, `U` is the full polynomial range. Only parts applies
`Y`. The transfers and optional image reuse `U`. Range evaluation follows
the shared layout rule, including endpoint and vertex evaluation in the
univariate quadratic case.

`composition/nodes.py` assembles the fixed block from the compiled native
value/JVP helper and runs the planned generic, path, centered or reciprocal
transfer. The univariate Softplus cubic rule lives with its provider. The
shared selector compares whole top boxes using their extent-weighted widths.
Storage is restored from the input representation at output, including
compact scalar radii. JAX uses its interval operations directly. The
plan's fast-pass retry mode is implemented in Warp.

Use the compiled native JAX rule as the fixed-coefficient reference. For
matched specialized plans, compare ranges, candidates and selected top boxes
within floating-point limitations. Generic top coefficients are a parity
exception because JAX composes before reducing and Warp reduces stepwise.

Primitive packages keep scalar numerics and degree declarations in
`enclosures.py`. Cos shares sin's module.
Constants and turning-point tables shared with Warp live in `jnp_bounds.primitive_constants`.
Shared scalar validation/assembly lives in `primitives/_scalar.py`; numerical
guards and reusable turning-point rules live in `primitives/_numerics.py`.
`_scalar.specs` binds `(degree, coefficient_bounds, ratio)` rows to native fixed
coefficients once during setup. Parameterized pow and log's domain handling keep
explicit constructors using the same validation/assembly helpers.

To add a primitive, put its scalar enclosure, composition hooks and any candidate bodies in a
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
Scalar log enclosures require a positive center and positive region. Log
composition assembles its fixed block from the native rule even when the top
box is invalid.

Pow (degrees 1–3) is one provider with static parameters `exponent` and
`native` (the bound JAX function: `sqrt`, `rsqrt`, `cbrt`, `reciprocal` or `pow`, whose
forward/JVP chain the fixed coefficients follow). `sqrt_p`, `rsqrt_p`, `cbrt_p`
(the real cube root) and `pow_p` with a static exponent operand bind it; a
traced exponent raises. Domains: `x > 0` for fractional powers (`sqrt` also
`a = 0` when `c > 0`), sign-consistent regions for the real cube root and
integer powers, and every region where `f^(d+1)` keeps one sign (e.g. `x**2`).
Invalid lanes return NaN top coefficients. `1/x`, `x**-1` and `jnp.reciprocal`
bind to the native reciprocal variant. Other `integer_pow_p` operations and
`square_p` bind `ipow` with a static integer exponent. It uses native integer-power fixed
coefficients on JAX and Warp, with generic composition at degrees 1–3 and
the centered divided-difference transfer at degree 2. Nonnegative
powers allow zero-crossing regions. Negative powers require a region strictly
on one side of zero. Large exponents use the image of the normalized
degree-d derivative for the remainder interval.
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
requires a positive degree. Requests for unsupported primitives, degrees or
dtypes raise explicitly.
Selection happens in Python during tracing; this adds no GPU kernel dispatch.
Every built-in primitive also has a Warp provider; see `warp_kernels/README.md`
for algorithm routing.
