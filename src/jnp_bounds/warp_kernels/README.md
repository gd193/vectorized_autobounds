# Warp enclosure layer

Scalar enclosure providers share the launch, composition, and reduction layers
below. Composition and reduction operate in registers using the current JAX
monomial metadata.

```text
warp_kernels/
├── api.py                    # entry points for JAX/bound propagation
├── protocols.py              # immutable Python factory contracts
├── registry.py               # binds catalog providers to device functions, cached
├── orchestration.py          # shared composition, stage, enclosure and root launchers
├── common/
│   ├── composition.py        # reusable multiply/reduce and composition
│   ├── degree_reduction.py   # monomial factoring, polynomial box range
│   ├── polynomial_roots.py   # ray restriction, real roots and radius solvers
│   ├── primitive.py          # specialize scalar functions by dtype and degree
│   ├── scalar_enclosures.py  # scalar assembly, constant guards, turning-point rules
│   ├── scalar_math.py        # shared scalar device math
│   ├── transcendentals.py    # shared transcendental implementations
│   ├── native_jax.py         # device math matching native JAX evaluation
│   ├── interval_arithmetic.py # endpoint math, integer powers, conversion
│   ├── types.py              # enclosure structs/coefficient adapters
│   ├── ffi.py                # JAX FFI binding
│   └── io/
│       ├── arrays.py         # packed, strided and volatile access
│       ├── enclosures.py     # layout-normalizing readers, region reader, writer
│       └── intervals.py      # native interval storage codecs
└── primitives/
    ├── softplus/
    │   ├── enclosures.py      # degree 1–3 scalar formulas
    │   ├── numerics.py        # shared transcendental/secant helpers
    │   └── compositions/
    │       ├── quadratic.py
    │       └── cubic_1d.py
    ├── exp/                   # scalar enclosures; quadratic secant + generic
    ├── tanh/, sigmoid/        # scalar enclosures; degree-2 transfer
    ├── swish/                 # on sigmoid's ratios; degree-2 transfer
    ├── log/                   # positive domain; quadratic secant + generic
    ├── gelu/                  # exact GELU; degree-2 transfer
    ├── pow/                   # static parameters; degree-two power and reciprocal transfers
    ├── sin/                   # periodic core shared with cos, degree-2 transfer
    └── cos/                   # provider only: cos = sin'
```

## Supported behavior

Softplus scalar enclosures support degrees 1–3 in f32/f64. Its `softplus_cheap`
algorithm supports degrees 1/2 in dimensions 1–3 and degree 3 in dimension 1.
Degree 1 uses the common generic transfer. The explicit `generic` algorithm
supports all three degrees in dimensions 1–3.
Algorithms independently declare degree/dimension/dtype support; scalar support
alone implies no composition capability. Both launch modes use the same math.
Storage and compute precision must match. Endpoint, midpoint/radius and
scalar-radius box storage are supported through the interval backend registry.
Composition reshapes coefficient buffers from `[C,B,H]` (coefficients, queries,
neurons) to `[C,B*H]` at the Warp boundary and restores the original shape on
return. Shared coefficient I/O uses these 2D buffers, including outer `vmap`
launch offsets; polynomial dimension and degree are independent of array rank.
Composition, stage and root builders take the flattened output count as `batch`.
Builders canonicalize JAX and Warp dtype spellings to Warp types and codec names
to their registered representation classes before caching. Feature counts affect
interval indexing for compact storage, and its radius layout is keyed
independently for regions.

The `stored=(num_fixed, num_interval)` layout tells the loaders how many
coefficient rows are present. Fixed-only inputs are padded with zeros and fixed
terms in the target top block become point intervals, all in registers. The
composition launch exposes the buffers used by its specialization. Its FFI
signature omits absent inputs such as interval buffers for fixed-only inputs,
bias and supplied ranges. The FFI aliases compatible fixed coefficient
buffers or allocates outputs for the selected layout.

For `ScalarRadius`, midpoint coefficients stay `[C,...,H]`, while radii stay
`[C,...,1]`: each coefficient and query has its own equal-radius box. Scalar
outputs use `vector_axis=None` and aligned radius storage. The FFI reads these
compact buffers directly, with no expanded radius input, output or scratch
buffer. One Warp thread loops over the final feature vector and reduces the
output radius in registers before storing it. This trades feature parallelism
for compact storage and can be slower than independent midpoint/radius storage;
it does not change the register-local endpoint mathematics. Scalar-radius
regions also retain compact radii, including a single radius per `[B,D]` query
box; existing endpoint regions keep their endpoint storage. The standalone
`build_enclosure_kernel` also accepts
`interval_representation="scalar_radius", vector_features=H`; launch `N/H`
threads for `N` centers, with radius inputs and outputs of length `N/H`.
Unfused composition also compacts the elemental enclosure before the second
launch; fused composition retains its per-feature intervals in registers until
the final store. Consequently the unfused result can be wider, beyond the
rounding difference already present with independent midpoint/radius storage.

Exp, log, tanh, sigmoid, swish, exact GELU, pow and ipow support degrees 1–3 with `generic` composition.
Pow compiles its `exponent` and `native` parameters in; its fixed coefficients
copy XLA's simplified GPU chain of the bound function (`common/native_jax.py`).
Sin, cos, tanh, sigmoid, swish and exact GELU register the shared degree-2
derivative-based quadratic transfer (dimensions 1–3) under `softplus_cheap` and
`specialized`, matching JAX. Their `generic` algorithm is the fallback at
degrees 1 and 3. Exp and log use a separate monotone quadratic transfer that
uses scalar secant enclosures. Stored and fused composition share the
thread-local stages in `common/composition.py`. See the
[chain analysis](../../../docs/nonlinear_chain_composition.md) for formulas,
numerical safeguards and measured costs.

The `specialized` selector combines those transfers with Softplus's cheap
algorithm, degree-two exp/log secant transfer in dimensions 1–3, and a sharp
degree-two 1D reciprocal composer in `pow/composition.py`. Exp/log preserve
native fixed terms even when the top interval is rejected. Log additionally
requires the auxiliary linear path to be positive. Dynamic `supplied_range`
endpoints are passed per output column. The `restrict` hook intersects the
applicable path with that interval in generic and quadratic transfers,
specialized Softplus, and the sharp 1D reciprocal composer.
The bound walk propagates these actual-value intervals
independently of polynomial coefficient storage.
The reciprocal factory accepts static exponent -1 with `native="pow"` or
`native="reciprocal"`; other powers, including native integer powers, use the centered transfer. Other
degrees/dimensions use dispatch fallback. Fused composition updates both polynomial
coefficients and the registered primitive’s output range in one launch; unfused
composition updates the range in its second launch. The endpoint buffers pass
directly between nonlinearities without JAX image computation or packing kernels.

`compose_enclosure(..., primitive=..., algorithm=..., fused=...)` selects an
algorithm directly. Bound propagation (`composition_implementation="warp"` or
`"warp_fused"`) asks each primitive's provider for the selected algorithm
(required: `"generic"`, `"softplus_cheap"` or `"specialized"`) where it supports the degree,
dimension and dtype, else its `generic` algorithm: the same fallback JAX makes
when a composer declines. A primitive without a Warp provider, or an
unsupported layout, raises; there is no fallback to JAX inside a Warp graph.

Graph optimization recognizes eligible registered elementwise transfers,
including parameterized bindings. It can fold a point bias into a transfer
with a single-use bias result. For degree 2 in dimension 3, `warp_fused` can also
prepare f32 midpoint/radius coefficients for an adjacent dot with a point matrix
on either side. This path requires a midpoint/radius region and a single-use
transfer result. The grouped transfer forwards the input range through the bias
and propagates any activation range through the dot.

## Register stages: products and box ranges

Polynomial arithmetic without a scalar enclosure is not a primitive. Its
register function is packaged as a `RegisterStage(function, operands, output)`
and launched by `build_stage_kernel`, which only adds the shared readers (stored
operand layouts are normalized in registers), the region reader and an
enclosure or interval writer. A launch is needed only because a JAX graph
equation cannot call a register function. Input columns are `("shared", f)`
(f consecutive outputs per column) or `("tiled", c)` (cycling, one polynomial
for many boxes).

- `product_stage` (`reduced_product_function`): `multiply_enclosures`, used by
  both Warp implementations for `mul` of two non-point enclosures in degrees
  1–2, dimensions 1–3. Point operands scale in JAX and matmuls use JAX; other
  products the kernel does not support raise.
- `range_stage` (`polynomial_range_function`, the algorithm of JAX `eval`):
  `polynomial_range`, degrees 1–3, dimensions 1–3, optionally [B, D] boxes.
  Selected through `mixed_polynomials_arithmetic.range_over_box`, which raises
  for unsupported polynomials under a Warp implementation.

## Adding an enclosure

1. Add a primitive directory and cached `factory(dtype) -> wp.Function` returning
   `enclose(center, absolute_lower, absolute_upper)`. The result uses the degree's
   struct from `common.types.enclosure_type(dtype, degree)`. The current adapter
   family supports degrees 1–3; extending it is explicit.
2. Describe it in an `implementation()` returning a `WarpImplementation` of
   `WarpEnclosureSpec` entries, and register it in `jnp_bounds.primitives.catalog`
   (see `primitives/README.md`). To reuse common composition, attach
   `generic_composition_algorithm` with the primitive's supported degrees,
   dimensions and dtypes. No transfer code is required.
3. Add the primitive's reference to `tests/_primitive_references.py`, its
   scalar and ratio profiles (with the `warp` backend) to
   `tests/data/primitive_cases.toml`, and its algorithms to
   `WARP_COMPOSITIONS` in `tests/unit/test_warp_protocols.py`. Ratio tests use
   each spec's `ratio` factory.
   `tests/unit/test_warp_polynomial_math.py` additionally demonstrates registering
   polynomial primitives and using common composition in both launch modes and
   representations. Use the detailed Softplus tests as a model for audits of
   transcendental rounding, branches and underflow. Smoke profiles are not proofs.

Example registration (the scalar factory is supplied by the new primitive):

```python
def implementation():
    return WarpImplementation(
        enclosures=(WarpEnclosureSpec(2, scalar_factory),),
        compositions=(generic_composition_algorithm(degrees=(2,)),),
    )
```

A parameterized primitive declares `WarpEnclosureSpec(degree, factory,
params=("exponent",))`; the factory is called as `factory(dtype, exponent=...)`
and should compile the value in (`dtype(wp.static(exponent))`). Composition
factories receive the parameters they declare in `CompositionAlgorithm.params`
as keyword arguments, and an `enclose` already bound to all of them.

For a specialized transfer, attach a `CompositionAlgorithm` with its own
`CompositionCapability(degree, dimensions, dtypes)` rows. Its cached factory
accepts `(dtype, dim, degree, enclose)` and returns `CompositionFunctions`:

- `enclose` is the supplied registered scalar function.
- `checked=TransferStages(prepare, compose)` is always required.
- `unchecked=TransferStages(prepare_fast, compose_fast)` explicitly enables NaN
  recovery. It may share either stage with the checked pair. `unchecked=None`
  selects checked execution only; function object identity has no semantic role.

`prepare(real, top, offset_lower, offset_upper)` returns a context with absolute
`domain` endpoints and a NaN-detection `probe`.
An optional `TransferStages.restrict(context, center, actual_range)` intersects
the applicable path range with an independently valid actual-value interval.
Call it after `prepare` and before `enclose`, then pass that context to `compose`.
Both unchecked and checked recovery paths use their own hook, when present.
This hook contains register-local math only; the shared value-range reader
handles endpoint-buffer addressing, outer `vmap`, strides and volatile reloads.
`compose(real, top, offset_lower, offset_upper, outer, context)` returns fixed
coefficients, interleaved top endpoints and a probe. An unchecked path must signal
invalid arithmetic via NaN in its probe, before NaN-dropping operations hide it.
Orchestration reloads inputs and invokes checked stages on recovery. Unfused
composition reuses its stored outer enclosure; preparation failures are checked
in the preceding enclosure launch.

An optional `WarpImplementation.value_range(dtype, **params)` factory supplies
`image(input_endpoints) -> output_endpoints`. The registry binds it alongside
`CompositionFunctions`; it is shared by generic and specialized algorithms.
Exp/log reuse their degree-one padded scalar ratios and shared interval arithmetic.
`compose_enclosure(..., return_value_range=True)` returns `(polynomial, Interval)`;
the output range always uses separate endpoint buffers regardless of polynomial
storage. Shared I/O handles allocation, outer `vmap` and compact feature groups.
The image uses the supplied range when present. Otherwise the wrapper reuses
the polynomial range in `ctx.full`, the `prepare` context's `full` field.
Providers without that field evaluate the polynomial range in the same kernel.
The bound walk requests this output automatically from providers that support it.

These functions can be embedded directly in external Warp kernels. Degree and
algorithm selection happens in Python, with no device registry or dispatch.

## Common mathematics

`common.polynomial_roots.restriction_function(dtype, dim, degree, interval_top)`
and `real_root_function(dtype, degree, lower_open)` fuse ray restriction and
degree 1/2/3 real-root candidates through
`jnp_bounds.polynomial_roots.ray_envelope_roots(..., implementation="warp")`.
Dimensions 1–3, f32/f64, endpoint/midpoint-radius/scalar-radius storage, all-fixed polynomials
and outer vmap are supported. Only the top degree has interval coefficients.
Cubic solving selects a largest-magnitude Cardano/trigonometric candidate,
polishes it and deflates to recover small roots. Repeated roots, exact degree
reduction, domain masks and numerical-failure statuses follow the JAX interface.

`common.polynomial_roots.cubic_bound_function(dtype, steps)` implements the
nonnegative radius equation `K1*r + K2*r**2 + K3*r**3 = K0` for finite `K>=0`.
Select it with `solve_3rd_order_bound(..., implementation="warp")`; JAX remains
the default. Its fixed Newton budget (default 6) and final residual correction
match the JAX algorithm. It supports broadcasting and outer vmap. This scalar
radius equation is distinct from nearest distance to a general cubic surface.
Launch sizing uses Warp's defaults; no GPU-specific block size is selected.
Root results are floating-point approximations, not certified root isolation
or rounding-certified bounds. Subnormal inputs are outside the accuracy domain.

Root factories are also exported from `jnp_bounds.warp_kernels` for embedding in
external kernels. The `build_ray_roots_kernel`, `build_cubic_bound_kernel` and
`build_quadratic_distance_kernel` builders follow the shared launcher pattern:
`return_jax_ffi_flag=True` uses packed shared I/O and `common.ffi.wrap_ffi`, with
FFI-allocated outputs; `False` returns a raw Warp kernel using stride-aware I/O.
Ray polynomial inputs use `coefficient_reader` and the registered interval codec;
scalar, vector and result buffers use `array_reader` and `array_writer`.
For scalar-radius ray inputs, `vector_features=H` reads coefficient midpoints
with `B*H` columns and independent compact radius rows with `B` columns. This
applies to both FFI and raw strided launches, including cubic polynomials.

Composition's existing fused/unfused choice controls its enclosure and transfer
launches. Roots can consume either mode's stored result. A standalone root query
adds a terminal launch; it does not automatically merge with an earlier FFI call.
For a single composition-to-roots kernel, call the registered `prepare`,
`enclose`, `compose`, ray-restriction and root functions directly in registers.
The integration regression compares both stored composition modes with this
embedding on 3D quadratic and 1D cubic layouts, including cubic radius solving,
both dtypes and interval formats. The root suite covers degrees/dimensions 1–3.

The six-step cubic-radius budget has an exact-arithmetic justification. For
`K0>0` with an active nonconstant term, the initial upper bound `r0` is the
minimum of the active single-term roots. Normalizing `x=r/r0` gives
`w1*x+w2*x**2+w3*x**3=1` with `0<=wi<=1` and at least one `wi=1`. Thus
`r*/r0 >= alpha`, where `alpha+alpha**2+alpha**3=1` (`alpha=0.543689...`).
For a Newton iterate above the root, its relative error `q` satisfies
`q_next <= q**2*(3+2*q)/(3*(1+q)**2)`, the pure-cubic upper bound. Starting
from `q0<=1/alpha-1`, six steps give `q6<3.062e-19`; final residual correction
can at most double that relative error in exact arithmetic. This bounds
iteration error only: floating-point rounding and overflow are separate.

`common.polynomial_roots.quadratic_distance_function(dtype, dim, steps)` solves
the nearest-zero distance for `c + v.x + sum((lambda-error)*x**2)`, with `c>=0`
and `error>=0`. The safeguarded secular solve stays on its positive semidefinite
branch, evaluates a dual lower distance, and handles the singular boundary,
tangency, zero gradient and absent surfaces. Its vectors stay in registers.
The Warp iteration reuses each denominator's reciprocal for the secular value
and derivative. Launch sizing uses Warp's defaults, without a GPU-specific
block size in this package.
The public `jnp_bounds.polynomial_roots.quadratic_distance_root` selects this
factory with `implementation="warp"` or the JAX reference with `"jax"` (default).
Inputs use `[D, *batch]` for gradient/eigenvalues; Warp supports D=1,2,3 and outer
vmap. The default budget is 24 steps. These are floating-point approximations,
not rounding-certified distance bounds. Subnormal values may flush to zero;
subnormal inputs are outside the expected accuracy domain.

`degree_reduction_function(dtype, dim, source_degree, target_degree,
source_num_fixed=None)` copies the retained fixed prefix and factors every
remaining monomial `z**alpha` into `z**beta * z**(alpha-beta)`. It uses JAX's first
eligible degree-target `beta` and checked box powers for the residual. It returns
register vectors, not arrays or a launch. `polynomial_range_function` performs
reduction to a degree-zero box interval. The input polynomial degree is positive;
a constant alone can be wrapped as a point interval.

`reduced_product_function` sums product terms by monomial and applies the same
factoring rule, without materializing a full degree-2d polynomial. It computes
box factors once per product and uses scalar coefficient accumulators. Generic composition accumulates
powers of `P-P(0)`, reducing after each multiplication. Each step encloses the
pointwise polynomial in real arithmetic. Repeated
truncation can yield wider intervals than JAX's compose-then-reduce algorithm;
coefficient or bitwise agreement with that algorithm is not promised. Optimized
Softplus transfers use their existing specialized mathematics instead.

Checked interval operations cover their elementary rounding. Fixed coefficients
below the target degree still use native scalar arithmetic, so these statements
do not certify containment of every rounded JAX computation. Tests use exact
dyadic polynomial fixtures to separate shared algebra from transcendental and
fixed-coefficient rounding limitations.

## Interval storage and execution

`common/io/intervals.py` obtains codecs from the interval backend registry. A new
representation supplies `warp_codec()` with two-buffer component extraction,
reconstruction and register pack/unpack functions. `requires_conversion` selects
conversion, while `prepared_matmul` declares support for the audited producer
store. Additional storage buffers require an orchestration change. Primitive
formulas operate on register endpoints and never inspect storage fields.

Registration and factory caches run during Python construction/tracing. GPU work
uses concrete calls, with one FFI call per fused activation and two per unfused
activation. This is a structural property, not a measured runtime claim. Generic
math can use more registers and take longer to compile than a specialized
transfer; preservation of optimized Softplus PTX is checked independently.
