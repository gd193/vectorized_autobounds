# Warp enclosure layer

Scalar enclosure providers share the launch, composition, and reduction layers
below. Composition and reduction operate in registers using the current JAX
monomial metadata.

```text
warp_kernels/
├── api.py                    # entry points for JAX/bound propagation
├── protocols.py              # immutable Python factory contracts
├── registry.py               # binds catalog providers to device functions, cached
├── orchestration.py          # composition, product, range, enclosure and root launchers
├── composition/              # static register graph, nodes and range rules
├── common/
│   ├── composition.py        # register-local multiply/reduce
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
    │   └── candidates.py      # quadratic scalar hooks and candidate math
    ├── exp/                   # scalar enclosures; quadratic secant + generic
    ├── tanh/, sigmoid/        # scalar enclosures; degree-2 transfer
    ├── swish/                 # on sigmoid's ratios; degree-2 transfer
    ├── log/                   # positive domain; quadratic secant + generic
    ├── gelu/                  # exact GELU; degree-2 transfer
    ├── pow/                   # static parameters; degree-two power and reciprocal transfers
    ├── sin/                   # periodic core shared with cos, degree-2 transfer
    └── cos/                   # provider only: cos = sin'
```

## Composition

`dispatch.plan` selects a frozen `CompositionPlan` from backend-neutral rows.
The plan is the static graph key. Node factories bind one base transfer
(generic, path, centered, reciprocal or Softplus cubic), ordered candidates
and optional image. The
[primitive provider guide](../primitives/README.md) describes planning and
whole-box selection.

Each thread prepares `c = P(0)`, the linear part `l`, the remainder
`q = P - c - l`, and `V = range_X(c + l)` as needed. The parts node
evaluates the full polynomial range once per pass and intersects it with
the optional supplied range `Y` to obtain `U`. All consumers, including the
image, reuse `U`. The fixed node uses scalar hooks that follow the compiled
native JAX rule. Transfers and candidates produce only the top block. Compare
specialized JAX and Warp plans on matching layouts and inputs, allowing for
floating-point differences. Generic Warp composition reduces powers stepwise
while JAX composes before reducing, so their generic top boxes can differ.

The `checked` arithmetic mode uses checked interval operations.
`fast_then_checked` runs the fast graph and reloads inputs to repeat the
thread with checked arithmetic when its NaN probes trigger. This mode is
currently bound for the quadratic Softplus convex candidate rows. It preserves
the planned transfer and candidate list on retry.

Warp composition launches require monomial input, dimension 1–3 and a
supported degree and dtype. `compose_enclosure` binds the plan to
`build_composition_kernel` using matching storage and compute precision.
`warp_fused` runs the graph and writes the result and optional image in one
launch. `warp` uses two launches and carries the prepared parts and elemental
packet across their boundary. Graph fusion requests an affine epilogue
through the plan in either launch mode. Bias fusion supports all composition
codecs. Prepared dot output requires MidpointRadius storage so it uses the
same independent-radius contraction as the separate dot.

## Composition I/O

Shared layout rules admit the working coefficient layout and fixed-only
prefixes. The Warp reader pads fixed-only prefixes and promotes top-degree
fixed terms to point intervals in registers. The adapter flattens the data
axes of coefficient-major buffers for the launch. Coefficient padding,
slicing and broadcasting stay out of the JAX adapter.

Builders canonicalize the flattened batch count, Warp dtype, interval codec,
stored layout and active compact-storage arguments before caching. The
builder binds only active FFI buffers, including optional bias, supplied range
and image buffers. Fixed-only inputs have no interval input buffers.

Results follow the input interval representation. For vector `ScalarRadius`
storage, midpoints retain the feature axis while radii keep a singleton feature
axis. A thread reduces output radii over the feature vector at the final store,
and the codec reads compact radii directly. Scalar outputs use aligned radii.
Standalone `build_enclosure_kernel` accepts
`interval_representation="scalar_radius", vector_features=H`; launch `N/H`
threads for `N` centers.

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

## Adding an enclosure or embedding a thread

Declare `WarpEnclosureSpec` entries in a primitive's `implementation()`.
A scalar factory specializes on dtype, degree and declared static parameters
and returns `enclose(center, absolute_lower, absolute_upper)` using
`common.types.enclosure_type(dtype, degree)`. Supply the native fixed hook
and any scalar hooks required by the plan, such as path slope, centered ratios
or image. Keep candidate bodies with the primitive and bind their names through
`CompositionHooks` and the provider's shared plan rows. Nodes and hooks operate
on register values. Buffer addressing, codecs and launching belong to the
shared I/O and orchestration layers. Add scalar reference cases and cover new
capabilities in the Warp protocol tests.

`get_composition_thread(plan)` returns `(compose, enclose, image)` for embedding
in external Warp kernels. Call `compose` with working fixed and interval
vectors, region endpoints and a supplied-range endpoint vector when the plan
uses one. The signature always takes that vector, so pass a default vector
when the plan has no supplied range. The composer returns the fixed block,
selected top box and image vector. The image function is optional and the
returned image vector is default-initialized when absent.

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
For a single composition-to-roots kernel, use `get_composition_thread` with the ray-restriction and root functions directly in registers.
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
pointwise polynomial in real arithmetic.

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
activation. Use offline PTX and register checks when modifying kernels.
