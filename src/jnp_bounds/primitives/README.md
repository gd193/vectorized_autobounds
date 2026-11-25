# Primitive providers

```text
primitives/
├── catalog.py    # providers: (primitive, id) -> JAX and/or Warp implementation
├── bindings.py   # JAX primitives and composite functions -> catalog primitive
└── dispatch.py   # Selection -> CompositionPlan, before tracing
```

A **provider** is one mathematical formulation of a primitive, identified by
`(primitive, id)`. It carries a `JaxImplementation`
(`jax_enclosures/protocols.py`), a lazily loaded `WarpImplementation`
(`warp_kernels/protocols.py`), or both. Each primitive has one default provider,
which must cover every backend any of its providers covers. Registrations are
permanent, so caches keyed on providers stay valid.

`taylor_bounds(..., providers={"softplus": "<id>"})` selects providers for one
bound computation; other primitives use their default. The selection is static
and part of every cache key. Required `composition_algorithm` (`"generic"`
or `"specialized"`) and `composition_implementation`
(`"jax"` by default, `"warp"`, `"warp_fused"`) complete the `dispatch.Selection`.

## Composition planning

`dispatch.plan` builds one frozen, array-free `CompositionPlan` per elementwise
composition. Its canonical cache key includes the primitive and provider ID,
sorted static parameters, dtype, degree, dimension, stored coefficient counts,
base transfer, ordered candidates, image and supplied-range flags, arithmetic,
epilogue and launch mode.

Both backends use the same provider rows in `composition_rules.py`.
`"generic"` picks generic polynomial composition. `"specialized"` picks the
first matching row for the normalized working layout, or plans generic
composition when no row matches. Unsupported backend requests raise during
setup. Execution follows the selected graph without runtime transfer or
backend fallback.

The working monomial layout stores fixed coefficients below degree `d` and
interval coefficients at degree `d`. `supports_coefficient_layout` accepts
that layout and nonempty fixed-only prefixes that fit it. Normalization pads
missing rows with zeros and promotes fixed terms in the top block to point
intervals. Output storage follows the input interval representation.

| Base transfer | Use |
| --- | --- |
| Generic | Elemental enclosure on the admitted range, followed by polynomial composition and reduction |
| Path | Degree-two transfer along the linear part and from the linear part to the full argument |
| Centered | Degree-two transfer using divided differences centered at the constant term |
| Reciprocal | Degree-two rational transfer for exponent −1 |
| Cubic | Specialized univariate degree-three Softplus |

The shared fixed node assembles the lower-degree block from the compiled native
value/JVP rule. Candidates propose alternative top blocks, such as the centered
log box, scalar or convex Softplus boxes, power inverse-map and endpoint-curvature
boxes, and univariate reciprocal extrema. Selection prefers finite boxes and
accepts a strict decrease in the sum of coefficient widths weighted by
`max_X |z^alpha|` over the offset box `X`. It keeps the entire winning box and
retains the earlier box on ties.

**Static parameters** (e.g. a pow exponent) are sorted `(name, value)` pairs.
A graph binding fixes them: `Binding("pow", (("exponent", 0.5), ("native", "sqrt")))`
for `sqrt_p`, where `native` names the JAX function whose JVP chain the fixed
coefficients follow. `pow_p` takes its exponent as an operand:
`bindings.pow_binding` binds it per equation when the walk finds a literal or
closed-over constant, and raises for a runtime parameter or traced value.
They travel through `dispatch.plan` into the selected implementation and are
part of the plan key. Each scalar enclosure spec declares its parameter names
and receives their values as keyword arguments. The Warp provider binds these
values at build time.

Resolve scalar enclosures through `catalog.jax_enclosure` and construct graph
bounds through `taylor_bounds`. Scalar providers return a polynomial with
static `dim=1`. Composition retains the inner polynomial's dimension.

## Adding a primitive

1. JAX: a package in `jax_enclosures/primitives/<name>/` exporting
   `IMPLEMENTATION = JaxImplementation(enclosures=(JaxEnclosureSpec(degree, fn,
   ratio=ratio_fn), ...), hooks=...)`. Hooks supply native fixed terms and
   optional path slope, centered ratio, image and other transfer hooks, plus
   candidate bodies. `ratio` is the direct
   remainder-ratio helper the shared ratio tests evaluate.
2. Warp: a package in `warp_kernels/primitives/<name>/` whose `implementation()`
   returns a `WarpImplementation` of `WarpEnclosureSpec(degree, factory,
   ratio=ratio_factory)` entries and matching register-local hooks and candidates
   (see `warp_kernels/README.md`).
3. Register it in `catalog.py`:
   `register(Provider("<name>", "<id>", <jax>.IMPLEMENTATION, _warp("<name>"), rules.ROWS), default=True)`.
   Add ordered plan rows for specialized combinations and bind each named
   candidate in the backend hooks. Candidate bodies consume prepared parts
   and return an alternative top box for the shared fixed polynomial.
4. Bind its graph form with `bindings.register_primitive(jax_primitive, Binding(name, params))`
   or `bindings.register_composite(function, Binding(name, params))` before constructing bounds.
   Nested pure calls preserve known captures; the interpreter and batching need no edits.
5. Tests: reference in `tests/_primitive_references.py`; scalar and ratio
   profiles in `tests/data/primitive_cases.toml`; expected capabilities in
   `JAX_DEGREES` (`tests/integration/test_taylor_bounds_jax.py`) and
   `test_provider_uses_same_plan_rows_on_both_backends` (`tests/unit/test_warp_protocols.py`).

Composite matching includes semantic parameters, captured values, dtype and
weak type. Constant preparation before the callable input's first use is
supported. JIT/checkpoint planning carries known captures across call arguments
and returns, but does not treat runtime parameter arrays as static values.

Opaque custom-derivative metadata must also match. Checkpoint can regenerate a
custom-JVP thunk, causing an otherwise registered composite to be rejected.
The matcher does not infer equal derivatives from equal primal graphs or from
JAX cache identity. Robust equivalence of those derivative programs remains
separate work; use the public extension tests to exercise the exact wrappers
your primitive supports, including native forward/JVP checks.
