# Primitive providers

```text
primitives/
├── catalog.py    # providers: (primitive, id) -> JAX and/or Warp implementation
├── bindings.py   # JAX primitives and composite functions -> catalog primitive
└── dispatch.py   # Selection -> WarpPlan | JaxPlan, before tracing
```

A **provider** is one mathematical formulation of a primitive, identified by
`(primitive, id)`. It carries a `JaxImplementation`
(`jax_enclosures/protocols.py`), a lazily loaded `WarpImplementation`
(`warp_kernels/protocols.py`), or both. Each primitive has one default provider,
which must cover every backend any of its providers covers. Registrations are
permanent, so caches keyed on providers stay valid.

`taylor_bounds(..., providers={"softplus": "<id>"})` selects providers for one
bound computation; other primitives use their default. The selection is static
and part of every cache key. Required `composition_algorithm` (`"generic"`,
`"softplus_cheap"`, or `"specialized"`) and `composition_implementation`
(`"jax"` by default, `"warp"`, `"warp_fused"`) complete the `dispatch.Selection`.

`"generic"` always uses generic polynomial composition. `"softplus_cheap"`
selects Softplus and the sin/cos, tanh/sigmoid and SiLU/GELU transfers.
`"specialized"` additionally enables degree-two exp/log and reciprocal
composition (sharp rational extrema in 1D, direct rational transfer in higher
dimensions). Missing specializations fall back to generic composition.
Reciprocal is implemented by `pow` with static exponent -1: `native="pow"`
preserves floating-power coefficients, while `native="reciprocal"` preserves
ordinary `1/x`, `x**-1` and `jnp.reciprocal` forward/JVP semantics. Other `pow`
variants use centered degree-two transfer where supported. `ipow` binds integer
exponents other than the reciprocal spelling and shares the centered degree-two
transfer.
Warp factories make the parameter-value choice during setup; capability
metadata describe parameter names, not value-specific acceleration.
See the [chain analysis](../../../docs/nonlinear_chain_composition.md) for
the mathematical contract, numerical limitations and measured costs.

Dispatch, per elementwise equation:

- JAX: the provider's composer for the requested algorithm where it declares
  the degree, dimension and dtype; generic polynomial composition where it does
  not, or where the composer returns `None`.
- Warp: the provider's requested algorithm where supported, else its `generic`
  algorithm; otherwise `NotImplementedError`. Warp never falls back to JAX.

**Static parameters** (e.g. a pow exponent) are sorted `(name, value)` pairs.
A graph binding fixes them: `Binding("pow", (("exponent", 0.5), ("native", "sqrt")))`
for `sqrt_p`, where `native` names the JAX function whose JVP chain the fixed
coefficients follow. `pow_p` takes its exponent as an operand:
`bindings.pow_binding` binds it per equation when the walk finds a literal or
closed-over constant, and raises for a runtime parameter or traced value.
They travel through `dispatch.plan` into the selected implementation and are
part of every selection and cache key. A scalar enclosure spec declares the
names it requires (`params=("exponent",)`) and is selected only for exactly
those names; it receives them as keyword arguments. A composition declares the
names it needs, receives only those, and gets an elemental enclosure already
bound to all of them. A Warp factory compiles them in as constants.

Only catalog primitives are bound. Resolve scalar enclosures through
`catalog.jax_enclosure`; construct graph bounds through `taylor_bounds`.
Scalar providers must return a polynomial with static `dim=1`. Composers retain
`inner.dim`, which dispatch checks against the selected input dimension.

## Adding a primitive

1. JAX: a package in `jax_enclosures/primitives/<name>/` exporting
   `IMPLEMENTATION = JaxImplementation(enclosures=(JaxEnclosureSpec(degree, fn,
   ratio=ratio_fn), ...), compositions=(...))`. Composers receive
   `elemental_provider` from dispatch; `ratio` is the direct remainder-ratio
   helper the shared ratio tests evaluate.
2. Warp: a package in `warp_kernels/primitives/<name>/` whose `implementation()`
   returns a `WarpImplementation` of `WarpEnclosureSpec(degree, factory,
   ratio=ratio_factory)` (see `warp_kernels/README.md`).
3. Register it in `catalog.py`:
   `register(Provider("<name>", "<id>", <jax>.IMPLEMENTATION, _warp("<name>")), default=True)`.
4. Bind its graph form with `bindings.register_primitive(jax_primitive, Binding(name, params))`
   or `bindings.register_composite(function, Binding(name, params))` before constructing bounds.
   Nested pure calls preserve known captures; the interpreter and batching need no edits.
5. Tests: reference in `tests/_primitive_references.py`; scalar and ratio
   profiles in `tests/data/primitive_cases.toml`; expected capabilities in
   `JAX_DEGREES` (`tests/integration/test_taylor_bounds_jax.py`) and
   `WARP_COMPOSITIONS` (`tests/unit/test_warp_protocols.py`).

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
