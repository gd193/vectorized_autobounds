# Native primitive providers

A provider identifies a mathematical formulation by `(primitive, id)`. The
same freestanding C++23 formulas run on CPU and CUDA. The runtime compiles
the selected native kernel with Clang or NVRTC and binds it through XLA FFI.

- `registry.py` defines permanent `ProviderSpec` registrations, defaults, and
  ordered `RuleSpec` predicates for specialized formulas. `select_target` resolves
  the algorithm and primitive C++ types and their owning headers.
- `bindings.py` maps JAX primitives and registered composite functions to a
  primitive name and static parameters.
- `composition.py` owns the shared coefficient layout rules and
  `CompositionPlan`, which launches a standalone composition. The cluster IR
  owns bias addition and prepared-dot outputs.
- `dispatch.py` validates the bound walk's `Selection` and builds the plan from
  the binding, dtype, dimension, degree, and coefficient layout.
- `power.py` specializes power parameters into C++ configuration types. Negative
  exponents other than −1 use the output polynomial for their range.

`taylor_bounds(..., providers={"softplus": "<id>"})` overrides the default
provider for one primitive. `composition_algorithm="generic"` chooses the
generic formula. `"specialized"` tries the provider's rules in order and uses
the generic formula when no rule matches. Provider identity and canonical
static parameters participate in kernel specialization.

Every algorithm implements `compose(P, X, Y) -> (enclosure, range)`. `P` is
the inner polynomial enclosure, `X` is the offset box, and `Y` is always an
interval in registers. Native coefficient readers normalize supported stored
layouts as they load them. The launcher includes a supplied-range buffer
pair and image buffer pair only when requested. Standalone scalar enclosures
take an absolute argument interval and produce a dimension-one polynomial.

## Adding a primitive

1. Add one freestanding C++23 header under
   `native/include/jnp/primitives/`. Follow the concepts required by the
   selected algorithms and put primitive-specific formulas, fixed
   derivatives, remainder bounds, and hooks in that header. Reuse shared
   interval, degree reduction, and composition helpers.
2. Register one `ProviderSpec` in `registry.py`. Give it the header name and
   C++ primitive type, declare its static parameter names and any applicable
   `RuleSpec` entries, and register it with `default=True` for a new
   primitive. Add representative parameter values to the protocol suite if
   the provider introduces a new static parameter signature.
3. Register its graph binding in `bindings.py` with
   `register_primitive(jax_primitive, Binding(name, params))` or
   `register_composite(function, Binding(name, params))`. The interpreter
   and fusion logic use the binding and dispatch plan.
4. Add an independent reference in `tests/_primitive_references.py` and
   its domain profile in `tests/data/primitive_cases.toml`. Exercise the
   actual binding and add a witness case for any new specialized formula.

Static parameters are sorted `(name, value)` pairs. A square-root binding
uses `Binding("pow", (("exponent", 0.5), ("native", "sqrt")))`. The
`native` parameter selects the JAX operation used to match the fixed
coefficients. The pow operand binding accepts a literal or closed-over
constant exponent. Composite matching includes semantic parameters,
captured values, dtype, weak type, and opaque custom-derivative metadata.
JIT and checkpoint planning can carry known captures through call
arguments and returns. Runtime parameter arrays remain dynamic.
