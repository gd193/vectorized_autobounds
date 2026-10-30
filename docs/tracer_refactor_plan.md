# Autobounds tracer design

Design baseline: main at `07f1543`, inspected with JAX 0.11.0 on CPU.
The problem table and source anchors below describe that pre-refactor baseline.

## Objective

Make the public transform a small staged Jaxpr interpreter with explicit graph semantics, uniform transfer rules, and independent backend optimization. Adding a scalar primitive should require its provider implementation and graph binding, plus rows in existing tests. It should not require modifying the interpreter, batching loop, or fusion machinery.

Preserve MixedIntervalPolynomial, IntermediateEnclosure, TaylorEnclosureArithmetic, primitive providers, backend dispatch, interval representations, and the existing numerical policy. Fixed coefficients below the requested degree continue to follow the specified native forward/JVP reference.

## Baseline problems

| Behavior | Current result / cause |
| --- | --- |
| Bound sin, with or without an outer jit | Works. |
| Bound jit(sin), or sin inside another jit | NotImplementedError: jit. No generic nested-call interpretation. |
| Additional jit around Softplus | Same failure, although the direct registered wrapper works. |
| Jitted operation using only a runtime parameter | One-output multiple-results primitive is wrapped twice; the resulting extra axis causes a concatenate error. |
| Direct jax.nn.gelu versus lambda x: gelu(x) | Direct form rejects one argument; counting declared positional parameters mistakes the optional approximate flag for the bounded argument. |
| Tuple output | Bare assertion. Output tree is discarded. |
| Graph matcher with different captured array constants | Reports an equivalent match. ClosedJaxpr.consts are ignored. |
| Rewrite of a graph containing debug.print | Graph/equation effects are dropped. Source/debug metadata is also not carried through reconstruction. |
| checkpoint or unregistered custom_jvp wrapper | Unsupported remat2/custom_jvp_call. Their semantics need separate decisions. |

Source anchors: autobounds.py:215, 340, 371, 435, 572, 602, 666; jaxpr_editor.py:192, 236; primitives/bindings.py:75; intermediate_enclosures.py:181, 221, 262.

## Module boundaries

| Module | Ownership |
| --- | --- |
| autobounds.py | Public API, region validation/construction, parameter preparation, input/output pytrees, TaylorBounds. |
| tracing.py, replacing jaxpr_editor.py in the bound path | Capture and analyze ClosedJaxpr; resolve bindings/composites; nested-call adapters; static operand provenance; source context and plan validation. Keep JAX-version-sensitive handling here. |
| interpreter.py | Environment reads/writes, literals/constants, planned rule execution, recursive calls, query batching, result validation. No primitive-specific branches or Warp imports. |
| intermediate_enclosures.py | Uniform transfer-rule table and adapters to existing arithmetic. Optional native batch rule; generic vmap adapter otherwise. Remove dead convolution implementation. |
| primitives/bindings.py | Registration and resolution of direct primitives, operand-dependent bindings, and semantic composites. |
| graph_optimizations.py | Existing bias/Softplus/matmul grouping, use-def checks, backend capability/shape eligibility, fused lowering. |
| Existing catalog.py, dispatch.py, enclosure_arithmetic.py | Mathematical provider identity, backend/algorithm selection, and polynomial operations respectively. |

Use functions and small immutable records. Avoid an inheritance hierarchy or a generic pass-manager framework. Replace the old path and remove its unused graph-editor infrastructure once its behavioral tests have migrated; do not retain two tracers or compatibility shims.

## Capture and public call contract

- Keep the documented convention: the last supplied positional argument is x0; preceding arguments are runtime parameters. Trust-region options become strictly keyword-only. Update repository callers that use the old positional-region ambiguity.
- Configure static callable options using ordinary partial/application; do not infer required arguments by counting inspect.signature parameters. This handles gelu and callable objects naturally.
- Capture input/output pytree structure alongside ClosedJaxpr. Keep vector [D] / batched [B,D] bounded-input contracts explicit for this refactor.
- Interpret all flattened graph outputs. Reconstruct an output pytree of TaylorBounds leaves; a single array output continues to produce one TaylorBounds.
- Keep captured constants paired with their constvars at every nested scope. Lifted model weights and PreparedParameters remain dynamic operands.

## Graph planning and recognition

Keep the original ClosedJaxpr as the semantic source. A small plan references original equations, resolved transfer rules/bindings, source locations, nested plans, and optional fusion groups. It is an execution schedule over the Jaxpr, not a new algebraic IR. Stop converting and rebuilding the entire graph for each activation pattern.

Recognition order:
1. Match registered semantic composites at the current graph boundary/span.
2. Resolve direct primitive bindings and explicit operand-parameter resolvers.
3. For unrecognized supported pure calls, recursively plan the body and repeat recognition there.
4. Resolve ordinary arithmetic/structural rules or report a contextual unsupported operation.

This keeps a Softplus provider intact before its implementation expands into max/abs/select/log1p, and keeps exact GELU distinct from approximate GELU. Extra user jit wrappers become transparent to recognition.

Reuse the useful matching algorithm, but enforce exact relevant parameter, literal and captured-constant comparisons, valid arities/types, and use-def boundaries. Unknown callable parameters must not compare equal merely because both are Python functions. Permit only explicitly declared shape-polymorphic elementwise patterns; preserve dtype/weak-type distinctions. Reject ambiguous matches; larger registered composites take precedence over contained matches. Build/cache reference patterns lazily from the relevant abstract signature and JAX configuration, not import-time dummy arrays with global x64 toggles.

Support ordinary pure single-device jit and checkpoint/remat bodies first. Validate call properties before interpreting them; explicit sharding, donation, or other nontransparent execution constraints must have a documented handler or a clear rejection. Never recurse through any arbitrary parameter named jaxpr.

Unknown custom_jvp/custom_vjp calls need a derivative contract: blindly interpreting only their primal would bypass the native-JVP coefficient reference. Registered composites may handle them atomically. Keep other cases explicitly unsupported until such a rule exists. cond/scan/while require their own enclosure semantics and are separate feature work. Reject effects explicitly at planning time initially; never erase effect metadata.

## Uniform rule and value contracts

Each transfer rule receives a context, an ordered tuple of inputs, resolved static parameters, and output abstract values; it returns a tuple of IntermediateEnclosure results. Optional batch transfer shares the same semantic contract. Backend selection stays in existing dispatch.

Native point evaluation normalizes results using primitive.multiple_results, never the number of output variables. Validate output count and abstract shape/dtype, then handle DropVar centrally.

Keep three facts distinct:
- Compile-time-known operand: eligible for resolving a static pow exponent.
- Point-valued polynomial: fixed over the bounded input, possibly a dynamic model parameter.
- Query-mapped value: carries a query axis, even if a polynomial collapses to a point as in x**0.

Use explicit metadata for static provenance/query axes; retain existing polynomial and interval payload types. Static resolvers use a small whitelist of pure constant-preserving operations. No NumPy conversion or compile-time evaluation of runtime parameters/tracers. Carry prepared-matrix magnitudes as runtime metadata through call argument binding.

Single-query semantics are authoritative. Batch execution centrally selects the existing coefficient-major rule or a vmap adapter, preserving [C,B,...] layout. A new scalar provider inherits batching automatically. Keep interval compaction/validation centralized at rule boundaries.

## Registration workflow

Retain catalog.Provider and Binding. Expose small binding APIs, conceptually:

    register_primitive(lax.foo_p, Binding("foo"))
    register_primitive(lax.pow_p, resolve_pow_binding)
    register_composite(foo_callable, Binding("foo"))

The resolver gets only equation metadata and explicitly known static operands; the pow special case moves out of the interpreter. Direct primitives and registered composites reach the same elemental transfer adapter and existing dispatch.

For a new scalar primitive: implement its JAX/Warp provider using shared math/composition helpers; register provider and graph form; add reference/profile/capability rows to existing suites. A new structural or genuinely multivariate operation adds one explicit transfer rule. Provider support never implies that missing polynomial arithmetic is implemented.

Registrations occur before bound-function construction. Freeze a registry view for each transform so later additions cannot change a compiled transform's meaning.

## Optimization, tracing, and caching

Move existing Softplus fusion code into a separate pass over planned operations. Preserve its exact eligibility checks, shared-use checks, prepared magnitudes and existing backend routes. The interpreter invokes the selected lowering without knowing activation names or Warp details. All planning executes in Python during tracing; device code remains existing JAX arithmetic/FFI.

Make optimization choice explicit and independent of attaching an observer. A trace event corresponds to an executed plan step, with its original source equations and actual inputs/outputs. To inspect every unfused intermediate, select unoptimized execution explicitly. Do not fabricate unavailable fused intermediates or re-run an unfused computation under an optimized trace. Migrate current trace-hook consumers and retain optimized/reference coefficient-equivalence tests.

Use JAX's existing capture cache. Cache immutable graph/rule planning only with all static dependencies: graph/signature and treedefs, dtype/weak type, relevant JAX config, static binding values and registry snapshot; specialized lowering additionally keys degree/dimension, representation/layout, precision, algorithm/backend and provider selection. Keep runtime const buffers, region values, parameter arrays and active tracers outside persistent cache entries. If a static value cannot be resolved safely, decline caching/binding rather than keying on an incomplete signature.

Measure setup/tracing, compilation, cache size, and steady-state runtime separately. Do not claim a speedup from moving source code. Existing fusion must not gain kernels or host/device synchronization.

Errors include nested function/equation path, primitive, operand shape/dtype, degree and requested backend/provider. Replace bare assertions, accidental shape errors, and late dead stubs with specific unsupported contracts.

## Implementation order and acceptance

1. Establish contracts and extend existing tests with direct/target-jit/outer-jit forms; add narrow graph-matching regressions for constants, escaping intermediates, and effects. Fix the public argument interpretation and multiple-results contract.
2. Extract the interpreter and annotated graph planning. Add recursive pure jit/remat handling; retain semantic composite recognition, constants, source information and output trees. Remove old reconstruction and synthetic-primitive rewrites when switched over.
3. Unify binding resolvers and ordinary/batched transfer rules; move static exponent resolution and prepared-operand handling behind those interfaces. Verify a test provider can be registered and used publicly without changing interpreter code.
4. Extract fusion planning and explicit observation modes; preserve the current fusion eligibility and coefficient checks. Remove abandoned helpers/stubs and consolidate documentation.
5. Run focused CPU/Warp integration and matched compile/runtime checks. Check changed parameters/centers reuse compiled code, real static changes specialize correctly, and active tracers never escape into caches.

Use test_registered_activation_dispatch for wrapper-form parameters; test_taylorbounds_misc for parameters, degree collapse, weak type and result trees; test_intermediate_enclosures and test_primitive_catalog for binding/transfer contracts; existing editor tests for retained matcher semantics; test_warp_enclosures for optimized/reference and prepared-parameter behavior. Avoid multiplying every wrapper by the full numerical slow matrix: run a representative structural matrix plus existing scalar/ratio/composition tests unchanged.

First milestone: sin/cos and registered activations work through arbitrary ordinary nested jit wrappers, single-output constant calls have correct shape, direct gelu accepts its normal callable signature, and unsupported graph forms report their location. Final architectural criterion: adding an elementwise provider never edits the interpreter or batch loop.

Current baseline: 23 selected existing tests passed in 6.86 seconds; 209 warnings identify missing Jaxpr DebugInfo in the old reconstruction path. Temporary probes confirm the structural failures above. These are planning evidence, not implementation validation.

JAX references: https://docs.jax.dev/en/latest/notebooks/Writing_custom_interpreters_in_Jax.html and https://docs.jax.dev/en/latest/jax.extend.html. The custom interpreter model supports a rule registry; higher-order calls require explicit handling. jax.extend exposes internal machinery without cross-release compatibility guarantees, so localize that dependency and test the installed supported version.


## Implementation status (2026-10-30)

- [x] Split public API, graph planning, recursive interpretation, binding
  registration, transfer rules, and graph optimization into the modules above.
- [x] Preserve original Jaxprs and captured constants; remove synthetic primitive
  rewriting and graph reconstruction from the bound path.
- [x] Support ordinary nested jit/remat calls, output pytrees, dynamic prepared
  parameters, and registered primitives through the public API.
- [x] Extract the existing Softplus fusion and make `optimize=False` explicit;
  migrate the diagnostic hook to original-equation operation spans.
- [x] Extend existing test matrices and review integration across the three
  separately owned Sol-agent work areas.
- [ ] Complete focused GPU fusion/prepared-parameter regressions.
- [ ] Compare baseline/refactored lowering, FFI counts, tracing/compilation time,
  parameter/center cache reuse, and steady-state runtime. No performance claim
  is made by this refactor.

Validation recorded before the commit:

- Registered activation dispatch, including target-jitted forms: **912 passed**.
- Final graph/matcher, transfer-rule, and provider unit checks: **338 passed**.
- Scoped Ruff and whitespace checks passed.
- Focused CPU integration: **269 passed, 4 failed**. Those same four option-
  validation failures reproduce on the unchanged baseline: two callable Warp
  algorithm factory-validation cases and two invalid-settings exception-type
  cases. Their expectations and production behavior were left unchanged.
- An earlier integration slice passed 274 cases before fixture/broadcast
  failures were corrected. This overlaps the later runs and is not an additional
  count of unique passing tests.
- GPU and matched performance validation remain open; the user requested this
  checkpoint be committed and pushed before leaving.

Deliberate limits remain: bounded inputs are vectors `[D]` or batches `[B,D]`;
trust-region options are keyword-only; general control flow, effects, unknown
custom derivative wrappers, and degree zero require separate contracts.
Registered semantic composites can handle their own custom derivative wrappers
atomically. Graph plans are ephemeral; this implementation relies on JAX's
capture cache rather than introducing a persistent cache of plans or buffers.
