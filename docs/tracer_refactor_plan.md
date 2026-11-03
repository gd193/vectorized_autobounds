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


## Implementation status (updated 2026-11-01)

The runtime acceptance checks below cover the tested contracts. The Astra
follow-up below records subsequent extension fixes and the remaining opaque
custom-derivative restriction. Existing option-validation and numerical
failures remain separate work.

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
- [x] Complete focused GPU fusion/prepared-parameter regressions.
- [x] Compare baseline/refactored lowering, FFI counts, tracing/compilation time,
  parameter/center cache reuse, and steady-state runtime. No performance claim
  is made by this refactor.

Validation recorded before the 2026-10-30 checkpoint commit:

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
- GPU and matched performance validation were left open; the user requested this
  checkpoint be committed and pushed before leaving.

Deliberate limits remain: bounded inputs are vectors `[D]` or batches `[B,D]`;
trust-region options are keyword-only; general control flow, effects, unknown
custom derivative wrappers, and degree zero require separate contracts.
Registered semantic composites can handle their own custom derivative wrappers
atomically. Graph plans are ephemeral; this implementation relies on JAX's
capture cache rather than introducing a persistent cache of plans or buffers.

## Acceptance measurements (2026-11-01)

Environment: gorilla, NVIDIA A40, Python 3.14.3, JAX/jaxlib 0.10.2 and Warp
1.18.0, using `/system/apps/userenv/volkmann/jax_env/bin/python`. This is a
different JAX version from the original design inspection above. No shared
environment packages were changed. Warp 1.18 removed `warp.jax_experimental`;
the common FFI wrapper now imports `jax_kernel` from `warp`. The detached
`07f1543` benchmark baseline received the same import-only change.

Validation of the architecture and focused GPU contracts:

- CPU graph/matcher, transfer, catalog and public-contract suites: 410 passed,
  four failed. The same four failures reproduce on `07f1543`: two callable
  Warp algorithm validation cases and two invalid-settings exception-type cases.
- Seven new CPU regressions pass: automatic registered-provider batching through
  nested JIT, frozen transform registrations, and raw/prepared runtime updates
  without recompilation or tracer leaks for single and batched inputs.
- Representative CPU nested-JIT/remat, static-exponent and native-JVP/layout
  integration checks: 30 passed.
- GPU fusion: all 112 cases passed, including optimized/reference coefficients,
  shared-use eligibility, outer vmap, prepared-store specialization and unchanged
  FFI signatures/counts when attaching an observer.
- Expanded GPU prepared-parameter matrix: all 96 cases passed. It covers
  supported degree/dimension representatives (1/3, 2/3, 3/1), f32/f64,
  endpoint/midpoint-radius/scalar-radius storage, single/batched queries, shared
  consumers, nested target JIT plus outer JIT, and parameter/center updates.
- Another 16 existing low-level GPU compact-FFI/launch/vmap cases passed,
  making 224 unique GPU passes in this focused gate. The remaining 50 optional
  low-level cases were not required or completed; this is not a full Warp-suite run.
- The full default selection in `tests/integration/test_taylor_bounds_jax.py`
  on GPU completed: 1073 passed, 149 xfailed, 4 skipped, 70 slow cases deselected,
  and 31 failed. The failures comprise 13 Softplus-chain and 18 sin–affine–cos
  cases described below; every failing case also fails on `07f1543`, with all
  71 per-case numerical diagnostic messages matching byte-for-byte. The full
  log is `integration/jax-gpu.log` under the artifact directory below;
  `performance/containment/full-payload-comparison.json` records attribution.
- Scoped Ruff, formatting and whitespace checks passed. Numerical tolerances
  and enclosure formulas are unchanged.

Long aggregate GPU runs intermittently stalled in XLA
`backend_compile_and_load`. The stalled case passed in isolation, including on
the baseline. All focused cases passed when remaining IDs were run in small
subprocess groups with per-case coverage tracked; an uninterrupted aggregate
pass is not claimed. Logs and coverage are in
`/local00/bioinf/volkmann/autobounds-refactor/gpu/`.

The wider public-bound integration checks also expose existing numerical
limitations in depth-eight float64 Softplus chains at center 20. Against the
separately compiled native JAX forward reference, quadratic cases miss the
upper endpoint by 5 output ULPs (`1.7763568394002505e-14`), and cubic cases by
6 output ULPs (`2.1316282072803006e-14`). Baseline checks reproduce these in
the JAX and Warp variants, including quadratic dimensions 1–3. They exceed
the existing 4-ULP xfail allowance and remain failures; no tolerance or
mathematical formula was changed. Reproduction scripts and baseline logs are
under `performance/containment/` in the artifact directory below.

The sin–affine–cos integration test uses a different reference: exact arithmetic
on stored weights and sampled points, evaluated with mpmath. Its documented
affine-rounding limitations are retained: fixed affine coefficients are rounded
but not enclosed, so small-radius tests, especially around center 1000 in f32,
can miss that reference. These tests do not establish native-forward agreement
or certify real-arithmetic containment merely by passing other sampled cases.
The largest observed sin-affine miss is about `1.86e-5`, or 320322 output ULPs,
at a near-zero reference of about `-6.32e-4` (about 2.95% relative); the baseline
diagnostic is identical.

The matched workload is a two-layer Softplus network, dimensions 3 -> 32 -> 8,
degree 2, float32, midpoint/radius storage, coefficient-major batches, runtime
parameters, and highest matmul precision. The table compares baseline `07f1543`
with the refactored checkout at `60484d0` plus the import change. Each cell is
**baseline / refactored**. GPU 1 was dedicated to these measurements.

| Backend | Queries | Transform setup (ms) | Trace/lower (s) | XLA compile (s) | Synchronized warm call (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| JAX | 256 | 0.072 / 0.189 | 2.193 / 2.205 | 10.561 / 10.800 | 0.486 / 0.455 |
| JAX | 8192 | 0.057 / 0.178 | 2.139 / 2.101 | 11.029 / 10.773 | 2.175 / 2.172 |
| Warp fused | 256 | 0.071 / 0.192 | 0.395 / 0.601 | 0.865 / 0.939 | 0.107 / 0.101 |
| Warp fused | 8192 | 0.066 / 0.198 | 0.387 / 0.449 | 1.116 / 0.926 | 0.203 / 0.197 |

JAX's persistent compilation cache was disabled for compilation measurements.
Warp trace/lower measurements use a warm kernel disk cache; cold Warp kernel
builds happen during lowering and were logged separately. Warm calls include
Python dispatch and synchronize every output leaf: medians of 60 calls for
JAX and 1000 calls for Warp, after warm-up. Short Warp windows varied by tens
of microseconds, so the longer windows are reported. These measurements show
no sustained runtime regression on this workload, not a speedup or a guarantee
for every network. Warp tracing adds about 60–210 ms in the reported runs.

All four output leaves are bitwise identical between baseline and refactor for
both backends and both batch sizes: absolute, relative and ULP differences are
zero. JAX StableHLO is byte-identical, with four dots and no custom calls.
Warp has four dots and two FFI/custom calls with unchanged operand/output
signatures; its IR only reorders two independent parameter reshapes. Extra
slice/squeeze operations in the high-level refactored Jaxpr do not add device
operations in this lowering.

Changing parameters, centers and region widths retains one compiled entry and
one capture. Introducing `PreparedParameters` creates the expected second
entry for its different pytree; subsequent prepared-value updates reuse it and
match ordinary parameters bitwise. Changing batch shape creates a third entry.
Metadata-cache sizes remain stable across runtime-value updates. Separate
`jax.checking_leaks()` runs and inspection of persistent metadata caches found
no escaped tracers. Leak instrumentation changes tracing time, so it is excluded
from the table; instrumented and ordinary runs have identical coefficients and
StableHLO.

Temporary harnesses, JSON measurements, coefficient arrays, StableHLO and logs
are retained on gorilla under
`/local00/bioinf/volkmann/autobounds-refactor/performance/`. `measure.py` and
`run.sh` reproduce the workload; `normal-results/` holds ordinary trace/compile
JAX measurements and `long-results/` holds the reported Warp measurements. These
are diagnostic artifacts, not a new benchmark framework.

## Astra review follow-up (2026-11-01)

The additional review found extension defects outside the earlier test matrix.
This pass fixes semantic `name` matching, static-capture provenance across nested
calls, and recognition of registered composites beginning with constant work:

- Generic parameter mappings compare every key, including `name`. Only the
  actual JAX JIT primitive's top-level display name is ignored. A public
  regression protects against matching a negative function to an exp provider.
- Planning carries known captures through call arguments and returns using
  the existing conservative static-operation rules. Runtime arrays and tracers
  remain unknown. Static outputs are returned privately during planning rather
  than added as cached buffers to the execution plan.
- A literal/static prefix can use distinct live operand signatures to construct
  candidate references. References remain local and cached by signature;
  matching retains exact captures, ambiguity rejection and use-def checks.
  This avoids graph-tail rescans, but is not an unconditional linear-time claim
  when a graph has many distinct live shapes.
- Public extension fixtures now have actual native evaluation/JVP semantics
  and honest quadratic providers. They check selected providers, center/fixed
  coefficients, batching, different captures and dynamic parameters.

The stronger checkpoint/custom-JVP reproducer exposed an additional restriction:
checkpoint can rebuild opaque derivative thunks even without captures. Matching
reference functions inside checkpoint only fixes identical Python wrappers by
JAX cache coincidence; it fails equivalent enclosing lambdas. No such workaround
was retained. This pass conservatively rejects nonmatching opaque derivative
metadata and tests that rejection explicitly. Ordinary captured composites work
through checkpoint, while robust opaque custom-JVP checkpoint support remains
open and would require a separate derivative-equivalence contract. The original
custom-JVP checkpoint reproduction is therefore not claimed fully resolved.

Astra reviewed the focused production changes and found no further actionable
defects. New regressions were observed failing before their corresponding fixes.
Final validation for this pass:

- Graph/matcher suite: 31 passed.
- Provider/public-contract unit suites: 124 passed, with the four unchanged
  option-validation failures documented above. The new cases use explicit
  assertions, not xfails.
- Registered activation dispatch matrix on CPU: 912 passed; native nested
  JIT/checkpoint integration checks: 12 passed.
- Representative GPU fused-Softplus checks: 4 passed across single/batched
  queries and endpoint/midpoint-radius storage, including observer checks.
- Static provenance/cache/leak selection: 19 passed (overlaps the unit suites).
- Scoped Ruff, formatting and whitespace checks passed.

A warm-capture, CPU planning-only smoke measured 4.04 ms before and 4.22 ms
after for 50 sin/cos equations (20-run medians). This excludes lowering,
compilation and runtime and is not a general performance claim.
Follow-up logs and temporary probes are under
`/local00/bioinf/volkmann/autobounds-review-fixes/`.
