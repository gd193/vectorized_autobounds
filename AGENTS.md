# Intent and architecture

`vectorized_autobounds` (`jnp_bounds`) is a vectorized AutoBound library for Taylor polynomial
enclosures and interval-aware roots across massively batched GPU queries (neural networks,
implicit surfaces, ray/distance queries).

Its core design is **JIT kernel construction and fusion**: Python and NVIDIA Warp act as a
compile-time metaprogramming language (playing the role of C++ templates), backed by small,
focused C++ utility headers (`native/*.h`) for tight register-local numerical routines. Static
protocols and staged specialization separate generic graph planning and kernel assembly from
concrete primitives and storage codecs, compiling each eligible composition into one fused,
register-local kernel.

## Two stages: Python + Warp metaprogramming

1. **Compile-time / bind-time stage (Python):** Tracing (`tracing.py`), binding resolution
   (`primitives/bindings.py`), composition planning (`primitives/dispatch.py`), affine/activation/dot
   lowering (`graph_optimizations.py`), provider/codec/layout selection, and kernel construction
   (`warp_kernels/orchestration.py`) all happen in Python before device execution. `wp.static(...)`,
   cached factories, and `_group_kernel` specialize one Warp/CUDA kernel per combination of
   primitive, provider, algorithm, static parameters, dtype, degree, dimension, storage codec, and
   active optional buffers.
2. **Execution stage (compiled Warp/CUDA + JAX FFI):** The CUDA compiler sees only the specialized
   register-local kernel.
   - **Fusion boundary:** One FFI call fuses coefficient loads, optional bias addition, register
     composition, and output stores (including prepared-dot layout). Matrix contractions
     (`dot_general_p`) stay separate optimized JAX operations—do not move matmuls into Warp.
   - **Zero-cost abstractions:** No runtime dispatch, mode flags, extra state fields, dummy buffers,
     redundant loads, or eager JAX coefficient preprocessing that exist only for an abstraction.
   - **Register-local composability:** Compositions, products, ranges, and root solvers are built as
     register-local `wp.Function`s first and wrapped in array launchers (`orchestration.py` +
     `common/ffi.py`) only for JAX graph equations. Callers can embed `plan.composition.warp` and
     root/range functions directly in caller-owned kernels by merging `extra_build_options`.
   - **Hard C++ utilities:** Inner loops (stationary searches, Illinois root finding, trigonometry)
     live in package-owned `native/*.h` headers with template/policy dispatch (`GatePolicy`,
     `PeriodicPolicy`, parameterized by the `Inline` enum).

## Layers and ownership

Dependencies point downward: primitives and graph code depend on contracts and shared math; generic
orchestration, I/O, and graph fusion never import, name, or detect concrete primitives;
`jax_enclosures/` never loads Warp.

- **Graph & public API (`src/jnp_bounds/`):** `autobounds.py`, `tracing.py`,
  `_composite_matching.py`, `interpreter.py`, `graph_optimizations.py`, `intermediate_enclosures.py`,
  `types.py`, `polynomial_layout.py`, `enclosure_arithmetic.py`, `mixed_polynomials_arithmetic.py`,
  `interval_arithmetic.py`, `polynomial_roots.py`.
- **Shared utilities & constants:** `utils/` (`cache_system.py`, `degree_reduction.py`,
  `integer_power.py`, `bilinear.py`, `dim_degree_coefficients.py`, `numeric.py`, `types.py`) and
  `primitive_constants/` (exact constants and turning-point tables). Reuse before adding backend math.
- **Contracts & planning (`primitives/`):** `catalog.py` (providers; may implement one backend, Warp
  loads lazily), `bindings.py`, `composition.py` (`supports_coefficient_layout`,
  `working_coefficient_layout`, `CompositionPlan`), `composition_rules.py`, `dispatch.py`
  (`Selection` -> `CompositionPlan`). See `src/jnp_bounds/primitives/README.md`.
- **JAX backend (`jax_enclosures/`):** `protocols.py`, `composition/{nodes,parts,sharp,sharp_roots}.py`,
  `primitives/<name>/`. Reference and JAX-native execution; never imports Warp. See `jax_enclosures/README.md`.
- **Warp layer (`warp_kernels/`):** `protocols.py` (`WarpImplementation`, `WarpEnclosureSpec`,
  `CompositionHooks`, `RegisterStage`), `registry.py`, `api.py`, `orchestration.py`, `common/ffi.py`,
  `common/io/{intervals,enclosures,arrays}.py` (`IntervalCodec`, layout readers/writers),
  `common/{headers,primitive,composition,degree_reduction,polynomial_roots,interval_arithmetic,scalar_enclosures,scalar_math,transcendentals,trigonometry,native_jax,types}.py`
  (`NativeHeaders`, `package_headers`, `WarpPrimitive`), `composition/{__init__,nodes,ranges,sharp,sharp_roots,hooks,stationary}.py`
  (`nodes.parts`), `primitives/<name>/`, and owning `native/*.h` headers. See `warp_kernels/README.md`.

| Change | Owner | Do not |
| --- | --- | --- |
| New provider (existing primitive) | `jax_enclosures/primitives/<name>/` and/or `warp_kernels/primitives/<name>/` (using `WarpPrimitive`), registered in `primitives/catalog.py` | Edit `interpreter.py`, `graph_optimizations.py`, or `orchestration.py` to recognize it |
| New graph primitive / spelling | Provider packages + `primitive_constants/` + `primitives/{catalog,bindings}.py` | Hardcode primitive names in graph lowering or orchestration |
| New composition math / transfer | `jax_enclosures/composition/` & `warp_kernels/composition/`, registered in `primitives/composition_rules.py` | Change `compose(P, X, Y)` or add single-primitive/algorithm fields to `CompositionPlan`/`Selection` |
| Shared math / constants | `utils/` or `primitive_constants/` | Duplicate degree reduction, combinatorics, or tables per backend |
| New interval storage format | `interval_arithmetic.py` (`warp_codec()`, two-component `components`/`rebuild`/`pack`/`unpack`, optional `prepared_components`) + `common/io/intervals.py` | Inspect storage fields inside primitive or composition register math |
| Layout rules vs. buffer I/O | Predicates in `primitives/composition.py`; readers/writers in `common/io/{enclosures,arrays}.py` | Eagerly pad, slice, cast, promote, or broadcast polynomial coefficients in `api.py` before FFI |
| Graph fusion | `graph_optimizations.py` (structural `add_p`/`dot_general_p` + `bindings.Registry` + `dispatch.plan`) | Hardcode primitive/algorithm allowlists or move matmuls into Warp |
| Array stages vs. root solvers | `RegisterStage` + `build_stage_kernel` (products, box ranges); dedicated `build_*_kernel` + `common/polynomial_roots.py` (roots) | Duplicate kernel templates or bypass shared readers/writers |
| Hot C++ numerical helper | `native/*.h` in owning package (`common/`, `composition/`, or `primitives/<name>/`) via `NativeHeaders` | Copy C++ math across headers or include a primitive header from generic code |
| Interval arithmetic | `interval_arithmetic.py` (JAX) and `warp_kernels/common/interval_arithmetic.py` (Warp) | Scatter endpoint/midpoint math across callers or write custom matmul reductions |

# Architectural invariants

## Uniform composition interface (non-negotiable, permanent)

- Every primitive composition—JAX or Warp, generic or specialized, every primitive—has the exact
  signature `compose(P, X, Y) -> (enclosure, range)`:
  - `P`: **inner** Taylor enclosure (fixed coefficients below degree `d`, interval at degree `d`).
  - `X`: **offset box** for `z = x - x0` (standalone scalar providers instead take an **absolute
    argument interval**).
  - `Y`: bound on inner value `P`. At register level `Y` is **always an interval** (`[-inf, inf]`
    when unconstrained)—never `Optional`/`None`, a `has_range` flag, or a `wp.static` fork.
    Active-buffer FFI selection decides whether a `Y` buffer crosses FFI.
  - Return: `(enclosure, range)` where `range` bounds the composed output; `CompositionPlan.launch`
    suppresses the image buffer and returns `None` when unrequested.
- `dispatch.py` validates and forwards the algorithm selector when building `CompositionPlan`;
  downstream graph code (`interpreter.py`, `autobounds.py`, `orchestration.py`,
  `graph_optimizations.py`) treats the composition as opaque. Transfers, candidates, boxes, and
  selection stay private to each composition (sharing helpers in `composition/`). No per-algorithm
  signatures, extra arguments, side channels, or `CompositionPlan`/`Selection`/capability fields
  meaningful for only one primitive or algorithm.
- Flag any deviation immediately and purge it—never accept or defer it. Reviewers check this first.

## Specialization, I/O, caching, and native C++ headers

- **Strict layer split:** Register math never inspects storage codecs, buffer shapes, or launches.
  `warp_kernels/api.py` may validate metadata, reshape stored buffers, broadcast *query-side*
  operands (regions, bias, root queries), and rebuild outputs via codec; it must **never** eagerly
  pad, slice, cast, promote, or broadcast *polynomial coefficients* in JAX before FFI.
- **Canonical cache keys & active-only FFI:** Canonicalize before `@cache`: flattened `batch: int`,
  `as_warp_dtype`, `interval_codec(...).representation`, `stored` layout, sorted static parameters,
  and provider identity. Keep epilogue choices in launcher keys so the register composition cache is
  reused across epilogues. Build optional device helpers lazily and expose only active buffers via
  `_group_kernel` (which aliases inactive formals internally); never pass zero-row dummy arrays or
  duplicate kernel templates for optional flags.
- **Single register composition & range reuse:** Apply `Y` once in `parts`
  (`jax_enclosures/composition/parts.py` / `warp_kernels/composition/nodes.py:parts`) and reuse the
  admitted range for the primitive image. Share the kernel builder with affine graph fusion.
- **Primitive-blind graph fusion:** Match structural `add_p`/`dot_general_p` equations only; derive
  activation identity from `bindings.Registry`, eligibility from `dispatch.plan`, and formula
  selection from provider rules. Forward `supplied_range`, `return_value_range`, and `compute_dtype`.
- **Native C++ headers:** Live in `<owner>/native/*.h` with `#pragma once` on line 1, in
  `namespace jnp`, acyclic includes resolved relative to `warp_kernels/` (e.g.
  `#include "common/native/stationary.h"`). Primitive headers may include `common/` and
  `composition/` headers, never the reverse. Declare entry headers and *every* transitive local
  dependency via `package_headers(entries..., dependencies=(...)).merged(...)`, wire with
  `wp.set_module_options({"extra_build_options": _HEADERS.to_build_options()})`, and expose calls
  with `wp.func_native(...)`. FP32 kernels must stay strictly FP32 (no unintended `.f64` or
  `ld.local.`/`st.local.` regressions in PTX).

## Replace, do not accumulate & anti-bolt-on rule

- Target Python 3.14 and the current API; no compatibility shims, forwarding wrappers, or legacy
  reference modules (use independent mathematical or native JAX references). When replacing an API,
  implementation, or representation, migrate all callers and delete superseded paths and old-only
  tests in the same change. Search catalog entries, bindings, and name-based factory lookups before
  declaring code unused. Delete temporary files in `diagnostics/`/`tools/` (or commit with a stated
  purpose) before finishing.
- **Anti-bolt-on rule (stop and push back):** Stop and propose refactoring the shared abstraction
  (updating all callers, no shims) before proceeding whenever a task would force: (1) primitive or
  algorithm hardcoding in orchestration/fusion, (2) zero-row dummy FFI buffers or copy-pasted kernel
  templates, (3) duplicated JAX/Warp layout, codec, or range logic, (4) behavioral `wp.static` forks
  (good: unrolling `dim`/`degree` or static-parameter formula cases like `exponent`; bad:
  `if wp.static(has_range)` or `if wp.static(optional_hook is not None)`), or (5) cache-key
  divergence or PTX register/local-memory/FP64 regressions.

# Scope, formulation, and core research

- Develop AutoBound primitives (math, numerics, performance) and interval-aware root solving in
  `jnp_bounds`; never suggest branch-and-bound. Keep coefficients below degree `d` fixed floating
  point (`real_coeffs`) and only degree `d` as intervals—do not add an error-state model. Keep
  interval details in `interval_arithmetic.py`, use optimized JAX matmuls (not custom reductions),
  and avoid fusion barriers. Separate tracing/setup, compilation, and runtime measurements.
- **Core research issue (width growth through matmuls):** Target loss of cross-neuron dependence
  and signed cancellation across successive affine layers (`r @ abs(W1) @ abs(W2)` vs.
  `r @ abs(W1 @ W2)`—mathematical wrapping/decorrelation, not GEMM rounding). Do not redirect toward
  scalar softplus bounds without new matched attribution evidence. Seek tighter local affine or
  affine–activation propagation for massively batched queries: fixed-size query state, no accumulated
  symbols/history or per-query iterative solver; shared weight-matrix precomputation is encouraged.

# Verification, numerical policy, and review

## Checks, test scope, and contract tests

- **Static/native checks:** `make check` (`ruff`, `pyright`, and `tools/check_native_cpp.py` running
  `clang-format`, `clang-tidy`, `clang++`, `nvcc`); `make check-cpp` for C++ header iteration.
- **Test tiers:** Iterate with `make check-cpp` and targeted `pytest` (e.g. dim-1 during refactors)
  or `make test-fast` (all `tests/unit/`, including GPU protocol tests). At milestones run
  `make check`, `make test` (unit + integration), and `make test-warp` on a GPU host (`test-jax` and
  `test-warp` exclude `mlp`; `test-mlp` runs MLP containment; `test-all` adds `e2e/`). **Any check
  skipped due to missing GPU, CUDA, `nvcc`, or `clang-tidy` is not verified—never report it passed.**
- **Contract tests (`tests/unit/test_warp_protocols.py`):** Extend the matching test for new
  capabilities: `test_registered_composition_signatures`,
  `test_composition_routing_treats_compositions_as_opaque`,
  `test_composition_has_no_static_forks_on_optional_helpers`, `test_fixed_only_ffi_inputs`,
  `test_composition_ffi_active_inputs`, `test_graph_fusion_delegates_eligibility_to_plan`,
  `test_{builder,enclosure_io,math_builder}_cache_keys_are_canonical`,
  `test_warp_register_composition_cache_excludes_epilogue`, `test_native_header_dependencies`,
  `test_native_headers_typecheck`. For PTX, `test_sharp_{native,scalar}_warp_capability*` check
  sharp FP32 kernels on `cuda:0`; for other Warp kernel changes, inspect PTX via
  `wp.compile_aot_module(..., use_ptx=True)` against a same-architecture baseline.

## Numerical policy

- Name the reference (mathematical function, exact arithmetic on stored parameters, or rounded
  implementation; native JAX forward + `jax.jvp`/`jacfwd` for networks). Add primitive coverage in
  `tests/_primitive_references.py` and `tests/data/primitive_cases.toml` (with a witness case for
  specializations), not ad-hoc scripts.
- Separate coefficient construction, composition, and evaluation; separate new vs. inherited errors;
  record dtype, backend, layout, and compilation context; report absolute, relative, and
  reference-value ULP errors (distinguishing containment misses, approximation error, and width).
- Keep fast math enabled; add no new overflow, NaN, or subnormal guards/fallbacks (root kernels may
  flush subnormals to zero; subnormals are outside the accuracy domain).
- **Containment policy (sampled finite containment):** exact passes; misses `<= 4` reference-output
  ULPs xfail; larger misses fail. Width, exact coefficients, contracts, and root solvers need their
  own assertions. Separate **newly introduced** failures from pre-existing ones (a new `> 4` ULP
  miss blocks unless accepted by the user). Never loosen tolerances or conceal failures. State
  domain, center, degree, and arithmetic assumptions; sampled checks do not prove validity.

## Reviewing code

Report architectural violations as findings even when code works and is fast:
1. **Uniform interface:** `compose(P, X, Y) -> (enclosure, range)` (`Y` always interval in
   registers, `X` offset box), no side-channel fields in `CompositionPlan`/`Selection`/graph.
2. **Ownership & primitive-blindness:** Correct owning layer; no allowlists or layout/codec leaks in
   generic code; reuses `utils/` and `WarpPrimitive`.
3. **Zero-cost specialization & caching:** Bind-time selection, canonical cache keys (incl. static
   params & provider ID), separate launcher/register caches, active-only FFI, no behavioral
   `wp.static` forks, no eager JAX coefficient preprocessing.
4. **Native C++ & PTX:** Owning `native/*.h`, `#pragma once` line 1, `warp_kernels/`-relative
   includes, full transitive `dependencies=`, `make check-cpp`, FP32 PTX clean (report unavailable
   tools/GPUs as unverified).
5. **Replacement & dead code:** All callers, catalog/bindings, and name-based lookups checked;
   superseded paths, shims, temporary diagnostics, and dead code deleted.
6. **Tests & numerics:** Contract tests updated, specialization witness present, named reference and
   new-vs-pre-existing failures separated.

# Mathematical terms

Let `X` be the domain, `x0` the center, `z = x - x0`, `d >= 1`:
- **Taylor polynomial:** `T_m = sum_{i=0}^m f^(i)(x0) * z^i / i!` (local approximation, not a bound);
  remainder `f(x) - T_m(x)`.
- **Interval polynomial:** `P(z) = sum C_alpha * z^alpha`; an enclosure only if it contains `f` on
  all of `X`. Multivariate Taylor coefficients: `D^alpha f(x0) / alpha!`.
- **Taylor polynomial enclosure:** `F(x) = T_{d-1}(x) + I * z^d`, pointwise endpoints `L(x) <= f(x) <= U(x)`
  on `X` (distinct from a range bound over `X`; respect monomial signs).
- **Tightness:** exactness at the center, `F(x0) = {f(x0)}` (`L(x0) = U(x0) = f(x0)`). Say
  narrower/wider for width comparisons; center agreement alone does not imply validity.
- **Sharpness** (univariate, fixed `f, x0, X, d`): smallest admissible `I`, the interval hull of
  `(f(x) - T_{d-1}(x)) / z^d` for nonzero `z`. Sharp primitives need not yield sharp compositions;
  degree reduction must enclose discarded terms.
- **Taylor model:** `p(x) + J` has an additive remainder (nonzero `J` leaves slack at `x0`); do not
  conflate with `TaylorBounds`.
- **API:** `x_trust_region` is `X`; `trust_region_size` is full width; `TaylorBounds(x)` evaluates
  at `x - x0` without checking domain membership.

Sources: `algo_papers/autobounds.pdf` §2.2, §2.3, ch. 5;
`algo_papers/sharp_taylor_polynomial_enclosures.pdf` §§2–3. Distinguish paper results, project
conventions, and proposed extensions.
