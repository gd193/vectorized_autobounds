# Intent and architecture

`vectorized_autobounds` (`jnp_bounds`) computes Taylor polynomial enclosures and interval-aware roots
for massively batched queries, including neural networks, implicit surfaces, and distance queries.
The native implementation uses one set of freestanding C++23 kernel headers for CPU and
CUDA and binds the resulting kernels directly through typed XLA FFI.

## Tracing, specialization, and execution

1. Python traces and plans the JAX graph. `primitives/bindings.py` resolves primitive and composite
   bindings. `primitives/dispatch.py` selects a provider and algorithm through
   `primitives/registry.py` and creates a `CompositionPlan`. `compiler/clusters.py` plans bounded
   register clusters including single compositions over
   structural arithmetic, compositions, and trailing dot equations.
2. The runtime emits a C++23 kernel with the selected algorithm, primitive, dtype, dimension,
   degree, storage layout, codec, and active buffers. `runtime/compiler.py` compiles host shared
   objects with Clang and CUDA device code with NVRTC. `runtime/cache.py` keys compiled artifacts
   on source, transitive headers, compiler, flags, and target.
3. `runtime/ffi.py` binds the typed XLA FFI call. `native/ffi/jnp_ffi.cpp` handles buffer mapping
   and CPU or CUDA execution. Launch arguments carry batch size and addressing metadata.
   A composition call fuses coefficient loads, optional bias addition, register composition, and
   output stores, including prepared-dot storage. Matrix contractions stay in optimized JAX
   `dot_general` operations.

Native register functions can be called from other kernels through their owning headers.
Stationary searches, polynomial roots, and trigonometry live beside their owning C++ numerical
routines. Template and policy selection specialize the implementation before execution.

## Layers and ownership

| Change | Owner |
| --- | --- |
| Public bound API and graph interpretation | `autobounds.py`, `tracing.py`, `_composite_matching.py`, `interpreter.py` |
| Provider registration, graph bindings, and plan metadata | `primitives/{registry,bindings,dispatch,composition}.py` |
| Primitive formulas, derivatives, and remainder bounds | `native/include/jnp/primitives/`, power parameters in `primitive_constants/pow.py` and `primitives/power.py`, series verification in `tests/unit/test_native_series.py` |
| Composition algorithms and admitted-range calculation | `native/include/jnp/composition/` |
| Native coefficient views, layouts, and launch ABI | `native/include/jnp/core/` |
| Native storage codecs and interval arithmetic | `native/include/jnp/codecs/` and `native/include/jnp/math/interval.hpp` |
| Native products, range helpers, degree reduction, and roots | `native/include/jnp/algebra/` and `native/include/jnp/math/` |
| Register-cluster IR, extraction, and emission | `compiler/{ir,clusters,emit}.py` |
| Scalar, product and root emission, storage and dot boundaries | `runtime/{compose,stages,roots,layout}.py` |
| Compiler and FFI integration | `runtime/{compiler,cache,ffi}.py` and `native/ffi/jnp_ffi.cpp` |
| JAX interval operations and shared Python layout utilities | `interval_arithmetic.py`, `polynomial_layout.py`, and `utils/` |

# Architectural invariants

## Uniform composition interface

Every native composition implements `compose(P, X, Y) -> (enclosure, range)`.

- `P` is the inner Taylor enclosure. Coefficients below degree `d` are fixed and coefficients
  at degree `d` are intervals.
- `X` is the offset box for `z = x - x0`. Standalone scalar enclosures take an absolute argument
  interval.
- `Y` is always an `Interval<T>` in registers. Use `Interval<T>::unconstrained()` when there is
  no supplied range buffer. Apply `Y` once in composition parts and reuse the admitted range for
  the primitive image.
- The result is a `ComposeResult<T, Dim, Deg>`. The launcher omits image buffers and returns
  `None` for the range when the caller does not request it.

Dispatch validates the algorithm and selects the target before tracing. Graph interpretation,
fusion, and runtime launch treat the plan as opaque. Formula-specific parameters, candidates, and
transfer logic belong to their provider or algorithm. Reject signature variants, optional
register arguments, range-presence flags, and algorithm-specific fields in generic plans.

## Specialization, I/O, and caching

- Match structural `add_p` and `dot_general_p` operations. Derive primitive identity from the
  bindings registry and eligibility from dispatch. Validate storage precision before dispatch and forward
  `supplied_range` and `return_value_range` through the plan. Keep provider names and algorithm allowlists out of generic
  graph and runtime code.
- Keep coefficient layout validation in planning, buffer I/O in views and codecs, and register
  math independent of codecs, shapes, and launch metadata. Reshape stored buffers and broadcast
  query-side operands as needed. Coefficient padding, slicing, conversion, and promotion belong
  inside the native I/O path.
- Canonicalize dtype, dimension, degree, stored layout, codec, static parameters, and provider
  identity before kernel cache lookup. Batch extents travel in launch arguments. Kernel keys distinguish direct, per-query and
  remapped range layouts, addressing rank and packed versus wide metadata. Reuse kernels
  across batch sizes within each addressing class. Specialize
  epilogues and active buffer slots in kernel emission while sharing the register algorithms.
  Pass only active buffers across FFI. Fixed-only inputs omit interval buffers, and optional bias,
  supplied range, and image outputs occupy slots only when active.
- Emit only the selected algorithm header and its dependencies. Use template specialization
  for static dimensions, degrees, and parameterized formulas. The kernel body calls the same
  composition interface for each buffer layout.

## Freestanding C++23 headers

- Place headers under the owning layer in `native/include/jnp/` with `#pragma once` on line 1.
  Use quoted `jnp/...` includes and keep the dependency graph acyclic. The generic `core/`,
  `math/`, `codecs/`, `algebra/`, and `composition/` layers cannot include primitive headers.
- Keep system and STL headers at the host FFI boundary. The kernel headers must typecheck with
  `clang++ -std=c++23 -nostdinc++` and compile with `nvcc -std=c++23`. Use the shared
  freestanding scalar, interval, and metaprogramming utilities.
- Keep FP32 PTX free of FP64 instructions and register spills. Inspect local-memory instructions
  against a same-architecture baseline when changing a kernel. Use NVRTC and `runtime/ptx_audit.py`
  with `ptxas` to verify offline.

## Replace superseded code

Target Python 3.14 and the current API. Migrate all callers and remove obsolete implementations,
registrations, tests, and compatibility aliases in the same change. Check bindings, provider
entries, and name-based lookups before removing code. Use independent mathematical or JAX
references. Remove temporary diagnostics or give committed diagnostic scripts a stated purpose.

**Anti-bolt-on rule.** Refactor the shared abstraction and migrate callers if a change requires
primitive-specific graph or runtime branches, dummy FFI buffers, duplicate kernel templates,
duplicated layout or range logic, register-level optional-range dispatch, cache-key divergence,
or PTX register, spill, local-memory, or FP64 regressions.

# Scope, formulation, and core research

- Develop AutoBound primitives, numerical methods, performance improvements, and interval-aware
  root solving in `jnp_bounds`. Keep coefficients below degree `d` fixed floating point
  (`real_coeffs`) and degree `d` as intervals. Use optimized JAX matmuls, avoid fusion barriers,
  and keep the existing coefficient representation. Exclude branch-and-bound and extra error
  state. Measure tracing/setup, compilation, and runtime separately, and always measure performance
  numbers at large batch sizes (`>= 1,000,000` queries).
- **Core research issue (width growth through matmuls).** Successive affine layers lose cross-neuron
  dependence and signed cancellation. Compare `r @ abs(W1) @ abs(W2)` with
  `r @ abs(W1 @ W2)` to measure mathematical wrapping independently of GEMM rounding. Seek tighter
  local affine or affine–activation propagation with fixed-size query state, no accumulated
  symbols or history, and no per-query iterative solver. Shared weight-matrix precomputation is
  encouraged. Require matched attribution evidence before redirecting work toward scalar softplus
  bounds.

# Verification, numerical policy, and review

## Checks, test scope, and contract tests

- Use `make check-cpp` for native iteration and `make check` at milestones. These targets run
  clang-format, clang-tidy, clang++, and nvcc through `tools/check_native_cpp.py`. The full target
  also runs Ruff and Pyright. The host bridge typechecks against JAX's XLA FFI headers.
- Use targeted pytest or `make test-fast` during iteration. At milestones, run `make test-cpu`,
  `make test-cuda` on a GPU host, and `make test-mlp` for network containment. `make test` covers
  unit and integration tests and `make test-all` adds e2e. Mark tests that execute CUDA kernels
  with `pytest.mark.cuda`. Offline NVRTC and ptxas audits run without a GPU. Report checks skipped
  for missing hardware or tools as unverified.
- Extend `tests/unit/test_native_protocols.py` for new capabilities. It covers freestanding
  headers, uniform composition, primitive-blind routing, minimal algorithm includes, canonical
  cache keys, active-only FFI buffers, supported degrees, native typechecking, and FP32 PTX audits.

## Numerical policy

- Name the reference (mathematical function, exact arithmetic on stored parameters, or rounded
  implementation; native JAX forward + `jax.jvp`/`jacfwd` for networks). Add primitive coverage in
  `tests/_primitive_references.py` and `tests/data/primitive_cases.toml` (with a witness case for
  specializations), not ad-hoc scripts.
- Separate coefficient construction, composition, and evaluation; separate new vs. inherited errors;
  record dtype, backend, layout, and compilation context; report absolute, relative, and
  reference-value ULP errors (distinguishing containment misses, approximation error, and width).
- Keep FMA contraction and explicit approximate intrinsics enabled. Leave global CUDA
  `--use_fast_math` disabled. Add no new overflow, NaN, or subnormal guards/fallbacks (root kernels may
  flush subnormals to zero; subnormals are outside the accuracy domain).
- **Containment policy (sampled finite containment):** exact passes; misses `<= 4` reference-output
  ULPs xfail; larger misses fail. Width, exact coefficients, contracts, and root solvers need their
  own assertions. Separate **newly introduced** failures from pre-existing ones (a new `> 4` ULP
  miss blocks unless accepted by the user). Never loosen tolerances or conceal failures. State
  domain, center, degree, and arithmetic assumptions; sampled checks do not prove validity.

## Reviewing code

Report architectural violations even when sampled results and performance pass.

1. Check the uniform composition signature, offset box, interval-valued restriction, and opaque
   plans.
2. Check dependency direction, primitive-blind graph and runtime code, and reuse of shared
   layout and interval logic.
3. Check canonical, batch-independent kernel keys, active-only FFI, and coefficient I/O performed
   in native code.
4. Check freestanding C++23 headers, paths and dependencies, `make check-cpp`, and FP32 PTX and
   spill results.
5. Check migrations for dead code, obsolete tests, registrations, and temporary files.
6. Check contract coverage, specialization witnesses, reference choice, and new versus inherited
   numerical failures.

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
