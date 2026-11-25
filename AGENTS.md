# Project instructions

## Scope and implementation

- Develop AutoBound primitives: mathematics, numerical behavior, and performance.
  Interval-aware root solving belongs in jnp_bounds. Never suggest branch-and-bound for this approach.
- Keep code/file growth controlled; consolidate existing implementations and
  tests. This is research code with only us as users: no compatibility shims.
- Target Python 3.14 and the current API. Remove replaced implementations,
  callers, and old-only tests; Git preserves their history. Do not retain legacy
  implementations as reference modules. Use independent mathematical or native
  JAX references for current tests.
- Keep coefficients below degree d fixed (`real_coeffs`); only degree d has
  interval coefficients. "Real" means fixed floating-point values, not exact
  arithmetic. Preserve this formulation rather than adding an error-state model.
- Put interval-operation details in `interval_arithmetic.py`. Use optimized JAX
  matmul kernels, not custom reductions. Avoid substantial runtime overhead or
  fusion barriers; scalar composition should remain suitable for a fused,
  single-thread GPU/Warp implementation.
- Distinguish tracing/setup, compilation, and runtime. Favor precomputation and
  existing caches with complete dependency keys; measure recompilation, cache
  growth, and steady-state runtime separately.
- Keep exploratory diagnostics temporary and retain small bug regressions in
  existing suites. Preserve user files and useful research results.

## Uniform composition interface (non-negotiable, permanent)

- Every primitive composition has the same inputs and outputs, in JAX and
  Warp, generic or specialized, every flavour, every primitive: input is the
  Taylor enclosure (fixed coefficients below degree d, interval coefficients
  at degree d), the box X it is composed over, and the optional supplied
  range Y; output is the composed Taylor enclosure in the same form.
  Different inputs or outputs for different compositions are forbidden. This
  library is built on that uniformity.
- The graph (interpreter, `taylor_bounds`, planner, Warp builder, graph
  fusion) only calls "compose f with this enclosure over X and Y". It treats
  a composition as opaque: it must not know or branch on whether a
  composition is generic or specialized, which specialized flavour it is, or
  how it computes its result. Transfers, candidates, boxes and selection are
  private to each composition implementation (they may share helpers) and
  never appear in the graph's interface. No per-algorithm signatures, extra
  arguments, side channels, or flags threaded through the graph.
- Any deviation found in code, review, or a delegated diff must be flagged to
  the user and purged immediately, never accepted as a documented exception or
  deferred. Reviewers check this first. Back it with a contract test in
  `tests/unit/test_warp_protocols.py` that fails on any interface mismatch.

## Warp kernel architecture

- Preserve the layer split (see `src/jnp_bounds/warp_kernels/README.md`):
  Composition functions and primitive helpers contain register-local endpoint math
  only and never inspect storage codecs, buffer shapes, or launches. Storage
  packing (`IntervalCodec`), layout normalization (`supports_coefficient_layout`
  + `coefficient_reader`), and addressing (`array_reader`/`array_writer`) live
  in `common/io/`. JAX adapters (`warp_kernels/api.py`) only validate metadata
  and reshape/transpose regions; never eagerly pad, slice, or broadcast
  coefficients in JAX before FFI.
- Canonicalize all builder and I/O cache keys *before* `@cache`: flattened
  `batch: int`, `as_warp_dtype`, `interval_codec(...).representation`,
  `stored` layout, and drop compact-only arguments when non-compact. Build
  optional device helpers lazily and expose only active buffers across FFI
  (via `_group_kernel`); never pass zero-row dummy arrays or duplicate kernel
  templates for optional flags.
- Bind every Warp composition as one register function
  `compose(P, X, Y) -> (enclosure, range)`. Keep mathematical helpers and
  interval arithmetic inside the composition. Apply the supplied range in
  `parts` and reuse the admitted range for the primitive image.
  Share the kernel builder with affine graph fusion. The output request
  controls whether the builder writes the range.
- Generalize graph optimizations (`graph_optimizations.py`) through
  `bindings.Registry`, `dispatch.plan`, and codec/dtype/layout predicates—never
  primitive-name or algorithm-name allowlists. Fused graph lowerings must
  forward `supplied_range`, `return_value_range`, and `compute_dtype` cleanly.
- **Anti-bolt-on rule (stop and push back):** Do not silently code around an
  awkward seam just to keep a diff small. You have explicit permission to stop
  and flag architectural degradation whenever a task would force:
  (a) primitive/algorithm hardcoding in orchestration or graph fusion,
  (b) zero-row dummy FFI buffers or copy-pasted kernel templates,
  (c) duplicated JAX/Warp layout, codec, or range logic,
  (d) behavioral `wp.static` forks in a composition or helper factory
      (compile-time unrolling and static-parameter case analysis of one
      formula are not behavioral), or
  (e) cache-key divergence or PTX register/local-memory regressions.
  Surface the mismatch to the user and propose extending or refactoring the
  shared abstraction (updating all callers with no shims) before proceeding.
- **Structural contract tests:** Back every architectural invariant with a
  failing-fast test in `tests/unit/test_warp_protocols.py` (canonical cache
  keys, zero JAX coefficient preprocessing ops, active-only FFI signatures,
  single polynomial-range evaluation, capability contracts) plus offline
  PTX/register checks when kernels change. New Warp capabilities or invariants
  must add or extend a contract test so future drift fails tests directly.

## Core research issue: width growth through matmuls

- Target loss of cross-neuron dependence and signed cancellation when interval
  coefficients pass through successive affine layers. In row convention,
  radius transport uses `r @ abs(W)`; repeated boxing can make
  `r @ abs(W1) @ abs(W2)` much wider than `r @ abs(W1 @ W2)` in the linear
  control. This is mathematical wrapping/decorrelation, not GEMM rounding.
- Existing no-mixing softplus-chain experiments isolate relatively small
  nonlinear losses in the tested regimes. Do not redirect this investigation
  toward scalar softplus bounds without new, matched attribution evidence.
- Seek tighter local affine or affine–activation propagation for massively
  batched queries: fixed-size query state, no accumulated symbols/history or
  per-query iterative solver. Shared weight-matrix precomputation is encouraged.
  Sharpness of interval GEMM for an independent box explains the loss; it does
  not solve it or prove that all compatible local approaches are exhausted.

## Numerical work and tests

- Name the reference: mathematical function, exact arithmetic on stored
  parameters, or a particular rounded implementation. For neural-network checks,
  use native JAX forward evaluation and forward-mode AD (`jax.jvp`/`jacfwd`).
- Separate coefficient construction, composition, and enclosure evaluation;
  distinguish newly introduced errors from inherited ones. Check identical
  inputs and record dtype, backend, batch/layout, and compilation context.
  Verify that diagnostic instrumentation does not change the result.
- Report absolute, meaningful relative, and reference-value ULP errors across
  relevant inputs/degrees/dtypes/backends. Distinguish containment misses,
  approximation error, and enclosure width. ULP counts at different magnitudes
  are not additive; near-zero values can have large ULP counts but small errors.
- Root kernels may flush subnormal values to zero. Subnormal
  inputs are outside the expected accuracy domain; do not add slow fallback
  paths solely to preserve their results.
- Current containment policy: exact containment passes; misses <=4 output ULPs
  xfail; larger misses fail. Failing tests document numerical limitations and
  are not automatically commit blockers. Never conceal them by loosening
  tolerances or unexplained widening; record outstanding failures.
- State domain, center, degree, and arithmetic assumptions. Separate real-
  arithmetic guarantees, floating-point behavior, and sampled evidence.
  Passing samples, structural checks, and extra precision do not prove validity.

## Mathematical terms

Let X be the input domain, x0 the center, and z=x-x0. For d>=1:

- Taylor polynomial: `T_m = sum_{i=0}^m f^(i)(x0)*z^i/i!`; a local approximation,
  not inherently a bound. Remainder: `f(x)-T_m(x)`.
- Interval polynomial: `P(z)=sum C_alpha*z^alpha`, with fixed or interval
  coefficients. It is an enclosure only if it contains the target everywhere
  on the domain. Multivariate Taylor coefficients are `D^alpha f(x0)/alpha!`.
- Taylor polynomial enclosure: `F(x)=T_{d-1}(x)+I*z^d`. Bounds are its pointwise
  endpoints L,U; validity means `L(x)<=f(x)<=U(x)` throughout X. A range bound
  over all X is different. Respect monomial signs when evaluating intervals.
- Tightness here means **exactness at the center**: `F(x0)={f(x0)}`, or
  `L(x0)=U(x0)=f(x0)`. Say narrower/wider for width comparisons; the papers also
  use "tightness" more broadly. Center agreement alone does not imply validity.
- Sharpness (univariate, fixed f,x0,X,d): the smallest admissible I, the interval
  hull of `(f(x)-T_{d-1}(x))/z^d` for nonzero z. Sharp primitives need not yield
  sharp compositions. Degree reduction must enclose discarded terms.
- A Taylor model `p(x)+J` has an additive remainder, unlike `I*z^d`; nonzero-width
  J leaves slack at the center. Do not conflate it with `TaylorBounds`.
- API: `x_trust_region` is X; `trust_region_size` is full width.
  `TaylorBounds(x)` evaluates at x-x0 without checking domain membership.

Sources: `algo_papers/autobounds.pdf` §2.2 (definitions), §2.3 and chapter 5
(Taylor models); `algo_papers/sharp_taylor_polynomial_enclosures.pdf` §§2–3
(sharpness). Cite relevant definitions/assumptions; distinguish paper results,
project conventions, and proposed extensions. Update this file as terms evolve.

