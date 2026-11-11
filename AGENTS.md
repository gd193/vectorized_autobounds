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

