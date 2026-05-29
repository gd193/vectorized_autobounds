# Implementation Plan

## Goal
Introduce a monomial-only polynomial basis/layout abstraction and route coefficient metadata/arithmetic/backend decisions through it, while preserving current public behavior and peak JAX/Warp hot-path performance for `dim <= 3`, `degree <= 3`.

## Tasks
1. **Capture a performance baseline before refactoring**: Add or document scoped benchmark commands for current monomial hot paths.
   - File: `benchmarks/benchmark_polynomial_layout_routing.py` (new) or extend `benchmarks/bench_chain_overhead.py`
   - Changes: benchmark representative `dim in {1,2,3}`, `degree in {1,2,3}` cases for `eval`, `add`, `multiply_interval_polynomials`/`arbitrary_bilinear`, `integer_power`, `enclose_in_trust_region`, and one `TaylorBounds` MLP fallback path; include compile-time and warm-runtime timing separately.
   - Acceptance: baseline numbers are recorded for CPU/GPU command lines; later refactor must match warm-runtime within noise and not introduce dynamic dispatch inside compiled hot paths.

2. **Create the layout abstraction with only monomial implemented**: Define a small static metadata API that replaces direct calls to global monomial caches at routing boundaries.
   - File: `src/jnp_bounds/polynomial_layout.py` (new)
   - Changes: introduce `PolynomialBasisName = Literal["monomial"]` for implemented layouts, `PolynomialLayout`/`MonomialLayout` dataclass with static fields `basis`, `dim`, `degree`; methods/properties `coeff_len`, `exponents_np`, `exponents_static`, `exponents_jnp`, `degree_for_coeff_len(coeff_len)`, `num_coeffs_leq(leq_degree)`, `low_degree_indices(high_degree)`, `bilinear_metadata(degree_b)`, `integer_power_metadata(power)`, `degree_reduction_metadata(reduction_degree)`. Internally delegate to existing monomial caches; do not implement Bernstein/Chebyshev yet.
   - Acceptance: all metadata returned for monomial is bit/shape-identical to existing `utils.dim_degree_coefficients`, `utils.addition`, `utils.bilinear`, `utils.integer_power`, and `utils.degree_reduction` caches.

3. **Add a narrow layout registry/resolver**: Centralize basis validation and monomial fallback.
   - File: `src/jnp_bounds/polynomial_layout.py`
   - Changes: add `get_layout(basis: PolynomialBasis, dim: int, degree: int) -> PolynomialLayout`, `layout_from_coeff_len(basis: PolynomialBasis, dim: int, coeff_len: int) -> PolynomialLayout`, and `assert_same_basis(*polys)`. For now, only `"monomial"` succeeds; non-monomial basis raises `NotImplementedError` at operation entry points with clear messaging.
   - Acceptance: default code path still resolves `"monomial"`; constructing non-monomial tags remains possible only if already public, but arithmetic fails early rather than silently using monomial metadata.

4. **Preserve and strengthen `MixedIntervalPolynomial` metadata behavior**: Make basis propagation explicit without changing default construction.
   - File: `src/jnp_bounds/types.py`
   - Changes: keep `MixedIntervalPolynomial(..., basis="monomial")`; extend `MixedIntervalPolynomial.create(..., basis: PolynomialBasis = "monomial")`; update `degree(dim)` and `exponents(dim)` to call `polynomial_layout.layout_from_coeff_len`; preserve pytree auxiliary `basis`; ensure `data_shape`, `dtype`, indexing behavior stay unchanged.
   - Acceptance: existing public behavior with no `basis` argument is unchanged; pytrees preserve `basis`; all `create(...)` callers that omit `basis` still produce monomial polynomials.

5. **Route pure-JAX polynomial arithmetic through layout objects**: Replace direct monomial cache lookups in hot functions while keeping static Python loops and compile-time constants.
   - File: `src/jnp_bounds/mixed_polynomials_arithmetic.py`
   - Changes: at each public operation entry (`eval`, `add_real_coeffs_only`, `add`, `scalar_multiply`, `scalar_multiply_nonzero_coeffs`, `integer_power`, `arbitrary_bilinear`, `enclose_in_trust_region`, `compose_polynomials`) resolve `layout = layout_from_coeff_len(poly.basis, dim, poly.num_coeffs)` once; use layout methods for degree/exponents/cache metadata; call `assert_same_basis` for binary operations; pass `basis=...` into every `MixedIntervalPolynomial.create`. Keep current static `for range(...)` loops for small `dim/degree`; do not replace them with `lax.scan` unless benchmarks prove a win.
   - Acceptance: monomial outputs are numerically identical and keep `basis="monomial"`; non-matching bases raise before computation; warm-runtime benchmark from Task 1 remains unchanged within noise.

6. **Route enclosure arithmetic and fast-path selection through layout**: Make backend dispatch reject unsupported layouts before packing Warp-specific buffers.
   - File: `src/jnp_bounds/enclosure_arithmetic.py`
   - Changes: replace `dim_coeff_len_to_degree_cache` / `dim_degree_to_coeff_len_cache` lookups in `TaylorEnclosureArithmetic` with `layout_from_coeff_len` / `get_layout`; make `_validate_taylor_enclosure` validate basis support and degree; preserve `use_warp` fast paths only for monomial; pass `basis=a.basis` in `negative`, `map_over_enclosure`, and compose/fused return constructors.
   - Acceptance: monomial fast paths take the same branches and produce same shapes; a future non-monomial `MixedIntervalPolynomial` cannot accidentally enter Warp monomial kernels.

7. **Route autobounds initialization/identity construction through layout**: Remove direct dependency on monomial exponent caches from public Taylor-bound setup.
   - File: `src/jnp_bounds/autobounds.py`
   - Changes: where identity/linear Taylor coefficients are initialized, use `get_layout("monomial", dim, 1).exponents_static` for now; thread `basis="monomial"` explicitly into created `MixedIntervalPolynomial` objects where appropriate; do not add a public `basis` parameter to `taylor_bounds` yet unless a call site already needs it.
   - Acceptance: public `taylor_bounds(...)` signature and returned values remain unchanged; code has one explicit monomial boundary for initialization.

8. **Isolate Warp as monomial-layout backends**: Make monomial assumptions explicit at the bridge points without rewriting kernels.
   - Files: `src/jnp_bounds/warp_kernels/utils/task_metadata.py`, `src/jnp_bounds/warp_kernels/compose_polynomials/builder.py`, selected fused compose/neural-field bridge files that import `dim_degree_to_exponents_cache`
   - Changes: add comments and/or small helper calls showing these kernels consume `MonomialLayout` metadata; keep kernel signatures unchanged; ensure callers only reach these paths after `basis == "monomial"` validation in `enclosure_arithmetic.py` / `autobounds.py`.
   - Acceptance: no Warp kernel math changes; all current monomial benchmarks/tests still call identical kernels; unsupported layouts fail in Python routing before kernel construction.

9. **Keep legacy cache modules as monomial implementation details**: Avoid a broad rewrite while making future replacement possible.
   - Files: `src/jnp_bounds/utils/dim_degree_coefficients.py`, `src/jnp_bounds/utils/addition.py`, `src/jnp_bounds/utils/bilinear.py`, `src/jnp_bounds/utils/integer_power.py`, `src/jnp_bounds/utils/degree_reduction.py`
   - Changes: update docstrings to state these are monomial/grlex caches; optionally add type aliases for monomial cache keys; do not change algorithms or cache keys in this refactor.
   - Acceptance: existing imports continue working; new code prefers `polynomial_layout.py` at operation boundaries.

10. **Add abstraction-level unit tests**: Pin routing and propagation behavior rather than fixing unrelated failing tests.
    - File: `tests/unit/test_polynomial_layout.py` (new)
    - Changes: test monomial layout coeff counts/exponents for `dim <= 3`, `degree <= 3`; test `layout_from_coeff_len`; test invalid coeff length/basis handling; test metadata equality with existing caches; test `MixedIntervalPolynomial.create(..., basis="monomial")`, pytree basis preservation, and operation result basis propagation.
    - Acceptance: tests pass independently and demonstrate no metadata drift from legacy monomial caches.

11. **Add routing tests for unsupported future bases**: Ensure extensions fail safely without implementing them.
    - File: `tests/unit/test_polynomial_layout_routing.py` (new) or extend `tests/unit/test_polynomial_layout.py`
    - Changes: construct a `MixedIntervalPolynomial(..., basis="bernstein")` or use a cast if type aliases remain broader; assert `add`, `multiply_interval_polynomials`, `enclose_in_trust_region`, `TaylorEnclosureArithmetic._validate_taylor_enclosure`, and Warp fast-path routing raise `NotImplementedError`/`ValueError` before monomial cache math.
    - Acceptance: non-monomial layouts cannot silently produce monomial results.

12. **Add regression tests for public behavior preservation**: Focus on small monomial behavior, not current unrelated suite failures.
    - Files: `tests/unit/test_polynomial_validity.py`, `tests/unit/test_intermediate_enclosures.py`, `tests/unit/test_taylorbounds_misc.py`
    - Changes: add small assertions that existing operations return `basis == "monomial"`; add one `TaylorBounds` call/pytree roundtrip if not already present; add `map_over_enclosure` basis preservation assertion.
    - Acceptance: existing public defaults remain monomial and user-visible behavior is unchanged.

13. **Run scoped performance verification after routing changes**: Compare against Task 1 before touching more files.
    - Files: `benchmarks/benchmark_polynomial_layout_routing.py`, `benchmarks/benchmark_compose_kernel.py`, `benchmarks/benchmark_neural_field.py`
    - Changes: run warm-runtime benchmarks on GPU for representative `dim <= 3`, `degree <= 3`; include at least one pure-JAX fallback and one Warp fused path; record before/after in benchmark output or PR notes.
    - Acceptance: peak hot-path runtime does not regress beyond noise; if compile time increases, document it separately and keep only if warm-runtime is preserved.

14. **Document the extension boundary**: Explain how to add Bernstein later without implying it exists now.
    - Files: `USAGE.md` or a new `docs/polynomial_layout.md`
    - Changes: document current `MonomialLayout`, operation routing, unsupported basis behavior, and where future basis-specific evaluation/arithmetic/backend packing hooks must be implemented.
    - Acceptance: docs clearly say only monomial is implemented; no public promise that Bernstein/Chebyshev work today.

## Files to Modify
- `src/jnp_bounds/types.py` - add basis-aware `create`, route `degree`/`exponents` through layout resolver, preserve pytree basis metadata.
- `src/jnp_bounds/mixed_polynomials_arithmetic.py` - replace direct monomial cache routing with layout metadata; preserve static loops and monomial behavior.
- `src/jnp_bounds/enclosure_arithmetic.py` - validate basis/layout, keep Warp fast paths monomial-only, propagate basis in returned polynomials.
- `src/jnp_bounds/autobounds.py` - route identity/initial polynomial layout through monomial layout helper and make monomial boundary explicit.
- `src/jnp_bounds/utils/dim_degree_coefficients.py` - document as monomial/grlex cache implementation detail.
- `src/jnp_bounds/utils/addition.py` - document as monomial cache implementation detail; no algorithm change.
- `src/jnp_bounds/utils/bilinear.py` - document as monomial cache implementation detail; no algorithm change.
- `src/jnp_bounds/utils/integer_power.py` - document as monomial cache implementation detail; no algorithm change.
- `src/jnp_bounds/utils/degree_reduction.py` - document as monomial cache implementation detail; no algorithm change.
- `src/jnp_bounds/warp_kernels/utils/task_metadata.py` - mark metadata as monomial layout metadata.
- `src/jnp_bounds/warp_kernels/compose_polynomials/builder.py` - keep kernels unchanged but document/validate monomial layout at caller boundary if needed.
- `USAGE.md` or `docs/polynomial_layout.md` - document current abstraction and future extension points.
- `benchmarks/bench_chain_overhead.py` or new benchmark file - add focused before/after layout-routing performance checks.
- `tests/unit/test_polynomial_validity.py` - add basis preservation checks for existing monomial operations.
- `tests/unit/test_intermediate_enclosures.py` - add basis preservation/routing checks around enclosure arithmetic.
- `tests/unit/test_taylorbounds_misc.py` - add `TaylorBounds`/`map_over_enclosure` basis preservation checks if not already covered.

## New Files
- `src/jnp_bounds/polynomial_layout.py` - basis/layout abstraction, monomial implementation wrapper, registry/resolver, validation helpers.
- `tests/unit/test_polynomial_layout.py` - unit tests for monomial layout metadata, resolver behavior, and basis propagation.
- `tests/unit/test_polynomial_layout_routing.py` - safety tests for unsupported future basis tags and mixed-basis operation rejection.
- `benchmarks/benchmark_polynomial_layout_routing.py` - small hot-path benchmark matrix for before/after runtime validation.
- `docs/polynomial_layout.md` - optional focused design note if `USAGE.md` would become too detailed.

## Dependencies
- Task 1 should run before code changes to establish baseline performance.
- Tasks 2 and 3 must land before routing changes in Tasks 4-8.
- Task 4 should precede Tasks 5-7 so returned polynomials can preserve basis consistently.
- Task 5 pure-JAX routing should precede Task 6 fast-path routing so fallback semantics are stable.
- Task 6 should precede Task 8 because Warp kernels should be protected by Python-side monomial validation rather than modified broadly.
- Tasks 10-12 depend on Tasks 2-7.
- Task 13 depends on Tasks 5-8 and compares against Task 1.
- Task 14 should be updated after the final shape of the abstraction is known.

## Risks
- **Hot-path regression:** Adding object/dynamic dispatch inside `jax.jit` could affect tracing or runtime. Resolve layout outside inner loops where possible; layout methods must return static tuples/arrays backed by existing caches.
- **Accidental monomial fallback for future bases:** If `basis` is ignored in one constructor or operation, a future non-monomial object may silently use monomial algebra. Add unsupported-basis routing tests and pass `basis=` explicitly in all constructors.
- **Public API churn:** Adding a public `basis` parameter to `taylor_bounds` now may overcommit before alternate bases exist. Prefer internal routing first; keep public behavior default-only unless explicitly requested.
- **Warp coupling:** Warp kernels encode monomial grlex packing. Do not rewrite kernels in this refactor; validate monomial before entering them and document the backend contract.
- **Compile-time vs runtime tradeoff:** Static Python loops are acceptable and likely best for `dim <= 3`, `degree <= 3`; avoid replacing them with `scan` without benchmark evidence. Track compile time separately from warm runtime.
- **Type alias ambiguity:** Existing `PolynomialBasis = Literal["monomial", "bernstein", "chebyshev"]` suggests future bases are accepted. The new resolver must make unsupported bases fail explicitly until implemented.
- **Current unrelated test failures:** The suite has existing failures/timeouts. Use scoped tests/benchmarks for this refactor and do not spend effort fixing unrelated failures unless they block validating layout routing.
