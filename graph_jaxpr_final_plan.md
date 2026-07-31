# Implementation Plan

## Goal
Add a tractable 18-test suite for pure graph editing and public JAXPR rewriting behavior without brittle full-JAXPR snapshots or unsupported identity-rewrite assumptions.

## Tasks

1. **Add pure graph editor test module and local DSL**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Create a JAX-free unit test module with small helpers:
     - `op(data, ins, outs) -> graph_editor.Operation`
     - `graph(ops, *, inputs=("x",), outputs=("z",), data="metadata") -> graph_editor.ComputationGraph`
     - `can_bind_all(_u, _v) -> True`
     - `can_bind_no_constants(u, _v) -> not str(u).startswith("const")`
   - Acceptance: Module imports without JAX/GPU initialization and LSP reports no diagnostics.

2. **Test `Operation.subs` immutability and boundary rewriting**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Add `test_operation_subs_rewrites_inputs_and_outputs_only` using `op("add", ("x", "c"), ("y",))`, substitute `{"x": "x2", "y": "y2"}`, and assert data/unmapped vars are preserved and original operation is unchanged.
   - Acceptance: Test passes in isolation.

3. **Test `ComputationGraph.intermediate_variables` union semantics**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Add `test_computation_graph_intermediate_variables_includes_inputs_outputs_and_ops` for graph `x,bias -> sin/add -> z`; assert exact set `{"x", "bias", "u", "z"}`.
   - Acceptance: Test passes in isolation.

4. **Test successful matching and mismatch rejection**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Add:
     - `test_match_success_returns_consistent_variable_map` for contiguous `add1 -> mul2` pattern and subject.
     - `test_match_rejects_data_arity_and_length_mismatches` parametrized over operation-count, input-arity, and operation-data mismatches.
   - Acceptance: Matching returns a usable substitution map for success and `None` for each mismatch.

5. **Test repeated variable binding and `can_bind` callback**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Add:
     - `test_match_rejects_inconsistent_repeated_pattern_variable`
     - `test_match_accepts_consistent_repeated_pattern_variable`
     - `test_match_respects_can_bind_for_first_binding`
   - Acceptance: Repeated pattern variables must bind consistently, and `can_bind_no_constants` can reject a first binding.

6. **Test pure graph replacement contracts**
   - File: `tests/unit/test_graph_editor.py`
   - Changes: Add:
     - `test_replace_rewrites_single_contiguous_window_and_preserves_graph_metadata`
     - `test_replace_rewrites_greedily_without_overlapping_matches`
     - `test_replace_leaves_no_match_subject_unchanged`
     - `test_replace_can_insert_multi_operation_replacement_with_internal_variable`
   - Acceptance: Replacement is contiguous, left-to-right/non-overlapping, no-op on no match, preserves subject graph IO/data, and supports replacement-internal variables.

7. **Add JAXPR editor test module and helpers**
   - File: `tests/unit/test_jaxpr_editor.py`
   - Changes: Create helpers:
     - `jaxpr_of(fn, *args) -> jex.core.Jaxpr` via `jax.make_jaxpr(fn)(*args).jaxpr`
     - `eval_scalar_jaxpr(jaxpr, *args)` via `jax.core.eval_jaxpr(jaxpr, (), *args)` and exactly one output
     - `primitive_names(jaxpr) -> list[str]`
     - constants `X = jnp.asarray(0.7, dtype=jnp.float32)`, `Y = jnp.asarray(2.0, dtype=jnp.float32)`
   - Acceptance: Module imports and LSP reports no diagnostics.

8. **Test single-primitive and binary-primitive public rewrites**
   - File: `tests/unit/test_jaxpr_editor.py`
   - Changes: Add:
     - `test_replace_single_primitive_changes_behavior`: pattern `sin(x)`, replacement `cos(x)`, subject `2 * sin(x)`, assert result `2 * cos(x)` and no `sin` remains.
     - `test_replace_binary_primitive_preserves_input_boundary`: pattern `x + y`, replacement `x * y`, subject `(a + b) - 1`, assert `(X * Y) - 1`.
   - Acceptance: Rewritten JAXPRs evaluate to expected float32 results with `np.testing.assert_allclose(..., rtol=1e-6, atol=1e-6)`.

9. **Test multi-op contiguous rewrite without identity replacement**
   - File: `tests/unit/test_jaxpr_editor.py`
   - Changes: Add `test_replace_multi_op_pattern_when_contiguous` using pattern `exp(log(x))`, replacement `tanh(x)`, subject `3 * exp(log(x))`; assert result `3 * tanh(X)` and that `log`/`exp` are not in rewritten primitive names.
   - Acceptance: Test does not use replacement `lambda x: x`; replacement has a defining operation to avoid current identity/alias remapping limitations.

10. **Test non-contiguous/interrupted pattern does not rewrite**
    - File: `tests/unit/test_jaxpr_editor.py`
    - Changes: Add `test_replace_does_not_match_interrupted_noncontiguous_ops` with pattern `exp(log(x))`, replacement `tanh(x)`, subject `exp(log(x) + 1.0)`; assert behavior and primitive-name list equal the original subject.
    - Acceptance: Documents current contiguous operation-window semantics.

11. **Test literal value matching without dtype overclaiming**
    - File: `tests/unit/test_jaxpr_editor.py`
    - Changes: Add `test_replace_literal_pattern_matches_equal_literal_value_only` with pattern `x + 1.0`, replacement `x - 1.0`, subjects `2 * (x + 1.0)` and `2 * (x + 2.0)`; assert only equal literal value rewrites.
    - Acceptance: Do not assert literal dtype/weak-type exactness because current `_can_bind` compares literal value, not full aval/weak type.

12. **Test replacement-internal intermediates and repeated matches**
    - File: `tests/unit/test_jaxpr_editor.py`
    - Changes: Add:
      - `test_replace_replacement_with_internal_intermediate_uses_fresh_variables`: pattern `x * x`, replacement `(x + 1) * (x + 1)`, subject `5 + (x * x)`; assert `5 + (X + 1) * (X + 1)`.
      - `test_replace_rewrites_repeated_non_overlapping_matches`: pattern `sin(x)`, replacement `cos(x)`, subject `sin(x) + sin(x + 1)`; assert both occurrences rewrite.
    - Acceptance: Rewritten JAXPR evaluates correctly; primitive-name checks are secondary only.

13. **Test no-op, arity validation, and constvar handling**
    - File: `tests/unit/test_jaxpr_editor.py`
    - Changes: Add:
      - `test_replace_leaves_subject_behavior_unchanged_when_pattern_absent`
      - `test_replace_rejects_input_arity_mismatch`
      - `test_replace_rejects_output_arity_mismatch`
      - `test_replace_rejects_pattern_constvars`
      - `test_replace_rejects_replacement_constvars`
      - `test_replace_preserves_subject_constvars_when_rewriting_inside_subject`
    - Acceptance:
      - No-match preserves behavior and primitive names.
      - Arity errors raise `ValueError`; keep `match=` only if active error text is stable.
      - Pattern/replacement constvars raise `NotImplementedError` mentioning `constvars`.
      - Subject constvars are allowed: use a captured float32 array/vector in subject, rewrite a subexpression that does not come from the constvar, assert `subject.constvars` exists and rewritten evaluation matches expected output.

14. **Run focused CPU-free/static validation**
    - File: N/A
    - Changes: Run LSP diagnostics on both new files.
    - Acceptance: No diagnostics for:
      - `tests/unit/test_graph_editor.py`
      - `tests/unit/test_jaxpr_editor.py`

15. **Run focused tests on GPU 6**
    - File: N/A
    - Changes: Execute:
      ```bash
      CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src pytest \
        tests/unit/test_graph_editor.py \
        tests/unit/test_jaxpr_editor.py \
        -q --tb=short
      ```
    - Acceptance: All graph/JAXPR editor tests pass on GPU 6.

16. **Run adjacent coverage tests on GPU 6**
    - File: N/A
    - Changes: Execute:
      ```bash
      CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src pytest \
        tests/unit/test_graph_editor.py \
        tests/unit/test_jaxpr_editor.py \
        tests/unit/test_combinatorial_helpers.py \
        tests/unit/test_taylorbounds_misc.py \
        -q --tb=short
      ```
    - Acceptance: Existing new helper/TaylorBounds tests still pass; expected current `xfail` in `test_combinatorial_helpers.py` remains acceptable.

## Files to Modify

- `tests/unit/test_graph_editor.py` - new pure unit tests for `jnp_bounds.utils.graph_editor` operation matching and replacement contracts.
- `tests/unit/test_jaxpr_editor.py` - new black-box behavioral tests for `jnp_bounds.jaxpr_editor.replace` using tiny JAX functions.

## New Files

- `tests/unit/test_graph_editor.py` - 10 pure graph micrograph tests with local fixture DSL.
- `tests/unit/test_jaxpr_editor.py` - 8 public JAXPR rewrite tests covering primitive rewrites, multi-op contiguous rewrites, literals, internal intermediates, repeated matches, validation errors, and constvars.

## Dependencies

- Tasks 2-6 depend on Task 1.
- Tasks 8-13 depend on Task 7.
- Task 9 must incorporate the reviewer finding: do not use identity replacement for `exp(log(x))`.
- Task 13 should verify the active JAX version actually produces `constvars` for captured arrays before asserting constvar rejection/preservation.
- Task 15 depends on Tasks 1-13.
- Task 16 depends on Task 15 passing.

## Risks

- **Identity replacement risk**: Current `jaxpr_editor.replace` may not support replacement JAXPRs where an input aliases the output and no operation defines the replacement output. Avoid `lambda x: x` replacements unless implementation is changed first.
- **Literal dtype/weak-type risk**: Current binding compares literal values, not full dtype/weak-type metadata. Tests should only assert equal literal value matching, not dtype-exact matching.
- **Subject constvar risk**: Pattern/replacement constvars are unsupported, but subject constvars should round-trip. Include one preservation test so production closed-over constants do not regress.
- **Primitive-name brittleness**: Use primitive-name assertions only for simple primitives and as secondary checks. Behavior via `eval_jaxpr` should be the primary oracle.
- **Empty pattern risk**: Do not add empty-pattern tests; current pure graph replacement can infinite-loop with zero-operation patterns.
- **Full suite instability**: Do not use repo-wide `pytest` as acceptance for this task; current suite has unrelated timeouts/failures on GPU 6.
