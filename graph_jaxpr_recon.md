# Code Context

## Files Retrieved
1. `src/jnp_bounds/utils/graph_editor.py` (lines 32-151) - pure graph abstraction, public `Operation`, `ComputationGraph`, `match`, and `replace` contracts.
2. `src/jnp_bounds/jaxpr_editor.py` (lines 26-91) - public JAXPR replacement function and validation/graph-bridge flow.
3. `src/jnp_bounds/jaxpr_editor.py` (lines 94-203) - private JAXPR-to-graph conversion, graph-to-JAXPR conversion, and literal/var binding semantics that make replacements safe.
4. `src/jnp_bounds/jaxpr_editor.py` (lines 209-285) - brittle equation-parameter equality and variable-renaming equivalence helpers.
5. `src/jnp_bounds/intermediate_enclosures.py` (lines 16-44, 72-98) - production source of JAXPR rewrite rules registered per dtype.
6. `src/jnp_bounds/autobounds.py` (lines 196-203, 548-553) - production call site: `taylor_bounds()` traces user function and `_rewrite_jaxpr()` applies every registered JAXPR rewrite rule.
7. `tests/unit/test_intermediate_enclosures.py` (lines 265-302) - existing indirect coverage only verifies rewrite-rule registration and invocability, not replacement behavior.

## Key Code

### `utils.graph_editor` public surface

```python
@dataclasses.dataclass
class Operation:
  data: Any
  inputs: Sequence[IntermediateVariable]
  outputs: Sequence[IntermediateVariable]

  def subs(self, mapping):
    return Operation(self.data,
                     [mapping.get(u, u) for u in self.inputs],
                     [mapping.get(v, v) for v in self.outputs])
```

```python
@dataclasses.dataclass
class ComputationGraph:
  inputs: Sequence[IntermediateVariable]
  outputs: Sequence[IntermediateVariable]
  operations: Sequence[Operation]
  data: Any = None

  def intermediate_variables(self) -> set[IntermediateVariable]: ...
```

```python
def match(pattern, subject, can_bind) -> Optional[dict[IntermediateVariable, IntermediateVariable]]:
  # Requires equal operation count, equal input/output arity, equal op data.
  # Repeated pattern variables must bind consistently.
  # New bindings are accepted only if can_bind(pattern_var, subject_var).
```

```python
def replace(pattern, replacement, subject, can_bind) -> ComputationGraph:
  # Greedy contiguous sequence replacement over subject.operations.
  # Replacement ops are `subs()`-mapped by the match mapping.
  # Graph inputs/outputs/data are preserved verbatim.
```

### `jaxpr_editor` public surface

```python
def replace(pattern: jex.core.Jaxpr,
            replacement: jex.core.Jaxpr,
            subject: jex.core.Jaxpr) -> jex.core.Jaxpr:
  if len(pattern.invars) != len(replacement.invars): raise ValueError()
  if len(pattern.outvars) != len(replacement.outvars): raise ValueError()
  if pattern.constvars or replacement.constvars: raise NotImplementedError()
  pattern_graph = _jaxpr_to_graph(pattern)
  replacement_graph = _jaxpr_to_graph(replacement, offset=max_count + 1)
  # remap replacement graph inputs/outputs onto pattern graph inputs/outputs
  hypergraph = graph_editor.replace(..., _can_bind)
  return _graph_to_jaxpr(hypergraph)
```

Important private contracts worth black-box testing through public `jaxpr_editor.replace`:

- `_can_bind(u, v)` allows pattern vars to bind only to subject vars, and pattern literals only to equal subject literals (`src/jnp_bounds/jaxpr_editor.py` lines 199-203).
- `_EqnData.__eq__` compares primitive and params via `_jaxpr_eqn_params_equiv`, not object identity (`src/jnp_bounds/jaxpr_editor.py` lines 94-106, 209-234).
- `_same_jaxpr_up_to_variable_renaming` supports nested JAXPR params and can ignore shapes for params (`src/jnp_bounds/jaxpr_editor.py` lines 241-285).

## Architecture

1. `intermediate_enclosures._register_elementwise_function()` creates custom primitives and appends dtype-specific rewrite rules. Each rule returns `(pattern_jaxpr, replacement_jaxpr)` (`src/jnp_bounds/intermediate_enclosures.py` lines 72-98).
2. `autobounds.taylor_bounds()` traces the target function with `jax.make_jaxpr()` then calls `_rewrite_jaxpr()` (`src/jnp_bounds/autobounds.py` lines 196-203).
3. `_rewrite_jaxpr()` loops over all registered rewrite rules and calls `jaxpr_editor.replace(pattern, replacement, jaxpr)` (`src/jnp_bounds/autobounds.py` lines 548-553).
4. `jaxpr_editor.replace()` converts pattern/replacement/subject JAXPRs into `ComputationGraph`s, remaps replacement inputs/outputs onto pattern inputs/outputs, delegates contiguous greedy matching/replacement to `utils.graph_editor.replace`, then converts back to a JAXPR.
5. Existing tests only cover registry mutation/invocation of rewrite-rule factories. There are no direct tests of `graph_editor.match`, `graph_editor.replace`, or `jaxpr_editor.replace` behavior.

## Contract Map

### Public functions/classes to cover

#### `src/jnp_bounds/utils/graph_editor.py`
- `Operation(data, inputs, outputs)`
  - Dataclass equality is structural.
  - `subs(mapping)` replaces only variables present in mapping; operation `data` is unchanged.
- `ComputationGraph(inputs, outputs, operations, data=None)`
  - `intermediate_variables()` returns union of graph inputs, outputs, op inputs, and op outputs.
- `match(pattern, subject, can_bind)`
  - Contiguous sequence-level matcher, not graph isomorphism.
  - Requires same pattern/subject operation count.
  - Requires same per-op arity and equal `data`.
  - Repeated pattern variables must bind to the same subject variable.
  - `can_bind` is consulted only when a pattern variable is first seen.
- `replace(pattern, replacement, subject, can_bind)`
  - Greedy left-to-right replacement of contiguous operation windows.
  - Non-overlapping: after a match, index advances by `len(pattern)`.
  - Output graph preserves `subject.inputs`, `subject.outputs`, and `subject.data` exactly.

#### `src/jnp_bounds/jaxpr_editor.py`
- `replace(pattern, replacement, subject)`
  - Public API; should be primary test target.
  - Raises `ValueError` when pattern/replacement input or output arity differs.
  - Raises `NotImplementedError` when pattern or replacement has constvars.
  - Requires pattern ops to match contiguous subject eqns.
  - Replacement invars/outvars are spliced onto the matched pattern boundary.
  - Literal matching is exact; variable matching is type/category constrained.

### Brittle invariants / risks

1. **Empty pattern infinite loop risk**: `graph_editor.replace()` uses `k = len(pattern)` and advances by `k` on match. Empty pattern would make `i += 0`; tests should not hang. Either avoid empty patterns or add an expected-failure/guard test only after implementation is changed.
2. **Contiguity only**: The matcher sees `subject.operations[i:i+k]`; it does not match non-contiguous DAG subgraphs. Tests should explicitly assert no rewrite when equivalent ops are interrupted by another op.
3. **Greedy non-overlap**: Overlapping matches are not both replaced. This is intended by the loop (`i += k`) and should be pinned with a simple sequence fixture.
4. **Boundary remapping in JAXPR replacement**: Replacement graph internals get offset to avoid count collisions, then replacement inputs/outputs are remapped to pattern inputs/outputs. Tests should cover a replacement with an internal intermediate, e.g. `square(x) -> (x + 1) * (x + 1)`.
5. **Literal semantics**: `_can_bind` requires literal equality. Pattern `x + 1` should not match subject `x + 2`, but should match `y + 1`.
6. **Param equality is subtle**: Eqn params ignore `weak_type` and `jvp_jaxpr_fun`, recursively compare nested JAXPRs, treat Python functions and WrappedFun by type only, and otherwise use equality. Avoid broad tests against unstable full JAXPR text; use behavior/primitive counts.
7. **JAX internals version sensitivity**: Tests that inspect `Var.count`, exact printed JAXPRs, or private primitive param objects will be brittle. Prefer evaluating rewritten JAXPRs with `jax.core.eval_jaxpr` and counting primitive names only when necessary.
8. **Constvars unsupported**: Closed-over constants in pattern/replacement raise `NotImplementedError`; subject constvars are preserved through graph data. Tests can cover pattern/replacement error path without requiring subject const replacement.
9. **Production rules are dtype-sensitive**: Rewrite rules are generated for fp32/fp64 prototypes because JAX config changes traced JAXPRs. Keep core graph/jaxpr tests dtype-minimal (`float32` scalar/vector) and leave dtype matrix to existing integration tests.

## Feasible Test Fixtures

### Pure graph fixture helpers

Recommended local helpers in `tests/unit/test_graph_editor.py`:

```python
def op(data, ins, outs):
    return graph_editor.Operation(data, tuple(ins), tuple(outs))

def graph(ops, inputs=("x",), outputs=("z",), data="metadata"):
    return graph_editor.ComputationGraph(tuple(inputs), tuple(outputs), tuple(ops), data=data)

def can_bind_all(_u, _v):
    return True

def can_bind_no_constants(u, v):
    return not str(u).startswith("const")
```

Use small canonical shapes only:

- Single op: `x -> sin -> y`
- Chain: `x -> add1 -> y -> mul2 -> z`
- Diamond metadata only: operations that share input `x` and converge; do not require topological validation.
- Repeated/overlap sequence: `A(x)->u; A(u)->v; A(v)->w` with pattern `[A(a)->b, A(b)->c]`.

### JAXPR fixture helpers

Recommended local helpers in `tests/unit/test_jaxpr_editor.py`:

```python
def jaxpr_of(fn, *args):
    return jax.make_jaxpr(fn)(*args).jaxpr

def eval_jaxpr(jaxpr, *args):
    (out,) = jax.core.eval_jaxpr(jaxpr, (), *args)
    return out

def primitive_names(jaxpr):
    return [eqn.primitive.name for eqn in jaxpr.eqns]
```

Use scalar or length-2 `jnp.float32` inputs to avoid dtype/config noise. Prefer primitives with stable names and no nested params for baseline tests: `add`, `mul`, `sin`, `cos`, `exp`, `log`.

## Exact Pytest File Structure

### `tests/unit/test_graph_editor.py`

Purpose: small pure contract tests for the graph editor. Keep this file independent of JAX.

Suggested tests:

1. `test_operation_subs_rewrites_inputs_and_outputs_only()`
   - Build `Operation("add", ["x", "c"], ["y"])`; map `x->x2`, `y->y2`; assert `data` and unmapped `c` unchanged.
2. `test_computation_graph_intermediate_variables_includes_inputs_outputs_and_ops()`
   - Assert union includes graph-level IO plus op IO.
3. `test_match_success_returns_consistent_variable_map()`
   - Pattern and subject have same two-op chain; assert mapping satisfies `[op.subs(m) for op in pattern] == subject`.
4. `test_match_rejects_data_arity_and_length_mismatches()`
   - Parametrize three small mismatch cases.
5. `test_match_rejects_inconsistent_repeated_pattern_variable()`
   - Pattern uses same var twice (`add(x, x)`); subject uses two different vars (`add(a, b)`).
6. `test_match_respects_can_bind_for_first_binding()`
   - `can_bind` rejects `const*` pattern vars; assert match is `None`.
7. `test_replace_rewrites_single_contiguous_window_and_preserves_graph_metadata()`
   - Subject chain contains pattern once; replacement has same boundary vars; assert operations changed and `inputs`, `outputs`, `data` are preserved.
8. `test_replace_rewrites_greedily_without_overlapping_matches()`
   - Subject `A,A,A`, pattern `A,A`, replacement `B`; assert result `B,A` not `B,B`.
9. `test_replace_leaves_no_match_subject_unchanged()`
   - Assert structural equality with original ops for no match.
10. `test_replace_can_insert_multi_operation_replacement_with_internal_variable()`
   - Pattern one op `square(x)->y`; replacement two ops `add(x,c)->tmp; mul(tmp,tmp)->y`; assert inserted ops are boundary-substituted and internal var stays internal.

Avoid an empty-pattern test unless the implementation is changed to raise a clear error.

### `tests/unit/test_jaxpr_editor.py`

Purpose: black-box JAXPR rewrite behavior, plus narrow error contracts.

Suggested tests:

1. `test_replace_single_primitive_changes_behavior()`
   - Pattern `lambda x: jnp.sin(x)`; replacement `lambda x: jnp.cos(x)`; subject `lambda x: 2.0 * jnp.sin(x)`; evaluate rewritten JAXPR and compare to `2.0 * jnp.cos(x)`.
2. `test_replace_binary_primitive_preserves_input_boundary()`
   - Pattern `lambda x, y: x + y`; replacement `lambda x, y: x * y`; subject `lambda a, b: (a + b) - 1`; compare rewritten behavior to `(a * b) - 1`.
3. `test_replace_multi_op_pattern_only_when_contiguous()`
   - Pattern `lambda x: jnp.exp(jnp.log(x))`; replacement `lambda x: x`; subject contains contiguous `exp(log(x))`; assert primitive names no longer include both `log` and `exp` for that segment and behavior matches identity segment.
4. `test_replace_does_not_match_interrupted_noncontiguous_ops()`
   - Pattern `exp(log(x))`; subject computes `y = log(x); z = y + 1; exp(z)`; assert rewritten JAXPR primitive names/behavior unchanged.
5. `test_replace_literal_pattern_matches_equal_literal_only()`
   - Pattern `lambda x: x + 1.0`; replacement `lambda x: x - 1.0`; subject with `+1.0` rewrites, subject with `+2.0` does not.
6. `test_replace_replacement_with_internal_intermediate_uses_fresh_variables()`
   - Pattern `lambda x: x * x`; replacement `lambda x: (x + 1.0) * (x + 1.0)`; subject uses surrounding ops; evaluate expected result.
7. `test_replace_rejects_input_arity_mismatch()`
   - Pattern one input, replacement two inputs; assert `ValueError`.
8. `test_replace_rejects_output_arity_mismatch()`
   - Use replacement returning tuple where pattern returns scalar, or vice versa; assert `ValueError`.
9. `test_replace_rejects_pattern_or_replacement_constvars()`
   - Build a pattern/replacement that closes over a constant array so `jax.make_jaxpr` produces `constvars`; assert `NotImplementedError`.
10. `test_replace_matches_jit_param_equivalent_jaxprs_without_snapshotting_text()`
   - Optional if needed for production confidence: rewrite a simple `jax.jit(lambda x: x + 1)(x)` wrapper to a custom equivalent or assert `_jaxpr_eqn_params_equiv` via behavior. Keep this optional because JAX param internals are version-sensitive.

### Optional production smoke test location

Add at most one smoke test to `tests/unit/test_intermediate_enclosures.py` or a new `tests/unit/test_autobounds_jaxpr_rewrite.py`:

- `test_rewrite_jaxpr_replaces_registered_softplus_with_autobound_primitive()`
  - Trace `lambda x: jax.nn.softplus(x)` for `jnp.float32` vector.
  - Call `autobounds._rewrite_jaxpr(jaxpr)`.
  - Assert primitive names include an `__autobound_softplus__`-style primitive and do not leave the original softplus decomposition/jit pattern unchanged.
  - Keep this as smoke only; do not snapshot full JAXPR text.

## Start Here

Start with `tests/unit/test_jaxpr_editor.py`. It gives the most confidence per line because it exercises `jaxpr_editor.replace()` through the public API and indirectly validates the graph conversion/binding/replacement pipeline used by `autobounds._rewrite_jaxpr()`. After those pass, add the smaller pure `tests/unit/test_graph_editor.py` contract tests to pin greedy/contiguous matching semantics.

## Supervisor coordination

No blocking decisions. Main recommendation: do not try to exhaustively test graph isomorphism; this implementation is a contiguous operation-sequence rewriter. Keep final coverage to ~18-22 small tests across `test_jaxpr_editor.py` and `test_graph_editor.py`, plus at most one production rewrite smoke test.
