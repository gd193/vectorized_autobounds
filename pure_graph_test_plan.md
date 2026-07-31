# Pure `utils.graph_editor` Micrograph Test Plan

## Goal

Make `utils.graph_editor` coverage feasible by testing it as a tiny contiguous operation-sequence rewriter, not as a general graph-isomorphism engine. The suite should use a local fixture DSL and golden micrographs to pin contracts for `Operation.subs`, `ComputationGraph.intermediate_variables`, `match`, and `replace`.

Target file:

```text
tests/unit/test_graph_editor.py
```

Keep it independent of JAX. Public JAXPR behavior should live separately in `tests/unit/test_jaxpr_editor.py`.

## Local Fixture DSL

Paste near the top of `tests/unit/test_graph_editor.py`:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from jnp_bounds.utils import graph_editor


def op(
    data: Any,
    ins: Sequence[graph_editor.IntermediateVariable],
    outs: Sequence[graph_editor.IntermediateVariable],
) -> graph_editor.Operation:
    return graph_editor.Operation(data=data, inputs=tuple(ins), outputs=tuple(outs))


def graph(
    ops: Sequence[graph_editor.Operation],
    *,
    inputs: Sequence[graph_editor.IntermediateVariable] = ("x",),
    outputs: Sequence[graph_editor.IntermediateVariable] = ("z",),
    data: Any = "metadata",
) -> graph_editor.ComputationGraph:
    return graph_editor.ComputationGraph(
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        operations=tuple(ops),
        data=data,
    )


def can_bind_all(
    _u: graph_editor.IntermediateVariable,
    _v: graph_editor.IntermediateVariable,
) -> bool:
    return True


def can_bind_no_constants(
    u: graph_editor.IntermediateVariable,
    _v: graph_editor.IntermediateVariable,
) -> bool:
    return not str(u).startswith("const")
```

Notes:

- Use strings for variables. They are hashable and readable.
- Keep graph-level `inputs`, `outputs`, and `data` explicit in replacement tests because preservation is a public contract.
- Do not add empty-pattern tests unless implementation is first changed to reject empty patterns; current `replace` can infinite-loop when `len(pattern.operations) == 0`.

## Canonical Micrograph Shapes

Use only these shapes:

1. Single op: `x -> sin -> y`
2. Chain: `x -> add1 -> y -> mul2 -> z`
3. Repeated sequence: `A(x)->u; A(u)->v; A(v)->w`
4. Boundary-plus-internal replacement: `square(x)->y` replaced by `add(x,c)->tmp; mul(tmp,tmp)->y`
5. No-match graph: same arity but different `data`

Avoid testing topological validation or graph isomorphism; `graph_editor` does not provide those contracts.

## Concrete Test Cases

### 1. `Operation.subs`

```python
def test_operation_subs_rewrites_inputs_and_outputs_only() -> None:
    operation = op("add", ("x", "c"), ("y",))

    rewritten = operation.subs({"x": "x2", "y": "y2"})

    assert rewritten == op("add", ("x2", "c"), ("y2",))
    assert operation == op("add", ("x", "c"), ("y",))
```

Pins:

- `data` unchanged
- mapped inputs and outputs rewritten
- unmapped variables preserved
- original operation not mutated

### 2. `ComputationGraph.intermediate_variables`

```python
def test_computation_graph_intermediate_variables_includes_inputs_outputs_and_ops() -> None:
    subject = graph(
        (
            op("sin", ("x",), ("u",)),
            op("add", ("u", "bias"), ("z",)),
        ),
        inputs=("x", "bias"),
        outputs=("z",),
    )

    assert subject.intermediate_variables() == {"x", "bias", "u", "z"}
```

Pins union semantics across graph IO and op IO.

### 3. Successful two-op match returns a usable substitution map

```python
def test_match_success_returns_consistent_variable_map() -> None:
    pattern = graph(
        (
            op("add1", ("p_x",), ("p_y",)),
            op("mul2", ("p_y",), ("p_z",)),
        ),
        inputs=("p_x",),
        outputs=("p_z",),
    )
    subject = graph(
        (
            op("add1", ("x",), ("y",)),
            op("mul2", ("y",), ("z",)),
        ),
        inputs=("x",),
        outputs=("z",),
    )

    mapping = graph_editor.match(pattern, subject, can_bind_all)

    assert mapping == {"p_x": "x", "p_y": "y", "p_z": "z"}
    assert mapping is not None
    assert tuple(operation.subs(mapping) for operation in pattern.operations) == subject.operations
```

Pins consistent variable mapping and the practical invariant that substituted pattern ops equal subject ops.

### 4. Match rejects operation count, arity, and data mismatches

```python
@pytest.mark.parametrize(
    ("pattern", "subject"),
    [
        pytest.param(
            graph((op("a", ("x",), ("y",)), op("b", ("y",), ("z",)))),
            graph((op("a", ("x",), ("y",)),)),
            id="operation-count",
        ),
        pytest.param(
            graph((op("a", ("x",), ("y",)),)),
            graph((op("a", ("x", "extra"), ("y",)),)),
            id="input-arity",
        ),
        pytest.param(
            graph((op("a", ("x",), ("y",)),)),
            graph((op("different", ("x",), ("y",)),)),
            id="operation-data",
        ),
    ],
)
def test_match_rejects_data_arity_and_length_mismatches(
    pattern: graph_editor.ComputationGraph,
    subject: graph_editor.ComputationGraph,
) -> None:
    assert graph_editor.match(pattern, subject, can_bind_all) is None
```

Pins the simple sequence matcher contract without overfitting to internals.

### 5. Repeated pattern variables must bind consistently

```python
def test_match_rejects_inconsistent_repeated_pattern_variable() -> None:
    pattern = graph((op("add", ("x", "x"), ("y",)),))
    subject = graph((op("add", ("a", "b"), ("out",)),))

    assert graph_editor.match(pattern, subject, can_bind_all) is None
```

Optional paired success case:

```python
def test_match_accepts_consistent_repeated_pattern_variable() -> None:
    pattern = graph((op("add", ("x", "x"), ("y",)),))
    subject = graph((op("add", ("a", "a"), ("out",)),))

    assert graph_editor.match(pattern, subject, can_bind_all) == {"x": "a", "y": "out"}
```

### 6. `can_bind` is respected on first binding

```python
def test_match_respects_can_bind_for_first_binding() -> None:
    pattern = graph((op("add", ("x", "const_one"), ("y",)),))
    subject = graph((op("add", ("a", "literal_one"), ("out",)),))

    assert graph_editor.match(pattern, subject, can_bind_no_constants) is None
```

This keeps literal/constant policy out of pure graph editor while proving the callback is consulted.

### 7. Single contiguous replacement preserves subject metadata

```python
def test_replace_rewrites_single_contiguous_window_and_preserves_graph_metadata() -> None:
    pattern = graph(
        (op("add1", ("p_x",), ("p_y",)),),
        inputs=("p_x",),
        outputs=("p_y",),
    )
    replacement = graph(
        (op("sub1", ("p_x",), ("p_y",)),),
        inputs=("p_x",),
        outputs=("p_y",),
    )
    subject = graph(
        (
            op("neg", ("x",), ("u",)),
            op("add1", ("u",), ("v",)),
            op("abs", ("v",), ("z",)),
        ),
        inputs=("x",),
        outputs=("z",),
        data={"source": "subject"},
    )

    rewritten = graph_editor.replace(pattern, replacement, subject, can_bind_all)

    assert rewritten.operations == (
        op("neg", ("x",), ("u",)),
        op("sub1", ("u",), ("v",)),
        op("abs", ("v",), ("z",)),
    )
    assert rewritten.inputs is subject.inputs
    assert rewritten.outputs is subject.outputs
    assert rewritten.data is subject.data
```

Important nuance: current implementation passes `subject.inputs`, `subject.outputs`, and `subject.data` through directly. If exact object identity is considered too brittle, use equality instead. Identity pins the current “preserved verbatim” contract from recon.

### 8. Greedy replacement is non-overlapping

```python
def test_replace_rewrites_greedily_without_overlapping_matches() -> None:
    pattern = graph(
        (
            op("A", ("p0",), ("p1",)),
            op("A", ("p1",), ("p2",)),
        ),
        inputs=("p0",),
        outputs=("p2",),
    )
    replacement = graph(
        (op("B", ("p0",), ("p2",)),),
        inputs=("p0",),
        outputs=("p2",),
    )
    subject = graph(
        (
            op("A", ("x",), ("u",)),
            op("A", ("u",), ("v",)),
            op("A", ("v",), ("w",)),
        ),
        inputs=("x",),
        outputs=("w",),
    )

    rewritten = graph_editor.replace(pattern, replacement, subject, can_bind_all)

    assert rewritten.operations == (
        op("B", ("x",), ("v",)),
        op("A", ("v",), ("w",)),
    )
```

Pins left-to-right greedy behavior: subject `A,A,A` with pattern `A,A` becomes `B,A`, not `B,B`.

### 9. No-match replacement is structural no-op

```python
def test_replace_leaves_no_match_subject_unchanged() -> None:
    pattern = graph((op("sin", ("p_x",), ("p_y",)),))
    replacement = graph((op("cos", ("p_x",), ("p_y",)),))
    subject = graph(
        (
            op("exp", ("x",), ("u",)),
            op("log", ("u",), ("z",)),
        ),
        inputs=("x",),
        outputs=("z",),
    )

    rewritten = graph_editor.replace(pattern, replacement, subject, can_bind_all)

    assert rewritten == subject
```

This relies on dataclass equality and ensures no unexpected changes.

### 10. Multi-operation replacement with an internal variable

```python
def test_replace_can_insert_multi_operation_replacement_with_internal_variable() -> None:
    pattern = graph(
        (op("square", ("p_x",), ("p_y",)),),
        inputs=("p_x",),
        outputs=("p_y",),
    )
    replacement = graph(
        (
            op("add", ("p_x", "const_one"), ("tmp",)),
            op("mul", ("tmp", "tmp"), ("p_y",)),
        ),
        inputs=("p_x",),
        outputs=("p_y",),
    )
    subject = graph(
        (
            op("square", ("x",), ("y",)),
            op("neg", ("y",), ("z",)),
        ),
        inputs=("x",),
        outputs=("z",),
    )

    rewritten = graph_editor.replace(pattern, replacement, subject, can_bind_all)

    assert rewritten.operations == (
        op("add", ("x", "const_one"), ("tmp",)),
        op("mul", ("tmp", "tmp"), ("y",)),
        op("neg", ("y",), ("z",)),
    )
```

Pins boundary substitution: replacement input `p_x` maps to subject `x`; replacement output `p_y` maps to subject `y`; replacement-internal `tmp` stays internal.

## Optional Extra: Contiguous Sequence Only

Add this if there is concern future contributors may expect DAG-subgraph matching:

```python
def test_match_is_sequence_based_not_noncontiguous_graph_isomorphism() -> None:
    pattern = graph(
        (
            op("log", ("p_x",), ("p_y",)),
            op("exp", ("p_y",), ("p_z",)),
        )
    )
    subject_window = graph(
        (
            op("log", ("x",), ("y",)),
            op("add", ("y", "one"), ("u",)),
        )
    )

    assert graph_editor.match(pattern, subject_window, can_bind_all) is None
```

This is a pure-graph analog of the JAXPR interrupted-op test. It explicitly communicates that matching is contiguous operation-window matching.

## Recommended Final Test Count

Use the first 10 tests as the baseline. Add the optional repeated-variable success and contiguous-only test only if reviewers want extra clarity.

Expected final size: 10–12 tests, no GPU/JAX dependency, very fast.

## What Not To Test Here

Do not test:

- Empty pattern behavior, unless implementation gets a guard.
- JAXPR literals, constvars, primitive params, or nested JAXPR equality; those belong in `test_jaxpr_editor.py`.
- Exact topological ordering beyond operation-sequence replacement.
- Graph validation of undefined variables; `ComputationGraph` is a simple container.
- Full production rewrite rules from `intermediate_enclosures`; use a separate one-test smoke if desired.

## Suggested Follow-Up: JAXPR Black-Box Tests

After this pure suite, create `tests/unit/test_jaxpr_editor.py` with public API tests for:

- `sin -> cos`
- `x + y -> x * y`
- contiguous `exp(log(x)) -> x`
- interrupted non-contiguous pattern does not rewrite
- literal `+1.0` matches only equal literal
- replacement with internal intermediate uses fresh variables
- arity mismatch errors
- pattern/replacement constvars unsupported

Those tests give production confidence that graph conversion, `_can_bind`, and replacement boundary remapping work through `jaxpr_editor.replace()`.
