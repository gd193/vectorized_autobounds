"""Contract tests for the small sequence-based graph editor."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from jnp_bounds.utils import graph_editor


def op(
    data: Any,
    ins: Sequence[graph_editor.IntermediateVariable],
    outs: Sequence[graph_editor.IntermediateVariable],
) -> graph_editor.Operation:
    return graph_editor.Operation(data=data, inputs=list(ins), outputs=list(outs))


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


def test_operation_subs_rewrites_inputs_and_outputs_only() -> None:
    operation = op("add", ("x", "c"), ("y",))

    rewritten = operation.subs({"x": "x2", "y": "y2"})

    assert rewritten == op("add", ("x2", "c"), ("y2",))
    assert operation == op("add", ("x", "c"), ("y",))


def test_computation_graph_intermediate_variables_includes_inputs_outputs_and_ops() -> (
    None
):
    subject = graph(
        (
            op("sin", ("x",), ("u",)),
            op("add", ("u", "bias"), ("z",)),
        ),
        inputs=("x", "bias"),
        outputs=("z",),
    )

    assert subject.intermediate_variables() == {"x", "bias", "u", "z"}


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

    mapping = graph_editor.match(pattern.operations, subject.operations, can_bind_all)

    assert mapping == {"p_x": "x", "p_y": "y", "p_z": "z"}
    assert mapping is not None
    assert (
        tuple(operation.subs(mapping) for operation in pattern.operations)
        == subject.operations
    )


def test_match_rejects_data_arity_and_length_mismatches() -> None:
    cases = (
        (
            graph((op("a", ("x",), ("y",)), op("b", ("y",), ("z",)))),
            graph((op("a", ("x",), ("y",)),)),
        ),
        (
            graph((op("a", ("x",), ("y",)),)),
            graph((op("a", ("x", "extra"), ("y",)),)),
        ),
        (
            graph((op("a", ("x",), ("y",)),)),
            graph((op("different", ("x",), ("y",)),)),
        ),
    )
    for pattern, subject in cases:
        assert (
            graph_editor.match(pattern.operations, subject.operations, can_bind_all)
            is None
        )


def test_match_rejects_inconsistent_repeated_pattern_variable() -> None:
    pattern = graph((op("add", ("x", "x"), ("y",)),))
    subject = graph((op("add", ("a", "b"), ("out",)),))

    assert (
        graph_editor.match(pattern.operations, subject.operations, can_bind_all) is None
    )


def test_match_respects_can_bind_for_first_binding() -> None:
    pattern = graph((op("add", ("x", "const_one"), ("y",)),))
    subject = graph((op("add", ("a", "literal_one"), ("out",)),))

    assert (
        graph_editor.match(
            pattern.operations, subject.operations, can_bind_no_constants
        )
        is None
    )


def test_replace_rewrites_single_contiguous_window_and_preserves_graph_metadata() -> (
    None
):
    pattern = graph(
        (op("add1", ("p_x",), ("p_y",)),), inputs=("p_x",), outputs=("p_y",)
    )
    replacement = graph(
        (op("sub1", ("p_x",), ("p_y",)),), inputs=("p_x",), outputs=("p_y",)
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

    rewritten = graph_editor.replace(
        pattern.operations, replacement.operations, subject, can_bind_all
    )

    assert tuple(rewritten.operations) == (
        op("neg", ("x",), ("u",)),
        op("sub1", ("u",), ("v",)),
        op("abs", ("v",), ("z",)),
    )
    assert rewritten.inputs is subject.inputs
    assert rewritten.outputs is subject.outputs
    assert rewritten.data is subject.data


def test_replace_rewrites_greedily_without_overlapping_matches() -> None:
    pattern = graph(
        (op("A", ("p0",), ("p1",)), op("A", ("p1",), ("p2",))),
        inputs=("p0",),
        outputs=("p2",),
    )
    replacement = graph((op("B", ("p0",), ("p2",)),), inputs=("p0",), outputs=("p2",))
    subject = graph(
        (
            op("A", ("x",), ("u",)),
            op("A", ("u",), ("v",)),
            op("A", ("v",), ("w",)),
        ),
        inputs=("x",),
        outputs=("w",),
    )

    rewritten = graph_editor.replace(
        pattern.operations, replacement.operations, subject, can_bind_all
    )

    assert tuple(rewritten.operations) == (
        op("B", ("x",), ("v",)),
        op("A", ("v",), ("w",)),
    )


def test_replace_leaves_no_match_subject_operations_unchanged() -> None:
    pattern = graph((op("sin", ("p_x",), ("p_y",)),))
    replacement = graph((op("cos", ("p_x",), ("p_y",)),))
    subject = graph(
        (op("exp", ("x",), ("u",)), op("log", ("u",), ("z",))),
        inputs=("x",),
        outputs=("z",),
    )

    rewritten = graph_editor.replace(
        pattern.operations, replacement.operations, subject, can_bind_all
    )

    assert tuple(rewritten.operations) == subject.operations
    assert rewritten.inputs == subject.inputs
    assert rewritten.outputs == subject.outputs
    assert rewritten.data == subject.data


def test_replace_can_insert_multi_operation_replacement_with_internal_variable() -> (
    None
):
    pattern = graph(
        (op("square", ("p_x",), ("p_y",)),), inputs=("p_x",), outputs=("p_y",)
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
        (op("square", ("x",), ("y",)), op("neg", ("y",), ("z",))),
        inputs=("x",),
        outputs=("z",),
    )

    rewritten = graph_editor.replace(
        pattern.operations, replacement.operations, subject, can_bind_all
    )

    assert tuple(rewritten.operations) == (
        op("add", ("x", "const_one"), ("tmp",)),
        op("mul", ("tmp", "tmp"), ("y",)),
        op("neg", ("y",), ("z",)),
    )
