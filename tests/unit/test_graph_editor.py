"""Focused contracts for the sequence matcher used by graph planning."""

from jnp_bounds.utils import graph_editor


def op(data, inputs, outputs):
    return graph_editor.Operation(data, tuple(inputs), tuple(outputs))


def test_match_returns_consistent_injective_variable_map():
    pattern = (op("add", ("a", "b"), ("c",)), op("mul", ("c", "a"), ("d",)))
    subject = (op("add", ("x", "y"), ("u",)), op("mul", ("u", "x"), ("z",)))
    mapping = graph_editor.match(pattern, subject, lambda a, b: True)
    assert mapping == {"a": "x", "b": "y", "c": "u", "d": "z"}
    assert tuple(p.subs(mapping) for p in pattern) == subject


def test_match_rejects_arity_data_and_length_differences():
    pattern = (op("add", ("a", "b"), ("c",)),)
    subjects = (
        (),
        (op("mul", ("x", "y"), ("z",)),),
        (op("add", ("x",), ("z",)),),
        (op("add", ("x", "y"), ("z", "w")),),
    )
    for subject in subjects:
        assert graph_editor.match(pattern, subject, lambda a, b: True) is None


def test_match_rejects_aliasing_and_inconsistent_repeated_variables():
    for pattern, subject in (
        (op("add", ("a", "b"), ("c",)), op("add", ("x", "x"), ("y",))),
        (op("add", ("a", "a"), ("b",)), op("add", ("x", "y"), ("z",))),
    ):
        assert graph_editor.match((pattern,), (subject,), lambda a, b: True) is None


def test_match_respects_binding_predicate():
    pattern = (op("add", ("x", "constant"), ("y",)),)
    subject = (op("add", ("a", "literal"), ("b",)),)
    assert graph_editor.match(pattern, subject, lambda a, b: a != "constant") is None
