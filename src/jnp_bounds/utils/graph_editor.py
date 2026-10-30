"""Small sequence matcher; execution plans retain the original graph objects."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

IntermediateVariable = Hashable


@dataclass(frozen=True)
class Operation:
    data: Any
    inputs: Sequence[IntermediateVariable]
    outputs: Sequence[IntermediateVariable]

    def subs(self, mapping: Mapping[IntermediateVariable, IntermediateVariable]):
        return Operation(
            self.data,
            tuple(mapping.get(u, u) for u in self.inputs),
            tuple(mapping.get(v, v) for v in self.outputs),
        )


def match(
    pattern: Sequence[Operation],
    subject: Sequence[Operation],
    can_bind: Callable[[IntermediateVariable, IntermediateVariable], bool],
) -> dict[IntermediateVariable, IntermediateVariable] | None:
    """Match a sequence with consistent, injective variable renaming."""
    if len(pattern) != len(subject):
        return None
    mapping = {}
    reverse = {}
    for p, s in zip(pattern, subject, strict=True):
        if p.data != s.data or len(p.inputs) != len(s.inputs) or len(p.outputs) != len(s.outputs):
            return None
        for u, v in zip((*p.inputs, *p.outputs), (*s.inputs, *s.outputs), strict=True):
            if u in mapping:
                if mapping[u] != v:
                    return None
            elif v in reverse or not can_bind(u, v):
                return None
            else:
                mapping[u] = v
                reverse[v] = u
    return mapping
