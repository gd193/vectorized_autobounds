"""Array-free IR for lane-independent enclosure kernels."""

from dataclasses import dataclass

import numpy as np

from jnp_bounds.primitives.registry import NativeTarget


@dataclass(frozen=True)
class ClusterInput:
    index: int
    stored: tuple[int, int]
    has_range: bool


@dataclass(frozen=True)
class ScalarParamInput:
    index: int
    is_broadcast_bias: bool


@dataclass(frozen=True)
class ComposeOp:
    src: int
    target: NativeTarget
    has_range_in: bool
    want_range_out: bool


@dataclass(frozen=True)
class AddOp:
    lhs: int
    rhs: int


@dataclass(frozen=True)
class SubOp:
    lhs: int
    rhs: int


@dataclass(frozen=True)
class NegOp:
    src: int


@dataclass(frozen=True)
class AddConstOp:
    src: int
    param_idx: int


@dataclass(frozen=True)
class MulConstOp:
    src: int
    param_idx: int


@dataclass(frozen=True)
class MulOp:
    lhs: int
    rhs: int


type ClusterOp = ComposeOp | AddOp | SubOp | NegOp | AddConstOp | MulConstOp | MulOp


@dataclass(frozen=True)
class ClusterOutput:
    node_idx: int
    representation: type
    want_range: bool
    contraction_size: int | None = None
    perm_axes: int = 0


@dataclass(frozen=True)
class ClusterIR:
    """Inputs precede operation results in the register numbering."""

    dim: int
    degree: int
    dtype: np.dtype
    inputs: tuple[ClusterInput, ...]
    params: tuple[ScalarParamInput, ...]
    ops: tuple[ClusterOp, ...]
    outputs: tuple[ClusterOutput, ...]

    def cache_key(self) -> tuple:
        return (
            int(self.dim), int(self.degree), np.dtype(self.dtype),
            tuple((tuple(map(int, item.stored)), bool(item.has_range)) for item in self.inputs),
            tuple(bool(item.is_broadcast_bias) for item in self.params),
            self.ops,
            tuple(
                (
                    int(output.node_idx), output.representation, bool(output.want_range),
                    None if output.contraction_size is None else int(output.contraction_size),
                    int(output.perm_axes),
                )
                for output in self.outputs
            ),
        )
