"""Array-free IR for lane-independent enclosure kernels."""

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np

from jnp_bounds.primitives.registry import NativeTarget


@dataclass(frozen=True)
class ClusterInput:
    index: int
    stored: tuple[int, int]
    has_range: bool


type ParameterLayout = Literal["direct", "shared", "scalar"]


@dataclass(frozen=True)
class ComposeOp:
    src: int
    target: NativeTarget
    range_src: int | None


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
    params: tuple[ParameterLayout, ...]
    ops: tuple[ClusterOp, ...]
    outputs: tuple[ClusterOutput, ...]

    @cached_property
    def required_ranges(self) -> frozenset[int]:
        """Trace range dependencies independently of polynomial dependencies."""
        needed = {out.node_idx for out in self.outputs if out.want_range}
        for i, op in reversed(tuple(enumerate(self.ops, start=len(self.inputs)))):
            if isinstance(op, ComposeOp):
                if op.range_src is not None:
                    needed.add(op.range_src)
            elif i in needed:
                if isinstance(op, (AddConstOp, MulConstOp, NegOp)):
                    needed.add(op.src)
                else:
                    needed.update((op.lhs, op.rhs))
        return frozenset(needed)

    def cache_key(self) -> tuple:
        return (
            int(self.dim),
            int(self.degree),
            np.dtype(self.dtype),
            tuple(
                (tuple(map(int, item.stored)), i in self.required_ranges)
                for i, item in enumerate(self.inputs)
            ),
            self.params,
            self.ops,
            self.required_ranges,
            tuple(
                (
                    int(output.node_idx),
                    output.representation,
                    bool(output.want_range),
                    None if output.contraction_size is None else int(output.contraction_size),
                    int(output.perm_axes),
                )
                for output in self.outputs
            ),
        )


def composition_ir(
    target: NativeTarget,
    *,
    dtype: np.dtype,
    dim: int,
    degree: int,
    stored: tuple[int, int],
    representation: type,
    bias: ParameterLayout | None,
    supplied: bool,
    image: bool,
    contraction_size: int | None,
    perm_axes: int,
) -> ClusterIR:
    """Lower a bound composition. Its supplied range already includes any bias."""
    src = int(bias is not None)
    compose = ComposeOp(src, target, 0 if supplied else None)
    return ClusterIR(
        dim,
        degree,
        dtype,
        (ClusterInput(0, stored, supplied),),
        (bias,) if bias is not None else (),
        (AddConstOp(0, 0), compose) if bias is not None else (compose,),
        (ClusterOutput(src + 1, representation, image, contraction_size, perm_axes),),
    )
