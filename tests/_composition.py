"""Exercise the same dispatch and launch path as the graph interpreter."""

import jax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.compiler.emit import emit_cluster_kernel, launch_cluster
from jnp_bounds.compiler.ir import (
    AddConstOp,
    ClusterInput,
    ClusterIR,
    ClusterOutput,
    ComposeOp,
    composition_ir,
)
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives import dispatch
from jnp_bounds.primitives.composition import Params
from jnp_bounds.primitives.registry import Algorithm
from jnp_bounds.runtime.layout import Representation, get_dot_boundary, permutation
from jnp_bounds.types import IntermediateEnclosure, Interval, IntervalRep, MixedIntervalPolynomial


def _biased_cluster(target, dim, degree, dtype, stored, layout, supplied, output):
    """Match the graph's AddConst -> Compose range dependency."""
    return ClusterIR(
        dim,
        degree,
        dtype,
        (ClusterInput(0, stored, supplied),),
        (layout,),
        (AddConstOp(0, 0), ComposeOp(1, target, supplied)),
        (output,),
    )


def compose_enclosure(
    primitive: str,
    P: MixedIntervalPolynomial,
    X: IntervalRep,
    Y: IntervalRep | None = None,
    *,
    degree: int,
    algorithm: Algorithm = "specialized",
    provider: str | None = None,
    params: Params = (),
    batched: bool = False,
    bias: jax.Array | None = None,
    return_value_range: bool = False,
    contraction: ia.ContractionSpec | None = None,
) -> tuple[MixedIntervalPolynomial | PreparedMatmulPolynomial, IntervalRep | None]:
    """Compose the inner enclosure P over offset box X with supplied value range Y."""
    providers = () if provider is None else ((primitive, provider),)
    selection = dispatch.Selection(degree, P.dim, algorithm, providers)
    plan = dispatch.plan(primitive, P, selection, params)
    if bias is None:
        assert contraction is None
        return plan.launch(P, X, Y, batched=batched, return_value_range=return_value_range)

    queries = P.data_shape[:1] if batched else ()
    axes = 0
    if contraction is not None and get_dot_boundary(plan.representation).packed:
        axes = len(permutation(contraction, queries))
    output = ClusterOutput(
        2, plan.representation, return_value_range, contraction.size if contraction else None, axes
    )
    ir = _biased_cluster(
        plan.target,
        P.dim,
        degree,
        plan.dtype,
        plan.stored,
        "shared" if batched else "direct",
        Y is not None,
        output,
    )
    results = launch_cluster(
        ir,
        (IntermediateEnclosure(P, Y),),
        X,
        mapped=batched,
        parameters=(bias,),
        contractions=(contraction,),
    )
    assert results is not None
    return results[0]


def composition_witness(
    target,
    *,
    dtype,
    dim,
    degree,
    stored,
    representation: Representation = Interval,
    has_bias=False,
    range_axes=None,
    return_value_range=False,
    contraction_size=None,
    perm_axes=0,
):
    """Build an offline compilation witness without allocating device arrays."""
    supplied = range_axes is not None
    if has_bias:
        output = ClusterOutput(2, representation, return_value_range, contraction_size, perm_axes)
        ir = _biased_cluster(target, dim, degree, dtype, stored, "shared", supplied, output)
    else:
        assert contraction_size is None and not perm_axes
        ir = composition_ir(
            target,
            dim=dim,
            degree=degree,
            dtype=dtype,
            stored=stored,
            representation=representation,
            supplied_range=supplied,
            return_value_range=return_value_range,
        )
    return emit_cluster_kernel(ir, (range_axes,), False)
