"""Exercise the same dispatch and launch path as the graph interpreter."""

import jax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.compiler.emit import emit_cluster_kernel
from jnp_bounds.compiler.ir import composition_ir
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives import dispatch
from jnp_bounds.primitives.registry import Algorithm, Params
from jnp_bounds.runtime.compose import Representation
from jnp_bounds.types import Interval, IntervalRep, MixedIntervalPolynomial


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
    plan = dispatch.plan(
        primitive, P, selection, params, has_bias=bias is not None, contraction=contraction
    )
    return plan.launch(P, X, Y, batched=batched, bias=bias, return_value_range=return_value_range)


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
    ir = composition_ir(
        target,
        dim=dim,
        degree=degree,
        dtype=dtype,
        stored=stored,
        representation=representation,
        bias="shared" if has_bias else None,
        supplied=range_axes is not None,
        image=return_value_range,
        contraction_size=contraction_size,
        perm_axes=perm_axes,
    )
    return emit_cluster_kernel(ir, (range_axes,), False)
