"""Exercise the same dispatch and launch path as the graph interpreter."""

import jax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.mixed_polynomials_arithmetic import PreparedMatmulPolynomial
from jnp_bounds.primitives import dispatch
from jnp_bounds.primitives.registry import Algorithm, Params
from jnp_bounds.types import IntervalRep, MixedIntervalPolynomial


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
    return plan.launch(
        P, X, Y, batched=batched, bias=bias, return_value_range=return_value_range
    )
