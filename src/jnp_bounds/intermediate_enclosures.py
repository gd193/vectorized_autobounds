import functools
from collections.abc import Callable, Mapping
from typing import cast

import jax
import jax.extend as jex
import jax.numpy as jnp
from jax.core import ShapedArray

from jnp_bounds import enclosure_arithmetic, interval_arithmetic, primitive_enclosures
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.primitive_registry import PrimitiveBinding, binding_for_provider
from jnp_bounds.types import *

# Graph primitives bind stable identities, static parameters, and providers.
# TODO(mstreeter): support more elementwise functions.
_ELEMENTWISE_PRIMITIVE_ENCLOSURES = {
    jax.lax.abs_p: PrimitiveBinding(identity="abs", provider=primitive_enclosures.abs_enclosure),
    jax.lax.cbrt_p: PrimitiveBinding(
        identity="pow",
        static_params=(("exponent", 1 / 3),),
        provider=functools.partial(primitive_enclosures.pow_enclosure, 1 / 3),
    ),
    jax.lax.cos_p: PrimitiveBinding(identity="cos", jax_provider="cos", warp_provider="cos"),
    jax.lax.exp_p: PrimitiveBinding(identity="exp", jax_provider="exp", warp_provider="exp"),
    jax.lax.log_p: PrimitiveBinding(identity="log", provider=primitive_enclosures.log_enclosure),
    jax.lax.logistic_p: PrimitiveBinding(
        identity="sigmoid", jax_provider="sigmoid", warp_provider="sigmoid"
    ),
    jax.lax.tanh_p: PrimitiveBinding(identity="tanh", jax_provider="tanh", warp_provider="tanh"),
    jax.lax.rsqrt_p: PrimitiveBinding(
        identity="pow",
        static_params=(("exponent", -0.5),),
        provider=functools.partial(primitive_enclosures.pow_enclosure, -0.5),
    ),
    jax.lax.sin_p: PrimitiveBinding(identity="sin", jax_provider="sin", warp_provider="sin"),
    jax.lax.sqrt_p: PrimitiveBinding(
        identity="pow",
        static_params=(("exponent", 0.5),),
        provider=functools.partial(primitive_enclosures.pow_enclosure, 0.5),
    ),
}


def get_elementwise_binding(primitive: jex.core.Primitive) -> PrimitiveBinding | None:
    """Return a graph operation's static mathematical/backend binding."""
    return _ELEMENTWISE_PRIMITIVE_ENCLOSURES.get(primitive)


def _is_softplus_primitive(primitive):
    binding = _ELEMENTWISE_PRIMITIVE_ENCLOSURES.get(primitive)
    return (
        binding is not None
        and binding.identity == "softplus"
        and not binding.static_params
        and binding.warp_provider is not None
    )


_PRIMITIVE_NAMES: set[str] = set()
# Rewrite rules are callables that return (pattern Jaxpr, replacement Jaxpr)
# pairs.  We make them callables because the Jaxpr returned by jax.make_jaxpr
# depends on how Jax is configured (in particular whether float64 is enabled),
# and we need to use the Jaxprs that match whatever configuration is being
# used when the rule is applied.
_JAXPR_REWRITE_RULES: list[Callable[[], tuple[jex.core.Jaxpr, jex.core.Jaxpr]]] = []

# Set of primitives that can be applied separately to each coefficient of a
# TaylorEnclosure.
_PASS_THRU_PRIMITIVES = frozenset(
    [
        jax.lax.convert_element_type_p,
        jax.lax.reshape_p,
        jax.lax.reduce_sum_p,
        jax.lax.reduce_window_sum_p,
        jax.lax.squeeze_p,
        jax.lax.transpose_p,
        # TODO(mstreeter): add more of these
    ]
)


def register_elementwise_primitive(
    p: jex.core.Primitive,
    get_enclosure: ElementwiseEnclosureGeneratingFunction | PrimitiveBinding,
    *,
    identity: str | None = None,
    static_params: tuple = (),
):
    """Register an enclosure-generating function for a user-defined primitive.

    Args:
      p: a jex.core.Primitive
      get_enclosure: an ElementwiseEnclosureGeneratingFunction for p.
      identity: explicit mathematical identity, or the provider declaration.
      static_params: fixed mathematical parameters, such as a power exponent.
    """
    if isinstance(get_enclosure, PrimitiveBinding):
        if identity is not None or static_params:
            raise ValueError("binding records already contain identity and static parameters")
        binding = get_enclosure
    else:
        declared = binding_for_provider(get_enclosure)
        binding = PrimitiveBinding(
            identity=identity or (declared.identity if declared else f"custom:{p.name}"),
            static_params=static_params or (declared.static_params if declared else ()),
            provider=get_enclosure,
            jax_provider=declared.jax_provider if declared else None,
            warp_provider=declared.warp_provider if declared else None,
        )
    _ELEMENTWISE_PRIMITIVE_ENCLOSURES[p] = binding


def _register_elementwise_function(
    f: Callable[[jnp.ndarray], jnp.ndarray],
    get_enclosure: ElementwiseEnclosureGeneratingFunction | PrimitiveBinding,
    *,
    identity: str | None = None,
):
    """Register enclosure-generating function for elementwise Jax function."""
    name = f"__autobound_{f.__name__}__"
    if name in _PRIMITIVE_NAMES:
        raise ValueError(f)
    _PRIMITIVE_NAMES.add(name)
    p = jex.core.Primitive(name)
    p.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    # Register one rewrite rule per supported dtype. Under x64=True with
    # fp32 input (the mixed-precision case), the default `jnp.array([0.])`
    # prototype lands at fp64 and the resulting jaxpr only pattern-matches
    # fp64 inputs — fp32 softplus stays as `jit_p` and the bound walker
    # falls into NotImplementedError. Generating both fp32 and fp64
    # variants makes pattern-matching dtype-aware.
    for _dt in (jnp.float32, jnp.float64):
        # Registration happens at import time, often before callers enable x64.
        # Build the fp64 prototype under an explicit x64 context so it is not
        # silently truncated to fp32 and the nested ``jit[softplus]`` rewrite is
        # available regardless of import/config ordering.
        with jax.enable_x64(_dt == jnp.float64):
            proto = jnp.array([0.0], dtype=_dt)
            pattern = jax.make_jaxpr(f)(proto).jaxpr
            replacement = jax.make_jaxpr(p.bind)(proto).jaxpr
        _JAXPR_REWRITE_RULES.append(
            lambda pattern=pattern, replacement=replacement: (pattern, replacement)
        )
    register_elementwise_primitive(p, get_enclosure, identity=identity)


_register_elementwise_function(
    jax.nn.sigmoid, _ELEMENTWISE_PRIMITIVE_ENCLOSURES[jax.lax.logistic_p]
)
_register_elementwise_function(
    jax.nn.softplus,
    PrimitiveBinding(identity="softplus", jax_provider="softplus", warp_provider="softplus"),
)
_register_elementwise_function(jax.nn.swish, primitive_enclosures.swish_enclosure, identity="swish")
_register_elementwise_function(jax.nn.relu, primitive_enclosures.relu_enclosure, identity="relu")


def _broadcast_in_dim_pushforward_fun(
    intermediate: IntermediateEnclosure,
    shape: tuple[int, ...],
    broadcast_dimensions: tuple[int, ...],
) -> IntermediateEnclosure:
    """Enclosure-generating function for jax.lax.broadcast_in_dim."""
    enclosure = intermediate.enclosure

    def broadcast_ndarray(a: jax_NDArray) -> jax_NDArray:
        return jax.lax.broadcast_in_dim(a, shape, broadcast_dimensions)

    return enclosure_arithmetic.map_over_enclosure(enclosure, broadcast_ndarray)


def constant_intermediate_enclosure(
    val: jax_NDArray, *, like: IntervalRep | None = None
) -> IntermediateEnclosure:
    val = jnp.asarray(val)
    # Pin empty interval-coeff arrays to val's dtype: under x64=True with
    # fp32 input, jnp.array([]) defaults to fp64 and the dtype mismatch
    # propagates through downstream concatenations (e.g. Group A inner_real
    # construction in enclosure_arithmetic), breaking mixed-precision
    # dispatch.
    empty = jnp.empty((0, *val.shape), dtype=val.dtype)
    return IntermediateEnclosure(
        enclosure=MixedIntervalPolynomial.create(
            jnp.expand_dims(val, axis=0), interval_arithmetic.from_point(empty, like=like)
        ),
        trust_region=interval_arithmetic.from_point(val, like=like),
    )


def _conv_general_dilated_pushforward_fun(
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
):
    """Returns function that implements conv_general_dilated on enclosures."""

    def fun(
        lhs_intermediate: IntermediateEnclosure,
        rhs_intermediate: IntermediateEnclosure,
        outvars: list[jex.core.Var],
        **params,
    ):

        def pairwise_batched_bilinear(
            a: jnp.ndarray, b: jnp.ndarray, p: int, q: int
        ) -> jnp.ndarray:
            def move_last_n_dims_to_front(x: jnp.ndarray, n: int):
                if n == 0:
                    return x
                perm = tuple(range(x.ndim - n, x.ndim)) + tuple(range(x.ndim - n))
                transposed = jnp.transpose(x, axes=perm)
                return jnp.reshape(transposed, (-1, *x.shape[: x.ndim - n]))

            raise NotImplementedError("conv_general_dilated not yet supported with new enclosures")
            a_reshaped = move_last_n_dims_to_front(a, p)
            b_reshaped = move_last_n_dims_to_front(b, q)

            c = jax.lax.conv_general_dilated_p.bind(a_reshaped, b_reshaped, **params)
            if p == 0 and q == 0:
                return c
            elif p == 0 or q == 0:
                raise NotImplementedError((p, q))
            c_perm = (*range(2, c.ndim), 0, 1)
            c_transposed = jnp.transpose(c, axes=c_perm)
            return jnp.reshape(
                c_transposed, c.shape[2:] + a.shape[a.ndim - p :] + b.shape[b.ndim - q :]
            )

        return arithmetic.arbitrary_bilinear(
            lhs_intermediate.enclosure, rhs_intermediate.enclosure, pairwise_batched_bilinear
        )

    return fun


def _dot_general_pushforward_fun(arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic):
    """Dispatch point-operand contractions separately from polynomial products."""

    def fun(
        lhs_intermediate: IntermediateEnclosure,
        rhs_intermediate: IntermediateEnclosure,
        outvars: list[jex.core.Var],
        point_abs=None,
        **params,
    ):
        if len(outvars) != 1:
            raise NotImplementedError("dot_general with multiple outputs not supported")
        lhs, rhs = lhs_intermediate.enclosure, rhs_intermediate.enclosure
        output = cast(ShapedArray, outvars[0].aval)
        lhs_is_point = lhs.num_coeffs == lhs.num_real_coeffs == 1
        if lhs_is_point or rhs.num_coeffs == rhs.num_real_coeffs == 1:
            arithmetic._validate_taylor_enclosure(lhs)  # pyright: ignore[reportPrivateUsage]
            arithmetic._validate_taylor_enclosure(rhs)  # pyright: ignore[reportPrivateUsage]
            point, poly = (lhs, rhs) if lhs_is_point else (rhs, lhs)
            result = ipoly.matmul_by_point(
                poly,
                point.real_coeffs[0],
                polynomial_on_left=not lhs_is_point,
                output_shape=output.shape,
                output_dtype=output.dtype,
                point_abs=point_abs,
                **params,
            )
            return arithmetic._truncate_if_necessary(result)  # pyright: ignore[reportPrivateUsage]

        assume_product = bool(output.shape) and rhs.data_shape in (
            (1, output.shape[-1]),
            (output.shape[-1], 1),
        )
        bilinear = functools.partial(
            interval_arithmetic.arbitrary_bilinear,
            bilinear=functools.partial(jax.lax.dot_general, **params),
            assume_product=assume_product,
        )
        return arithmetic.arbitrary_bilinear(lhs, rhs, bilinear, output_data_shape=output.shape)

    return fun


def _elementwise_pushforward_fun(arithmetic, get_enclosure, *, query_region=None):
    f = arithmetic.get_elementwise_fun(
        get_enclosure.provider, binding=get_enclosure, query_region=query_region
    )

    def g(intermediate, **params):
        return f(intermediate.enclosure, intermediate.trust_region)

    return g


def softplus_bias_fusions(jaxpr: jex.core.Jaxpr) -> dict[int, jex.core.JaxprEqn]:
    """Find adjacent, single-use add -> Softplus pairs at trace time."""
    from collections import Counter

    uses = Counter(
        var
        for var in [*jaxpr.outvars, *(v for eq in jaxpr.eqns for v in eq.invars)]
        if isinstance(var, jex.core.Var)
    )
    return {
        i: activation
        for i, (add, activation) in enumerate(zip(jaxpr.eqns, jaxpr.eqns[1:], strict=False))
        if add.primitive is jax.lax.add_p
        and len(add.outvars) == 1
        and uses[add.outvars[0]] == 1
        and activation.invars == add.outvars
        and _is_softplus_primitive(activation.primitive)
    }


def softplus_matmul_fusions(jaxpr: jex.core.Jaxpr) -> dict[int, jex.core.JaxprEqn]:
    """Single-use adjacent Softplus -> dot candidates; eligibility checked by caller."""
    from collections import Counter

    uses = Counter(
        var
        for var in [*jaxpr.outvars, *(v for eq in jaxpr.eqns for v in eq.invars)]
        if isinstance(var, jex.core.Var)
    )
    return {
        i: dot
        for i, (activation, dot) in enumerate(zip(jaxpr.eqns, jaxpr.eqns[1:], strict=False))
        if _is_softplus_primitive(activation.primitive)
        and len(activation.outvars) == 1
        and uses[activation.outvars[0]] == 1
        and dot.primitive is jax.lax.dot_general_p
        and activation.outvars[0] in dot.invars
    }


def batched_elementwise_funs(arithmetic, query_region):
    """Rules that consume [C,B,...] directly instead of per-query vmap.

    Registered Warp providers declare their supported layouts. Other rules
    retain the ordinary single-query interpreter path.
    """
    if arithmetic.composition_implementation not in ("warp", "warp_fused"):
        return {}
    from jnp_bounds.warp_kernels.api import supported_composition_layouts

    return {
        primitive: _elementwise_pushforward_fun(
            arithmetic, get_enclosure, query_region=query_region
        )
        for primitive, get_enclosure in _ELEMENTWISE_PRIMITIVE_ENCLOSURES.items()
        if not get_enclosure.static_params
        and (algorithm := arithmetic.warp_algorithm(get_enclosure)) is not None
        and supported_composition_layouts(
            arithmetic.dim,
            arithmetic.max_degree,
            primitive=get_enclosure.identity,
            provider=get_enclosure.warp_provider,
            algorithm=algorithm,
        )
    }


def _pass_thru_pushforward_fun(primitive):
    def fun(intermediate, *, outvars: list[jex.core.Var] | None = None, **params):
        array_fun = functools.partial(primitive.bind, **params)
        interval_fun = None
        if primitive in (
            jax.lax.convert_element_type_p,
            jax.lax.reduce_sum_p,
            jax.lax.reduce_window_sum_p,
        ):
            # Native dispatch preserves the endpoint primitive's rounding order;
            # ia.sum uses different, outward-rounded arithmetic.
            interval_fun = functools.partial(interval_arithmetic.apply_elementwise_fn, fn=array_fun)
        return enclosure_arithmetic.map_over_enclosure(
            intermediate.enclosure, array_fun, interval_fun=interval_fun
        )

    return fun


def pushforward_funs(
    arithmetic: enclosure_arithmetic.TaylorEnclosureArithmetic,
) -> dict[jex.core.Primitive, PushforwardFunction]:
    """Returns dict from primitive to function that inputs/outputs enclosures."""

    def pushforward_integer_pow(intermediate, y: int, **params):
        return arithmetic.power(intermediate.enclosure, y)

    def pushforward_pow(intermediate_0, intermediate_1, **params):
        if not intermediate_1.is_constant():
            raise NotImplementedError()
        exponent = float(intermediate_1.constant_value())
        return arithmetic.power(intermediate_0.enclosure, exponent)

    def wrap(f):
        def g(*args, **params):
            return f(*[intermediate.enclosure for intermediate in args])

        return g

    primitive_to_enclosure_fun = {
        jax.lax.add_p: wrap(arithmetic.add),
        jax.lax.div_p: wrap(arithmetic.divide),
        jax.lax.integer_pow_p: pushforward_integer_pow,
        jax.lax.mul_p: wrap(arithmetic.multiply),
        jax.lax.neg_p: wrap(arithmetic.negative),
        jax.lax.pow_p: pushforward_pow,
        jax.lax.sub_p: wrap(arithmetic.subtract),
        # TODO(mstreeter): handle all bilinear primitives in a uniform way.
        jax.lax.dot_general_p: _dot_general_pushforward_fun(arithmetic),
        # jax.lax.conv_general_dilated_p: _conv_general_dilated_pushforward_fun(arithmetic),
        jax.lax.broadcast_in_dim_p: _broadcast_in_dim_pushforward_fun,
    }
    primitive_to_enclosure_fun.update(
        {
            primitive: _elementwise_pushforward_fun(arithmetic, get_enclosure)
            for primitive, get_enclosure in _ELEMENTWISE_PRIMITIVE_ENCLOSURES.items()
        }
    )
    primitive_to_enclosure_fun.update(
        {primitive: _pass_thru_pushforward_fun(primitive) for primitive in _PASS_THRU_PRIMITIVES}
    )
    return primitive_to_enclosure_fun


def get_intermediate(
    invar: jex.core.Var | jex.core.Literal,
    var_to_intermediate: Mapping[jex.core.Var, IntermediateEnclosure]
    | Mapping[jex.core.Var | jex.core.Literal, IntermediateEnclosure],
    *,
    like: IntervalRep | None = None,
) -> IntermediateEnclosure:
    if isinstance(invar, jex.core.Var):
        return var_to_intermediate[invar]
    else:
        assert isinstance(invar, jex.core.Literal)
        return constant_intermediate_enclosure(invar.val, like=like)
