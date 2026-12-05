"""Interval operations with practical f32/f64 endpoint corrections.

Add/subtract use residual-directed rounding; multiplication uses one outward
step per elementary product, except cheap exact identities (zero and +/-one).
This does not certify the full module: general powers, arbitrary bilinear
contractions and transcendental functions have separate error behavior, and
backend flush-to-zero behavior is not emulated or repaired.
"""

import builtins
import functools
import inspect
import math
import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from operator import index
from typing import Any, ParamSpec, Protocol, TypeVar, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from jnp_bounds.types import *


class IntervalBackend(Protocol):
    """Required representation interface; native arithmetic methods are optional.

    Implement each supported arithmetic operation with its public signature
    (excluding ``like``). An absent operation raises ``NotImplementedError``.
    """

    def endpoints(self, a: IntervalRep) -> tuple[jax_NDArray, jax_NDArray]: ...

    def from_endpoints(self, lower: jax_NDArray, upper: jax_NDArray) -> IntervalRep: ...

    def from_point(self, x: Numeric) -> IntervalRep: ...

    def map_structure(
        self, fn: Callable[..., jax_NDArray], *intervals: IntervalRep
    ) -> IntervalRep: ...


_BACKENDS: dict[type, IntervalBackend] = {}


def register_interval_backend(rep_type: type[IntervalRep], backend: IntervalBackend) -> None:
    """Register one native operation backend per concrete representation type.

    Register before tracing; changing a backend does not invalidate JAX caches.
    Backend methods use the public operation signatures, including point inputs
    in either order. Missing methods fail explicitly, never via endpoint fallback.
    Backend methods omit the public ``like`` selector. ``map_structure`` handles only structural
    transforms and must preserve representation invariants and static metadata.
    """
    if rep_type in _BACKENDS:
        raise ValueError(f"Backend already registered for {rep_type.__name__}")
    _BACKENDS[rep_type] = backend


def is_interval(x: Any) -> bool:
    """Recognize interval tensors without assuming a storage representation."""
    return type(x) in _BACKENDS or (hasattr(type(x), "tree_flatten") and isinstance(x, IntervalRep))


def validate(a: IntervalRep) -> IntervalRep:
    """Check registration and aligned-leaf metadata at a Python/trace boundary.

    No numerical checks or runtime JAX operations. Keep this out of constructors,
    which must accept placeholders during JAX pytree reconstruction.
    """
    if not is_interval(a):
        raise TypeError("Expected a registered interval representation")
    _backend_for(a)
    for leaf in jax.tree_util.tree_leaves(a):
        if not isinstance(leaf, (jax.Array, Tracer, np.ndarray)):
            raise TypeError("Interval dynamic leaves must be arrays; metadata must be static")
        if leaf.shape != a.shape:
            raise ValueError(f"Interval leaf shape {leaf.shape} does not match {a.shape}")
        if leaf.dtype != a.dtype:
            raise ValueError(f"Interval leaf dtype {leaf.dtype} does not match {a.dtype}")
    return a


def get_interval_backend(representation: type[IntervalRep]) -> IntervalBackend:
    """Resolve a registered storage backend at a Python construction boundary."""
    try:
        return _BACKENDS[representation]
    except KeyError:
        raise TypeError(f"No interval backend registered for {representation}") from None


def _backend_for(*operands: Any) -> IntervalBackend:
    reps = {
        x if isinstance(x, type) else type(x)
        for x in operands
        if (isinstance(x, type) and x in _BACKENDS) or is_interval(x)
    }
    if len(reps) > 1:
        raise TypeError("Mixed interval representations require explicit conversion")
    rep = next(iter(reps), Interval)
    try:
        return _BACKENDS[rep]
    except KeyError:
        raise TypeError(f"No interval backend registered for {rep.__name__}") from None


def _operation(backend: IntervalBackend, name: str) -> Callable[..., Any]:
    try:
        return getattr(backend, name)
    except AttributeError:
        raise NotImplementedError(f"Interval backend does not implement {name}") from None


def endpoints(a: IntervalInput) -> tuple[jax_NDArray, jax_NDArray]:
    """Explicit endpoint extraction; point inputs have equal endpoints."""
    if is_interval(a):
        return _backend_for(a).endpoints(cast(IntervalRep, a))
    point = cast(jax_NDArray, a)
    return point, point


def lower(a: IntervalInput) -> jax_NDArray:
    return endpoints(a)[0]


def upper(a: IntervalInput) -> jax_NDArray:
    return endpoints(a)[1]


def from_endpoints(
    lower: jax_NDArray, upper: jax_NDArray, like: IntervalRep | type[IntervalRep] | None = None
) -> IntervalRep:
    """Construct an interval using ``like`` storage (endpoint storage by default)."""
    return _operation(_backend_for(like), "from_endpoints")(lower, upper)


def from_point(
    x: Numeric | IntervalRep, like: IntervalRep | type[IntervalRep] | None = None
) -> IntervalRep:
    """Construct a point interval, or preserve an existing matching interval."""
    if is_interval(x):
        _backend_for(x, like)
        return cast(IntervalRep, x)
    return _operation(_backend_for(like), "from_point")(jnp.asarray(x))


def map_structure(fn: Callable[..., jax_NDArray], *intervals: IntervalRep) -> IntervalRep:
    """Apply a shape/index/selection transform, preserving representation.

    This is NOT an arithmetic map: numeric transforms (including dtype casts,
    reductions and negation) must use native operations or explicit endpoints.
    All operands must use the same representation and compatible pytree metadata.
    """
    if not intervals or not all(is_interval(x) for x in intervals):
        raise TypeError("map_structure requires interval operands")
    return _operation(_backend_for(*intervals), "map_structure")(fn, *intervals)


def concatenate(intervals: Sequence[IntervalRep], axis: int = 0) -> IntervalRep:
    return map_structure(lambda *xs: cast(jax_NDArray, jnp.concatenate(xs, axis=axis)), *intervals)


def stack(intervals: Sequence[IntervalRep], axis: int = 0) -> IntervalRep:
    return map_structure(lambda *xs: cast(jax_NDArray, jnp.stack(xs, axis=axis)), *intervals)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _dispatch(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Choose native implementation in Python, before any JAX computation."""
    signature = inspect.signature(func)
    operand_names = tuple(n for n in ("a", "b", "values", "like") if n in signature.parameters)

    @functools.wraps(func)
    def dispatched(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        bound = signature.bind(*args, **kwargs)
        operands = (bound.arguments[n] for n in operand_names if n in bound.arguments)
        backend = _backend_for(*operands)
        implementation = (
            func if backend is _BACKENDS[Interval] else _operation(backend, func.__name__)
        )
        if "like" in signature.parameters:
            bound.arguments.pop("like", None)
            return implementation(*bound.args, **bound.kwargs)
        return implementation(*args, **kwargs)

    return dispatched


@functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
def _step_endpoint(h, adjust, upper):
    """One representable step, with the derivative of the underlying arithmetic.

    No fusion barriers or subnormal emulation. The caller justifies each step
    from an elementary operation; this is not padding of a final enclosure.
    """
    if not jnp.issubdtype(h.dtype, jnp.floating):
        return h
    return jnp.where(adjust, jnp.nextafter(h, jnp.full_like(h, jnp.inf if upper else -jnp.inf)), h)


@_step_endpoint.defjvp
def _step_endpoint_jvp(upper, primals, tangents):
    h, adjust = primals
    # Differentiate the underlying arithmetic, not discrete representable steps.
    return _step_endpoint(h, adjust, upper), tangents[0]


def _add_endpoint(a, b, upper):
    h = a + b
    v = h - a
    error = (a - (h - v)) + (b - v)
    inward = error > 0 if upper else error < 0
    overflow = jnp.isneginf(h) if upper else jnp.isposinf(h)
    adjust = inward | (jnp.isfinite(a) & jnp.isfinite(b) & (overflow | jnp.isnan(error)))
    return _step_endpoint(h, adjust, upper)


def _multiply_bounds(a, b):
    h = a * b
    zero = (a == 0) | (b == 0)
    zero_infinity = zero & (jnp.isinf(a) | jnp.isinf(b))
    h = jnp.where(zero_infinity & ~jnp.isnan(a) & ~jnp.isnan(b), jnp.zeros_like(h), h)
    exact = zero | (jnp.abs(a) == 1) | (jnp.abs(b) == 1) | ~(jnp.isfinite(a) & jnp.isfinite(b))
    return Interval(_step_endpoint(h, ~exact, False), _step_endpoint(h, ~exact, True))


@_dispatch
def multiply_points(
    a: jax_NDArray, b: jax_NDArray, like: IntervalRep | type[IntervalRep] | None = None
) -> IntervalRep:
    """Outward interval for one product of stored floating-point values."""
    return _multiply_bounds(a, b)


@_dispatch
def multiply_interval_by_point(a: IntervalRep, b: jax_NDArray) -> IntervalRep:
    """Outward product of an interval and a stored floating-point value."""
    a = cast(Interval, a)
    lower_product = _multiply_bounds(a.lower, b)
    upper_product = _multiply_bounds(a.upper, b)
    return Interval(
        jnp.minimum(lower_product.lower, upper_product.lower),
        jnp.maximum(lower_product.upper, upper_product.upper),
    )


class ConservativeBilinearWarning(UserWarning):
    """Emitted when ``arbitrary_bilinear(assume_product=False)`` is called
    with two interval operands.

    Endpoint storage uses the sign-split extension in AutoBound §3.2.1.
    Midpoint/radius storage uses a center product and a Rump radius.
    Both can be wider than the collection of exact componentwise products.

    Set the env var ``JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=1``
    to silence, or use ``warnings.filterwarnings`` /
    ``pytest.mark.filterwarnings`` for finer control.
    """


_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = bool(
    int(os.environ.get("JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING", "0"))
)


def _warn_conservative_bilinear():
    if not _SUPPRESS_CONSERVATIVE_BILINEAR_WARNING:
        warnings.warn(
            "arbitrary_bilinear(assume_product=False) can widen an interval product. "
            "For a single product per output, specify assume_product=True. "
            "Set JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=1 to silence.",
            category=ConservativeBilinearWarning,
            stacklevel=3,
        )


def unary_interval_operator(unary_op: Callable[..., jax_NDArray], interval_arg: int = 0):
    def operator_decorator(
        func: Callable[..., IntervalInput],
    ) -> Callable[..., IntervalInput]:
        """
        A decorator to handle automatic promotion of numeric types to Intervals for unary operations.
        """
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: IntervalInput, **kwargs: dict[Any, Any]) -> IntervalInput:
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            a = bound_args.args[interval_arg]
            if isinstance(a, jnp.ndarray):
                return unary_op(*args, **kwargs)
            else:
                return func(*args, **kwargs)

        return wrapper

    return operator_decorator


def binary_interval_operator(
    binary_op: Callable[..., jax_NDArray], interval_args: tuple[int, int] = (0, 1)
):
    def operator_decorator(
        func: Callable[..., IntervalInput],
    ) -> Callable[..., IntervalInput]:
        """
        A decorator to handle automatic promotion of numeric types to Intervals for binary operations.
        """
        sig = inspect.signature(func)
        param_names = list(sig.parameters)

        @functools.wraps(func)
        def wrapper(*args: IntervalInput, **kwargs: dict[Any, Any]) -> IntervalInput:
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()

            name_a = param_names[interval_args[0]]
            name_b = param_names[interval_args[1]]
            a = bound_args.arguments[name_a]
            b = bound_args.arguments[name_b]
            if isinstance(a, float | int):
                a = jnp.asarray(a)
            if isinstance(b, float | int):
                b = jnp.asarray(b)

            if isinstance(a, jnp.ndarray) and isinstance(b, jnp.ndarray):
                return binary_op(a, b, **kwargs)
            else:
                like = a if is_interval(a) else b
                bound_args.arguments[name_a] = from_point(a, like=like)
                bound_args.arguments[name_b] = from_point(b, like=like)
                return func(**bound_args.arguments)  # type: ignore

        return wrapper

    return operator_decorator


@overload
def add(a: Numeric, b: Numeric) -> jax_NDArray: ...
@overload
def add(a: IntervalRep, b: IntervalRep) -> IntervalRep: ...
@overload
def add(a: Numeric, b: IntervalRep) -> IntervalRep: ...
@overload
def add(a: IntervalRep, b: Numeric) -> IntervalRep: ...
@_dispatch
@binary_interval_operator(binary_op=jnp.add)
def add(a: Numeric | IntervalRep, b: Numeric | IntervalRep) -> IntervalInput:
    """Interval addition."""
    a = cast(Interval, a)
    b = cast(Interval, b)

    if a.lower.size != 0 and b.lower.size != 0:
        return Interval(
            _add_endpoint(a.lower, b.lower, False), _add_endpoint(a.upper, b.upper, True)
        )
    elif a.lower.size == 0 and b.lower.size != 0:
        return b
    elif a.lower.size != 0 and b.lower.size == 0:
        return a
    else:
        return a  # both are empty intervals


@overload
def negative(a: jax_NDArray) -> jax_NDArray: ...
@overload
def negative(a: IntervalRep) -> IntervalRep: ...
@_dispatch
@unary_interval_operator(unary_op=jnp.negative)
def negative(a: IntervalInput) -> IntervalInput:
    """Interval negation."""
    a = cast(Interval, a)
    return Interval(jnp.negative(a.upper), jnp.negative(a.lower))


@overload
def subtract(a: jax_NDArray, b: jax_NDArray) -> jax_NDArray: ...
@overload
def subtract(a: IntervalRep, b: IntervalRep) -> IntervalRep: ...
@overload
def subtract(a: jax_NDArray, b: IntervalRep) -> IntervalRep: ...
@overload
def subtract(a: IntervalRep, b: jax_NDArray) -> IntervalRep: ...
@_dispatch
@binary_interval_operator(binary_op=jnp.subtract)
def subtract(a: IntervalInput, b: IntervalInput) -> IntervalInput:
    """Interval subtraction."""
    a = cast(Interval, a)
    b = cast(Interval, b)
    return add(a, negative(b))


@_dispatch
def sum_window(a: IntervalRep, fn: Callable, terms: int) -> IntervalRep:
    """Apply a positive unit-weight window sum to an interval."""
    return Interval(fn(a.lower), fn(a.upper))


@_dispatch
def apply_elementwise_fn(
    a: IntervalInput,
    fn: Callable[[jax_NDArray], jax_NDArray],
    monotone: str = "increasing",
) -> IntervalInput:
    """Apply a coordinatewise monotone array function to an interval.

    The endpoint backend also supports positive-linear reductions and monotone
    dtype conversions here, preserving the supplied function exactly. Other
    representations dispatch to their own implementation of this operation.

    ``fn`` MUST be monotone in the specified direction over the entire
    input range — caller's responsibility. Non-monotone ``fn`` produces
    an unsound bound (the function silently uses endpoint values, missing
    interior extrema). For non-monotone functions, register a
    primitive provider in ``jnp_bounds.primitives``.

    Args:
      a: interval or plain array input.
      fn: callable applied elementwise. Must be monotone over `a`.
      monotone: direction of monotonicity, "increasing" (default) or
        "decreasing". For decreasing, the bound's lower/upper are
        swapped to preserve `lo <= hi`.
    """
    a = cast(Interval | jax_NDArray, a)
    if not isinstance(a, Interval):
        return fn(a)
    if monotone == "increasing":
        return Interval(fn(a.lower), fn(a.upper))
    if monotone == "decreasing":
        return Interval(fn(a.upper), fn(a.lower))
    raise ValueError(
        f"monotone must be 'increasing' or 'decreasing'; got {monotone!r}. "
        f"For non-monotone functions, register a primitive provider in "
        f"jnp_bounds.primitives instead."
    )


@_dispatch
@functools.partial(jax.jit, static_argnames=("bilinear",))
def arbitrary_product_bilinear(
    a: IntervalInput,
    b: IntervalInput,
    bilinear: Callable[[jax_NDArray, jax_NDArray], jax_NDArray],
) -> IntervalInput:
    """4-corner enumeration of `bilinear(a, b)`.

    Each output entry must equal a fixed multiple of one product `x[I] * y[J]`. This includes
    outer products and contractions with total contracted extent one.
    For multi-term contractions use `arbitrary_bilinear(..., assume_product=False)`.
    Four joint corners can underestimate a sum of independently varying products.

    The caller must establish this property from the operation. Operand
    shapes alone cannot distinguish vector dot products from outer products.
    """
    a, b = cast(Interval | jax_NDArray, a), cast(Interval | jax_NDArray, b)
    if not isinstance(a, Interval) and not isinstance(b, Interval):
        return bilinear(a, b)
    elif isinstance(a, Interval) and not isinstance(b, Interval):
        lower_products = bilinear(a.lower, b)
        upper_products = bilinear(a.upper, b)
        return Interval(
            jnp.minimum(lower_products, upper_products),
            jnp.maximum(lower_products, upper_products),
        )
    elif not isinstance(a, Interval) and isinstance(b, Interval):
        lower_products = bilinear(a, b.lower)
        upper_products = bilinear(a, b.upper)
        return Interval(
            jnp.minimum(lower_products, upper_products),
            jnp.maximum(lower_products, upper_products),
        )
    elif isinstance(a, Interval) and isinstance(b, Interval):
        endpoint_products = jnp.array(
            [
                bilinear(a.lower, b.lower),
                bilinear(a.lower, b.upper),
                bilinear(a.upper, b.lower),
                bilinear(a.upper, b.upper),
            ]
        )
        return Interval(jnp.min(endpoint_products, axis=0), jnp.max(endpoint_products, axis=0))
    else:
        raise TypeError("Invalid types for arbitrary_product_bilinear.")


@_dispatch
def matrix_multiplication(
    a: IntervalInput,
    b: IntervalInput,
    *,
    point_weights: jax_NDArray | None = None,
    **params: Any,
) -> IntervalInput:
    """Contract point operands or use a native interval affine step."""
    if not isinstance(a, Interval) and not isinstance(b, Interval):
        return jax.lax.dot_general(a, b, **params)
    if isinstance(a, Interval) and isinstance(b, Interval):
        raise TypeError("matrix_multiplication requires at least one point operand")
    left = isinstance(a, Interval)
    interval, point = (a, b) if left else (b, a)
    axes = params["dimension_numbers"][0]
    contraction = ContractionSpec(interval.shape, axes[0 if left else 1])
    contraction.match(ContractionSpec(point.shape, axes[1 if left else 0]))
    operand = _prepare_endpoints(interval, contraction)
    return _prepared_endpoint_matmul(
        operand, point, prepared_on_left=left, point_weights=point_weights, **params
    )


@dataclass(frozen=True)
class ContractionSpec:
    """Static operand shape and contracted axes in dot order."""

    data_shape: tuple[int, ...]
    axes: tuple[int, ...]

    def __post_init__(self):
        shape, axes = tuple(map(index, self.data_shape)), tuple(map(index, self.axes))
        if len(set(axes)) != len(axes) or any(not 0 <= axis < len(shape) for axis in axes):
            raise TypeError("Contracting dimensions must be distinct axes of the operand")
        object.__setattr__(self, "data_shape", shape)
        object.__setattr__(self, "axes", axes)

    @property
    def extents(self) -> tuple[int, ...]:
        return tuple(self.data_shape[axis] for axis in self.axes)

    @property
    def size(self) -> int:
        return math.prod(self.extents)

    @property
    def remaining_axes(self) -> tuple[int, ...]:
        return tuple(axis for axis in range(len(self.data_shape)) if axis not in self.axes)

    @property
    def outer_shape(self) -> tuple[int, ...]:
        return tuple(self.data_shape[axis] for axis in self.remaining_axes)

    def match(self, other: "ContractionSpec") -> None:
        if self.extents != other.extents:
            raise TypeError(
                "dot_general requires contracting dimensions to have the same shape, "
                f"got {self.extents} and {other.extents}."
            )


@functools.partial(
    jax.tree_util.register_dataclass, data_fields=("components",), meta_fields=("contraction",)
)
@dataclass(frozen=True)
class EndpointMatmulOperand:
    components: jax_NDArray
    contraction: ContractionSpec


def endpoint_matmul_padding(n: int, dtype: Any) -> float:
    """Compute γ₃ₙ/(1−γ₃ₙ) using ordinary floating-point arithmetic."""
    nu = 3 * n * (float(np.finfo(dtype).eps) / 2)
    gamma = nu / (1 - nu)
    return gamma / (1 - gamma)


def _collapse_contraction(array, contraction):
    order = contraction.remaining_axes + contraction.axes
    return jnp.transpose(array, order).reshape(*contraction.outer_shape, contraction.size)


def _prepare_endpoints(interval, contraction):
    lo = _collapse_contraction(interval.lower, contraction)
    hi = _collapse_contraction(interval.upper, contraction)
    padding = endpoint_matmul_padding(contraction.size, lo.dtype)
    q = jnp.asarray(padding, lo.dtype) * jnp.maximum(jnp.abs(lo), jnp.abs(hi))
    return EndpointMatmulOperand(jnp.concatenate((lo, hi, q), axis=-1), contraction)


def _endpoint_point_weights(point):
    return jnp.maximum(point, 0), jnp.minimum(point, 0), jnp.abs(point)


def _prepared_endpoint_matmul(operand, point, *, prepared_on_left, point_weights=None, **params):
    """Contract the packed endpoint operand using the real-arithmetic padding model.

    With a=max(abs(lo), abs(hi)) and q=γ₃ₙ/(1−γ₃ₙ)*a, disjoint supports
    of W+ and W- bound the absolute dot terms by (a+q) @ abs(W).
    Multiplying this by γ₃ₙ gives q @ abs(W) in real arithmetic. The
    lower dot subtracts that padding and the upper dot adds it.

    The 3n-term constant and max-endpoint scaling can widen the result
    relative to the midpoint/radius n-term contractions. Floating-point
    details, including rounding of the padding itself, are deferred.
    """
    contract, batch = params["dimension_numbers"]
    i = 0 if prepared_on_left else 1
    j = 1 - i
    if operand.contraction.axes != tuple(contract[i]):
        raise ValueError("Prepared operand contraction axes must match the consumer")
    point_contraction = ContractionSpec(point.shape, contract[j])
    operand.contraction.match(point_contraction)
    if point_weights is None:
        point_weights = _endpoint_point_weights(point)
    plus, minus, magnitude = (_collapse_contraction(w, point_contraction) for w in point_weights)
    batch_axes = tuple(
        tuple(axis - builtins.sum(c < axis for c in contract[k]) for axis in batch[k])
        for k in (0, 1)
    )
    axes = [0, 0]
    axes[i] = operand.components.ndim - 1
    axes[j] = plus.ndim - 1
    params = dict(params, dimension_numbers=((tuple(axes[:1]), tuple(axes[1:])), batch_axes))

    def dot(first, second, padding):
        weights = jnp.concatenate((first, second, padding), axis=-1)
        args = (operand.components, weights) if prepared_on_left else (weights, operand.components)
        return jax.lax.dot_general(*args, **params)

    return Interval(dot(plus, minus, -magnitude), dot(minus, plus, magnitude))


def _direct_bilinear(bilinear, a, b):
    """Recognize a bare multiply or dot, including its standard JIT wrappers."""
    jaxpr = jax.make_jaxpr(bilinear)(a, b).jaxpr
    while len(jaxpr.eqns) == 1:
        eqn = jaxpr.eqns[0]
        if eqn.invars != jaxpr.invars or eqn.outvars != jaxpr.outvars:
            break
        if eqn.primitive in (jax.lax.mul_p, jax.lax.dot_general_p):
            return eqn
        if eqn.primitive.name != "jit":
            break
        jaxpr = eqn.params["jaxpr"].jaxpr
    return None


def _sign_split_bilinear(a, b, bilinear):
    """Theorem 3 of autobounds.pdf, §3.2.1, for nonnegative bilinear weights."""
    al, au = endpoints(a)
    bl, bu = endpoints(b)
    a_pos_lo, a_pos_hi = jnp.maximum(al, 0), jnp.maximum(au, 0)
    a_neg_lo, a_neg_hi = jnp.minimum(al, 0), jnp.minimum(au, 0)
    b_pos_lo, b_pos_hi = jnp.maximum(bl, 0), jnp.maximum(bu, 0)
    b_neg_lo, b_neg_hi = jnp.minimum(bl, 0), jnp.minimum(bu, 0)
    lower_terms = (
        bilinear(a_pos_lo, b_pos_lo), bilinear(a_pos_hi, b_neg_lo),
        bilinear(a_neg_lo, b_pos_hi), bilinear(a_neg_hi, b_neg_hi),
    )
    upper_terms = (
        bilinear(a_pos_hi, b_pos_hi), bilinear(a_neg_hi, b_pos_lo),
        bilinear(a_pos_lo, b_neg_hi), bilinear(a_neg_lo, b_neg_lo),
    )
    return Interval(jnp.stack(lower_terms).sum(axis=0), jnp.stack(upper_terms).sum(axis=0))


def _bilinear_basis(x):
    return jnp.eye(x.size, dtype=x.dtype).reshape(x.size, *x.shape)


def _signed_bilinear(a, b, bilinear):
    """Separate the terms of an opaque bilinear with potentially signed weights.

    Applying the map to coordinate basis pairs gives the coefficient of each
    scalar product. Four corners per product enclose it regardless of the sign
    of that coefficient. Summing those bounds allows independent variation of
    the products. With a point operand, only the varying coordinates need a
    basis. The rounding accuracy of the opaque map itself is caller-dependent.
    """
    al, au = endpoints(a)
    bl, bu = endpoints(b)
    if not isinstance(a, Interval):
        terms = jax.vmap(lambda y: bilinear(a, y))(_bilinear_basis(bl))
        shape = (bl.size,) + (1,) * (terms.ndim - 1)
        varying = Interval(bl.reshape(shape), bu.reshape(shape))
        bounds = arbitrary_product_bilinear(varying, terms, jnp.multiply)
        return Interval(bounds.lower.sum(axis=0), bounds.upper.sum(axis=0))
    if not isinstance(b, Interval):
        return _signed_bilinear(b, a, lambda x, y: bilinear(y, x))

    terms = jax.vmap(jax.vmap(bilinear, in_axes=(None, 0)), in_axes=(0, None))(
        _bilinear_basis(al), _bilinear_basis(bl)
    )
    trailing = (1,) * (terms.ndim - 2)
    lhs = Interval(al.reshape(-1, 1, *trailing), au.reshape(-1, 1, *trailing))
    rhs = Interval(bl.reshape(1, -1, *trailing), bu.reshape(1, -1, *trailing))
    products = arbitrary_product_bilinear(lhs, rhs, jnp.multiply)
    bounds = arbitrary_product_bilinear(products, terms, jnp.multiply)
    return Interval(bounds.lower.sum(axis=(0, 1)), bounds.upper.sum(axis=(0, 1)))


def _endpoint_bilinear(a, b, bilinear, *, nonnegative):
    if isinstance(a, Interval) and isinstance(b, Interval):
        _warn_conservative_bilinear()
    if nonnegative:
        return _sign_split_bilinear(a, b, bilinear)
    return _signed_bilinear(a, b, bilinear)


@_dispatch
@functools.partial(jax.jit, static_argnames=("bilinear", "assume_product"))
def arbitrary_bilinear(
    a: IntervalInput,
    b: IntervalInput,
    bilinear: Callable[[jax_NDArray, jax_NDArray], jax_NDArray],
    assume_product: bool,
) -> IntervalInput:
    """Enclose a bilinear map over point or interval operands.

    Single-product outputs use four endpoint corners. For multi-term maps,
    known nonnegative weights permit the sign-split extension. Opaque maps
    use four corners for each individual term before summing the bounds.
    With two interval operands, multi-term bounds can be conservative and
    emit `ConservativeBilinearWarning` once per trace.
    """
    if assume_product:
        return arbitrary_product_bilinear(a, b, bilinear)
    if not isinstance(a, Interval) and not isinstance(b, Interval):
        return bilinear(a, b)
    direct = _direct_bilinear(bilinear, lower(a), lower(b))
    return _endpoint_bilinear(a, b, bilinear, nonnegative=direct is not None)


@overload
def multiply(a: jax_NDArray, b: Numeric) -> jax_NDArray: ...
@overload
def multiply(a: IntervalRep, b: Numeric) -> IntervalRep: ...
@overload
def multiply(a: jax_NDArray, b: IntervalRep) -> IntervalRep: ...
@overload
def multiply(a: IntervalRep, b: IntervalRep) -> IntervalRep: ...
@_dispatch
@binary_interval_operator(binary_op=jnp.multiply)
def multiply(a: IntervalInput, b: Number | IntervalInput) -> IntervalInput:
    """Endpoint-corrected multiplication; see the module docstring for FP limits."""
    a, b = cast(Interval, a), cast(Interval, b)
    corners = [_multiply_bounds(x, y) for x in (a.lower, a.upper) for y in (b.lower, b.upper)]
    return Interval(
        jnp.min(jnp.stack([p.lower for p in corners]), axis=0),
        jnp.max(jnp.stack([p.upper for p in corners]), axis=0),
    )


@overload
def sum(a: jax_NDArray, axis: Axis = None, keepdims: bool = False) -> jax_NDArray: ...
@overload
def sum(a: IntervalRep, axis: Axis = None, keepdims: bool = False) -> IntervalRep: ...
@_dispatch
@unary_interval_operator(unary_op=jnp.sum)
def sum(a: IntervalInput, axis: Axis = None, keepdims: bool = False) -> IntervalInput:
    """Interval sum."""
    return _sum_interval(cast(IntervalRep, a), axis, keepdims)


def _sum_interval(a, axis=None, keepdims=False):
    """Balanced native addition, shared by all interval storage backends."""
    axes = (
        tuple(range(a.ndim))
        if axis is None
        else ((axis,) if isinstance(axis, int) else tuple(axis))
    )
    if not a.ndim and axes in ((0,), (-1,)):
        axes = ()
    if any(not -a.ndim <= i < a.ndim for i in axes):
        raise ValueError("reduction axis out of range")
    axes = tuple(i % a.ndim for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("duplicate reduction axes")
    remaining = tuple(i for i in range(a.ndim) if i not in axes)
    shape = tuple(a.shape[i] for i in remaining)
    n = math.prod(a.shape[i] for i in axes)
    values = map_structure(lambda x: jnp.transpose(x, axes + remaining).reshape((n, *shape)), a)
    while n > 1:
        paired = add(values[: n - n % 2 : 2], values[1 : n - n % 2 : 2])
        values = concatenate((paired, values[-1:])) if n % 2 else paired
        n = values.shape[0]
    result = values[0] if n else from_point(jnp.zeros(shape, a.dtype), like=a)
    if keepdims:
        result = map_structure(
            lambda x: x.reshape(tuple(1 if i in axes else a.shape[i] for i in range(a.ndim))),
            result,
        )
    return result


@_dispatch
@unary_interval_operator(unary_op=jnp.ones_like)
def ones_like(a: IntervalInput) -> jax_NDArray:
    a = cast(Interval, a)
    return jnp.ones_like(a.lower)


@_dispatch
def zeros(
    shape: Sequence[int], dtype=None, like: IntervalRep | type[IntervalRep] | None = None
) -> IntervalRep:
    """Returns an Interval of zeros with the given shape and dtype."""
    if dtype is None:
        return Interval(jnp.zeros(shape), jnp.zeros(shape))
    return Interval(jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))


@_dispatch
@unary_interval_operator(unary_op=jnp.zeros_like)
def zeros_like(a: IntervalInput) -> jax_NDArray:
    a = cast(Interval, a)
    return jnp.zeros_like(a.lower)


@_dispatch
def zeros_like_interval(a: IntervalInput) -> IntervalRep:
    """Returns an Interval of zeros with the same shape as a."""
    return Interval(jnp.zeros(a.shape), jnp.zeros(a.shape))


def _odd_reflection_pad(a, pad_width, mode):
    """Apply odd reflection to endpoints using 2*edge minus the reflected interval."""
    widths = np.broadcast_to(np.asarray(pad_width), (a.ndim, 2))
    if not np.issubdtype(widths.dtype, np.integer) or np.any(widths < 0):
        raise ValueError("pad_width must contain nonnegative integers")

    for axis, pair in enumerate(widths):
        size = a.shape[axis]
        if not any(pair):
            continue
        if size == 0:
            raise ValueError(f"Cannot apply {mode!r} padding to empty axis")
        if size == 1:
            edge_width = tuple(tuple(pair) if i == axis else (0, 0) for i in range(a.ndim))
            a = map_structure(lambda x: jnp.pad(x, edge_width, "edge"), a)
            continue

        def flip(x):
            return map_structure(lambda endpoint: jnp.flip(endpoint, axis), x)

        offset = int(mode == "reflect")
        axis_prefix = (slice(None),) * axis
        edge_index = axis_prefix + (slice(1),)
        for after, remaining in enumerate(pair):
            if not remaining:
                continue
            if after:
                a = flip(a)
            while remaining:
                count = min(remaining, size - offset)
                edge = a[edge_index]
                mirror_index = axis_prefix + (slice(offset, offset + count),)
                reflected = subtract(add(edge, edge), flip(a[mirror_index]))
                a = concatenate((reflected, a), axis=axis)
                remaining -= count
            if after:
                a = flip(a)
    return a


@_dispatch
@unary_interval_operator(unary_op=jnp.pad)
def pad(
    a: IntervalInput, pad_width: Sequence[int], mode: str = "constant", **kwargs: Any
) -> IntervalInput:
    """Interval pad. A callable mode must preserve endpoint order."""
    a = cast(Interval, a)
    if mode in ("reflect", "symmetric") and kwargs == {"reflect_type": "odd"}:
        return _odd_reflection_pad(a, pad_width, mode)
    lower_padded = jnp.pad(a.lower, pad_width, mode, **kwargs)
    upper_padded = jnp.pad(a.upper, pad_width, mode, **kwargs)
    return Interval(lower_padded, upper_padded)


@_dispatch
@binary_interval_operator(binary_op=jnp.append)
def append(a: IntervalInput, b: IntervalInput, axis: int = 0) -> IntervalInput:
    """Interval append."""
    a = cast(Interval, a)
    b = cast(Interval, b)
    lower_appended = jnp.append(a.lower, b.lower, axis)
    upper_appended = jnp.append(a.upper, b.upper, axis)
    return Interval(lower_appended, upper_appended)


@_dispatch
@binary_interval_operator(binary_op=NotImplementedError())  # type: ignore
def intersect(a: IntervalInput, b: IntervalInput) -> IntervalInput:
    """Elementwise interval intersection. JIT-safe.

    When inputs are disjoint at any element (`max(a_lo, b_lo) >
    min(a_hi, b_hi)`), the naive intersection produces `lower > upper`
    — unsound for downstream consumers that don't check. This version
    saturates such elements to `NaN` instead.

    NaN is the right sentinel here:
      - `jax.config.update('jax_debug_nans', True)` raises at the
        producing op pointing at the call site — traceable.
      - Downstream arithmetic propagates NaN visibly, surfacing the
        contradiction at validation rather than silently weakening
        bounds.
      - `jax.debug.print` / `jax.debug.breakpoint` can trace the chain.

    Universe-saturation (`±inf`) was considered but propagates silently
    — `min(inf, x) = x` quietly hides the contradiction signal.
    """
    a = cast(Interval, a)
    b = cast(Interval, b)
    new_lo = jnp.maximum(a.lower, b.lower)
    new_hi = jnp.minimum(a.upper, b.upper)
    empty = new_lo > new_hi
    new_lo = jnp.where(empty, jnp.nan, new_lo)
    new_hi = jnp.where(empty, jnp.nan, new_hi)
    return Interval(new_lo, new_hi)


@_dispatch
@unary_interval_operator(unary_op=jnp.prod)
@functools.partial(jax.jit, static_argnames=("axis", "unroll"))
def prod(a: IntervalInput, axis: int = 0, unroll: bool = True) -> IntervalInput:
    """Interval product along an axis."""
    a = cast(Interval, a)
    interval_to_scan = Interval(jnp.moveaxis(a.lower, axis, 0), jnp.moveaxis(a.upper, axis, 0))
    init = cast(Interval, from_point(jnp.ones(interval_to_scan.shape[1:], dtype=a.lower.dtype)))

    def scan_fn(carry: Interval, x: Interval) -> tuple[Interval, None]:
        new_carry = cast(Interval, multiply(carry, x))
        return new_carry, None

    prod_interval, _ = jax.lax.scan(scan_fn, init, interval_to_scan, unroll=unroll)
    return prod_interval


@_dispatch
@unary_interval_operator(unary_op=jnp.reciprocal)
def reciprocal(a: IntervalInput) -> IntervalInput:
    """Outward elementary reciprocal on sign-consistent floating intervals.

    Each rounded endpoint division receives one representable outward step;
    +/-one and infinite endpoints are exact. This assumes native RN division
    on normal inputs/results, with the same FTZ limitations as multiplication.
    Zero-touching intervals return [-inf, inf]; NaN or unordered endpoints
    return NaN. This does not change the general negative-power operation.
    """
    a = cast(Interval, a)
    crossing = (a.lower <= 0) & (a.upper >= 0)
    low_arg = jnp.where(crossing, jnp.ones_like(a.upper), a.upper)
    high_arg = jnp.where(crossing, jnp.ones_like(a.lower), a.lower)
    lo = _step_endpoint(1 / low_arg, (jnp.abs(low_arg) != 1) & jnp.isfinite(low_arg), False)
    hi = _step_endpoint(1 / high_arg, (jnp.abs(high_arg) != 1) & jnp.isfinite(high_arg), True)
    lo = jnp.where(a.lower > 0, jnp.maximum(lo, 0), lo)
    hi = jnp.where(a.upper < 0, jnp.minimum(hi, 0), hi)
    lo, hi = jnp.where(crossing, -jnp.inf, lo), jnp.where(crossing, jnp.inf, hi)
    invalid = jnp.isnan(a.lower) | jnp.isnan(a.upper) | (a.lower > a.upper)
    return Interval(jnp.where(invalid, jnp.nan, lo), jnp.where(invalid, jnp.nan, hi))


def is_normal_or_zero(x: jax_NDArray) -> jax_NDArray:
    """Finite normal floating values and exact zero; subnormals are unsupported."""
    return jnp.isfinite(x) & ((x == 0) | (jnp.abs(x) >= jnp.finfo(x.dtype).tiny))


def _finite_normal_result(result: IntervalRep, valid: jax_NDArray) -> IntervalRep:
    lo, hi = endpoints(result)
    return from_endpoints(jnp.where(valid, lo, jnp.nan), jnp.where(valid, hi, jnp.nan), like=result)


def multiply_finite_normal(a: IntervalRep, b: IntervalRep) -> IntervalRep:
    """Multiply, rejecting nonfinite/FTZ endpoint arithmetic with NaN.

    Unlike general multiply, callers of this restricted operation require
    every nonzero endpoint product to remain finite and normal. Check raw
    products before exact-zero identities can conceal overflow/underflow.
    """
    valid = True
    for x in endpoints(a):
        for y in endpoints(b):
            product = x * y
            valid = (
                valid
                & is_normal_or_zero(x)
                & is_normal_or_zero(y)
                & jnp.isfinite(product)
                & (((x == 0) | (y == 0)) | (jnp.abs(product) >= jnp.finfo(x.dtype).tiny))
            )
    return _finite_normal_result(multiply(a, b), valid)


def add_finite_normal(a: IntervalRep, b: IntervalRep) -> IntervalRep:
    """Add with NaN for subnormal/nonfinite results or a collapsed cancellation."""
    result = add(a, b)
    lo, hi = endpoints(result)
    exact_zero = (lower(a) == upper(a)) & (lower(b) == upper(b)) & (lower(a) == -lower(b))
    valid = is_normal_or_zero(lo) & is_normal_or_zero(hi) & (((lo != 0) | (hi != 0)) | exact_zero)
    return _finite_normal_result(result, valid)


def reciprocal_finite_normal(a: IntervalRep) -> IntervalRep:
    """Reciprocate a finite sign-consistent interval; require normal nonzero results."""
    result = reciprocal(a)
    lo, hi = endpoints(result)
    valid = (
        is_normal_or_zero(lower(a))
        & is_normal_or_zero(upper(a))
        & ((lower(a) > 0) | (upper(a) < 0))
        & jnp.isfinite(lo)
        & jnp.isfinite(hi)
        & (jnp.abs(lo) >= jnp.finfo(lo.dtype).tiny)
        & (jnp.abs(hi) >= jnp.finfo(hi.dtype).tiny)
    )
    return _finite_normal_result(result, valid)


def square_finite_normal(a: IntervalRep) -> IntervalRep:
    """Square with corrected integer power after checking finite normal products."""
    checked = multiply_finite_normal(a, a)
    valid = jnp.isfinite(lower(checked)) & jnp.isfinite(upper(checked))
    return _finite_normal_result(power(a, 2), valid)


@_dispatch
@unary_interval_operator(unary_op=jnp.power)
def power(a: IntervalInput, exponent: int | jax_NDArray) -> IntervalInput:
    """Interval exponentiation.

    Python nonnegative integer exponents use corrected products, specialized
    at tracing time. Array/traced and negative exponents retain the endpoint
    pow path below; its floating-point rounding is not corrected here.

    Soundness on zero-crossing intervals:
      - Non-negative exponent: standard endpoint enumeration; even
        exponent + zero-crossing pins the lower bound to 0 (correct
        per `min |x|^p = 0` at x=0).
      - **Negative integer exponent + interval touching/crossing zero**:
        true range of `1/x^|p|` is unbounded as `x → 0`. Saturate to
        `[-inf, +inf]` for those elements rather than computing finite
        endpoint values that misrepresent the singularity. This is the
        mathematically correct bound, not a debugging signal — `±inf`
        is the right answer for `1/[-1, 1]`.
    """
    a = cast(Interval, a)
    if isinstance(exponent, Integral) and exponent >= 0:
        # Static integer powers use corrected elementary products. Work with
        # nonnegative magnitudes so squaring is monotone, not independent A*A.
        # The dynamic/negative-exponent path below retains its existing API.
        if exponent == 0:
            return Interval(jnp.ones_like(a.lower), jnp.ones_like(a.upper))
        if exponent == 1:
            return a
        if exponent % 2 == 0:
            lo = jnp.minimum(jnp.abs(a.lower), jnp.abs(a.upper))
            lo = jnp.where((a.lower <= 0) & (a.upper >= 0), 0, lo)
            base = Interval(lo, jnp.maximum(jnp.abs(a.lower), jnp.abs(a.upper)))
        else:
            magnitudes = jnp.stack([jnp.abs(a.lower), jnp.abs(a.upper)])
            base = Interval(magnitudes, magnitudes)
        result = base
        # Left-to-right binary powering: O(log n) statically unrolled products.
        for bit in bin(exponent)[3:]:
            result = Interval(
                jnp.maximum(_multiply_bounds(result.lower, result.lower).lower, 0),
                _multiply_bounds(result.upper, result.upper).upper,
            )
            if bit == "1":
                result = Interval(
                    jnp.maximum(_multiply_bounds(result.lower, base.lower).lower, 0),
                    _multiply_bounds(result.upper, base.upper).upper,
                )
        if exponent % 2:
            return Interval(
                jnp.where(a.lower < 0, -result.upper[0], result.lower[0]),
                jnp.where(a.upper < 0, -result.lower[1], result.upper[1]),
            )
        return result

    def case0(a: Interval, exp: jax_NDArray):
        return Interval(jnp.ones_like(a.lower), jnp.ones_like(a.upper))

    def case_non_zero(a: Interval, exp: jax_NDArray):
        contains_zero_strict = jnp.logical_and(a.lower < 0.0, a.upper > 0.0)
        contains_zero_loose = jnp.logical_and(a.lower <= 0.0, a.upper >= 0.0)
        pow_lower = jnp.pow(a.lower, exp)
        pow_upper = jnp.pow(a.upper, exp)
        min_vals = jnp.where(
            contains_zero_strict & (exp % 2 == 0), 0, jnp.minimum(pow_lower, pow_upper)
        )
        max_vals = jnp.maximum(pow_lower, pow_upper)
        # Negative exponent over zero-touching interval is genuinely
        # unbounded — saturate to ±inf at those elements.
        is_neg_exp_singular = jnp.logical_and(exp < 0, contains_zero_loose)
        min_vals = jnp.where(is_neg_exp_singular, -jnp.inf, min_vals)
        max_vals = jnp.where(is_neg_exp_singular, jnp.inf, max_vals)
        return Interval(min_vals, max_vals)

    index = jnp.where(exponent == 0, jnp.zeros_like(exponent), jnp.ones_like(exponent))
    fn_map = [case0, case_non_zero]
    return jax.lax.switch(index, fn_map, *(a, exponent))


@_dispatch
@unary_interval_operator(unary_op=jax.ops.segment_sum)
def segment_sum(
    a: IntervalInput,
    segment_ids: jax_IndexArray,
    num_segments: int,
    indices_are_sorted: bool = False,
    unique_indices: bool = False,
) -> IntervalInput:
    """Interval segment sum."""
    a = cast(Interval, a)
    lower_sum = jax.ops.segment_sum(
        a.lower, segment_ids, num_segments, indices_are_sorted, unique_indices
    )
    upper_sum = jax.ops.segment_sum(
        a.upper, segment_ids, num_segments, indices_are_sorted, unique_indices
    )
    return Interval(lower_sum, upper_sum)


@overload
def at_set(a: jax_NDArray, indices: IndexInput, values: Numeric) -> jax_NDArray: ...
@overload
def at_set(a: jax_NDArray, indices: IndexInput, values: IntervalRep) -> IntervalRep: ...
@overload
def at_set(a: IntervalRep, indices: IndexInput, values: IntervalRep) -> IntervalRep: ...
@overload
def at_set(a: IntervalRep, indices: IndexInput, values: Numeric) -> IntervalRep: ...


@_dispatch
def at_set(a: IntervalInput, indices: IndexInput, values: IntervalRep | Numeric) -> IntervalInput:
    if isinstance(a, jnp.ndarray) and not isinstance(values, Interval):
        return cast(jax_NDArray, a).at[indices].set(values)
    elif isinstance(a, jnp.ndarray) and isinstance(values, Interval):
        lower_set = cast(jax_NDArray, a).at[indices].set(values.lower)
        upper_set = cast(jax_NDArray, a).at[indices].set(values.upper)
        return Interval(lower_set, upper_set)
    elif isinstance(a, Interval) and isinstance(values, Interval):
        lower_set = a.lower.at[indices].set(values.lower)
        upper_set = a.upper.at[indices].set(values.upper)
        return Interval(lower_set, upper_set)
    elif isinstance(a, Interval) and not isinstance(values, Interval):
        lower_set = a.lower.at[indices].set(values)
        upper_set = a.upper.at[indices].set(values)
        return Interval(lower_set, upper_set)
    else:
        raise TypeError("Invalid types for at_set operation.")


@overload
def at_add(a: jax_NDArray, indices: IndexInput, values: Numeric) -> jax_NDArray: ...
@overload
def at_add(a: jax_NDArray, indices: IndexInput, values: IntervalRep) -> IntervalRep: ...
@overload
def at_add(a: IntervalRep, indices: IndexInput, values: IntervalRep) -> IntervalRep: ...
@overload
def at_add(a: IntervalRep, indices: IndexInput, values: Numeric) -> IntervalRep: ...


@_dispatch
def at_add(a: IntervalInput, indices: IndexInput, values: Numeric | IntervalInput) -> IntervalInput:
    if isinstance(a, jnp.ndarray) and not isinstance(values, Interval):
        return cast(jax_NDArray, a).at[indices].add(values)
    if not isinstance(a, (jnp.ndarray, Interval)):
        raise TypeError("Invalid types for at_add operation.")
    a = cast(Interval, from_point(a))
    if isinstance(indices, jnp.ndarray) and indices.ndim:
        # Preserve repeated-index semantics; the composition caller uses scalars.
        values = cast(Interval, from_point(values))
        shape = a.lower[indices].shape
        lo = jnp.broadcast_to(values.lower, shape).reshape((-1, *a.shape[1:]))
        hi = jnp.broadcast_to(values.upper, shape).reshape((-1, *a.shape[1:]))

        def update(carry, item):
            index, lower, upper = item
            return at_add(carry, index, Interval(lower, upper)), None

        return jax.lax.scan(update, a, (indices.ravel(), lo, hi))[0]
    updated = add(a[indices], values)
    return at_set(a, indices, updated)


class _EndpointBackend:
    """Interval arithmetic with explicit lower and upper storage."""

    prepare_point = staticmethod(_endpoint_point_weights)
    prepared_operand_type = EndpointMatmulOperand
    prepared_matmul = staticmethod(_prepared_endpoint_matmul)

    @staticmethod
    def warp_codec():
        from .warp_kernels.common.io.intervals import ENDPOINT_CODEC

        return ENDPOINT_CODEC

    from_endpoints = staticmethod(Interval)

    @staticmethod
    def from_point(x: Numeric) -> Interval:
        point = cast(jax_NDArray, x)
        return Interval(point, point)

    @staticmethod
    def endpoints(a: IntervalRep) -> tuple[jax_NDArray, jax_NDArray]:
        a = cast(Interval, a)
        return a.lower, a.upper

    @staticmethod
    def map_structure(fn: Callable[..., jax_NDArray], *intervals: IntervalRep) -> IntervalRep:
        return jax.tree_util.tree_map(fn, *intervals)


register_interval_backend(Interval, _EndpointBackend())


def convert(a: IntervalRep, representation: type[IntervalRep]) -> IntervalRep:
    """Explicit storage conversion; matching storage is an identity."""
    if type(a) is representation:
        return a
    return from_endpoints(*endpoints(a), like=representation)


def _upper_scalar(value: Fraction, dtype: Any) -> np.floating[Any]:
    dtype = np.dtype(dtype)
    rounded = dtype.type(float(value))
    if Fraction(float(rounded)) < value:
        rounded = np.nextafter(rounded, dtype.type(np.inf))
    return rounded


@functools.cache
def rational_constant_bounds(numerator: int, denominator: int, dtype: Any) -> tuple[float, float]:
    """Setup-only adjacent floating bounds on an exact rational constant.

    Return host scalars so a cached result never captures JAX tracers. Callers
    use interval multiplication to account for the subsequent rounded scaling.
    """
    value = Fraction(numerator, denominator)
    return float(-_upper_scalar(-value, dtype)), float(_upper_scalar(value, dtype))


def _midrad_point(x):
    if isinstance(x, MidpointRadius):
        return x
    x = jnp.asarray(x)
    return MidpointRadius(x, jnp.zeros_like(x))


def _midrad_from_endpoints(lo, hi):
    # Any finite m is valid when the two distances are rounded upward.
    # Equal endpoints bypass halving (important for tiny point intervals).
    equal = lo == hi
    finite = jnp.isfinite(lo) & jnp.isfinite(hi)
    m = jnp.where(equal, lo, jnp.where(finite, lo * 0.5 + hi * 0.5, 0))
    r = jnp.maximum(_add_endpoint(m, -lo, True), _add_endpoint(hi, -m, True))
    r = jnp.where(equal, 0, jnp.where(finite, r, jnp.inf))
    valid = (lo <= hi) & ~jnp.isnan(lo) & ~jnp.isnan(hi)
    return MidpointRadius(jnp.where(valid, m, jnp.nan), jnp.where(valid, r, jnp.nan))


def _midrad_endpoints(a):
    return _add_endpoint(a.midpoint, -a.radius, False), _add_endpoint(a.midpoint, a.radius, True)


def _midrad_add(a, b):
    """Corrected addition for finite inputs and intermediates; no overflow recovery."""
    a, b = _midrad_point(a), _midrad_point(b)
    if not a.midpoint.size:
        return b
    if not b.midpoint.size:
        return a
    m = a.midpoint + b.midpoint
    v = m - a.midpoint
    error = (a.midpoint - (m - v)) + (b.midpoint - v)
    r = _add_endpoint(_add_endpoint(a.radius, b.radius, True), jnp.abs(error), True)
    return MidpointRadius(m, r)


def _midrad_multiply(a, b):
    """Recenter the product hull without converting interval storage.

    In reals, R=p+q+t and k=min(p,q,t) give m=ma*mb+sign(ma*mb)*k,
    r=R-k, where p=|ma|*rb, q=|mb|*ra, t=ra*rb. Any 0<=k0<=k
    still encloses the hull with radius R-k0. Use downward k0 and upward
    R-k0, then cover rounding of the shifted midpoint independently.
    Requires finite inputs and intermediates (including rounding corrections).
    No infinity/overflow recovery. The helpers' flush-to-zero limitations remain.
    """
    a, b = _midrad_point(a), _midrad_point(b)
    p = _multiply_bounds(jnp.abs(a.midpoint), b.radius)
    q = _multiply_bounds(jnp.abs(b.midpoint), a.radius)
    t = _multiply_bounds(a.radius, b.radius)
    k = jnp.maximum(0, jnp.minimum(jnp.minimum(p.lower, q.lower), t.lower))
    shift = jnp.where(jnp.signbit(a.midpoint) == jnp.signbit(b.midpoint), k, -k)
    h = a.midpoint * b.midpoint
    zero = (a.midpoint == 0) | (b.midpoint == 0)
    # For a normal RN product, half the upward spacing bounds its error.
    # Keep that error as a radius: endpoint storage would round it to a full
    # step. If halving loses the bound, retain the full spacing instead;
    # this does not emulate subnormals on flush-to-zero backends.
    # The custom-JVP step also avoids differentiating nextafter.
    magnitude = jnp.abs(h)
    spacing = _step_endpoint(magnitude, True, True) - magnitude
    half_spacing = spacing * 0.5
    product_error = jnp.where(half_spacing == 0, spacing, half_spacing)
    exact = zero | (jnp.abs(a.midpoint) == 1) | (jnp.abs(b.midpoint) == 1)
    product_error = jnp.where(exact, 0, product_error)
    m = h + shift
    v = m - h
    addition_error = (h - (m - v)) + (shift - v)
    error = _add_endpoint(product_error, jnp.abs(addition_error), True)
    # R-k: subtract k from its selected term before summing, so rounding
    # the full R cannot erase the subtraction's benefit.
    p_min = (p.lower <= q.lower) & (p.lower <= t.lower)
    q_min = q.lower <= t.lower
    first = jnp.where(p_min, q.upper, p.upper)
    second = jnp.where(p_min | q_min, t.upper, q.upper)
    removed = jnp.where(p_min, p.upper, jnp.where(q_min, q.upper, t.upper))
    tail = _add_endpoint(removed, -k, True)
    r = _add_endpoint(_add_endpoint(first, second, True), tail, True)
    r = _add_endpoint(r, error, True)
    return MidpointRadius(m, r)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("midpoint", "radius_operand"),
    meta_fields=("contraction_size",),
)
@dataclass(frozen=True)
class MidpointRadiusMatmulOperand:
    """M and Q=alpha*abs(M)+beta*R for one contraction; NOT an interval."""

    midpoint: jax_NDArray
    radius_operand: jax_NDArray
    contraction_size: int


def midpoint_radius_matmul_factors(n: int, dtype: Any) -> tuple[float, float]:
    """Python scalars for full-precision RN GEMMs; shared with fused producers."""
    u = Fraction(float(np.finfo(dtype).eps)) / 2
    if n < 0 or 2 * n * u >= 1:
        raise ValueError("Contraction length outside the rounding-error bound")
    g, h = n * u / (1 - n * u), 1 - u
    return (
        float(_upper_scalar(g / ((1 - g) * h**2), dtype)),
        float(_upper_scalar(1 / ((1 - g) * h**2), dtype)),
    )


def _point_magnitude(point, magnitude):
    """Consume trusted abs(point) prepared with the same parameter snapshot."""
    if magnitude is None:
        return jnp.abs(point)
    if magnitude.shape != point.shape or magnitude.dtype != point.dtype:
        raise ValueError("Prepared absolute operand must match point shape and dtype")
    return magnitude


def _prepared_midrad_matmul(
    a: MidpointRadiusMatmulOperand,
    b: jax_NDArray,
    *,
    prepared_on_left: bool = True,
    point_weights: jax_NDArray | None = None,
    **params: Any,
) -> MidpointRadius:
    """Consume a prepared operand with native dot_general, returning a completed interval.

    For g=gamma_n, h=1-u, alpha>=g/((1-g)*h²), beta>=1/((1-g)*h²):
      Q=fl(alpha*abs(M)+beta*R) >= h²*(alpha*abs(M)+beta*R)
      rho=fl(Q*abs(W)) >= (1-g)*Q*abs(W) >= (g*abs(M)+R)*abs(W).
    This covers abs(fl(MW)-MW)+R*abs(W), without a third GEMM.
    Assumes full-precision RN, finite arithmetic without underflow/overflow.
    FMA may remove roundings. It does not certify a rounded network evaluation.
    """
    axes = params["dimension_numbers"][0][0 if prepared_on_left else 1]
    if math.prod(a.midpoint.shape[d] for d in axes) != a.contraction_size:
        raise ValueError("Prepared operand contraction length does not match consumer")

    def dot(x: jax_NDArray, y: jax_NDArray) -> jax_NDArray:
        return (
            jax.lax.dot_general(x, y, **params)
            if prepared_on_left
            else jax.lax.dot_general(y, x, **params)
        )

    return MidpointRadius(dot(a.midpoint, b), dot(a.radius_operand, _point_magnitude(b, point_weights)))


def _midrad_matmul(a, b, *, point_weights=None, **params):
    if isinstance(a, MidpointRadius) and isinstance(b, MidpointRadius):
        raise TypeError("matrix_multiplication requires at least one point operand")
    left = isinstance(a, MidpointRadius)
    if not left:
        a, b = b, a
    axes = params["dimension_numbers"][0][0 if left else 1]
    n = math.prod(a.shape[d] for d in axes)
    prepared = _prepare_midrad(a, n)
    return _prepared_midrad_matmul(prepared, b, prepared_on_left=left, point_weights=point_weights, **params)


def _prepare_midrad(a: MidpointRadius, n: int) -> MidpointRadiusMatmulOperand:
    alpha, beta = midpoint_radius_matmul_factors(n, a.dtype)
    return MidpointRadiusMatmulOperand(a.midpoint, alpha * jnp.abs(a.midpoint) + beta * a.radius, n)


def _midrad_endpoint_operation(operation, *args, **kwargs):
    """Explicit endpoint algorithms for nonlinear/opaque operations.

    These are not used by native add/multiply/sum or affine contractions.
    Their existing numerical limitations remain; conversion does not certify
    powers, transcendentals, or arbitrary user-supplied bilinear operations.
    """
    endpoint_args = tuple(Interval(*endpoints(x)) if is_interval(x) else x for x in args)
    endpoint_kwargs = {
        k: Interval(*endpoints(v)) if is_interval(v) else v for k, v in kwargs.items()
    }
    result = operation(*endpoint_args, **endpoint_kwargs)
    return _midrad_from_endpoints(*endpoints(result)) if is_interval(result) else result


def _midrad_pad(a, pad_width, mode="constant", **kwargs):
    """Keep the radius in native storage when padding copies elements."""
    if mode == "constant":
        return MidpointRadius(
            jnp.pad(a.midpoint, pad_width, mode, **kwargs),
            jnp.pad(a.radius, pad_width, mode),
        )
    if mode in ("edge", "wrap", "empty") or (
        mode in ("reflect", "symmetric") and kwargs.get("reflect_type", "even") == "even"
    ):
        return map_structure(lambda x: jnp.pad(x, pad_width, mode, **kwargs), a)
    return _midrad_endpoint_operation(pad, a, pad_width, mode, **kwargs)


def _midrad_segment_sum(a, segment_ids, num_segments, indices_are_sorted=False, unique_indices=False):
    """Accumulate each segment with the same corrected addition as interval sum."""
    initial = _midrad_point(jnp.zeros((num_segments, *a.shape[1:]), dtype=a.dtype))

    def accumulate(total, item):
        index, value = item
        # segment_sum drops indices outside [0, num_segments).
        if num_segments:
            total = jax.lax.cond(
                (0 <= index) & (index < num_segments),
                lambda x: _MidpointRadiusBackend.at_set(x, index, _midrad_add(x[index], value)),
                lambda x: x,
                total,
            )
        return total, None

    return jax.lax.scan(accumulate, initial, (segment_ids, a))[0]


@functools.partial(jax.jit, static_argnames=("bilinear", "assume_product"))
def _midrad_bilinear(a, b, bilinear, assume_product):
    a_interval, b_interval = isinstance(a, MidpointRadius), isinstance(b, MidpointRadius)
    direct = _direct_bilinear(
        bilinear, a.midpoint if a_interval else a, b.midpoint if b_interval else b
    )
    if direct is not None:
        if direct.primitive is jax.lax.mul_p and (assume_product or a_interval != b_interval):
            return _midrad_multiply(a, b)
        if direct.primitive is jax.lax.dot_general_p and a_interval != b_interval:
            return _midrad_matmul(a, b, **direct.params)
    if assume_product:
        return _midrad_endpoint_operation(arbitrary_product_bilinear, a, b, bilinear)
    return _midrad_endpoint_operation(
        _endpoint_bilinear, a, b, bilinear, nonnegative=direct is not None
    )


class _MidpointRadiusBackend:
    prepare_point = staticmethod(jnp.abs)

    prepared_operand_type = MidpointRadiusMatmulOperand
    prepared_matmul = staticmethod(_prepared_midrad_matmul)

    @staticmethod
    def warp_codec():
        from .warp_kernels.common.io.intervals import MIDPOINT_RADIUS_CODEC

        return MIDPOINT_RADIUS_CODEC

    from_endpoints = staticmethod(_midrad_from_endpoints)
    from_point = staticmethod(_midrad_point)
    endpoints = staticmethod(_midrad_endpoints)
    map_structure = staticmethod(jax.tree_util.tree_map)
    add = staticmethod(_midrad_add)
    multiply = staticmethod(_midrad_multiply)
    multiply_points = staticmethod(_midrad_multiply)
    multiply_interval_by_point = staticmethod(_midrad_multiply)
    matrix_multiplication = staticmethod(_midrad_matmul)
    sum = staticmethod(_sum_interval)

    @staticmethod
    def negative(a):
        return MidpointRadius(-a.midpoint, a.radius)

    @staticmethod
    def subtract(a, b):
        return _midrad_add(a, _MidpointRadiusBackend.negative(_midrad_point(b)))

    @staticmethod
    def zeros(shape, dtype=None):
        return _midrad_point(jnp.zeros(shape, dtype))

    @staticmethod
    def zeros_like(a):
        return jnp.zeros_like(a.midpoint)

    @staticmethod
    def ones_like(a):
        return jnp.ones_like(a.midpoint)

    @staticmethod
    def zeros_like_interval(a):
        return _midrad_point(jnp.zeros_like(a.midpoint))

    @staticmethod
    def append(a, b, axis=0):
        return concatenate((_midrad_point(a), _midrad_point(b)), axis)

    @staticmethod
    def at_set(a, indices, values):
        a, values = _midrad_point(a), _midrad_point(values)
        return MidpointRadius(
            a.midpoint.at[indices].set(values.midpoint), a.radius.at[indices].set(values.radius)
        )

    @staticmethod
    def at_add(a, indices, values):
        a = _midrad_point(a)
        if isinstance(indices, jnp.ndarray) and indices.ndim:
            # Preserve repeated-index semantics; do not reduce updates first.
            values = _midrad_point(values)
            shape = a.midpoint[indices].shape
            values = map_structure(
                lambda x: jnp.broadcast_to(x, shape).reshape((-1, *a.shape[1:])), values
            )

            def update(carry, item):
                index, value = item
                return _MidpointRadiusBackend.at_add(carry, index, value), None

            return jax.lax.scan(update, a, (indices.ravel(), values))[0]
        return _MidpointRadiusBackend.at_set(a, indices, _midrad_add(a[indices], values))

    @staticmethod
    def prod(a, axis=0, unroll=True):
        values = map_structure(lambda x: jnp.moveaxis(x, axis, 0), a)
        initial = _midrad_point(jnp.ones(values.shape[1:], a.dtype))
        if unroll:
            for i in range(values.shape[0]):
                initial = _midrad_multiply(initial, values[i])
            return initial
        return jax.lax.scan(lambda acc, x: (_midrad_multiply(acc, x), None), initial, values)[0]

    @staticmethod
    def power(a, exponent):
        if not isinstance(exponent, Integral) or exponent < 0:
            return _midrad_endpoint_operation(power, a, exponent)
        if exponent == 0:
            return _midrad_point(jnp.ones_like(a.midpoint))
        if exponent == 1:
            return a

        # For t=abs(m), split (t+r)^n into even and odd powers of r.
        # Multiplying two such splits preserves this parity algebra. Their
        # sum and difference are the endpoint powers before sign restoration.
        def combine(left, right):
            c, r = left
            d, s = right
            return (
                _midrad_add(_midrad_multiply(c, d), _midrad_multiply(r, s)),
                _midrad_add(_midrad_multiply(c, s), _midrad_multiply(r, d)),
            )

        base = _midrad_point(jnp.abs(a.midpoint)), _midrad_point(a.radius)
        terms = base
        for bit in bin(exponent)[3:]:
            terms = combine(terms, terms)
            if bit == "1":
                terms = combine(terms, base)
        center, radius = terms
        radius_hi = _add_endpoint(radius.midpoint, radius.radius, True)
        spread = _add_endpoint(radius_hi, center.radius, True)
        if exponent % 2:
            return MidpointRadius(jnp.copysign(center.midpoint, a.midpoint), spread)
        crosses_zero = jnp.abs(a.midpoint) <= a.radius
        half_upper = _add_endpoint(center.midpoint, spread, True) * 0.5
        return MidpointRadius(
            jnp.where(crosses_zero, half_upper, center.midpoint),
            jnp.where(crosses_zero, half_upper, spread),
        )

    reciprocal = staticmethod(functools.partial(_midrad_endpoint_operation, reciprocal))

    @staticmethod
    def intersect(a, b):
        a, b = _midrad_point(a), _midrad_point(b)
        # Preserve an already-contained operand without a lossy storage round trip.
        distance = jnp.maximum(
            _add_endpoint(a.midpoint, -b.midpoint, True),
            _add_endpoint(b.midpoint, -a.midpoint, True),
        )
        a_inside = _add_endpoint(distance, a.radius, True) <= b.radius
        b_inside = _add_endpoint(distance, b.radius, True) <= a.radius
        result = _midrad_endpoint_operation(intersect, a, b)
        return map_structure(
            lambda x, y, z: jnp.where(a_inside, x, jnp.where(b_inside, y, z)), a, b, result
        )

    @staticmethod
    def sum_window(a, fn, terms):
        midpoint = fn(a.midpoint)
        if terms <= 1:
            return MidpointRadius(midpoint, fn(a.radius))
        alpha, beta = midpoint_radius_matmul_factors(terms - 1, midpoint.dtype)
        error = _multiply_bounds(alpha, fn(jnp.abs(a.midpoint))).upper
        radius = _multiply_bounds(beta, fn(a.radius)).upper
        return MidpointRadius(midpoint, _add_endpoint(radius, error, True))

    pad = staticmethod(_midrad_pad)
    segment_sum = staticmethod(_midrad_segment_sum)
    apply_elementwise_fn = staticmethod(
        functools.partial(_midrad_endpoint_operation, apply_elementwise_fn)
    )
    arbitrary_product_bilinear = staticmethod(
        functools.partial(_midrad_bilinear, assume_product=True)
    )
    arbitrary_bilinear = staticmethod(_midrad_bilinear)


register_interval_backend(MidpointRadius, _MidpointRadiusBackend())
