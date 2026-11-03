"""Interval operations with practical f32/f64 endpoint corrections.

Add/subtract use residual-directed rounding; multiplication uses one outward
step per elementary product, except cheap exact identities (zero and +/-one).
This does not certify the full module: general powers, arbitrary bilinear
contractions and transcendental functions have separate error behavior, and
backend flush-to-zero behavior is not emulated or repaired.
"""

import functools
import inspect
import math
import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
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
        if not isinstance(a, ScalarRadius) and leaf.shape != a.shape:
            raise ValueError(f"Interval leaf shape {leaf.shape} does not match {a.shape}")
        if leaf.dtype != a.dtype:
            raise ValueError(f"Interval leaf dtype {leaf.dtype} does not match {a.dtype}")
    if isinstance(a, ScalarRadius):
        shape = list(a.shape)
        if a.vector_axis is not None:
            if not a.ndim or not -a.ndim <= a.vector_axis < a.ndim:
                raise ValueError("ScalarRadius vector_axis is out of range")
            shape[a.vector_axis] = 1
        if a.radius.shape != tuple(shape):
            raise ValueError(
                f"ScalarRadius radius shape {a.radius.shape} does not match {tuple(shape)}"
            )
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
    if isinstance(like, ScalarRadius):
        axis = like.vector_axis
        if axis is not None and -axis > jnp.ndim(lower):
            axis = None
        return scalar_radius_compact(_midrad_from_endpoints(lower, upper), vector_axis=axis)
    return _operation(_backend_for(like), "from_endpoints")(lower, upper)


def from_point(
    x: Numeric | IntervalRep, like: IntervalRep | type[IntervalRep] | None = None
) -> IntervalRep:
    """Construct a point interval, or preserve an existing matching interval."""
    if is_interval(x):
        _backend_for(x, like)
        return cast(IntervalRep, x)
    if isinstance(like, ScalarRadius):
        point = jnp.asarray(x)
        axis = like.vector_axis
        if axis is not None and -axis > point.ndim:
            axis = None
        return scalar_radius_compact(_midrad_point(point), vector_axis=axis)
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
    if intervals and all(isinstance(a, ScalarRadius) for a in intervals):
        midpoint = jnp.concatenate([a.midpoint for a in intervals], axis=axis)
        radius = jnp.concatenate(
            [jnp.broadcast_to(a.radius, a.shape) for a in intervals], axis=axis
        )
        return scalar_radius_compact(
            MidpointRadius(midpoint, radius), vector_axis=_scalar_axis(intervals, midpoint.shape)
        )
    return map_structure(lambda *xs: cast(jax_NDArray, jnp.concatenate(xs, axis=axis)), *intervals)


def stack(intervals: Sequence[IntervalRep], axis: int = 0) -> IntervalRep:
    if intervals and all(isinstance(a, ScalarRadius) for a in intervals):
        midpoint = jnp.stack([a.midpoint for a in intervals], axis=axis)
        radius = jnp.stack([jnp.broadcast_to(a.radius, a.shape) for a in intervals], axis=axis)
        vector_axis = intervals[0].vector_axis
        if vector_axis is not None and all(a.vector_axis == vector_axis for a in intervals):
            old = vector_axis % intervals[0].ndim
            added = axis % midpoint.ndim
            vector_axis = old + (added <= old) - midpoint.ndim
        else:
            vector_axis = None
        return scalar_radius_compact(MidpointRadius(midpoint, radius), vector_axis=vector_axis)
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

    The result implements Theorem 3 of `autobounds.pdf` (§3.2.1) — a
    sign-split bilinear extension that is sound but **strictly looser**
    than the 4-corner truth when entries of both operands straddle zero.
    For separable bilinears (matmul, dot, tensordot, conv), a tight
    per-element 4-corner alternative exists at K× memory + ~10×
    throughput cost (custom kernel; see the cost analysis in commit
    history). The current path is the documented portable choice.

    Set the env var ``JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=1``
    to silence, or use ``warnings.filterwarnings`` /
    ``pytest.mark.filterwarnings`` for finer control.
    """


_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = bool(
    int(os.environ.get("JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING", "0"))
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

    **Valid only when `bilinear` factors as a scalar product per output
    element** — i.e. `bilinear(x, y)` produces an output entry that is
    `x[I] * y[J]` for some index pair, with no contraction across
    operand axes. For matmul / dot / tensordot with both args interval,
    the per-element product depends on multiple independent (x, y)
    entries and the 4-corner enumeration **under-approximates** the
    true range — use ``arbitrary_bilinear(..., assume_product=False)``.

    Soundness guard: when both ``a`` and ``b`` are intervals, their
    shapes must be broadcast-compatible without a contracting axis.
    Mismatched shapes (interval vector × interval vector with the same
    length, indicating a likely contraction) raise ``ValueError``.
    """
    a, b = cast(Interval | jax_NDArray, a), cast(Interval | jax_NDArray, b)
    if isinstance(a, Interval) and isinstance(b, Interval):
        # Shape guard: scalar-fiber semantics require the bilinear's
        # output to be a per-element product. We can't introspect
        # `bilinear`, but we can rule out the most common misuse:
        # both args 1D vectors of equal length contracting via dot.
        a_shape = a.lower.shape
        b_shape = b.lower.shape
        # Broadcast-compatible without contraction: shapes are equal,
        # or one is a scalar (), or one is broadcast over the other.
        # NumPy broadcast rules — checked by attempting the broadcast.
        try:
            jnp.broadcast_shapes(a_shape, b_shape)
        except ValueError as exc:
            raise ValueError(
                f"arbitrary_product_bilinear requires broadcast-"
                f"compatible interval shapes (no contracting axis); "
                f"got {a_shape} and {b_shape}. For vector dot or "
                f"matmul of two intervals, use "
                f"arbitrary_bilinear(..., assume_product=False)."
            ) from exc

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
    point_abs: jax_NDArray | None = None,
    **params: Any,
) -> IntervalInput:
    """Point/interval contraction: three endpoint dots or two midpoint/radius dots.

    Uses |fl(AB)-AB| <= gamma_n |A||B| (Rump, Fast Interval Matrix
    Multiplication, section 2). Assumes full-precision round-to-nearest
    products/accumulation and no underflow/overflow; reduced precision and
    backend FTZ are not covered. Encloses the real product of stored inputs,
    not every rounded implementation of that product.

    The endpoint path below converts to midpoint/radius internally; native
    midpoint/radius inputs dispatch to _midrad_matmul without that conversion.
    With h=1-u, g=gamma_n, the raw radius r=max(fl(m-L),fl(U-m))
    can underestimate by h. Thus R0 <= g*S/(1-g)+T/((1-g)*h).
    Final endpoint rounding needs R >= (R0+u*abs(C))/h. Three positive
    products and two additions lose at most h**3 on each expression path;
    absorb all these factors into upward-rounded tracing-time constants.
    FMA contraction only removes roundings. No runtime endpoint stepping.
    """
    if not isinstance(a, Interval) and not isinstance(b, Interval):
        return jax.lax.dot_general(a, b, **params)  # type: ignore
    if isinstance(a, Interval) and isinstance(b, Interval):
        raise TypeError("matrix_multiplication requires at least one point operand")
    interval_on_left = isinstance(a, Interval)
    contract_axes = params["dimension_numbers"][0][0 if interval_on_left else 1]
    # Normalize only the Python variables; preserve dot operand order, axes,
    # precision and result layout. Both orientations share the error accounting.
    dot = functools.partial(jax.lax.dot_general, **params)
    if not interval_on_left:
        a, b = b, a
        dot = lambda x, y: jax.lax.dot_general(y, x, **params)
    a = cast(Interval, a)
    n = math.prod(a.lower.shape[d] for d in contract_axes)
    dtype = np.dtype(a.lower.dtype)
    u = Fraction(float(np.finfo(dtype).eps)) / 2
    if 2 * n * u >= 1:
        raise ValueError("Contraction too long for the rounding-error bound")
    g, h = n * u / (1 - n * u), 1 - u

    def upper_constant(value):
        rounded = dtype.type(float(value))
        if Fraction(float(rounded)) < value:
            rounded = np.nextafter(rounded, dtype.type(np.inf))
        return jnp.asarray(rounded)

    alpha = upper_constant(g / ((1 - g) * h**4))
    beta = upper_constant(1 / ((1 - g) * h**5))
    eta = upper_constant(u / h**4)
    m = a.lower * 0.5 + a.upper * 0.5
    r = jnp.maximum(m - a.lower, a.upper - m)
    c = dot(m, b)
    magnitude = _point_magnitude(b, point_abs)
    s = dot(jnp.abs(m), magnitude)
    t = dot(r, magnitude)
    radius = (alpha * s + beta * t) + eta * jnp.abs(c)
    return Interval(c - radius, c + radius)


@_dispatch
@functools.partial(jax.jit, static_argnames=("bilinear", "assume_product"))
def arbitrary_bilinear(
    a: IntervalInput,
    b: IntervalInput,
    bilinear: Callable[[jax_NDArray, jax_NDArray], jax_NDArray],
    assume_product: bool,
) -> IntervalInput:
    """Arbitrary bilinear operation.

    With ``assume_product=False`` AND both operands as intervals, this
    runs the Theorem-3 sign-split bilinear extension (autobounds.pdf
    §3.2.1) — a sound but **conservative** bound that may be strictly
    looser than 4-corner truth when entries straddle zero. A
    `ConservativeBilinearWarning` is emitted at trace time (once per
    JIT specialization) so accidental routing through this path is
    visible. Suppress via the env var
    ``JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=1`` or
    `warnings.filterwarnings` if intentional.
    """
    if assume_product:
        return arbitrary_product_bilinear(a, b, bilinear)
    else:
        # Warn at trace time when the conservative interval×interval
        # path actually fires. (Mixed array/interval routes through the
        # `binary_interval_operator` decorator's tighter path; arrays-only
        # is exact via direct bilinear application.)
        if (
            not _SUPPRESS_CONSERVATIVE_BILINEAR_WARNING
            and isinstance(a, Interval)
            and isinstance(b, Interval)
        ):
            warnings.warn(
                "arbitrary_bilinear(assume_product=False) on two "
                "interval operands uses the Theorem-3 sign-split bound "
                "(autobounds.pdf §3.2.1). Result is conservative when "
                "entries straddle zero — strictly looser than 4-corner "
                "truth in that regime. If the bilinear factors as a "
                "scalar product (and rhs has scalar fibers), pass "
                "assume_product=True for an exact bound. Set "
                "JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING=1 "
                "to silence.",
                category=ConservativeBilinearWarning,
                stacklevel=2,
            )

        def positive_and_negative_parts(x: jax_NDArray) -> Interval:
            return Interval(jnp.where(x > 0, x, 0.0), jnp.where(x < 0, x, 0.0))

        @binary_interval_operator(binary_op=bilinear)
        def bilinear_fn(a: IntervalInput, b: IntervalInput) -> IntervalInput:
            """Bilinear function."""
            a = cast(Interval, a)
            b = cast(Interval, b)
            u_pos_neg = positive_and_negative_parts(a.lower)
            v_pos_neg = positive_and_negative_parts(a.upper)
            w_pos_neg = positive_and_negative_parts(b.lower)
            x_pos_neg = positive_and_negative_parts(b.upper)

            # didn't come up with a nicer way to write this...
            min_val = jnp.array(
                [
                    bilinear(u_pos_neg.lower, w_pos_neg.lower),
                    bilinear(v_pos_neg.lower, w_pos_neg.upper),
                    bilinear(u_pos_neg.upper, x_pos_neg.lower),
                    bilinear(v_pos_neg.upper, x_pos_neg.upper),
                ]
            ).sum(axis=0)

            max_val = jnp.array(
                [
                    bilinear(v_pos_neg.lower, x_pos_neg.lower),
                    bilinear(v_pos_neg.upper, w_pos_neg.lower),
                    bilinear(u_pos_neg.lower, x_pos_neg.upper),
                    bilinear(u_pos_neg.upper, w_pos_neg.upper),
                ]
            ).sum(axis=0)

            return Interval(min_val, max_val)

        return bilinear_fn(a, b)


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


@_dispatch
@unary_interval_operator(unary_op=jnp.pad)
def pad(
    a: IntervalInput, pad_width: Sequence[int], mode: str = "constant", **kwargs: Any
) -> IntervalInput:
    """Interval pad."""
    a = cast(Interval, a)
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
    """Existing endpoint kernels; all floating-point formulas are unchanged."""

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


def _upper_constant(value: Fraction, dtype) -> jax_NDArray:
    return jnp.asarray(_upper_scalar(value, dtype))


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
class PreparedMatmulOperand:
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


def prepared_matmul(
    a: PreparedMatmulOperand,
    b: jax_NDArray,
    *,
    prepared_on_left: bool = True,
    point_abs: jax_NDArray | None = None,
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

    return MidpointRadius(dot(a.midpoint, b), dot(a.radius_operand, _point_magnitude(b, point_abs)))


def _midrad_matmul(a, b, *, point_abs=None, **params):
    if isinstance(a, MidpointRadius) and isinstance(b, MidpointRadius):
        raise TypeError("matrix_multiplication requires at least one point operand")
    left = isinstance(a, MidpointRadius)
    if not left:
        a, b = b, a
    axes = params["dimension_numbers"][0][0 if left else 1]
    n = math.prod(a.shape[d] for d in axes)
    alpha, beta = midpoint_radius_matmul_factors(n, a.dtype)
    prepared = PreparedMatmulOperand(a.midpoint, alpha * jnp.abs(a.midpoint) + beta * a.radius, n)
    return prepared_matmul(prepared, b, prepared_on_left=left, point_abs=point_abs, **params)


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


class _MidpointRadiusBackend:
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
        if isinstance(exponent, Integral):
            if exponent == 0:
                return _midrad_point(jnp.ones_like(a.midpoint))
            if exponent == 1:
                return a
        return _midrad_endpoint_operation(power, a, exponent)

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

    # These algorithms inherently use endpoints or an opaque caller function.
    pad = staticmethod(functools.partial(_midrad_endpoint_operation, pad))
    segment_sum = staticmethod(functools.partial(_midrad_endpoint_operation, segment_sum))
    apply_elementwise_fn = staticmethod(
        functools.partial(_midrad_endpoint_operation, apply_elementwise_fn)
    )
    arbitrary_product_bilinear = staticmethod(
        functools.partial(_midrad_endpoint_operation, arbitrary_product_bilinear)
    )
    arbitrary_bilinear = staticmethod(
        functools.partial(_midrad_endpoint_operation, arbitrary_bilinear)
    )


register_interval_backend(MidpointRadius, _MidpointRadiusBackend())


def _scalar_radius_cast(radius, dtype):
    """Cast a scalar radius without decreasing its represented magnitude."""
    rounded = radius.astype(dtype)
    if jnp.issubdtype(radius.dtype, jnp.floating) and jnp.issubdtype(dtype, jnp.floating):
        rounded = _step_endpoint(rounded, rounded.astype(radius.dtype) < radius, True)
    return rounded


def scalar_radius_expand(a: ScalarRadius) -> MidpointRadius:
    """Aligned native view, without an endpoint conversion or numerical change."""
    return MidpointRadius(a.midpoint, jnp.broadcast_to(a.radius, a.shape))


def scalar_radius_compact(a: MidpointRadius, *, vector_axis=-1) -> ScalarRadius:
    """Enclose aligned radii by their maximum along only the vector axis.

    Use vector_axis=None for scalar-valued query/coefficient batches. This
    grouping is explicit: no batch or coefficient reduction is performed.
    """
    m, r = a.midpoint, jnp.broadcast_to(a.radius, a.shape)
    if not m.ndim:
        vector_axis = None
    if vector_axis is not None:
        vector_axis = vector_axis % m.ndim - m.ndim
        r = jnp.max(r, axis=vector_axis, keepdims=True, initial=0)
    return ScalarRadius(m, r, vector_axis)


def _scalar_point(x):
    if isinstance(x, ScalarRadius):
        return x
    x = jnp.asarray(x)
    shape = (*x.shape[:-1], 1) if x.ndim else ()
    return ScalarRadius(x, jnp.zeros(shape, x.dtype))


def _scalar_axis(args, shape):
    grouped = [a.vector_axis for a in args if isinstance(a, ScalarRadius) and a.ndim]
    axes = [a for a in grouped if a is not None]
    # Ungrouped scalar-output batches must remain independent even when a
    # point operand broadcasts over them.
    if not shape:
        return None
    if not grouped:
        return -1
    if not axes or any(a is None for a in grouped):
        return None
    return axes[0] if all(a == axes[0] for a in axes) and -axes[0] <= len(shape) else None


def _scalar_native(operation, *args, **kwargs):
    expanded = tuple(scalar_radius_expand(a) if isinstance(a, ScalarRadius) else a for a in args)
    expanded_kw = {
        k: scalar_radius_expand(v) if isinstance(v, ScalarRadius) else v for k, v in kwargs.items()
    }
    result = operation(*expanded, **expanded_kw)
    if not isinstance(result, MidpointRadius):
        return result
    return scalar_radius_compact(result, vector_axis=_scalar_axis(args, result.shape))


def _scalar_radius_matmul_factors(n: int, dtype: Any) -> tuple[float, float]:
    """midpoint_radius_matmul_factors with one more rounding: the final product."""
    u = Fraction(float(np.finfo(dtype).eps)) / 2
    if n < 0 or 2 * n * u >= 1:
        raise ValueError("Contraction length outside the rounding-error bound")
    g, h = n * u / (1 - n * u), 1 - u
    return (
        float(_upper_scalar(g / ((1 - g) * h**3), dtype)),
        float(_upper_scalar(1 / ((1 - g) * h**3), dtype)),
    )


def _scalar_radius_contraction(a: ScalarRadius, b, point_abs, params) -> ScalarRadius:
    """Contract a's compact vector axis with point b, without a radius GEMM.

    prepared_matmul needs rho_j >= (g*abs(M) + R) @ abs(W) per output j. R is
    one value r along the contracted vector, so after compaction over j

        max_j ((g*abs(M) + R) @ abs(W))_j <= (g*max abs(M) + r) * c,
        c = max_j sum_i abs(W_ij),

    exact in the r term; only the rounding term uses max abs(M). With
    Q = fl(alpha*max abs(M) + beta*r) >= h**2*(...), C = fl(c) >= (1-g)*c
    (nonnegative sums) and fl(Q*C) >= h*Q*C, the factors
    alpha >= g/((1-g)*h**3) and beta >= 1/((1-g)*h**3) cover it. Same
    full-precision RN, finite, no-underflow assumptions as prepared_matmul.
    """
    (contract_a, contract_b), _ = params["dimension_numbers"]
    axis = contract_a[0]
    alpha, beta = _scalar_radius_matmul_factors(a.shape[axis], a.dtype)
    midpoint = jax.lax.dot_general(a.midpoint, b, **params)
    magnitude = jnp.max(jnp.abs(a.midpoint), axis=axis, keepdims=True)
    q = jnp.squeeze(alpha * magnitude + beta * a.radius, axis)
    column = jnp.max(jnp.sum(_point_magnitude(b, point_abs), axis=contract_b))
    radius = (q * column).reshape(q.shape + (1,) * (midpoint.ndim - q.ndim))
    # dot_general puts b's free axes last; the vector regroups along the last one.
    return ScalarRadius(midpoint, jnp.broadcast_to(radius, (*midpoint.shape[:-1], 1)), -1)


class _ScalarRadiusBackend:
    """Native midpoint/radius arithmetic followed by vector-local compression.

    Arithmetic inherits the corrected midpoint/radius formulas and their
    documented finite-normal RN assumptions. Structural transforms expand
    radii temporarily, preserving selection semantics before compression.
    """

    @staticmethod
    def warp_codec():
        from .warp_kernels.common.io.intervals import SCALAR_RADIUS_CODEC

        return SCALAR_RADIUS_CODEC

    @staticmethod
    def from_endpoints(lo, hi):
        return scalar_radius_compact(_midrad_from_endpoints(lo, hi))

    from_point = staticmethod(_scalar_point)

    @staticmethod
    def endpoints(a):
        return _midrad_endpoints(scalar_radius_expand(a))

    @staticmethod
    def map_structure(fn, *intervals):
        midpoint = fn(*(a.midpoint for a in intervals))
        radius = fn(*(jnp.broadcast_to(a.radius, a.shape) for a in intervals))
        # An opaque callable does not identify where it moved the vector
        # axis. Keep all output entries independent; callers with known layout
        # can explicitly compact along their output feature axis afterward.
        return scalar_radius_compact(MidpointRadius(midpoint, radius), vector_axis=None)

    @staticmethod
    def negative(a):
        return ScalarRadius(-a.midpoint, a.radius, a.vector_axis)

    @staticmethod
    def zeros(shape, dtype=None):
        return _scalar_point(jnp.zeros(shape, dtype))

    @staticmethod
    def zeros_like(a):
        return jnp.zeros_like(a.midpoint)

    @staticmethod
    def ones_like(a):
        return jnp.ones_like(a.midpoint)

    @staticmethod
    def zeros_like_interval(a):
        return ScalarRadius(jnp.zeros_like(a.midpoint), jnp.zeros_like(a.radius), a.vector_axis)

    @staticmethod
    def sum(a, axis=None, keepdims=False):
        result = _sum_interval(scalar_radius_expand(a), axis, keepdims)
        vector_axis = a.vector_axis
        if vector_axis is not None:
            axes = (
                tuple(range(a.ndim))
                if axis is None
                else ((axis,) if isinstance(axis, int) else tuple(axis))
            )
            axes = tuple(i % a.ndim for i in axes)
            old = vector_axis % a.ndim
            if old in axes:
                vector_axis = None
            elif not keepdims:
                vector_axis = old - len([i for i in axes if i < old]) - result.ndim
        return scalar_radius_compact(result, vector_axis=vector_axis)

    @staticmethod
    def prod(a, axis=0, unroll=True):
        result = _MidpointRadiusBackend.prod(scalar_radius_expand(a), axis, unroll)
        old = a.vector_axis
        if old is not None:
            old = old % a.ndim
            reduced = axis % a.ndim
            old = None if old == reduced else old - (reduced < old) - result.ndim
        return scalar_radius_compact(result, vector_axis=old)

    @staticmethod
    def matrix_multiplication(a, b, *, point_abs=None, **params):
        (contract_a, _), batches = params["dimension_numbers"]
        if (
            isinstance(a, ScalarRadius)
            and not isinstance(b, ScalarRadius)
            and a.vector_axis is not None
            and contract_a == (a.vector_axis % a.ndim,)
            and batches == ((), ())
            and b.ndim > len(params["dimension_numbers"][0][1])
        ):
            return _scalar_radius_contraction(a, b, point_abs, params)
        expanded_a = scalar_radius_expand(a) if isinstance(a, ScalarRadius) else a
        expanded_b = scalar_radius_expand(b) if isinstance(b, ScalarRadius) else b
        result = _midrad_matmul(expanded_a, expanded_b, point_abs=point_abs, **params)
        # Track the grouped vector through dot_general's documented output
        # order: batch dimensions, free lhs dimensions, free rhs dimensions.
        contracted, batches = params["dimension_numbers"]
        operands = (a, b)
        free = [
            tuple(i for i in range(x.ndim) if i not in contracted[k] and i not in batches[k])
            for k, x in enumerate(operands)
        ]
        grouped_axis = None
        for k, x in enumerate(operands):
            if not isinstance(x, ScalarRadius) or x.vector_axis is None:
                continue
            old = x.vector_axis % x.ndim
            if old in free[k]:
                grouped_axis = len(batches[0]) + (len(free[0]) if k else 0) + free[k].index(old)
            elif old in contracted[k] and free[1 - k]:
                other = 1 - k
                grouped_axis = (
                    len(batches[0]) + (len(free[0]) if other else 0) + len(free[other]) - 1
                )
        return scalar_radius_compact(result, vector_axis=grouped_axis)

    @staticmethod
    def at_set(a, indices, values):
        a = _scalar_point(a)
        axis = a.vector_axis
        values = (
            scalar_radius_expand(values)
            if isinstance(values, ScalarRadius)
            else _midrad_point(values)
        )
        result = _MidpointRadiusBackend.at_set(scalar_radius_expand(a), indices, values)
        return scalar_radius_compact(result, vector_axis=axis)

    @staticmethod
    def at_add(a, indices, values):
        a = _scalar_point(a)
        values = scalar_radius_expand(values) if isinstance(values, ScalarRadius) else values
        result = _MidpointRadiusBackend.at_add(scalar_radius_expand(a), indices, values)
        return scalar_radius_compact(result, vector_axis=a.vector_axis)

    @staticmethod
    def append(a, b, axis=0):
        return concatenate((_scalar_point(a), _scalar_point(b)), axis)


for _name in (
    "add",
    "subtract",
    "multiply",
    "multiply_points",
    "multiply_interval_by_point",
    "power",
    "reciprocal",
    "intersect",
    "pad",
    "segment_sum",
    "apply_elementwise_fn",
    "arbitrary_product_bilinear",
    "arbitrary_bilinear",
):
    setattr(
        _ScalarRadiusBackend,
        _name,
        staticmethod(functools.partial(_scalar_native, getattr(_MidpointRadiusBackend, _name))),
    )

register_interval_backend(ScalarRadius, _ScalarRadiusBackend())
