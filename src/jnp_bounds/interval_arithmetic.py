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
from fractions import Fraction
from numbers import Integral
from typing import Any, cast, overload

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds.types import *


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


def multiply_points(a: jax_NDArray, b: jax_NDArray) -> Interval:
    """Outward interval for one product of stored floating-point values."""
    return _multiply_bounds(a, b)


def multiply_interval_by_point(a: Interval, b: jax_NDArray) -> Interval:
    """Outward product of an interval and a stored floating-point value."""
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
                bound_args.arguments[name_a] = to_interval(a)
                bound_args.arguments[name_b] = to_interval(b)
                return func(**bound_args.arguments)  # type: ignore

        return wrapper

    return operator_decorator


@overload
def add(a: jax_NDArray, b: jax_NDArray) -> jax_NDArray: ...
@overload
def add(a: Interval, b: Interval) -> Interval: ...
@overload
def add(a: jax_NDArray, b: Interval) -> Interval: ...
@overload
def add(a: Interval, b: jax_NDArray) -> Interval: ...
@binary_interval_operator(binary_op=jnp.add)
def add(a: IntervalInput, b: IntervalInput) -> IntervalInput:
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
def negative(a: Interval) -> Interval: ...
@unary_interval_operator(unary_op=jnp.negative)
def negative(a: IntervalInput) -> IntervalInput:
    """Interval negation."""
    a = cast(Interval, a)
    return Interval(jnp.negative(a.upper), jnp.negative(a.lower))


@overload
def subtract(a: jax_NDArray, b: jax_NDArray) -> jax_NDArray: ...
@overload
def subtract(a: Interval, b: Interval) -> Interval: ...
@overload
def subtract(a: jax_NDArray, b: Interval) -> Interval: ...
@overload
def subtract(a: Interval, b: jax_NDArray) -> Interval: ...
@binary_interval_operator(binary_op=jnp.subtract)
def subtract(a: IntervalInput, b: IntervalInput) -> IntervalInput:
    """Interval subtraction."""
    a = cast(Interval, a)
    b = cast(Interval, b)
    return add(a, negative(b))


def apply_elementwise_fn(
    a: IntervalInput,
    fn: Callable[[jax_NDArray], jax_NDArray],
    monotone: str = "increasing",
) -> IntervalInput:
    """Apply a monotone function elementwise to an interval.

    ``fn`` MUST be monotone in the specified direction over the entire
    input range — caller's responsibility. Non-monotone ``fn`` produces
    an unsound bound (the function silently uses endpoint values, missing
    interior extrema). For non-monotone functions, build a
    function-specific enclosure via ``primitive_enclosures.py``.

    Args:
      a: interval or plain array input.
      fn: callable applied elementwise. Must be monotone over `a`.
      monotone: direction of monotonicity, "increasing" (default) or
        "decreasing". For decreasing, the bound's lower/upper are
        swapped to preserve `lo <= hi`.
    """
    if not isinstance(a, Interval):
        return fn(a)
    if monotone == "increasing":
        return Interval(fn(a.lower), fn(a.upper))
    if monotone == "decreasing":
        return Interval(fn(a.upper), fn(a.lower))
    raise ValueError(
        f"monotone must be 'increasing' or 'decreasing'; got {monotone!r}. "
        f"For non-monotone functions, build an enclosure via "
        f"primitive_enclosures.py instead."
    )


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


def matrix_multiplication(
    a: IntervalInput, b: IntervalInput, **params: dict[Any, Any]
) -> IntervalInput:
    """Point/interval contraction in either order using three optimized dots.

    Uses |fl(AB)-AB| <= gamma_n |A||B| (Rump, Fast Interval Matrix
    Multiplication, section 2). Assumes full-precision round-to-nearest
    products/accumulation and no underflow/overflow; reduced precision and
    backend FTZ are not covered. Encloses the real product of stored inputs,
    not every rounded implementation of that product.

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
    s = dot(jnp.abs(m), jnp.abs(b))
    t = dot(r, jnp.abs(b))
    radius = (alpha * s + beta * t) + eta * jnp.abs(c)
    return Interval(c - radius, c + radius)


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
def multiply(a: Interval, b: Numeric) -> Interval: ...
@overload
def multiply(a: jax_NDArray, b: Interval) -> Interval: ...
@overload
def multiply(a: Interval, b: Interval) -> Interval: ...
@binary_interval_operator(binary_op=jnp.multiply)
def multiply(a: IntervalInput, b: Number | IntervalInput) -> IntervalInput:
    """Endpoint-corrected multiplication; see the module docstring for FP limits."""
    corners = [_multiply_bounds(x, y) for x in (a.lower, a.upper) for y in (b.lower, b.upper)]
    return Interval(
        jnp.min(jnp.stack([p.lower for p in corners]), axis=0),
        jnp.max(jnp.stack([p.upper for p in corners]), axis=0),
    )


@overload
def sum(a: jax_NDArray, axis: Axis = None, keepdims: bool = False) -> jax_NDArray: ...
@overload
def sum(a: Interval, axis: Axis = None, keepdims: bool = False) -> Interval: ...
@unary_interval_operator(unary_op=jnp.sum)
def sum(a: IntervalInput, axis: Axis = None, keepdims: bool = False) -> IntervalInput:
    """Interval sum."""
    a = cast(Interval, a)
    axes = (
        tuple(range(a.lower.ndim))
        if axis is None
        else ((axis,) if isinstance(axis, int) else tuple(axis))
    )
    if not a.lower.ndim and axes in ((0,), (-1,)):
        axes = ()
    if any(not -a.lower.ndim <= i < a.lower.ndim for i in axes):
        raise ValueError("reduction axis out of range")
    axes = tuple(i % a.lower.ndim for i in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("duplicate reduction axes")
    remaining = tuple(i for i in range(a.lower.ndim) if i not in axes)
    shape = tuple(a.shape[i] for i in remaining)
    n = math.prod(a.shape[i] for i in axes)
    values = Interval(
        jnp.transpose(a.lower, axes + remaining).reshape((n, *shape)),
        jnp.transpose(a.upper, axes + remaining).reshape((n, *shape)),
    )
    while n > 1:
        paired = add(values[: n - n % 2 : 2], values[1 : n - n % 2 : 2])
        values = (
            Interval(
                jnp.concatenate([paired.lower, values.lower[-1:]]),
                jnp.concatenate([paired.upper, values.upper[-1:]]),
            )
            if n % 2
            else paired
        )
        n = values.shape[0]
    result = values[0] if n else zeros(shape, dtype=a.lower.dtype)
    if keepdims:
        result = result.reshape(*(1 if i in axes else a.shape[i] for i in range(a.lower.ndim)))
    return result


@unary_interval_operator(unary_op=jnp.ones_like)
def ones_like(a: IntervalInput) -> jax_NDArray:
    a = cast(Interval, a)
    return jnp.ones_like(a.lower)


def zeros(shape: Sequence[int], dtype=None) -> Interval:
    """Returns an Interval of zeros with the given shape and dtype."""
    if dtype is None:
        return Interval(jnp.zeros(shape), jnp.zeros(shape))
    return Interval(jnp.zeros(shape, dtype=dtype), jnp.zeros(shape, dtype=dtype))


@unary_interval_operator(unary_op=jnp.zeros_like)
def zeros_like(a: IntervalInput) -> jax_NDArray:
    a = cast(Interval, a)
    return jnp.zeros_like(a.lower)


def zeros_like_interval(a: IntervalInput) -> Interval:
    """Returns an Interval of zeros with the same shape as a."""
    return Interval(jnp.zeros(a.shape), jnp.zeros(a.shape))


@unary_interval_operator(unary_op=jnp.pad)
def pad(
    a: IntervalInput, pad_width: Sequence[int], mode: str = "constant", **kwargs: Any
) -> IntervalInput:
    """Interval pad."""
    a = cast(Interval, a)
    lower_padded = jnp.pad(a.lower, pad_width, mode, **kwargs)
    upper_padded = jnp.pad(a.upper, pad_width, mode, **kwargs)
    return Interval(lower_padded, upper_padded)


@binary_interval_operator(binary_op=jnp.append)
def append(a: IntervalInput, b: IntervalInput, axis: int = 0) -> IntervalInput:
    """Interval append."""
    a = cast(Interval, a)
    b = cast(Interval, b)
    lower_appended = jnp.append(a.lower, b.lower, axis)
    upper_appended = jnp.append(a.upper, b.upper, axis)
    return Interval(lower_appended, upper_appended)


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


@unary_interval_operator(unary_op=jnp.prod)
@functools.partial(jax.jit, static_argnames=("axis", "unroll"))
def prod(a: IntervalInput, axis: int = 0, unroll: bool = True) -> IntervalInput:
    """Interval product along an axis."""
    a = cast(Interval, a)
    interval_to_scan = Interval(jnp.moveaxis(a.lower, axis, 0), jnp.moveaxis(a.upper, axis, 0))
    init = to_interval(jnp.ones(interval_to_scan.shape[1:], dtype=a.lower.dtype))

    def scan_fn(carry: Interval, x: Interval) -> tuple[Interval, None]:
        new_carry = multiply(carry, x)
        return new_carry, None

    prod_interval, _ = jax.lax.scan(scan_fn, init, interval_to_scan, unroll=unroll)
    return prod_interval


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
def at_set(a: jax_NDArray, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_set(a: Interval, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_set(a: Interval, indices: IndexInput, values: Numeric) -> Interval: ...


def at_set(a: IntervalInput, indices: IndexInput, values: Interval | Numeric) -> IntervalInput:
    if isinstance(a, jnp.ndarray) and not isinstance(values, Interval):
        return a.at[indices].set(values)
    elif isinstance(a, jnp.ndarray) and isinstance(values, Interval):
        lower_set = a.at[indices].set(values.lower)
        upper_set = a.at[indices].set(values.upper)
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
def at_add(a: jax_NDArray, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_add(a: Interval, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_add(a: Interval, indices: IndexInput, values: Numeric) -> Interval: ...


def at_add(a: IntervalInput, indices: IndexInput, values: Numeric | IntervalInput) -> IntervalInput:
    if isinstance(a, jnp.ndarray) and not isinstance(values, Interval):
        return a.at[indices].add(values)
    if not isinstance(a, (jnp.ndarray, Interval)):
        raise TypeError("Invalid types for at_add operation.")
    a = to_interval(a)
    if isinstance(indices, jnp.ndarray) and indices.ndim:
        # Preserve repeated-index semantics; the composition caller uses scalars.
        values = to_interval(values)
        shape = a.lower[indices].shape
        lo = jnp.broadcast_to(values.lower, shape).reshape((-1, *a.shape[1:]))
        hi = jnp.broadcast_to(values.upper, shape).reshape((-1, *a.shape[1:]))

        def update(carry, item):
            index, lower, upper = item
            return at_add(carry, index, Interval(lower, upper)), None

        return jax.lax.scan(update, a, (indices.ravel(), lo, hi))[0]
    updated = add(a[indices], values)
    return at_set(a, indices, updated)
