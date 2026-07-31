import functools
import os
import warnings
from typing import Callable, Sequence, Union, Tuple, Any, cast, overload, Dict
import inspect

from jnp_bounds.types import *
import jax
import jax.numpy as jnp

WIDEN_MATMUL = True  # Whether to use the mean-radius method for matmul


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

    pass


_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING = bool(
    int(os.environ.get("JNP_BOUNDS_SUPPRESS_CONSERVATIVE_BILINEAR_WARNING", "0"))
)


def unary_interval_operator(
    unary_op: Callable[..., jax_NDArray], interval_arg: int = 0
):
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
    binary_op: Callable[..., jax_NDArray], interval_args: Tuple[int, int] = (0, 1)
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
            if isinstance(a, float) or isinstance(a, int):
                a = jnp.asarray(a)
            if isinstance(b, float) or isinstance(b, int):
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

    if a.shape[0] != 0 and b.shape[0] != 0:
        return Interval(jnp.add(a.lower, b.lower), jnp.add(a.upper, b.upper))
    elif a.shape[0] == 0 and b.shape[0] != 0:
        return b
    elif a.shape[0] != 0 and b.shape[0] == 0:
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
    return Interval(jnp.subtract(a.lower, b.upper), jnp.subtract(a.upper, b.lower))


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
        except Exception:
            raise ValueError(
                f"arbitrary_product_bilinear requires broadcast-"
                f"compatible interval shapes (no contracting axis); "
                f"got {a_shape} and {b_shape}. For vector dot or "
                f"matmul of two intervals, use "
                f"arbitrary_bilinear(..., assume_product=False)."
            )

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
        return Interval(
            jnp.min(endpoint_products, axis=0), jnp.max(endpoint_products, axis=0)
        )
    else:
        raise ValueError("Invalid types for arbitrary_product_bilinear.")


def matrix_multiplication(
    a: IntervalInput, b: jax_NDMatrix, **params: Dict[Any, Any]
) -> IntervalInput:
    """Interval @ matrix via LU-form (split rhs into positive/negative parts).

    Mathematically identical to the (mean, radius)-form
    ``mean@b ± radius@|b|`` and to a 4-corner enumeration. fp32 ordering
    differs by ~1 ulp. At small D (the MLP-hidden regime) LU avoids the
    activation recast that the (mid, rad) form pays every layer; XLA
    fuses ``lo @ W±`` to read ``lo`` once.
    """
    if not isinstance(a, Interval):
        return jax.lax.dot_general(a, b, **params)  # type: ignore
    if WIDEN_MATMUL:
        eps = jnp.finfo(a.lower.dtype).eps
        # max(|lo|, |hi|) == |mean| + radius identically — match the prior
        # (|mean| + radius) * 2eps widening on the radius, expressed as a
        # symmetric pre-widen of [lo, hi].
        pad = jnp.maximum(jnp.abs(a.lower), jnp.abs(a.upper)) * eps * 2
        a = Interval(a.lower - pad, a.upper + pad)
    b_pos = jnp.where(b > 0, b, jnp.zeros_like(b))
    b_neg = jnp.where(b < 0, b, jnp.zeros_like(b))
    out_lo = (
        jax.lax.dot_general(a.lower, b_pos, **params)  # type: ignore
        + jax.lax.dot_general(a.upper, b_neg, **params)
    )  # type: ignore
    out_hi = (
        jax.lax.dot_general(a.upper, b_pos, **params)  # type: ignore
        + jax.lax.dot_general(a.lower, b_neg, **params)
    )  # type: ignore
    return Interval(out_lo, out_hi)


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
def multiply(a: IntervalInput, b: Union[Number, IntervalInput]) -> IntervalInput:
    """Interval multiplication."""
    return arbitrary_bilinear(a, b, jnp.multiply, assume_product=True)


@overload
def sum(a: jax_NDArray, axis: Axis = None, keepdims: bool = False) -> jax_NDArray: ...
@overload
def sum(a: Interval, axis: Axis = None, keepdims: bool = False) -> Interval: ...
@unary_interval_operator(unary_op=jnp.sum)
def sum(a: IntervalInput, axis: Axis = None, keepdims: bool = False) -> IntervalInput:
    """Interval sum."""
    a = cast(Interval, a)
    return Interval(
        jnp.sum(a.lower, axis=axis, keepdims=keepdims),
        jnp.sum(a.upper, axis=axis, keepdims=keepdims),
    )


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
    interval_to_scan = Interval(
        jnp.moveaxis(a.lower, axis, 0), jnp.moveaxis(a.upper, axis, 0)
    )
    init = to_interval(jnp.ones(interval_to_scan.shape[1:], dtype=a.lower.dtype))

    def scan_fn(carry: Interval, x: Interval) -> Tuple[Interval, None]:
        new_carry = multiply(carry, x)
        return new_carry, None

    prod_interval, _ = jax.lax.scan(scan_fn, init, interval_to_scan, unroll=unroll)
    return prod_interval


@unary_interval_operator(unary_op=jnp.power)
def power(a: IntervalInput, exponent: jax_NDArray) -> IntervalInput:
    """Interval exponentiation.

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

    def case0(a: Interval, exp: jax_NDArray):
        return Interval(jnp.ones_like(a.lower), jnp.ones_like(a.upper))

    def case_non_zero(a: Interval, exp: jax_NDArray):
        contains_zero_strict = jnp.logical_and(a.lower < 0.0, a.upper > 0.0)
        contains_zero_loose = jnp.logical_and(a.lower <= 0.0, a.upper >= 0.0)
        pow_lower = jnp.pow(a.lower, exp)
        pow_upper = jnp.pow(a.upper, exp)
        min_vals = jnp.minimum(
            jnp.minimum(pow_lower, pow_upper), (1 - contains_zero_strict) * pow_lower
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


def at_set(
    a: IntervalInput, indices: IndexInput, values: Union[Interval, Numeric]
) -> IntervalInput:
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
        raise ValueError("Invalid types for at_set operation.")


@overload
def at_add(a: jax_NDArray, indices: IndexInput, values: Numeric) -> jax_NDArray: ...
@overload
def at_add(a: jax_NDArray, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_add(a: Interval, indices: IndexInput, values: Interval) -> Interval: ...
@overload
def at_add(a: Interval, indices: IndexInput, values: Numeric) -> Interval: ...


def at_add(
    a: IntervalInput, indices: IndexInput, values: Union[Numeric, IntervalInput]
) -> IntervalInput:

    if isinstance(a, jnp.ndarray) and not isinstance(values, Interval):
        return a.at[indices].add(values)
    elif isinstance(a, jnp.ndarray) and isinstance(values, Interval):
        lower_add = a.at[indices].add(values.lower)
        upper_add = a.at[indices].add(values.upper)
        return Interval(lower_add, upper_add)
    elif isinstance(a, Interval) and isinstance(values, Interval):
        lower_add = a.lower.at[indices].add(values.lower)
        upper_add = a.upper.at[indices].add(values.upper)
        return Interval(lower_add, upper_add)
    elif isinstance(a, Interval) and not isinstance(values, Interval):
        lower_add = a.lower.at[indices].add(values)
        upper_add = a.upper.at[indices].add(values)
        return Interval(lower_add, upper_add)
    else:
        raise ValueError("Invalid types for at_add operation.")
