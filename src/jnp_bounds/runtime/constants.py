"""Exact binary32 and binary64 constants for freestanding C++23 sources."""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

FloatValue = float | np.floating[Any]
FloatType = type[np.float32] | type[np.float64]
DType = np.dtype[Any] | type[Any]


def _float_type(dtype: DType) -> FloatType:
    resolved = np.dtype(dtype)
    if resolved == np.dtype(np.float32):
        return np.float32
    if resolved == np.dtype(np.float64):
        return np.float64
    raise TypeError(f"Expected float32 or float64, got {resolved}")


def hexfloat(value: FloatValue, dtype: DType) -> str:
    """Emit the stored value, preserving signed zero and nonfinite bits."""
    scalar = _float_type(dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        stored = scalar(value)
    single = scalar is np.float32
    if np.isfinite(stored):
        return float(stored).hex() + ("f" if single else "")

    # A C++ hexfloat cannot encode infinities or carry a NaN payload.
    if single:
        bits = int(stored.view(np.uint32))
        return f"__builtin_bit_cast(float, 0x{bits:08x}u)"
    bits = int(stored.view(np.uint64))
    return f"__builtin_bit_cast(double, 0x{bits:016x}ull)"


def constexpr_array(name: str, values: Sequence[FloatValue], dtype: DType) -> str:
    """Emit a C++ array declaration with each value rounded to the given dtype."""
    if len(values) == 0:
        raise ValueError("A C++ array must contain at least one element")
    scalar = _float_type(dtype)
    cpp_type = "float" if scalar is np.float32 else "double"
    entries = ", ".join(hexfloat(value, scalar) for value in values)
    return f"inline constexpr {cpp_type} {name}[{len(values)}] = {{{entries}}};"


def stored_neighbors_hex(exact: Fraction | float, dtype: DType) -> tuple[str, str]:
    """Emit outward neighbors in the requested storage dtype.

    An exactly representable value gets a neighbor on each side, like the
    stored turning-point guards. Otherwise the two values bracket the exact
    input, even if conversion through binary64 rounds a binary32 midpoint.
    """
    scalar = _float_type(dtype)
    try:
        estimate = float(exact)
    except OverflowError:
        estimate = math.inf if exact > 0 else -math.inf
    with np.errstate(over="ignore", under="ignore"):
        stored = scalar(estimate)
        rounded = float(stored)
        comparable = Fraction(rounded) if math.isfinite(rounded) else rounded
        low = np.nextafter(stored, scalar(-math.inf)) if comparable >= exact else stored
        high = np.nextafter(stored, scalar(math.inf)) if comparable <= exact else stored

    return hexfloat(low, scalar), hexfloat(high, scalar)
