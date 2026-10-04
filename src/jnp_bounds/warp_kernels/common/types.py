from functools import cache
from typing import TypeAlias

import warp as wp

wp_dtype: TypeAlias = wp.float32 | wp.float64
wp_vec2_t: TypeAlias = wp.vec2f | wp.vec2d

dtype_to_vec2_map: dict[type[wp_dtype], type[wp_vec2_t]] = {
    wp.float32: wp.vec2f,
    wp.float64: wp.vec2d,
}

_enclosure_type_cache: dict = {}


def get_enclosure_types(wp_dtype_key):
    """Return (LinearEnclosure, QuadraticEnclosure, CubicEnclosure) Warp struct types for the given wp_dtype."""
    if wp_dtype_key in _enclosure_type_cache:
        return _enclosure_type_cache[wp_dtype_key]

    @wp.struct
    class LinearEnclosure:
        p0: wp_dtype_key
        p1_l: wp_dtype_key
        p1_u: wp_dtype_key

    @wp.struct
    class QuadraticEnclosure:
        p0: wp_dtype_key
        p1: wp_dtype_key
        p2_l: wp_dtype_key
        p2_u: wp_dtype_key

    @wp.struct
    class CubicEnclosure:
        p0: wp_dtype_key
        p1: wp_dtype_key
        p2: wp_dtype_key
        p3_l: wp_dtype_key
        p3_u: wp_dtype_key

    result = (LinearEnclosure, QuadraticEnclosure, CubicEnclosure)
    _enclosure_type_cache[wp_dtype_key] = result
    return result


@cache
def linear_enclosure_coefficient_functions(dtype: type) -> tuple:
    """Register-local conversion between the linear struct and coefficient storage."""
    outer_t = get_enclosure_types(dtype)[0]
    real_t = wp.types.vector(length=1, dtype=dtype)
    interval_t = dtype_to_vec2_map[dtype]

    @wp.func
    def to_coefficients(outer: outer_t):
        return real_t(outer.p0), interval_t(outer.p1_l, outer.p1_u)

    @wp.func
    def from_coefficients(real: real_t, top: interval_t) -> outer_t:
        return outer_t(real[0], top[0], top[1])

    return to_coefficients, from_coefficients


@cache
def quadratic_enclosure_coefficient_functions(dtype: type) -> tuple:
    """Register-local conversion between the quadratic struct and coefficient storage."""
    outer_t = get_enclosure_types(dtype)[1]
    real_t = wp.types.vector(length=2, dtype=dtype)
    interval_t = dtype_to_vec2_map[dtype]

    @wp.func
    def to_coefficients(outer: outer_t):
        return real_t(outer.p0, outer.p1), interval_t(outer.p2_l, outer.p2_u)

    @wp.func
    def from_coefficients(real: real_t, top: interval_t) -> outer_t:
        return outer_t(real[0], real[1], top[0], top[1])

    return to_coefficients, from_coefficients


@cache
def cubic_enclosure_coefficient_functions(dtype: type) -> tuple:
    """Register-local conversion between the cubic struct and coefficient storage."""
    outer_t = get_enclosure_types(dtype)[2]
    real_t = wp.types.vector(length=3, dtype=dtype)
    interval_t = dtype_to_vec2_map[dtype]

    @wp.func
    def to_coefficients(outer: outer_t):
        return real_t(outer.p0, outer.p1, outer.p2), interval_t(outer.p3_l, outer.p3_u)

    @wp.func
    def from_coefficients(real: real_t, top: interval_t) -> outer_t:
        return outer_t(real[0], real[1], real[2], top[0], top[1])

    return to_coefficients, from_coefficients


@cache
def enclosure_coefficient_functions(dtype: type, degree: int) -> tuple:
    """Select struct/storage adapters in Python, independently of primitive math."""
    factories = {
        1: linear_enclosure_coefficient_functions,
        2: quadratic_enclosure_coefficient_functions,
        3: cubic_enclosure_coefficient_functions,
    }
    if degree not in factories:
        raise ValueError("Enclosure structs support degrees 1, 2, 3")
    return factories[degree](dtype)


dtype_and_dim_to_tr_map: dict[tuple[type[wp_dtype], int], type[wp_tr1_t | wp_tr2_t | wp_tr3_t]] = {
    (wp.float16, 1): wp.vec2h,
    (wp.float32, 1): wp.vec2f,
    (wp.float64, 1): wp.vec2d,
    (wp.float16, 2): wp.mat22h,
    (wp.float32, 2): wp.mat22f,
    (wp.float64, 2): wp.mat22d,
    (wp.float16, 3): wp.mat33h,
    (wp.float32, 3): wp.mat33f,
    (wp.float64, 3): wp.mat33d,
}
