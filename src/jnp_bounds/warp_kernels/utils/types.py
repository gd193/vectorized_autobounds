from functools import cache
from typing import TypeAlias

import warp as wp
from jaxtyping import Array, Num

jnp_1d_buffer = Num[Array, "N"]
wp_dtype: TypeAlias = (
    wp.int8
    | wp.uint8
    | wp.int16
    | wp.uint16
    | wp.int32
    | wp.uint32
    | wp.int64
    | wp.uint64
    | wp.float16
    | wp.float32
    | wp.float64
)
wp_vec2_t: TypeAlias = (
    wp.vec2b
    | wp.vec2ub
    | wp.vec2s
    | wp.vec2us
    | wp.vec2i
    | wp.vec2ui
    | wp.vec2l
    | wp.vec2ul
    | wp.vec2h
    | wp.vec2f
    | wp.vec2d
)
wp_vec3_t: TypeAlias = (
    wp.vec3b
    | wp.vec3ub
    | wp.vec3s
    | wp.vec3us
    | wp.vec3i
    | wp.vec3ui
    | wp.vec3l
    | wp.vec3ul
    | wp.vec3h
    | wp.vec3f
    | wp.vec3d
)

wp_tr1_t: TypeAlias = wp.vec2h | wp.vec2f | wp.vec2d
wp_tr2_t: TypeAlias = wp.mat22h | wp.mat22f | wp.mat22d
wp_tr3_t: TypeAlias = wp.mat33h | wp.mat33f | wp.mat33d

dtype_to_vec2_map: dict[type[wp_dtype], type[wp_vec2_t]] = {
    wp.int8: wp.vec2b,
    wp.uint8: wp.vec2ub,
    wp.int16: wp.vec2s,
    wp.uint16: wp.vec2us,
    wp.int32: wp.vec2i,
    wp.uint32: wp.vec2ui,
    wp.int64: wp.vec2l,
    wp.uint64: wp.vec2ul,
    wp.float16: wp.vec2h,
    wp.float32: wp.vec2f,
    wp.float64: wp.vec2d,
}


dtype_to_vec3_map: dict[type[wp_dtype], type[wp_vec3_t]] = {
    wp.int8: wp.vec3b,
    wp.uint8: wp.vec3ub,
    wp.int16: wp.vec3s,
    wp.uint16: wp.vec3us,
    wp.int32: wp.vec3i,
    wp.uint32: wp.vec3ui,
    wp.int64: wp.vec3l,
    wp.uint64: wp.vec3ul,
    wp.float16: wp.vec3h,
    wp.float32: wp.vec3f,
    wp.float64: wp.vec3d,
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
