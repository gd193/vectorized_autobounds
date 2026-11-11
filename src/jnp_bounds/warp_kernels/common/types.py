from functools import cache
from typing import TypeAlias

import warp as wp

wp_dtype: TypeAlias = wp.float32 | wp.float64
wp_vec2_t: TypeAlias = wp.vec2f | wp.vec2d

dtype_to_vec2_map: dict[type[wp_dtype], type[wp_vec2_t]] = {
    wp.float32: wp.vec2f,
    wp.float64: wp.vec2d,
}


@cache
def enclosure_type(dtype: type, degree: int) -> type:
    """Degree-d scalar enclosure value: fixed coefficients and the top interval.

    ``fixed`` holds p_0..p_(d-1) and ``top`` the [lower, upper] coefficient of
    z**d, in that storage order, for any degree.
    """
    if degree < 1:
        raise ValueError("Enclosures need degree >= 1")
    annotations = {
        "fixed": wp.types.vector(length=degree, dtype=dtype),
        "top": dtype_to_vec2_map[dtype],
    }
    name = f"Enclosure{degree}_{dtype.__name__}"
    return wp.struct(
        type(
            name, (), {"__annotations__": annotations, "__qualname__": name, "__module__": __name__}
        )
    )
