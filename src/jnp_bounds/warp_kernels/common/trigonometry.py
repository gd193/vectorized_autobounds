"""Register-local sin and cos, with CUDA's native binary32 rounding sequence."""

import warp as wp

from .headers import package_headers

HEADERS = package_headers("common/native/trigonometry.h")
wp.set_module_options({"extra_build_options": HEADERS.to_build_options()}, module=__name__)


@wp.func_native("return jnp::sincos(x);")
def sincos(x: wp.float32) -> wp.vec2f: ...


@wp.func
def sincos(x: wp.float64) -> wp.vec2d:
    return wp.vec2d(wp.sin(x), wp.cos(x))


@wp.func_native("return jnp::sincos<true>(x)[1];")
def cos_small(x: wp.float32) -> wp.float32: ...


@wp.func
def cos_small(x: wp.float64) -> wp.float64:
    return wp.cos(x)
