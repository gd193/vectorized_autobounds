"""Scalar quadratic sine and cosine composition on coefficient and range boundaries."""

from functools import cache, partial

import warp as wp

from ...common.headers import package_headers
from ...common.trigonometry import HEADERS as TRIGONOMETRY
from ...common.trigonometry import sincos
from ...common.types import dtype_to_vec2_map
from ...composition.stationary import bind_sharp
from .enclosures import derivative_range_function

_HEADERS = package_headers(
    "primitives/sin/native/stationary.h",
    dependencies=("common/native/stationary.h",),
).merged(TRIGONOMETRY)
wp.set_module_options({"extra_build_options": _HEADERS.to_build_options()}, module=__name__)


@wp.func_native("return jnp::periodic<0>(c,s,al,au,l,r,yl,yu);")
def _sine(
    c: wp.float32, s: wp.float32, al: wp.float32, au: wp.float32,
    l: wp.float32, r: wp.float32, yl: wp.float32, yu: wp.float32,
) -> wp.vec2: ...


@wp.func_native("return jnp::periodic<1>(c,s,al,au,l,r,yl,yu);")
def _cosine(
    c: wp.float32, s: wp.float32, al: wp.float32, au: wp.float32,
    l: wp.float32, r: wp.float32, yl: wp.float32, yu: wp.float32,
) -> wp.vec2: ...


def sharp_periodic(implementation, order):
    return bind_sharp(implementation, partial(_image, order), (_sine, _cosine)[order], _HEADERS)


@cache
def _image(order, dtype):
    bounds = derivative_range_function(dtype, order, 0)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def evaluate(y: interval):
        left, right = sincos(y[0]), sincos(y[1])
        return bounds(y[0], y[1], left[0], left[1], right[0], right[1])

    return evaluate
