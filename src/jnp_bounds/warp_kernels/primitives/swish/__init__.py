"""Swish Warp implementation: scalar enclosures and quadratic transfer."""

import warp as wp

from ...common.headers import package_headers
from .enclosures import SWISH, derivative_range_function, secant_range_function, value_range

__all__ = ["implementation", "sharp_implementation"]


def implementation():
    """Describe this primitive without importing launch orchestration."""
    from ...composition.hooks import secant_path

    return SWISH.implementation(
        path=lambda dtype, dim: secant_path(
            dtype,
            derivative_range_function(dtype),
            secant_range_function(dtype),
        ),
    )


_HEADERS = package_headers(
    "composition/native/gate_stationary.h", "primitives/swish/native/stationary.h",
    dependencies=("common/native/stationary.h",),
)
wp.set_module_options({"extra_build_options": _HEADERS.to_build_options()}, module=__name__)


@wp.func_native("return jnp::GateSearch<jnp::Swish>::compose({c,s,al,au,l,r,yl,yu});")
def _extrema(
    c: wp.float32, s: wp.float32, al: wp.float32, au: wp.float32,
    l: wp.float32, r: wp.float32, yl: wp.float32, yu: wp.float32,
) -> wp.vec2: ...


def sharp_implementation():
    """Bind the scalar float32 quadratic search."""
    from ...composition.stationary import bind_sharp

    return bind_sharp(implementation(), value_range, _extrema, _HEADERS)
