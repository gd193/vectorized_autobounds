"""Static-exponent pow enclosures for JAX: x**p, sqrt, rsqrt and the real cube root."""

from functools import partial

from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.pow.candidates import (
    endpoint_curvature,
    inverse_map,
    power_centered,
    reciprocal_extrema,
    reciprocal_valid,
)
from jnp_bounds.jax_enclosures.primitives.pow.enclosures import (
    degree1,
    degree2,
    degree3,
    integer_image,
    native_function,
    pow_cubic_ratio_bounds,
    pow_linear_ratio_bounds,
    pow_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import (
    CompositionHooks,
    JaxEnclosureSpec,
    JaxImplementation,
)

PARAMS = ("exponent", "native")


def _fixed(c, degree, *, exponent, native):
    return native_coefficients(native_function(exponent, native), c, degree)


_HOOKS = CompositionHooks(
    _fixed,
    centered=power_centered,
    reciprocal_valid=reciprocal_valid,
    candidates=(
        ("inverse_map", inverse_map),
        ("endpoint_curvature", endpoint_curvature),
        ("reciprocal_extrema", reciprocal_extrema),
    ),
)


IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, params=PARAMS, ratio=pow_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, params=PARAMS, ratio=pow_ratio_bounds),
        JaxEnclosureSpec(3, degree3, params=PARAMS, ratio=pow_cubic_ratio_bounds),
    ),
    hooks=_HOOKS,
    value_range=value_range,
)

INTEGER_IMPLEMENTATION = JaxImplementation(
    enclosures=tuple(
        JaxEnclosureSpec(
            degree,
            partial(enclose, native="ipow"),
            params=("exponent",),
            ratio=partial(ratio, native="ipow"),
        )
        for degree, enclose, ratio in (
            (1, degree1, pow_linear_ratio_bounds),
            (2, degree2, pow_ratio_bounds),
            (3, degree3, pow_cubic_ratio_bounds),
        )
    ),
    hooks=CompositionHooks(
        partial(_fixed, native="ipow"),
        centered=partial(power_centered, native="ipow"),
        reciprocal_valid=partial(reciprocal_valid, native="ipow"),
        candidates=(("reciprocal_extrema", partial(reciprocal_extrema, native="ipow")),),
    ),
    value_range=integer_image,
)
