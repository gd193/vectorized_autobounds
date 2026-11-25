"""Backend-neutral transfer rows for the catalog's built-in providers."""

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.primitives.composition import Rule

QUADRATIC_PATH = (Rule(2, "path"),)
LOG = (Rule(2, "path", ("centered",)),)
SOFTPLUS = (
    Rule(2, "path", ("softplus_scalar",), (1,)),
    Rule(2, "path", ("softplus_convex",), (2, 3), arithmetic="fast_then_checked"),
    Rule(2, "path"),
    Rule(3, "cubic", dimensions=(1,)),
)


def _reciprocal(dtype, items):
    return dict(items)["exponent"] == -1


def _positive_noninteger(dtype, items):
    params = dict(items)
    exponent, native = params["exponent"], params["native"]
    return (
        exponent > 0
        and not float(exponent).is_integer()
        and inverse_parameters(exponent, native, dtype) is not None
    )


_RECIPROCAL = (
    Rule(2, "reciprocal", ("reciprocal_extrema",), (1,), when=_reciprocal),
    Rule(2, "reciprocal", when=_reciprocal),
)
_CENTERED = Rule(2, "centered")
POWER = (
    *_RECIPROCAL,
    Rule(
        2,
        "centered",
        ("inverse_map", "endpoint_curvature"),
        when=_positive_noninteger,
    ),
    _CENTERED,
)
INTEGER_POWER = (*_RECIPROCAL, _CENTERED)
