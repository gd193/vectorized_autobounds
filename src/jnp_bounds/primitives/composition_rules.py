"""Backend-neutral transfer rows for the catalog's built-in providers."""

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.primitives.composition import Rule

QUADRATIC_PATH = (Rule(2, "path"),)
MONOTONE_PATH = (Rule(2, "path", layout="padded"),)
LOG = (Rule(2, "path", ("centered",), layout="padded"),)
SOFTPLUS = (
    Rule(2, "path", ("softplus_scalar",), (1,), "interval_top", pack_output=True),
    Rule(2, "path", ("softplus_convex",), (2, 3)),
    Rule(2, "path", minimum_dimension=4),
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
    Rule(2, "reciprocal", ("reciprocal_extrema",), (1,), "padded", when=_reciprocal),
    Rule(2, "reciprocal", layout="padded", when=_reciprocal),
)
_CENTERED = Rule(2, "centered", layout="padded")
POWER = (
    *_RECIPROCAL,
    Rule(
        2,
        "centered",
        ("inverse_map", "endpoint_curvature"),
        layout="padded",
        when=_positive_noninteger,
    ),
    _CENTERED,
)
INTEGER_POWER = (*_RECIPROCAL, _CENTERED)
