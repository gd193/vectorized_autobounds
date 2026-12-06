"""Composition registrations and capability predicates for built-in providers."""

from jnp_bounds.jax_enclosures import composition as jax_math
from jnp_bounds.primitive_constants.pow import inverse_parameters, validate
from jnp_bounds.primitives.composition import CompositionFactory, Rule

GENERIC = CompositionFactory(jax_math.generic)
PATH = CompositionFactory(jax_math.path, hook="path")
QUADRATIC_PATH = (Rule(2, PATH),)
LOG = (Rule(2, CompositionFactory(jax_math.log, hook="path", candidates=("centered",))),)
SHARP_SCALAR = CompositionFactory(jax_math.sharp_scalar, hook="stationary")


def _multivariate(dim):
    return dim > 1


def _wide(dim):
    return dim > 3


SOFTPLUS = (
    Rule(2, SHARP_SCALAR, (1,)),
    Rule(
        2,
        CompositionFactory(jax_math.softplus_convex, hook="path", candidates=("softplus_convex",)),
        (2, 3),
    ),
    Rule(2, PATH, _wide),
    Rule(3, CompositionFactory(jax_math.cubic), (1,)),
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
    Rule(2, SHARP_SCALAR, (1,), when=_reciprocal),
    Rule(
        2, CompositionFactory(jax_math.reciprocal, hook="reciprocal_valid"), _multivariate,
        when=_reciprocal,
    ),
)
_CENTERED = Rule(2, CompositionFactory(jax_math.centered, hook="centered"))
POWER = (
    *_RECIPROCAL,
    Rule(
        2,
        CompositionFactory(
            jax_math.positive_power,
            hook="centered",
            candidates=("inverse_map", "endpoint_curvature"),
        ),
        when=_positive_noninteger,
    ),
    _CENTERED,
)


def _nonnegative_integer(dtype, items):
    if len(items) != 1 or items[0][0] != "exponent":
        return False
    return validate(items[0][1], "ipow", dtype) >= 0


INTEGER_POWER = (
    *_RECIPROCAL,
    _CENTERED,
    Rule(
        lambda degree: degree > 3,
        CompositionFactory(
            jax_math.integer_power,
            has_warp=False,
            requires_scalar=False,
            needs_working_layout=False,
        ),
        when=_nonnegative_integer,
    ),
)
