"""Composition registrations and capability predicates for built-in providers."""

from functools import partial

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.primitives.composition import CompositionFactory, Rule


def _jax(binding, name):
    from jnp_bounds.jax_enclosures import composition

    return composition.bind(binding, getattr(composition, name))


def _warp(binding, name):
    from jnp_bounds.warp_kernels import composition

    return composition.bind(binding, getattr(composition, name))


def _composition(name):
    return CompositionFactory(
        partial(_jax, name=name),
        partial(_warp, name=name),
    )


GENERIC = _composition("generic")
PATH = _composition("path")
QUADRATIC_PATH = (Rule(2, PATH),)
LOG = (Rule(2, _composition("log")),)
SOFTPLUS = (
    Rule(2, _composition("softplus_scalar"), (1,)),
    Rule(2, _composition("softplus_convex"), (2, 3)),
    Rule(2, PATH),
    Rule(3, _composition("softplus_cubic"), (1,)),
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
    Rule(2, _composition("reciprocal_extrema"), (1,), when=_reciprocal),
    Rule(2, _composition("reciprocal"), when=_reciprocal),
)
_CENTERED = Rule(2, _composition("centered"))
POWER = (
    *_RECIPROCAL,
    Rule(
        2,
        _composition("positive_power"),
        when=_positive_noninteger,
    ),
    _CENTERED,
)
INTEGER_POWER = (*_RECIPROCAL, _CENTERED)
