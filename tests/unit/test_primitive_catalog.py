"""Provider catalog contracts: single-backend providers, defaults, selection, parameters."""

import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation
from jnp_bounds.primitives import catalog
from jnp_bounds.types import Interval, MixedIntervalPolynomial


def scaled(center, region, *, scale):
    """f(x) = scale*x; its degree-1 enclosure is exact."""
    top = jnp.full_like(center, scale)
    return MixedIntervalPolynomial.create(
        jnp.expand_dims(scale * center, 0),
        ia.from_endpoints(top[None], top[None], like=region),
        dim=1,
    )


def negated(center, region, *, scale):
    return scaled(center, region, scale=-scale)


def _jax_only(enclosure):
    return JaxImplementation((JaxEnclosureSpec(1, enclosure, params=("scale",)),))


catalog.register(catalog.Provider("test_scale", "test/scale", jax=_jax_only(scaled)), default=True)
catalog.register(catalog.Provider("test_scale", "test/negated", jax=_jax_only(negated)))


def _compose(params, providers=None):
    arithmetic = TaylorEnclosureArithmetic(
        1, Interval(-jnp.ones(1, jnp.float32), jnp.ones(1, jnp.float32)), providers=providers
    )
    inner = MixedIntervalPolynomial.create(
        jnp.full((1, 1), 0.5, jnp.float32),
        Interval(jnp.ones((1, 1), jnp.float32), jnp.ones((1, 1), jnp.float32)),
        dim=1,
    )
    return arithmetic.get_elementwise_fun("test_scale", params=params)(inner)


@pytest.mark.parametrize("provider,sign", [(None, 1.0), ("test/negated", -1.0)])
def test_parameters_and_provider_selection_reach_the_enclosure(provider, sign):
    providers = None if provider is None else {"test_scale": provider}
    result = _compose((("scale", 2.0),), providers)
    np.testing.assert_array_equal(result.real_coeffs, [[sign]])
    lower, upper = (np.asarray(x) for x in ia.endpoints(result.interval_coeffs))
    assert lower[0, 0] <= 2.0 * sign <= upper[0, 0]


@pytest.mark.parametrize("params", [(), (("exponent", 2.0),), (("scale", 2.0), ("x", 1))])
def test_enclosure_parameters_must_match_exactly(params):
    with pytest.raises(NotImplementedError, match="parameters"):
        _compose(params)


def test_scalar_resolution_enforces_its_dtype():
    """A float32-only provider rejects float64 centers instead of computing in float64."""
    provider = catalog.Provider(
        "test_float32",
        "test/float32",
        jax=JaxImplementation(
            (JaxEnclosureSpec(1, scaled, dtypes=(np.float32,), params=("scale",)),)
        ),
    )
    with pytest.raises(NotImplementedError, match="float64"):
        catalog.jax_enclosure(provider, 1, np.float64, (("scale", 2.0),))
    enclosure = catalog.jax_enclosure(provider, 1, np.float32, (("scale", 2.0),))
    center = np.float64(0.5)
    with pytest.raises(TypeError, match="expects float32, got float64"):
        enclosure(center, Interval(center, center))


def test_jax_only_provider_has_no_warp_route():
    with pytest.raises(NotImplementedError, match="No warp composition for test_scale"):
        TaylorEnclosureArithmetic(
            1, Interval(-jnp.ones(1), jnp.ones(1)), composition_implementation="warp"
        ).get_elementwise_fun("test_scale", params=(("scale", 2.0),))(
            MixedIntervalPolynomial.create(
                jnp.zeros((1, 1)), Interval(jnp.ones((1, 1)), jnp.ones((1, 1))), dim=1
            )
        )


def test_registration_contracts():
    with pytest.raises(ValueError, match="implements no backend"):
        catalog.Provider("test_scale", "test/empty")
    with pytest.raises(ValueError, match="already registered"):
        catalog.register(catalog.Provider("test_scale", "test/scale", jax=_jax_only(scaled)))
    with pytest.raises(ValueError, match="Default provider already registered"):
        catalog.register(
            catalog.Provider("test_scale", "test/other", jax=_jax_only(scaled)), default=True
        )
    # The JAX-only default cannot be outgrown by a provider adding Warp.
    with pytest.raises(ValueError, match="cannot add a backend"):
        catalog.register(catalog.Provider("test_scale", "test/warp", warp=lambda: None))
    with pytest.raises(ValueError, match="Unknown provider"):
        catalog.providers({"test_scale": "test/missing"})
    assert catalog.providers({"test_scale": "test/negated"}) == (("test_scale", "test/negated"),)
