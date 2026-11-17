"""End-to-end taylor_bounds through Warp composition for every catalog primitive.

The scalar suite checks Warp enclosures and the unit suites check composition
stages; here the public API routes an affine -> primitive graph through
compose_enclosure. Containment is against native JAX at sample points, and the
Warp polynomial is compared with the JAX composition of the same math.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds as ab
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives import catalog
from tests._containment import ContainmentCheck
from tests._primitive_references import PRIMITIVES

pytestmark = pytest.mark.warp
jax.config.update("jax_enable_x64", True)

DIM, FEATURES = 2, 3
# Pre-activations span about [-3, 3]: turning points of every primitive's
# derivatives and swish's minimum lie inside. Positive-domain references
# shift them by their origin.
W = np.asarray([[1.25, -0.75, 0.5], [-0.5, 1.0, 1.5]])
BIAS = np.asarray([-0.25, 0.5, -1.25])


def _warp_degrees(primitive: str) -> list[int]:
    implementation = catalog.warp_implementation(catalog.get(PRIMITIVES[primitive].primitive))
    return sorted(spec.degree for spec in implementation.enclosures)


CASES = [(p, d) for p in sorted(PRIMITIVES) for d in _warp_degrees(p)]


def _build(primitive, degree, dtype, batched, implementation):
    spec = PRIMITIVES[primitive]
    native = spec.native
    w, bias = jnp.asarray(W, dtype), jnp.asarray(BIAS + spec.origin, dtype)
    forward = lambda x: native(jnp.dot(x, w, precision="highest") + bias)
    build = ab.taylor_bounds(
        forward,
        degree,
        composition_algorithm="generic",
        batched=batched,
        composition_implementation=implementation,
    )
    return forward, build


@pytest.mark.parametrize("primitive,degree", CASES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_warp_taylor_bounds_contain_native_and_match_jax(
    primitive, degree, dtype, batched, implementation
):
    forward, build = _build(primitive, degree, dtype, batched, implementation)
    _, reference_build = _build(primitive, degree, dtype, batched, "jax")
    if batched:
        centers = jnp.asarray([[-0.6, 0.4], [0.1, -0.2], [0.7, 0.8]], dtype)
        widths = jnp.asarray([[0.1], [0.4], [1.0]], dtype)
    else:
        centers, widths = jnp.asarray([0.2, -0.3], dtype), jnp.asarray(1.0, dtype)
    run = lambda b: jax.jit(lambda c, r: b(c, trust_region_size=r))(centers, widths)
    bound, reference = run(build), run(reference_build)

    polynomial, expected = bound.polynomial_enclosure, reference.polynomial_enclosure
    assert polynomial.dtype == dtype
    assert polynomial.real_coeffs.shape == expected.real_coeffs.shape
    # Same fixed coefficients up to composition rounding; same interval width
    # up to padding: Warp and JAX run the same composition math.
    eps = float(np.finfo(np.dtype(dtype)).eps)
    np.testing.assert_allclose(
        polynomial.real_coeffs, expected.real_coeffs, rtol=64 * eps, atol=64 * eps
    )
    lo, hi = (np.asarray(x) for x in ia.endpoints(polynomial.interval_coeffs))
    rlo, rhi = (np.asarray(x) for x in ia.endpoints(expected.interval_coeffs))
    scale = np.maximum(np.abs(rhi - rlo), np.maximum(np.abs(rlo), np.abs(rhi)))
    np.testing.assert_array_less(np.abs(hi - rhi), 1e-3 * scale + 64 * eps)
    np.testing.assert_array_less(np.abs(lo - rlo), 1e-3 * scale + 64 * eps)

    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda b, x: b(x))
    native = jax.jit(forward)
    signs = jnp.asarray([1.0, -1.0], dtype)
    for t in np.linspace(-0.5, 0.5, 11):
        points = centers + dtype(t) * widths * signs
        out_lo, out_hi = ia.endpoints(evaluate(bound, points))
        check.observe(
            np.asarray(out_lo),
            np.asarray(out_hi),
            np.asarray(native(points)),
            msg=f"{primitive} d={degree} {implementation} batched={batched} {dtype} t={t}",
        )
    check.finish()


@pytest.mark.parametrize("primitive", ["log"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_warp_bounds_are_nan_outside_the_domain(primitive, dtype, implementation):
    """Batched regions inside, touching and crossing the domain boundary: the
    invalid lanes are NaN in every coefficient, the valid lane is finite."""
    spec = PRIMITIVES[primitive]
    edge = float(spec.domain[0])
    centers = jnp.asarray([[edge + 1.0], [edge + 0.5], [edge + 0.25]], dtype)
    sizes = jnp.ones((3, 1), dtype)
    for degree in _warp_degrees(primitive):
        build = ab.taylor_bounds(
            spec.native,
            degree,
            composition_algorithm="generic",
            batched=True,
            composition_implementation=implementation,
        )
        polynomial = jax.jit(lambda c, r, build=build: build(c, trust_region_size=r))(
            centers, sizes
        ).polynomial_enclosure
        lo, hi = (np.asarray(x) for x in ia.endpoints(polynomial.interval_coeffs))
        values = [np.asarray(polynomial.real_coeffs), lo, hi]
        assert all(np.all(np.isfinite(v[:, 0])) for v in values), degree
        assert all(np.all(np.isnan(v[:, 1:])) for v in values), degree
