"""Composition strategy and implementation configuration tests."""

from itertools import pairwise
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from mpmath import mp

from jnp_bounds import autobounds
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.enclosure_arithmetic import (
    TaylorEnclosureArithmetic,
)
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.primitives import catalog, dispatch
from jnp_bounds.types import (
    Interval,
    MidpointRadius,
    MixedIntervalPolynomial,
    ScalarRadius,
)
from tests._containment import ContainmentCheck
from tests._helpers import polynomial
from tests._primitive_cases import settings
from tests._primitive_references import PRIMITIVES

_RECIPROCAL = settings()["reciprocal_composition"]
_RECIPROCAL_BACKENDS = [
    ("jax", False),
    ("jax", True),
    pytest.param("warp", True, marks=pytest.mark.warp),
]
_BACKENDS = [
    "jax",
    pytest.param("warp", marks=pytest.mark.warp),
]
_STORAGE = {"endpoints": Interval, "midpoint_radius": MidpointRadius, "scalar_radius": ScalarRadius}
_RECIPROCAL_NATIVE = {
    "pow": PRIMITIVES["pow_m1"].native,
    "reciprocal": PRIMITIVES["reciprocal"].native,
}


@pytest.fixture(params=_BACKENDS)
def implementation(request):
    backend = request.param
    if backend != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    return backend


def _reciprocal_composer(implementation, native="reciprocal", *, region=None, compiled=True):
    """Preserve either captured-region or runtime-region composition contexts."""

    def for_region(region):
        return TaylorEnclosureArithmetic(
            2,
            region,
            composition_algorithm="specialized",
            composition_implementation=implementation,
        ).get_elementwise_fun("pow", params=(("exponent", -1.0), ("native", native)))

    compose = (
        for_region(region)
        if region is not None
        else lambda inner, region: for_region(region)(inner)
    )
    return jax.jit(compose) if compiled else compose


def _reciprocal_optimum(c, g, lower, upper, zl, zh):
    """Independent real oracle: differentiate the rational quotient in z."""

    def extrema(a):
        candidates = [zl, zh]
        # Numerator of d/dz [(g²-c*a+g*a*z)/(c²*(c+g*z+a*z²))].
        p, q, r = -g * a * a, -2 * a * (g * g - c * a), g * (2 * c * a - g * g)
        if p:
            discriminant = q * q - 4 * p * r
            candidates.extend(
                ((-q - mp.sqrt(discriminant)) / (2 * p), (-q + mp.sqrt(discriminant)) / (2 * p))
            )
        elif q:
            candidates.append(-r / q)
        candidates = [z for z in candidates if zl <= z <= zh]
        values = [
            (g * g - c * a + g * a * z) / (c * c * (c + g * z + a * z * z)) for z in candidates
        ]
        return min(values), max(values), candidates

    low, _, low_points = extrema(upper)
    _, high, high_points = extrema(lower)
    return low, high, low_points + high_points


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("native", ["pow", "reciprocal"])
@pytest.mark.parametrize("implementation,compiled", _RECIPROCAL_BACKENDS)
def test_specialized_reciprocal_optimal_quadratic(dtype, native, implementation, compiled):
    """Sharp real coefficient hull versus stored-input high-precision oracle.

    Floating output endpoints must contain that hull under the shared numerical
    policy; the separate sharpness comparison allows operation-rounding error.
    The singleton-domain case checks the chosen continuous quotient limit;
    a point-domain enclosure alone does not uniquely constrain its top term.
    """

    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    compose = _reciprocal_composer(implementation, native, compiled=compiled)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    native_fun = _RECIPROCAL_NATIVE[native]
    eps = np.finfo(np.dtype(dtype)).eps
    with mp.workdps(120):
        for index, case in enumerate(_RECIPROCAL["cases"]):
            stored = np.asarray(case, dtype=np.dtype(dtype))
            c, g, al, au, zl, zh = (mp.mpf(float(x)) for x in stored)
            inner = MixedIntervalPolynomial(
                jnp.asarray(stored[:2, None]),
                Interval(jnp.asarray(stored[2:3, None]), jnp.asarray(stored[3:4, None])),
                dim=1,
            )
            region = Interval(jnp.asarray(stored[4:5]), jnp.asarray(stored[5:6]))
            out = compose(inner, region)
            lo, hi = (np.asarray(x)[0, 0] for x in ia.endpoints(out.interval_coeffs))
            assert out.num_real_coeffs == 2 and out.num_interval_coeffs == 1
            assert out.dtype == dtype and np.isfinite([lo, hi]).all()
            best_lo, best_hi, critical = _reciprocal_optimum(c, g, al, au, zl, zh)
            check.observe(
                np.array([lo, lo]),
                np.array([hi, hi]),
                np.array([best_lo, best_hi], object),
                msg=f"{implementation} {native} {dtype} case={index} optimal hull",
            )
            scale = max(1.0, abs(float(best_lo)), abs(float(best_hi)))
            np.testing.assert_allclose(
                [lo, hi], [float(best_lo), float(best_hi)], rtol=128 * eps, atol=128 * eps * scale
            )
            points = critical + [zl + (zh - zl) * mp.mpf(k) / 16 for k in range(17)]
            truth = [
                (g * g - c * a + g * a * z) / (c * c * (c + g * z + a * z * z))
                for a in (al, (al + au) / 2, au)
                for z in points
            ]
            check.observe(
                np.full(len(truth), lo),
                np.full(len(truth), hi),
                truth,
                msg=f"{implementation} {native} {dtype} case={index} sampled quotient",
            )
            expected = jax.jvp(native_fun, (jnp.asarray(stored[0]),), (jnp.asarray(stored[1]),))
            np.testing.assert_array_equal(out.real_coeffs[0, 0], expected[0])
            np.testing.assert_allclose(out.real_coeffs[1, 0], expected[1], rtol=8 * eps, atol=0)
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
def test_specialized_reciprocal_rejects_quadratic_family_poles(dtype, implementation, dim):

    compose = _reciprocal_composer(implementation)
    for sign in (-1, 1):
        for case in _RECIPROCAL["invalid_cases"]:
            c, g, al, au, zl, zh = case
            zero = jnp.zeros((dim * (dim + 1) // 2, 1), dtype)
            inner = MixedIntervalPolynomial(
                jnp.pad(jnp.asarray([[sign * c], [sign * g]], dtype), ((0, dim - 1), (0, 0))),
                Interval(
                    zero.at[0, 0].set(min(sign * al, sign * au)),
                    zero.at[0, 0].set(max(sign * al, sign * au)),
                ),
                dim=dim,
            )
            out = compose(inner, Interval(jnp.full(dim, zl, dtype), jnp.full(dim, zh, dtype)))
            assert np.isnan(ia.lower(out.interval_coeffs)).all()
            assert np.isnan(ia.upper(out.interval_coeffs)).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "representation,affine",
    [
        ("endpoints", False),
        ("midpoint_radius", False),
        ("scalar_radius", False),
        ("endpoints", True),
    ],
)
def test_specialized_reciprocal_batch_and_storage(dtype, implementation, representation, affine):

    kind = _STORAGE[representation]
    centers = jnp.asarray([[2, -2, 2], [-2, 2, -2]], dtype)
    real = jnp.stack((centers, jnp.full_like(centers, 0.25)))
    n = 0 if affine else 1
    top = ia.from_endpoints(
        jnp.full((n, 2, 3), -0.1, dtype), jnp.full((n, 2, 3), 0.1, dtype), like=kind
    )
    inner = MixedIntervalPolynomial(real, top, dim=1)
    region = ia.from_endpoints(jnp.asarray([-0.5], dtype), jnp.asarray([0.5], dtype), like=kind)
    out = _reciprocal_composer(implementation, region=region)(inner)
    assert isinstance(out.interval_coeffs, kind)
    assert out.real_coeffs.shape == (2, 2, 3) and out.interval_coeffs.shape == (1, 2, 3)
    assert out.dtype == dtype
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for z in (-0.5, -0.125, 0, 0.25, 0.5):
        lo, hi = ia.endpoints(ipoly.eval(out, jnp.asarray([z], dtype)))
        for a in (0,) if affine else (-0.1, 0, 0.1):
            value = centers + dtype(z) * real[1] + dtype(a) * dtype(z) ** 2
            check.observe(
                lo,
                hi,
                jnp.reciprocal(value),
                msg=f"{implementation} {representation} affine={affine} z={z} a={a}",
            )
    check.finish()


@pytest.mark.parametrize("dim", [2, 3])
def test_reciprocal_restricted_actual_range(dim, implementation):
    """Only actual values must avoid zero; the auxiliary linear family may cross it."""
    real = (
        jnp.zeros((dim + 1, 2)).at[0].set(jnp.array([1.0, -1.0])).at[1].set(jnp.array([2.0, -2.0]))
    )
    top = jnp.zeros((dim * (dim + 1) // 2, 2)).at[0].set(real[1])
    inner = MixedIntervalPolynomial(real, Interval(top, top), dim=dim)
    region = Interval(-jnp.ones(dim), jnp.ones(dim))
    compose = jax.jit(
        TaylorEnclosureArithmetic(
            2,
            region,
            composition_algorithm="specialized",
            composition_implementation=implementation,
        ).get_elementwise_fun("pow", params=PRIMITIVES["reciprocal"].params)
    )
    actual = Interval(jnp.array([0.5, -5.0]), jnp.array([5.0, -0.5]))
    out = compose(inner, actual)
    assert np.isfinite(ia.lower(out.interval_coeffs)).all()
    invalid = compose(inner, Interval(jnp.array([6.0, -7.0]), jnp.array([7.0, -6.0])))
    np.testing.assert_array_equal(invalid.real_coeffs, out.real_coeffs)
    assert np.isnan(ia.lower(invalid.interval_coeffs)).all()


@pytest.mark.parametrize("vector_axis", [None, 0])
def test_quadratic_storage_preserves_independent_queries(vector_axis):
    """Compact storage must retain independent widths when queries are not grouped."""
    real = jnp.array([[2.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    radius = jnp.broadcast_to(jnp.array([[0.01, 0.5]]), (3, 2) if vector_axis is None else (1, 2))
    top = ScalarRadius(jnp.zeros((3, 2)), radius, vector_axis=vector_axis)
    compose = _reciprocal_composer("jax", region=Interval(-jnp.ones(2) / 8, jnp.ones(2) / 8))
    compact = compose(MixedIntervalPolynomial(real, top, dim=2)).interval_coeffs
    dense = compose(MixedIntervalPolynomial(real, ia.convert(top, Interval), dim=2)).interval_coeffs
    expected = ia.scalar_radius_compact(ia.convert(dense, MidpointRadius), vector_axis=vector_axis)
    assert compact.vector_axis == expected.vector_axis
    np.testing.assert_array_equal(compact.radius, expected.radius)


@pytest.mark.parametrize(
    "degree,dim,exponent,native",
    [
        (1, 1, -1.0, "pow"),
        (3, 1, -1.0, "pow"),
        (3, 1, 0.5, "pow"),
        (1, 1, 0.5, "sqrt"),
    ],
)
def test_specialized_power_declines_other_degrees(degree, dim, exponent, native):
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache

    n = dim_degree_to_coeff_len_cache[dim, degree - 1]
    total = dim_degree_to_coeff_len_cache[dim, degree]
    inner = MixedIntervalPolynomial(
        jnp.ones((n, 1)), Interval(jnp.zeros((total - n, 1)), jnp.zeros((total - n, 1))), dim=dim
    )
    params = (("exponent", exponent), ("native", native))
    selected = dispatch.plan("pow", inner, dispatch.Selection(degree, dim, "specialized"), params)
    generic = dispatch.plan("pow", inner, dispatch.Selection(degree, dim, "generic"), params)
    assert selected.composition == generic.composition


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("native", ["pow", "reciprocal"])
def test_specialized_reciprocal_chain_reaches_local_box_limit(dtype, native, implementation):
    """Sharper composition postpones narrow-box failure, while retaining the pole.

    The real double reciprocal is the identity. Its quadratic interval state
    loses dependence: radius .5 permits a pole at step3, radius .1 at step25.
    """

    forward = _RECIPROCAL_NATIVE[native]
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for radius, first_pole in ((0.5, 3), (0.1, 25)):
        region = Interval(jnp.asarray([-radius], dtype), jnp.asarray([radius], dtype))
        step = _reciprocal_composer(implementation, native, region=region)
        inner = MixedIntervalPolynomial(
            jnp.asarray([[1], [1]], dtype),
            Interval(jnp.zeros((1, 1), dtype), jnp.zeros((1, 1), dtype)),
            dim=1,
        )
        points = jnp.linspace(-radius, radius, 17, dtype=dtype)[:, None]
        evaluate = jax.jit(jax.vmap(lambda p, z: ipoly.eval(p, z), in_axes=(None, 0)))
        reference = 1 + points
        center, gradient = jnp.asarray(1, dtype), jnp.asarray(1, dtype)
        for depth in range(1, first_pole + 1):
            inner = step(inner)
            reference = forward(reference)
            center, gradient = jax.jvp(forward, (center,), (gradient,))
            np.testing.assert_array_equal(inner.real_coeffs[:, 0], jnp.stack((center, gradient)))
            if depth == first_pole:
                assert np.isnan(ia.lower(inner.interval_coeffs)).all()
                assert np.isnan(ia.upper(inner.interval_coeffs)).all()
            else:
                assert np.isfinite(ia.lower(inner.interval_coeffs)).all()
                assert np.isfinite(ia.upper(inner.interval_coeffs)).all()
                if depth in (1, 2, 8, 16, 24):
                    lo, hi = ia.endpoints(evaluate(inner, points))
                    check.observe(
                        lo,
                        hi,
                        reference,
                        msg=f"{implementation} {native} radius={radius} depth={depth}",
                    )
    check.finish()


@pytest.mark.parametrize(
    "dim,dtype,c,g,a",
    [
        (1, jnp.float32, 1e20, 1e20, 0),
        (1, jnp.float64, 1e200, 1e200, 0),
        (1, jnp.float32, 1e-20, 1e-20, 0),
        (1, jnp.float64, 1e-200, 1e-200, 0),
        (1, jnp.float32, 1e-15, 0, -1e-30),
        (1, jnp.float64, 1e-150, 0, -1e-200),
        (2, jnp.float32, 1, 1e-20, 0),
        (3, jnp.float32, 1, 1e-20, 0),
    ],
)
@pytest.mark.parametrize("native", ["pow", "reciprocal"])
def test_specialized_reciprocal_reports_unsafe_intermediate_products(
    dim, dtype, c, g, a, native, implementation
):
    """Normal inputs do not ensure normal intermediate products or native AD.

    Underflowed squares/products can turn a necessary remainder into zero;
    inverse input scales can overflow the native fixed slope. These inputs are
    explicitly unsupported by the extrema calculation. The shared grouped
    transfer can bound the univariate zero-gradient case using normal intermediates.
    """

    region = Interval(jnp.full(dim, -0.5, dtype), jnp.full(dim, 0.5, dtype))
    compose = _reciprocal_composer(implementation, native, region=region)
    forward = _RECIPROCAL_NATIVE[native]
    # Match the full composer's compilation context. GPU eager float-pow can
    # differ by one ULP from its compiled reciprocal simplification at extremes.
    reference = jax.jit(lambda center, slope: jax.jvp(forward, (center,), (slope,)))
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for sign in (-1, 1):
        center, slope, curvature = (jnp.asarray(sign * v, dtype) for v in (c, g, a))
        inner = MixedIntervalPolynomial(
            jnp.concatenate((center[None], jnp.full(dim, slope)))[:, None],
            ia.from_point(jnp.full((dim * (dim + 1) // 2, 1), curvature)),
            dim=dim,
        )
        out = compose(inner)
        expected = reference(center, slope)
        np.testing.assert_array_equal(
            out.real_coeffs[:, 0], jnp.concatenate((expected[0][None], jnp.full(dim, expected[1])))
        )
        lower, upper = ia.endpoints(out.interval_coeffs)
        if dim == 1 and g == 0:
            # The shared grouped node avoids the underflowed product c*a.
            # At g=0 the exact-real normalized residual is -a/(c*(c+a*z²)).
            # Its extrema on this interval occur at z²=0 and z²=1/4.
            with mp.workdps(120):
                c_stored, a_stored = (mp.mpf(float(value)) for value in (center, curvature))
                truth = [
                    -a_stored / (c_stored * (c_stored + a_stored * t))
                    for t in (mp.mpf(0), mp.mpf(1) / 4)
                ]
                check.observe(lower[0, 0], upper[0, 0], truth[0], msg="reciprocal at center")
                check.observe(lower[0, 0], upper[0, 0], truth[1], msg="reciprocal at endpoint")
        else:
            assert np.isnan(lower).all()
            assert np.isnan(upper).all()
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_specialized_formula_and_upper_cap(dtype):
    from jnp_bounds.jax_enclosures.composition import nodes
    from jnp_bounds.jax_enclosures.composition.parts import parts
    from jnp_bounds.jax_enclosures.primitives.softplus.candidates import softplus_scalar
    from tests._helpers import assert_close

    inner = MixedIntervalPolynomial(
        jnp.array([[0.0, 0.0], [2.0, 2.0]], dtype),
        Interval(
            jnp.array([[-1.0, 1.0]], dtype),
            jnp.array([[-0.5, 2.0]], dtype),
        ),
        dim=1,
    )
    outer = MixedIntervalPolynomial(
        jnp.array([[0.0, 0.0], [0.5, 0.5]], dtype),
        Interval(jnp.array([[0.125, 0.125]], dtype), jnp.array([[0.125, 0.125]], dtype)),
        dim=1,
    )
    region = Interval(jnp.array([0.0], dtype), jnp.array([1.0], dtype))
    prepared = parts(inner, region, None, degree=2, specialized=True)

    def enclose(center, domain, degree):
        return MixedIntervalPolynomial(
            jnp.array([0, 0.5], dtype),
            ia.from_endpoints(outer.interval_coeffs.lower[:, 0], outer.interval_coeffs.upper[:, 0]),
            dim=1,
        )

    out = softplus_scalar(prepared, enclose, outer.real_coeffs)
    expected_lower = np.asarray([-0.375, 1.0], dtype=np.dtype(dtype))
    # First state selects UT=.25; second selects UC=2.5 rather than UT=3.
    expected_upper = np.asarray([0.25, 2.5], dtype=np.dtype(dtype))
    assert_close(np.asarray(out.lower[0]), expected_lower, n_ulp=8, dtype=np.dtype(dtype))
    assert_close(np.asarray(out.upper[0]), expected_upper, n_ulp=8, dtype=np.dtype(dtype))
    result = MixedIntervalPolynomial(
        nodes.fixed(outer.real_coeffs, prepared, 2), out, dim=inner.dim
    )
    assert result.dtype == np.dtype(dtype)
    assert (result.num_real_coeffs, result.num_interval_coeffs) == (2, 1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_secant_limits(dtype):
    """Audit the new scalar operation against real Softplus, using shared ULP policy."""

    from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import softplus_secant

    maximum = np.finfo(np.dtype(dtype)).max
    x = jnp.asarray([-110, 0, 0, -40, 40, -maximum, -2, 2], dtype)
    y = jnp.asarray([-10, 100, 0, -40, 40, maximum, -2, 2], dtype)
    y = y.at[-2:].set(jnp.nextafter(y[-2:], jnp.full((2,), jnp.inf, dtype)))
    value = jax.jit(softplus_secant)(x, y)
    np.testing.assert_array_equal(value, jax.jit(softplus_secant)(y, x))
    assert np.all((np.asarray(value) >= 0) & (np.asarray(value) <= 1))
    with mp.workdps(400):
        truth = []
        for a, b in zip(np.asarray(x).tolist(), np.asarray(y).tolist(), strict=True):
            a, b = mp.mpf(a), mp.mpf(b)
            sp = lambda t: max(t, 0) + mp.log1p(mp.exp(-abs(t)))
            truth.append((sp(b) - sp(a)) / (b - a) if a != b else 1 / (1 + mp.exp(-a)))
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        check.observe(value, value, truth, msg="Softplus secant point accuracy")
    check.finish()


def test_specialized_cap_avoids_square_first_overflow():
    from jnp_bounds.jax_enclosures.composition.parts import parts
    from jnp_bounds.jax_enclosures.primitives.softplus.candidates import softplus_scalar

    dtype = jnp.float32
    g = jnp.asarray(2.0**66, dtype)
    inner = MixedIntervalPolynomial(
        jnp.stack((jnp.zeros(1, dtype=dtype), g[None])),
        Interval(jnp.zeros((1, 1), dtype), jnp.zeros((1, 1), dtype)),
        dim=1,
    )
    outer = MixedIntervalPolynomial(
        jnp.array([[0.0], [0.5]], dtype),
        Interval(jnp.zeros((1, 1), dtype), jnp.full((1, 1), 2.0**-10, dtype)),
        dim=1,
    )
    region = Interval(jnp.zeros(1, dtype), jnp.zeros(1, dtype))
    prepared = parts(inner, region, None, degree=2, specialized=True)

    def enclose(center, domain, degree):
        return MixedIntervalPolynomial(
            jnp.array([0, 0.5], dtype),
            ia.from_endpoints(outer.interval_coeffs.lower[:, 0], outer.interval_coeffs.upper[:, 0]),
            dim=1,
        )

    out = softplus_scalar(prepared, enclose, outer.real_coeffs)
    expected = np.float64(2.0**-10) * np.float64(2.0**66) ** 2
    assert np.isfinite(np.asarray(out.upper)).all()
    assert float(out.upper[0, 0]) >= expected


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_specialized_dispatch_and_growth(dim):
    region = Interval(-jnp.ones(dim), jnp.ones(dim))
    generic = TaylorEnclosureArithmetic(2, region, composition_algorithm="generic")
    cheap = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    n = dim * (dim + 1) // 2
    inner = MixedIntervalPolynomial(
        jnp.concatenate((jnp.array([[0.3]]), jnp.ones((dim, 1)))),
        Interval(jnp.full((n, 1), 512.0), jnp.full((n, 1), 513.0)),
        dim=dim,
    )
    a = cheap.get_elementwise_fun("softplus")(inner, None)
    b = generic.get_elementwise_fun("softplus")(inner, None)
    assert float(a.interval_coeffs.upper[0, 0]) < float(b.interval_coeffs.upper[0, 0]) / 10
    np.testing.assert_array_equal(a.real_coeffs, b.real_coeffs)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("affine", [False, True])
def test_specialized_elemental_evaluation_count(dim, affine, monkeypatch):
    from dataclasses import replace

    from jnp_bounds.primitives import catalog

    source = catalog.get("softplus")
    spec = source.jax.spec(2)
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return spec.enclosure(*args, **kwargs)

    implementation = replace(source.jax, enclosures=(replace(spec, enclosure=counted),))
    provider = replace(
        source,
        id="test/softplus-count",
        jax=implementation,
        warp=None,
        compositions=tuple(row for row in source.compositions if row.degree == 2),
    )
    monkeypatch.setattr(catalog, "_providers", dict(catalog._providers))
    catalog.register(provider)

    region = Interval(jnp.full((dim,), 0.5), jnp.ones(dim))
    n = 0 if affine else dim * (dim + 1) // 2
    batch = (1,) if dim == 1 else (2, 3)
    if dim > 1:
        region = Interval(jnp.full((dim, 3), 0.5), jnp.ones((dim, 3)))
    arithmetic = TaylorEnclosureArithmetic(
        2, region, composition_algorithm="specialized", providers={"softplus": provider.id}
    )
    inner = MixedIntervalPolynomial(
        jnp.concatenate((jnp.zeros((1, *batch)), jnp.ones((dim, *batch)))),
        Interval(jnp.full((n, *batch), -2.0), jnp.full((n, *batch), -2.0)),
        dim=dim,
    )
    # An optional full-path range must not replace the linear-path domain.
    supplied = Interval(jnp.array([-100.0]), jnp.array([100.0]))
    result = arithmetic.get_elementwise_fun("softplus")(inner, supplied)
    # Sharp scalar composition uses pointwise ratios without an elemental enclosure.
    assert calls == (0 if dim == 1 else 1)
    if dim > 1:
        without_hint = arithmetic.get_elementwise_fun("softplus")(inner)
        jax.tree.map(np.testing.assert_array_equal, result, without_hint)
        assert result.num_real_coeffs == dim + 1
        assert result.num_interval_coeffs == dim * (dim + 1) // 2


@pytest.mark.parametrize("primitive", ["sin", "cos", "tanh", "sigmoid", "swish", "gelu"])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("case", ["signed", "interval_top", "zero_linear", "affine"])
def test_quadratic_transfer_coefficients_are_radius_free(primitive, dim, case):
    """The transfer envelope is C*gamma*|g_i*g_j| + L*max|A_ij|.

    Generic expansion instead introduces terms proportional to A**2*r**2.
    """
    axes, pairs = quadratic_layout(dim)
    g = np.array([1.5, -2.0, 0.75][:dim]) * (case != "zero_linear")
    n = 0 if case == "affine" else len(pairs)
    a_lo = np.array([-3.0, 1.0, -0.5, 2.0, -1.25, 0.25][:n])
    a_hi = a_lo + (0.5 if case == "interval_top" else 0.0)
    inner = MixedIntervalPolynomial(
        jnp.asarray(np.concatenate(([0.7], g[list(axes)]))[:, None]),
        Interval(jnp.asarray(a_lo[:, None]), jnp.asarray(a_hi[:, None])),
        dim=dim,
    )
    i, j = (np.asarray(x) for x in zip(*pairs, strict=False))
    a_max = np.maximum(np.abs(a_lo), np.abs(a_hi)) if n else np.zeros(len(pairs))
    # Conservative global derivative bounds retain margin for the sharper
    # primitive constants and their existing floating-point ratio padding.
    lipschitz, curvature = {
        "sigmoid": (0.25, 0.125),
        "swish": (1.1, 0.5),
        "gelu": (1.129, 0.5),
    }.get(primitive, (1.0, 0.5))
    bound = np.where(i == j, 1, 2) * np.abs(g[i] * g[j]) * curvature + lipschitz * a_max
    for radius in (1e-2, 1.0, 1e2, 1e4):
        region = Interval(jnp.full((dim,), -radius), jnp.full((dim,), radius))
        out = TaylorEnclosureArithmetic(
            2, region, composition_algorithm="specialized"
        ).get_elementwise_fun(primitive)(inner)
        top = np.maximum(np.abs(out.interval_coeffs.lower), np.abs(out.interval_coeffs.upper))
        assert np.all(top[:, 0] <= bound * (1 + 1e-12) + 1e-300), (radius, top[:, 0], bound)
    if case == "signed" and (primitive in ("sin", "cos") or dim == 1):
        generic = TaylorEnclosureArithmetic(
            2, region, composition_algorithm="generic"
        ).get_elementwise_fun(primitive)(inner)
        assert np.max(np.abs(generic.interval_coeffs.upper)) > 1e3 * np.max(bound)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "sequence,algorithm,dim",
    [
        (("exp",), "specialized", 3),
        (("tanh",), "specialized", 1),
        (("sigmoid",), "specialized", 1),
        (("swish",), "specialized", 1),
        (("gelu",), "specialized", 1),
        (("softplus",), "specialized", 1),
        (("softplus", "tanh"), "specialized", 1),
        (("softplus", "sigmoid"), "specialized", 1),
        (("softplus", "tanh"), "specialized", 2),
        (("softplus", "tanh"), "specialized", 3),
        (("swish", "gelu"), "specialized", 1),
        (("swish", "gelu"), "specialized", 3),
    ],
)
def test_nonlinear_chains_do_not_amplify_quadratic_coefficients(
    dtype, sequence, algorithm, dim, implementation
):
    """Native, unscaled activation chains on [-4,4]^dim, without initial uncertainty.

    This is sampled evidence against native JAX forward evaluation and forward
    AD, alongside a coefficient-growth regression; it is not a proof of validity.
    The generic Softplus and tanh compositions overflow on these same inputs.
    """

    from jnp_bounds import intermediate_enclosures as rules
    from jnp_bounds.primitives.bindings import Binding
    from jnp_bounds.types import IntermediateEnclosure

    contracting = sequence == ("exp",)
    radius = 2.0 if contracting else 4.0
    axes, pairs = quadratic_layout(dim)
    g = jnp.asarray((-1.0) ** np.arange(dim), dtype) / dim
    region = Interval(jnp.full((dim,), -radius, dtype), jnp.full((dim,), radius, dtype))
    arithmetic = TaylorEnclosureArithmetic(
        2, region, composition_algorithm=algorithm, composition_implementation=implementation
    )
    steps = {
        name: jax.jit(rules._elementwise_pushforward_fun(arithmetic, Binding(name)))
        for name in sequence
    }
    native = {name: PRIMITIVES[name].native for name in sequence}
    if contracting:
        native["exp"] = jax.jit(lambda x: 0.5 - 0.5 * jnp.exp(x))
    inner = MixedIntervalPolynomial(
        jnp.concatenate((jnp.array([0.0 if contracting else 0.3], dtype), g[jnp.asarray(axes)]))[
            :, None
        ],
        Interval(jnp.zeros((len(pairs), 1), dtype), jnp.zeros((len(pairs), 1), dtype)),
        dim=dim,
    )
    points = jnp.linspace(-radius, radius, 65, dtype=dtype)[:, None] * jnp.sign(g)[None]
    evaluate = jax.jit(jax.vmap(lambda p, z: ipoly.eval(p, z), in_axes=(None, 0)))
    reference = inner.real_coeffs[0] + (points @ g)[:, None]
    center, slope = inner.real_coeffs[0, 0], jnp.array(1.0, dtype)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    long_chain = set(sequence) <= {"swish", "gelu"}
    value = IntermediateEnclosure(inner, arithmetic.value_range(inner))
    transfer = rules.pushforward_funs(arithmetic)
    scale, bias = (
        rules.constant_intermediate_enclosure(jnp.array(x, dtype), dim=dim) for x in (-0.5, 0.5)
    )
    plateau = previous_magnitude = None
    for depth in range(1, 129 if long_chain else 17):
        name = sequence[(depth - 1) % len(sequence)]
        value = steps[name](value)[0]
        if contracting:
            value = transfer[jax.lax.mul_p](value, scale)[0]
            value = transfer[jax.lax.add_p](value, bias)[0]
            assert float(ia.upper(value.trust_region)[0]) <= 0.501
        inner = value.enclosure
        reference = native[name](reference)
        center, slope = jax.jvp(native[name], (center,), (slope,))
        assert np.all(np.isfinite(ia.lower(inner.interval_coeffs)))
        assert np.all(np.isfinite(ia.upper(inner.interval_coeffs)))
        # All these native chains stay below this conservative envelope. Their
        # generic polynomial expansions can grow by hundreds of orders instead.
        assert np.max(np.abs(ia.lower(inner.interval_coeffs))) < 8
        assert np.max(np.abs(ia.upper(inner.interval_coeffs))) < 8
        magnitude = np.max(
            np.maximum(abs(ia.lower(inner.interval_coeffs)), abs(ia.upper(inner.interval_coeffs)))
        )
        if contracting and depth >= 6:
            assert magnitude < previous_magnitude
        previous_magnitude = magnitude
        if long_chain and depth == 32:
            plateau = magnitude
        if long_chain and depth > 32:
            # Pure unscaled SiLU/GELU chains settle as their linear paths tend
            # to zero. This checks a plateau, without requiring contraction.
            assert magnitude <= 1.01 * plateau
        # Later contracting-exp depths check width only: native cancellation
        # misses are retained in test_exp_composition_native_cancellation_limit.
        if depth in (1, 2, 4, 8, 16, 32, 64, 128) and not (contracting and depth > 8):
            np.testing.assert_array_equal(inner.real_coeffs[0, 0], center)
            # Forward AD and fixed-coefficient propagation may multiply in a
            # different order; compare their native floating-point accuracy.
            eps = np.finfo(np.dtype(dtype)).eps
            np.testing.assert_allclose(
                inner.real_coeffs[1:, 0], slope * g[jnp.asarray(axes)], rtol=8 * eps, atol=0
            )
            lower, upper = ia.endpoints(evaluate(inner, points))
            check.observe(lower, upper, reference, msg=f"{sequence} {dtype} depth={depth}")
    if contracting:
        assert magnitude < 0.001
    check.finish()


@pytest.mark.parametrize("primitive", ["swish", "gelu"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
def test_bounded_gate_secant_range(primitive, dtype, compiled):
    """The structural cap encloses secants, rather than all span derivatives."""

    from jnp_bounds.jax_enclosures.composition.nodes import bounded_gate_secant_range
    from jnp_bounds.primitive_constants.gelu import _GELU_HESSIAN_PEAK

    k = 0.25 if primitive == "swish" else _GELU_HESSIAN_PEAK
    c = np.dtype(dtype).type(0.3)
    neighbor = np.nextafter(c, np.dtype(dtype).type(np.inf))
    pairs = jnp.asarray(
        [
            (0, 0),
            (8, 1e-8),
            (40, 1e-8),
            (-8, -1e-8),
            (-40, -1e-8),
            (8, 0.1),
            (-8, -0.1),
            (c, c),
            (neighbor, c),
            (-neighbor, -c),
            (-120, -4),
            (120, 4),
        ],
        dtype,
    )
    u, v = pairs.T

    def enclose(u, v):
        return bounded_gate_secant_range(Interval(v, v), Interval(u, u), derivative_upper=k)

    bound = (jax.jit(enclose) if compiled else enclose)(u, v)
    spec = PRIMITIVES[primitive]
    with mp.workdps(140):
        truth = []
        for a, b in np.asarray(pairs).tolist():
            a, b = mp.mpf(a), mp.mpf(b)
            truth.append(spec.difference(b, a) / (a - b) if a != b else spec.coefficients(b)[1])
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        check.observe(
            ia.lower(bound), ia.upper(bound), truth, msg=f"{primitive} cap {dtype} jit={compiled}"
        )
        # At v=0, the quotient equals h(u) <= 1 even when f'(u)>1.
        zero = jnp.zeros(1, dtype)
        peak = jnp.asarray([1.5 if primitive == "gelu" else 2.4], dtype)
        special = enclose(peak, zero)
        assert float(ia.upper(special)[0]) == 1
        assert spec.coefficients(mp.mpf(float(peak[0])))[1] > 1
    check.finish()


@pytest.mark.parametrize("primitive", ["tanh", "sigmoid", "swish", "gelu", "reciprocal"])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius", "scalar_radius"])
@pytest.mark.parametrize("affine", [False, True])
def test_quadratic_transfer_dimension_four_and_batch_layout(primitive, representation, affine):
    """JAX transfers support arbitrary dimension and trailing batch axes."""

    spec = PRIMITIVES[primitive]
    kind = _STORAGE[representation]
    dim, shape = 4, (2, 3)
    axes, pairs = quadratic_layout(dim)
    region = ia.convert(Interval(-jnp.ones(dim), jnp.ones(dim)), kind if affine else Interval)
    g = jnp.asarray([1.0, -0.5, 0.25, -0.125])
    real = jnp.broadcast_to(
        jnp.r_[0.3 + spec.origin, g[jnp.asarray(axes)]][:, None, None], (5, *shape)
    )
    n = 0 if affine else len(pairs)
    top = ia.convert(Interval(jnp.full((n, *shape), -0.1), jnp.full((n, *shape), 0.1)), kind)
    inner = MixedIntervalPolynomial(real, top, dim=dim)
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    compose = jax.jit(arithmetic.get_elementwise_fun(spec.primitive, params=spec.params))
    out = compose(inner)
    assert isinstance(out.interval_coeffs, kind)
    assert out.real_coeffs.shape == (5, *shape)
    assert out.interval_coeffs.shape == (len(pairs), *shape)
    assert out.dtype == inner.dtype
    check = ContainmentCheck(dtype=inner.dtype, ulp_tolerance=4)
    for t in (-1.0, -0.25, 0.0, 0.5, 1.0):
        z = t * jnp.array([1.0, -1.0, 1.0, -1.0])
        lower, upper = ia.endpoints(ipoly.eval(out, z))
        for endpoint in ia.endpoints(top):
            fixed_inner = MixedIntervalPolynomial(real, Interval(endpoint, endpoint), dim=dim)
            value = ia.lower(ipoly.eval(fixed_inner, z))
            truth = PRIMITIVES[primitive].native(value)
            check.observe(lower, upper, truth, msg=f"{primitive} {representation} affine={affine}")
    check.finish()


def _arithmetic(*, composition_algorithm="generic", **kwargs: Any) -> TaylorEnclosureArithmetic:
    region = Interval(jnp.zeros(1), jnp.ones(1))
    return TaylorEnclosureArithmetic(
        2, region, composition_algorithm=composition_algorithm, **kwargs
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("without_top", [False, True])
def test_softplus_cubic_cheap_quotient(dtype, compiled, without_top, implementation):
    """Signed cubic quotient in exact arithmetic on stored inner parameters."""

    states = jnp.asarray(
        [[c, g, h] for c in (-3, 0, 3) for g, h in ((1, 0.2), (-2, -0.1), (0, 0))], dtype
    )
    n = len(states)
    a = (
        Interval(jnp.empty((0, n), dtype), jnp.empty((0, n), dtype))
        if without_top
        else Interval(jnp.full((1, n), -0.2, dtype), jnp.full((1, n), 0.3, dtype))
    )
    inner = MixedIntervalPolynomial(states.T, a, dim=1)

    def compose(inner, region):
        arithmetic = TaylorEnclosureArithmetic(
            3,
            region,
            composition_algorithm="specialized",
            composition_implementation=implementation,
        )
        return arithmetic.get_elementwise_fun("softplus")(inner)

    f = jax.jit(compose) if compiled else compose
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    with mp.workdps(120):
        for zl, zh in ((-1.0, 1.0), (-0.3, 0.7), (0.0, 0.0)):
            region = Interval(jnp.asarray([zl], dtype), jnp.asarray([zh], dtype))
            out = f(inner, region)
            assert out.num_real_coeffs == 3 and out.num_interval_coeffs == 1
            assert out.dtype == dtype
            low, high = (
                np.asarray(out.interval_coeffs.lower)[0],
                np.asarray(out.interval_coeffs.upper)[0],
            )
            for i, (c, g, h) in enumerate(np.asarray(states)):
                c, g, h = (mp.mpf(float(v)) for v in (c, g, h))
                s = 1 / (1 + mp.exp(-c))
                k = s * (1 - s) / 2
                for top in (0.0,) if without_top else (float(a.lower[0, i]), float(a.upper[0, i])):
                    top = mp.mpf(top)
                    for z in np.linspace(zl, zh, 17):
                        z = mp.mpf(float(z))
                        target = (
                            (
                                mp.log1p(mp.exp(c + g * z + h * z * z + top * z**3))
                                - mp.log1p(mp.exp(c))
                                - s * g * z
                                - (s * h + k * g * g) * z * z
                            )
                            / z**3
                            if z
                            else s * top + 2 * k * g * h + s * (1 - s) * (1 - 2 * s) * g**3 / 6
                        )
                        check.observe(
                            float(low[i]), float(high[i]), target, msg=f"{dtype} cubic z={z} c={c}"
                        )
    check.finish()


@pytest.mark.parametrize("factory", [autobounds.taylor_bounds, TaylorEnclosureArithmetic])
def test_composition_algorithm_is_required(factory):
    with pytest.raises(TypeError, match="composition_algorithm"):
        factory(None, None)


def test_default_composition_implementation_is_jax():
    arithmetic = _arithmetic()
    assert arithmetic.composition_implementation == "jax"


def test_composition_implementation_is_selectable():
    for implementation in ("jax", "warp"):
        arithmetic = _arithmetic(composition_implementation=implementation)
        assert arithmetic.composition_implementation == implementation


def test_unknown_composition_implementation_is_rejected():
    with pytest.raises(ValueError, match="composition_implementation"):
        _arithmetic(composition_implementation="unknown")


@pytest.mark.parametrize("algorithm", ["unknown", "standard", None, ""])
def test_unknown_composition_algorithm_is_rejected(algorithm):
    with pytest.raises(ValueError, match="composition algorithm"):
        _arithmetic(composition_algorithm=algorithm)


@pytest.mark.parametrize("primitive", ["exp", "log"])
@pytest.mark.parametrize("algorithm", ["generic", "specialized"])
@pytest.mark.parametrize("mismatch", ["region", "range", "top"])
def test_composition_rejects_mixed_input_dtypes(primitive, algorithm, mismatch, implementation):
    region_dtype = jnp.float64 if mismatch == "region" else jnp.float32
    range_dtype = jnp.float64 if mismatch == "range" else jnp.float32
    top_dtype = jnp.float64 if mismatch == "top" else jnp.float32
    region = Interval(jnp.array([-0.25], region_dtype), jnp.array([0.25], region_dtype))
    actual = Interval(jnp.array(0.5, range_dtype), jnp.array(1.5, range_dtype))
    inner = MixedIntervalPolynomial(
        jnp.array([1.0, 0.125], jnp.float32),
        Interval(jnp.array([0.125], top_dtype), jnp.array([0.25], top_dtype)),
        dim=1,
    )
    compose = TaylorEnclosureArithmetic(
        2, region, composition_algorithm=algorithm, composition_implementation=implementation
    ).get_elementwise_fun(primitive)
    with pytest.raises(TypeError, match="dtype"):
        jax.jit(compose)(inner, actual)


@pytest.mark.parametrize("gradient", [0.0, 2.0])
def test_log_quadratic_linear_domain_and_fixed_layout(gradient, implementation):
    """Normalize fixed quadratics and check the positive admitted log domain.

    1+2z+2z² is positive on [-1,1], but its auxiliary linear path is not.
    The zero-gradient case exercises the center-to-actual secant directly.
    """
    dtype = jnp.float64
    region = Interval(jnp.array([-1.0], dtype), jnp.array([1.0], dtype))
    inner = MixedIntervalPolynomial(
        jnp.array([1.0, gradient, 2.0], dtype),
        Interval(jnp.empty(0, dtype), jnp.empty(0, dtype)),
        dim=1,
    )
    actual = Interval(
        jnp.array(0.5 if gradient else 1.0, dtype), jnp.array(5.0 if gradient else 3.0, dtype)
    )
    compose = TaylorEnclosureArithmetic(
        2,
        region,
        composition_algorithm="specialized",
        composition_implementation=implementation,
    ).get_elementwise_fun("log")
    output = jax.jit(compose)(inner, actual)
    np.testing.assert_array_equal(output.real_coeffs, [0.0, gradient])
    assert np.all(np.isfinite(ia.lower(output.interval_coeffs)))
    assert np.all(np.isfinite(ia.upper(output.interval_coeffs)))
    points = jnp.linspace(-1.0, 1.0, 65, dtype=dtype)
    bounds = jax.jit(jax.vmap(lambda z: ipoly.eval(output, z[None])))(points)
    reference = jax.jit(lambda z: jnp.log(1 + gradient * z + 2 * z * z))(points)
    check = ContainmentCheck(dtype=jnp.float64, ulp_tolerance=4)
    check.observe(ia.lower(bounds), ia.upper(bounds), reference, msg="log positive admitted range")
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_scalar_supplied_range_width(dtype):
    region = Interval(jnp.array([-1], dtype), jnp.array([1], dtype))
    inner = MixedIntervalPolynomial(
        jnp.array([3, 5], dtype), Interval(jnp.array([8], dtype), jnp.array([8], dtype)), dim=1
    )
    supplied = Interval(jnp.array(2.5, dtype), jnp.array(12, dtype))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    top = arithmetic.get_elementwise_fun("softplus")(inner, supplied).interval_coeffs
    # The supplied range removes the middle and the right end of the offset box.
    # Independently solve the mathematical quotient on the two admitted pieces.
    with mp.workdps(90):
        ref = PRIMITIVES["softplus"]
        _, slope, curvature = ref.coefficients(mp.mpf(3))[:3]

        def q(t):
            return 3 + t * (5 + 8 * t)

        def ratio(t):
            if t:
                return (ref.difference(3, q(t)) - 5 * slope * t) / t**2
            return 8 * slope + 25 * curvature

        def stationary(t):
            y = q(t)
            dy = ref.coefficients(y)[1]
            return t * (dy * (5 + 16 * t) - 5 * slope) - 2 * t**2 * ratio(t)

        left, right = (-5 - mp.sqrt(9)) / 16, (-5 + mp.sqrt(313)) / 16
        cuts = (mp.mpf(-1), left, (-5 + mp.sqrt(9)) / 16, mp.mpf(0), right)
        values = [ratio(t) for t in cuts]
        for lo, hi in ((cuts[0], left), (cuts[2], 0), (0, right)):
            grid = [lo + (hi - lo) * i / 32 for i in range(33)]
            values.extend(ratio(t) for t in grid)
            for a, b in pairwise(grid):
                if stationary(a) * stationary(b) < 0:
                    root = mp.findroot(stationary, (a, b), solver="bisect", tol=mp.mpf("1e-30"))
                    values.append(ratio(root))
        hull = [min(values), max(values)]
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        check.observe(
            np.repeat(top.lower, 2), np.repeat(top.upper, 2), hull, msg="clipped softplus"
        )
        check.finish()
        np.testing.assert_allclose(
            [top.lower[0], top.upper[0]],
            np.asarray(hull, float),
            rtol=1024 * np.finfo(np.dtype(dtype)).eps,
        )


def test_sharp_scalar_tanh_contains_tail_with_rounded_quadratic_arguments():
    cases = np.array(
        [
            [
                46.46525557662669,
                -11.889333167356384,
                -16.551748534554463,
                0.25089776584930235,
                -1.4311361743094777,
                1.0678169156616917,
            ],
            [
                -33.57969253905768,
                8.743068624171862,
                -22.379022975034935,
                49.606699475666275,
                -0.8312734981045788,
                0.6502962011151336,
            ],
        ]
    )
    c, g, lower, upper, lo, hi = jnp.asarray(cases.T)
    inner = MixedIntervalPolynomial(jnp.stack((c, g)), Interval(lower[None], upper[None]), dim=1)
    region = Interval(lo[None], hi[None])
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    out = jax.jit(arithmetic.get_elementwise_fun("tanh"))(inner)
    check = ContainmentCheck(dtype=jnp.float64, ulp_tolerance=4)
    ref = PRIMITIVES["tanh"]
    with mp.workdps(100):
        for lane, row in enumerate(cases):
            c, g, lower, upper, lo, hi = (mp.mpf(float(x)) for x in row)
            slope = ref.coefficients(c)[1]
            targets = [
                (ref.difference(c, c + t * (g + a * t)) - slope * g * t) / t**2
                for t in (lo, hi)
                for a in (lower, upper)
            ]
            check.observe(
                np.repeat(out.interval_coeffs.lower[0, lane], len(targets)),
                np.repeat(out.interval_coeffs.upper[0, lane], len(targets)),
                targets,
                msg=f"tanh tail lane {lane}",
            )
    check.finish()


def test_sharp_scalar_exp_preserves_overflow_mask_under_clipping():
    c, g = jnp.array([[0, 0], [89, 0.25]], jnp.float32)
    inner = MixedIntervalPolynomial(
        jnp.stack((c, g)), ia.from_point(jnp.zeros((1, 2), c.dtype)), dim=1
    )
    region = Interval(jnp.array([-1], c.dtype), jnp.array([1], c.dtype))
    admitted = Interval(jnp.array(-0.5, c.dtype), jnp.array(0.5, c.dtype))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    compose = jax.jit(arithmetic.get_elementwise_fun("exp"))
    for supplied in (None, admitted):
        bounds = compose(inner, supplied).interval_coeffs
        np.testing.assert_array_equal(nodes.finite(bounds), [[False, True]])


@pytest.mark.parametrize("specialized", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_univariate_quadratic_range_preserves_endpoint_and_vertex_bounds(specialized, dtype):
    inner = polynomial([1, 2], [2], [2.5], 1)
    inner = jax.tree.map(lambda x: x.astype(dtype), inner)
    region = Interval(jnp.array([-1], dtype=dtype), jnp.array([1], dtype=dtype))
    supplied = Interval(jnp.array(0.75, dtype=dtype), jnp.array(3, dtype=dtype))
    prepared = parts(inner, region, supplied, degree=2, specialized=specialized)
    lower, upper = ia.endpoints(prepared.natural_range)
    # Finite-normal division can round the vertex outward.
    assert 0.49 < lower <= 0.5
    assert 5.5 <= upper < 5.51
    np.testing.assert_array_equal(ia.endpoints(prepared.U), [0.75, 3])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_reciprocal_reuses_the_vertex_range_for_top_and_image(dtype):
    inner = jax.tree.map(lambda x: x.astype(dtype), polynomial([1, 2], [2], [2], 1))
    region = Interval(jnp.array([-1], dtype=dtype), jnp.array([1], dtype=dtype))
    params = (("exponent", -1.0), ("native", "pow"))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    result = arithmetic.get_elementwise_fun("pow", params=params, return_intermediate=True)(inner)
    lo, hi = ia.endpoints(result.trust_region)
    assert 0 < lo <= 0.2
    assert 2 <= hi < jnp.inf
    assert bool(jnp.all(nodes.finite(result.enclosure.interval_coeffs)))


def test_select_uses_strict_weighted_whole_box_and_rejects_nonfinite():
    # The first finite candidate widens the heavily weighted first coefficient
    # but narrows the combined score. The next candidate ties in lane 0 and is
    # nonfinite in lane 1. Lane 2 has no finite candidate.
    base = Interval(jnp.zeros((2, 3)), jnp.array([[2.0, jnp.nan, 2.0], [8.0, 8.0, 8.0]]))
    candidate = Interval(jnp.zeros((2, 3)), jnp.array([[3.0, 3.0, jnp.nan], [2.0, 2.0, 2.0]]))
    tie = Interval(jnp.ones((2, 3)), jnp.array([[4.0, jnp.inf, jnp.nan], [3.0, 3.0, 3.0]]))
    selected = nodes.select(base, candidate, tie, region=jnp.array([[1.0], [0.5]]))
    np.testing.assert_array_equal(selected.lower, jnp.zeros((2, 3)))
    np.testing.assert_array_equal(selected.upper, [[3, 3, 2], [2, 2, 8]])


def test_centered_log_can_enclose_a_positive_input_with_a_crossing_linear_path():
    inner = polynomial([0.3, 1], [1], [1], 1)
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    supplied = Interval(jnp.asarray(0.04999), jnp.asarray(2.30001))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    result = arithmetic.get_elementwise_fun("log", return_intermediate=True)(inner, supplied)
    assert np.all(nodes.finite(result.enclosure.interval_coeffs))
    np.testing.assert_array_equal(
        result.enclosure.real_coeffs, jnp.stack((jnp.log(0.3), 1 / jnp.asarray(0.3)))
    )
    grid = jnp.linspace(-1, 1, 33)[:, None]
    output = jax.vmap(lambda z: ipoly.eval(result.enclosure, z))(grid)
    truth = jnp.log(0.3 + grid[:, 0] + grid[:, 0] ** 2)
    check = ContainmentCheck(dtype=np.float64, ulp_tolerance=4)
    check.observe(*ia.endpoints(output), truth, msg="centered log")
    check.finish()


@pytest.mark.parametrize("degree,dim", [(1, 1), (3, 2), (4, 1)])
def test_specialized_parts_rejects_unsupported_degree_and_dimension(degree, dim):
    inner = polynomial([2, *([0.1] * dim)], [], [], dim)
    region = Interval(jnp.full(dim, -0.25), jnp.full(dim, 0.25))
    with pytest.raises(ValueError, match="Specialized parts"):
        parts(inner, region, None, degree=degree, specialized=True)


def test_log_centered_candidate_shares_fixed_coefficient_guard():
    from jnp_bounds.jax_enclosures.primitives.log import _centered_candidate

    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    prepared = parts(inner, region, None, degree=2, specialized=True, representation=Interval)
    native = jnp.array([jnp.log(2.0), 0.5])
    real = nodes.fixed(native, prepared, 2)
    assert bool(jnp.all(nodes.finite(_centered_candidate(prepared, native, real))))
    bad_real = real.at[1].set(jnp.inf)
    masked = _centered_candidate(prepared, native, bad_real)
    assert bool(jnp.all(jnp.isnan(ia.lower(masked))))


def test_power_candidates_respect_centered_curvature_guard(monkeypatch):
    from dataclasses import replace

    source = catalog.get("pow")

    def centered(**params):
        hooks = source.jax.hooks.centered(**params)

        def ratios(c, U):
            _, secant = hooks.ratios(c, U)
            return ia.from_point(jnp.full_like(c, jnp.nan)), secant

        return replace(hooks, ratios=ratios)

    def candidate(prepared, *args, **params):
        return ia.from_point(jnp.zeros_like(prepared.a.lower))

    hooks = replace(
        source.jax.hooks,
        centered=centered,
        candidates=tuple((name, candidate) for name, _ in source.jax.hooks.candidates),
    )
    provider = replace(
        source,
        id="test/pow-curve",
        jax=replace(source.jax, hooks=hooks),
        compositions=tuple(
            row for row in source.compositions if row.composition.hook == "centered"
        ),
    )
    monkeypatch.setattr(catalog, "_providers", dict(catalog._providers))
    catalog.register(provider)
    inner = polynomial([2, 0.2], [0.01], [0.02], 1)
    region = Interval(jnp.array([-0.25]), jnp.array([0.25]))
    arithmetic = TaylorEnclosureArithmetic(
        2,
        region,
        composition_algorithm="specialized",
        providers={"pow": provider.id},
    )
    out = arithmetic.get_elementwise_fun("pow", params=(("exponent", 0.5), ("native", "pow")))(
        inner
    )
    assert bool(jnp.all(jnp.isnan(ia.lower(out.interval_coeffs))))


def test_generic_composition_batches_query_regions_and_features():
    P = MixedIntervalPolynomial(
        jnp.arange(12.0).reshape(3, 2, 2) / 8,
        MidpointRadius(jnp.full((3, 2, 2), 0.0625), jnp.full((3, 2, 2), 0.1875)),
        dim=2,
    )
    X = Interval(jnp.array([[-0.125, -0.25], [-0.375, -0.5]]), jnp.full((2, 2), 0.25))
    batched = TaylorEnclosureArithmetic(2, X[0], composition_algorithm="generic")
    result = jax.jit(batched.get_elementwise_fun("exp", query_region=X))(P)
    single = jax.jit(
        lambda p, x: TaylorEnclosureArithmetic(
            2, x, composition_algorithm="generic"
        ).get_elementwise_fun("exp")(p)
    )
    expected = jax.vmap(single, in_axes=(1, 0), out_axes=1)(P, X)
    jax.tree.map(np.testing.assert_array_equal, result, expected)


def test_affine_cube_mixed_coefficients(monkeypatch):
    """Cubic Taylor terms about 2 composed with 2 + z1/4 - z0/2, in grlex order."""
    inner = polynomial([2, 0.25, -0.5], [], [], 2)
    substitute = ipoly.compose_polynomials

    def affine_cube(outer, stored):
        assert outer.degree == 3 and stored.degree == 1
        return substitute(outer, stored)

    monkeypatch.setattr(ipoly, "compose_polynomials", affine_cube)
    region = Interval(jnp.full(2, -0.25), jnp.full(2, 0.5))
    arithmetic = TaylorEnclosureArithmetic(3, region, composition_algorithm="generic")
    composed = arithmetic.get_elementwise_fun("ipow", params=(("exponent", 3),))(inner)
    np.testing.assert_array_equal(composed.real_coeffs, [8, 3, -6, 3 / 8, -3 / 2, 3 / 2])
    expected = np.array([1 / 64, -3 / 32, 3 / 16, -1 / 8])
    lower, upper = map(np.asarray, ia.endpoints(composed.interval_coeffs))
    assert np.all(lower <= expected) and np.all(expected <= upper)
    np.testing.assert_array_max_ulp(lower, expected, maxulp=2)
    np.testing.assert_array_max_ulp(upper, expected, maxulp=2)


def test_generic_composition_of_affine_square(implementation):
    inner = polynomial([2, 0.25, -0.5], [], [], 2)
    region = Interval(jnp.full(2, -0.25), jnp.full(2, 0.5))
    arithmetic = TaylorEnclosureArithmetic(
        2, region, composition_algorithm="generic", composition_implementation=implementation
    )
    composed = arithmetic.get_elementwise_fun("ipow", params=(("exponent", 2),))(inner)
    np.testing.assert_array_equal(composed.real_coeffs, [4, 1, -2])
    expected = np.array([1 / 16, -1 / 4, 1 / 4])
    lower, upper = map(np.asarray, ia.endpoints(composed.interval_coeffs))
    assert np.all(lower <= expected) and np.all(expected <= upper)
    np.testing.assert_array_max_ulp(lower, expected, maxulp=2)
    np.testing.assert_array_max_ulp(upper, expected, maxulp=2)
