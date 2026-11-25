"""Composition strategy and implementation configuration tests."""

from typing import Any
from unittest.mock import Mock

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
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import (
    Interval,
    MidpointRadius,
    MixedIntervalPolynomial,
    ScalarRadius,
)
from tests._containment import ContainmentCheck
from tests._primitive_cases import settings
from tests._primitive_references import PRIMITIVES

_COMPOSITION = settings()["quadratic_composition"]
# Explicit Warp composition selection for the optimized Softplus kernels.
SOFTPLUS = {"primitive": "softplus", "algorithm": "specialized"}
_RECIPROCAL = settings()["reciprocal_composition"]
_RECIPROCAL_BACKENDS = [
    ("jax", False),
    ("jax", True),
    pytest.param("warp", True, marks=pytest.mark.warp),
    pytest.param("warp_fused", True, marks=pytest.mark.warp),
]
# All selectors support JAX and the two Warp launch modes.
_IMPLEMENTATIONS = {
    "generic": ("jax", "warp", "warp_fused"),
    "specialized": ("jax", "warp", "warp_fused"),
}


_BACKENDS = [
    "jax",
    pytest.param("warp", marks=pytest.mark.warp),
    pytest.param("warp_fused", marks=pytest.mark.warp),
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
            inner = MixedIntervalPolynomial.create(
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
            inner = MixedIntervalPolynomial.create(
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
    inner = MixedIntervalPolynomial.create(real, top, dim=1)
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
    inner = MixedIntervalPolynomial.create(real, Interval(top, top), dim=dim)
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
    compact = compose(MixedIntervalPolynomial.create(real, top, dim=2)).interval_coeffs
    dense = compose(
        MixedIntervalPolynomial.create(real, ia.convert(top, Interval), dim=2)
    ).interval_coeffs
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

    region = Interval(-jnp.ones(dim) / 8, jnp.ones(dim) / 8)
    arithmetic = TaylorEnclosureArithmetic(degree, region, composition_algorithm="specialized")
    n = dim_degree_to_coeff_len_cache[dim, degree - 1]
    total = dim_degree_to_coeff_len_cache[dim, degree]
    inner = MixedIntervalPolynomial.create(
        jnp.ones((n, 1)), Interval(jnp.zeros((total - n, 1)), jnp.zeros((total - n, 1))), dim=dim
    )
    from jnp_bounds.primitives import dispatch

    params = (("exponent", exponent), ("native", native))
    assert dispatch.plan("pow", inner, arithmetic.selection, params).base == "generic"


@pytest.mark.parametrize("implementation", _BACKENDS)
@pytest.mark.parametrize(
    "step,depth,max_width",
    [
        (lambda y: jnp.sqrt(y**2), 1, 1e-12),
        (lambda y: jnp.sqrt(jax.lax.pow(y, 2.0)), 1, 1e-12),
        (lambda y: jax.lax.pow(y, 1.5), 2, 0.034),
        (lambda y: 2 - (y - 1) ** 2, 4, 0.16),
    ],
)
def test_positive_power_chain_width(step, depth, max_width, implementation):
    def forward(x):
        y = 1 + x[0] - 0.5 * x[1]
        for _ in range(depth):
            y = step(y)
        return y

    build = autobounds.taylor_bounds(
        forward, 2, composition_algorithm="specialized", composition_implementation=implementation
    )
    center = jnp.zeros(2, jnp.float64)
    bound = jax.jit(build)(center, trust_region_size=jnp.array(0.5))
    t = jnp.linspace(-0.25, 0.25, 9)
    points = jnp.stack(jnp.meshgrid(t, t), axis=-1).reshape(-1, 2)
    lower, upper = ia.endpoints(jax.jit(jax.vmap(bound))(points))
    assert jnp.max(upper - lower) < max_width
    check = ContainmentCheck(dtype=center.dtype, ulp_tolerance=4)
    check.observe(lower, upper, jax.jit(jax.vmap(forward))(points), msg="positive power chain")
    check.finish()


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
        inner = MixedIntervalPolynomial.create(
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
    explicitly unsupported by the extrema calculation. The grouped JAX
    transfer can bound the zero-gradient case with normal intermediates.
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
        inner = MixedIntervalPolynomial.create(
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
        if implementation == "jax" and dim == 1 and g == 0:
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


@pytest.mark.parametrize("dtype", [np.dtype(d).type for d in _COMPOSITION["dtypes"]])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "primitive,dim,algorithm,implementation,storage",
    [
        pytest.param(
            primitive,
            dim,
            algorithm,
            implementation,
            storage,
            # Generic multivariate composition produces a large XLA graph,
            # including in eager mode through its internally jitted operations.
            marks=(
                [pytest.mark.warp]
                if implementation != "jax"
                else [pytest.mark.slow]
                if algorithm == "generic" and dim >= 2
                else []
            ),
        )
        for primitive, algorithms in _COMPOSITION["algorithms"].items()
        for dim in _COMPOSITION["dimensions"]
        for algorithm in algorithms
        for implementation in _IMPLEMENTATIONS[algorithm]
        for storage in (
            (None, *_STORAGE.values())
            if algorithm == "specialized"
            and PRIMITIVES[primitive].primitive in _COMPOSITION["primitives"]
            else (None,)
        )
    ],
)
def test_quadratic_composition_quotient(
    primitive, dtype, compiled, algorithm, implementation, dim, storage
):
    """Exact mathematical quotient of stored inputs, not the rounded native function."""

    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

    spec = PRIMITIVES[primitive]
    profiles = _COMPOSITION["primitives"]
    profile = _COMPOSITION | profiles.get(spec.primitive, {}) | profiles.get(primitive, {})

    if storage is not None and profile.get("restrict_storage", True):
        profile = profile | {"states": [[0.1, -4.0, 8.0]], "boxes": [[-1.0, 1.0]]}
    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    exponents = np.asarray(dim_degree_to_exponents_cache.static[dim, 2][0])
    directions = [np.ones(dim)]
    if dim > 1:
        directions.append((-1.0) ** np.arange(dim))
    states = np.array(
        [[c, g, a, a + width] for c in profile["centers"] for g, a, width in profile["states"]]
    )

    def compose(inner, region, actual):
        arithmetic = TaylorEnclosureArithmetic(
            2,
            region,
            composition_algorithm=algorithm,
            composition_implementation=implementation,
        )
        return arithmetic.get_elementwise_fun(spec.primitive, params=spec.params)(inner, actual)

    # Box endpoints are runtime inputs: compile once, not once per box.
    f = jax.jit(compose) if compiled else compose
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    failures = []
    for zl, zh in profile["boxes"]:
        region = Interval(jnp.full((dim,), zl, dtype), jnp.full((dim,), zh, dtype))
        data = jnp.asarray(states, dtype)
        linear = data[:, 1][None] * jnp.arange(1, dim + 1, dtype=dtype)[:, None] / dim
        factors = ((-1.0) ** np.arange(dim * (dim + 1) // 2))[:, None]
        endpoints = jnp.asarray(factors, dtype) * data[:, 2:4].T[:, None, :]
        inner = MixedIntervalPolynomial.create(
            jnp.concatenate((data[:, 0][None], linear)),
            ia.from_endpoints(
                jnp.min(endpoints, axis=0), jnp.max(endpoints, axis=0), like=storage or Interval
            ),
            dim=dim,
        )
        actual = None
        if storage is not None:
            radius = jnp.linspace(0.2, 0.4, len(states), dtype=dtype)
            actual = Interval(data[:, 0] - radius, data[:, 0] + radius)
        out = f(inner, region, actual)
        assert out.dtype == dtype
        out_lo, out_hi = map(np.asarray, ia.endpoints(out.interval_coeffs))
        assert out.num_real_coeffs == dim + 1 and out.num_interval_coeffs == dim * (dim + 1) // 2
        assert np.all(np.isfinite(ia.lower(out.interval_coeffs)))
        native_value, native_slope = jax.jit(
            lambda c: jax.jvp(spec.native, (c,), (jnp.ones_like(c),))
        )(inner.real_coeffs[0])
        expected_fixed = jnp.concatenate((native_value[None], native_slope * inner.real_coeffs[1:]))
        check.observe(
            out.real_coeffs,
            out.real_coeffs,
            expected_fixed,
            msg=f"{primitive} {implementation} {algorithm} fixed vs native JVP",
        )
        lows, highs, truths = [], [], []
        with mp.workdps(140):
            for direction in directions:
                # Signed rays only fit the symmetric box; asymmetric boxes retain
                # the positive ray. All terms (including mixed ones) participate.
                if np.any(direction < 0) and zl != -zh:
                    continue
                linear_weights = np.prod(direction ** exponents[1 : dim + 1], axis=1)
                weights = np.prod(direction ** exponents[dim + 1 :], axis=1)
                for i, row in enumerate(np.asarray(data).tolist()):
                    c = mp.mpf(row[0])
                    _, slope, curvature = spec.coefficients(c)[:3]
                    g = sum(
                        mp.mpf(float(v)) * int(w)
                        for v, w in zip(np.asarray(inner.real_coeffs[1:, i]), linear_weights)
                    )

                    def project(lo, hi, upper):
                        return sum(
                            mp.mpf(float(h if (w > 0) == upper else l)) * int(w)
                            for l, h, w in zip(lo, hi, weights)
                        )

                    al = project(
                        ia.lower(inner.interval_coeffs)[:, i],
                        ia.upper(inner.interval_coeffs)[:, i],
                        False,
                    )
                    ah = project(
                        ia.lower(inner.interval_coeffs)[:, i],
                        ia.upper(inner.interval_coeffs)[:, i],
                        True,
                    )
                    low = project(out_lo[:, i], out_hi[:, i], False)
                    high = project(out_lo[:, i], out_hi[:, i], True)
                    for a in (al, ah):
                        for z in np.linspace(
                            float(region.lower[0]), float(region.upper[0]), _COMPOSITION["samples"]
                        ):
                            z = mp.mpf(float(z))
                            v = z * (g + a * z)
                            # Only P(z) intersect Y represents the actual target.
                            if actual is not None and not float(actual.lower[i]) <= c + v <= float(
                                actual.upper[i]
                            ):
                                continue
                            psi = (
                                (spec.difference(c, c + v) - slope * v) / z**2
                                if z
                                else curvature * g * g
                            )
                            lows.append(low)
                            highs.append(high)
                            truths.append(slope * a + psi)
            try:
                # Check the whole region before raising: one earlier <=4-ULP
                # miss cannot hide a larger miss later in the batch.
                check.observe(
                    lows,
                    highs,
                    truths,
                    msg=f"{primitive} {implementation} {algorithm} quotient dim={dim} {dtype} Z=({zl},{zh}); "
                    f"index=(ray*states+state)*{2 * _COMPOSITION['samples']}+a_endpoint*{_COMPOSITION['samples']}+z_index",
                )
            except AssertionError as exc:
                failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


def test_audit_coordinates_and_subnormal_ulp():
    """Lock the two bugs that invalidated the first scratch audit."""

    c, r, intended = map(np.float32, (-40, 0.005, 0.5))
    x = np.float32(c + r * intended)
    with mp.workdps(140):
        exact_delta = mp.mpf(float(x)) - mp.mpf(float(c))
        assert exact_delta != mp.mpf(float(r)) * mp.mpf(float(intended))
        check = ContainmentCheck(dtype=np.float32, ulp_tolerance=4)
        check.observe(0, 0, -mp.exp(-120), msg="below-subnormal reference")
        assert 0 < check.worst_ulps < 1
        # One batch contains both the earlier tiny miss and this hard miss.
        with pytest.raises(AssertionError, match="containment miss 5"):
            check.observe(
                np.asarray([0, 1 + 5 * 2**-23], dtype=object),
                np.asarray([0, 2], dtype=object),
                np.asarray([-mp.exp(-120), mp.mpf(1)], dtype=object),
                msg="complete batch",
            )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_specialized_formula_and_upper_cap(dtype):
    from jnp_bounds.jax_enclosures.composition import nodes
    from jnp_bounds.jax_enclosures.composition.parts import parts
    from jnp_bounds.jax_enclosures.primitives.softplus.candidates import softplus_scalar
    from tests._helpers import assert_close

    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0, 0.0], [2.0, 2.0]], dtype),
        Interval(
            jnp.array([[-1.0, 1.0]], dtype),
            jnp.array([[-0.5, 2.0]], dtype),
        ),
        dim=1,
    )
    outer = MixedIntervalPolynomial.create(
        jnp.array([[0.0, 0.0], [0.5, 0.5]], dtype),
        Interval(jnp.array([[0.125, 0.125]], dtype), jnp.array([[0.125, 0.125]], dtype)),
        dim=1,
    )
    region = Interval(jnp.array([0.0], dtype), jnp.array([1.0], dtype))
    prepared = parts(inner, region, None, degree=2, transfer="path")

    def enclose(center, domain, degree):
        return MixedIntervalPolynomial.create(
            jnp.array([0, 0.5], dtype),
            ia.from_endpoints(outer.interval_coeffs.lower[:, 0], outer.interval_coeffs.upper[:, 0]),
            dim=1,
        )

    out = softplus_scalar(
        prepared, enclose, outer.real_coeffs, inner.real_coeffs, outer.interval_coeffs
    )
    expected_lower = np.asarray([-0.375, 1.0], dtype=np.dtype(dtype))
    # First state selects UT=.25; second selects UC=2.5 rather than UT=3.
    expected_upper = np.asarray([0.25, 2.5], dtype=np.dtype(dtype))
    assert_close(np.asarray(out.lower[0]), expected_lower, n_ulp=8, dtype=np.dtype(dtype))
    assert_close(np.asarray(out.upper[0]), expected_upper, n_ulp=8, dtype=np.dtype(dtype))
    result = MixedIntervalPolynomial.create(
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
    inner = MixedIntervalPolynomial.create(
        jnp.stack((jnp.zeros(1, dtype=dtype), g[None])),
        Interval(jnp.zeros((1, 1), dtype), jnp.zeros((1, 1), dtype)),
        dim=1,
    )
    outer = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [0.5]], dtype),
        Interval(jnp.zeros((1, 1), dtype), jnp.full((1, 1), 2.0**-10, dtype)),
        dim=1,
    )
    region = Interval(jnp.zeros(1, dtype), jnp.zeros(1, dtype))
    prepared = parts(inner, region, None, degree=2, transfer="path")

    def enclose(center, domain, degree):
        return MixedIntervalPolynomial.create(
            jnp.array([0, 0.5], dtype),
            ia.from_endpoints(outer.interval_coeffs.lower[:, 0], outer.interval_coeffs.upper[:, 0]),
            dim=1,
        )

    out = softplus_scalar(
        prepared, enclose, outer.real_coeffs, inner.real_coeffs, outer.interval_coeffs
    )
    expected = np.float64(2.0**-10) * np.float64(2.0**66) ** 2
    assert np.isfinite(np.asarray(out.upper)).all()
    assert float(out.upper[0, 0]) >= expected


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_specialized_dispatch_and_growth(dim):
    region = Interval(-jnp.ones(dim), jnp.ones(dim))
    generic = TaylorEnclosureArithmetic(2, region, composition_algorithm="generic")
    cheap = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    n = dim * (dim + 1) // 2
    inner = MixedIntervalPolynomial.create(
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

    from jnp_bounds.primitives import catalog, dispatch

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
        plan_rules=tuple(row for row in source.plan_rules if row.degree == 2),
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
    inner = MixedIntervalPolynomial.create(
        jnp.concatenate((jnp.zeros((1, *batch)), jnp.ones((dim, *batch)))),
        Interval(jnp.full((n, *batch), -2.0), jnp.full((n, *batch), -2.0)),
        dim=dim,
    )
    # An optional full-path range must not replace the linear-path domain.
    supplied = Interval(jnp.array([-100.0]), jnp.array([100.0]))
    result = arithmetic.get_elementwise_fun("softplus")(inner, supplied)
    if dim == 1 and affine:
        assert dispatch.plan("softplus", inner, arithmetic.selection).base == "generic"
        assert calls == 1
    else:
        # Scalar mixed layout evaluates both the path and scalar candidate.
        assert calls == (2 if dim == 1 else 1)
    if dim > 1:
        without_hint = arithmetic.get_elementwise_fun("softplus")(inner)
        jax.tree.map(np.testing.assert_array_equal, result, without_hint)
        assert result.num_real_coeffs == dim + 1
        assert result.num_interval_coeffs == dim * (dim + 1) // 2


def test_specialized_uses_generic_fallback():
    implementation = "jax"
    region = Interval(jnp.array([-1.0]), jnp.array([1.0]))
    arithmetic = TaylorEnclosureArithmetic(
        3,
        region,
        composition_algorithm="specialized",
        composition_implementation=implementation,
    )
    inner = MixedIntervalPolynomial.create(
        jnp.array([[0.0], [1.0]]),
        Interval(jnp.zeros((1, 1)), jnp.zeros((1, 1))),
        dim=1,
    )
    from jnp_bounds.primitives import dispatch

    assert dispatch.plan("softplus", inner, arithmetic.selection).base == "generic"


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
    inner = MixedIntervalPolynomial.create(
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
    inner = MixedIntervalPolynomial.create(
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
    region = ia.convert(Interval(-jnp.ones(dim), jnp.ones(dim)), kind)
    g = jnp.asarray([1.0, -0.5, 0.25, -0.125])
    real = jnp.broadcast_to(
        jnp.r_[0.3 + spec.origin, g[jnp.asarray(axes)]][:, None, None], (5, *shape)
    )
    n = 0 if affine else len(pairs)
    top = ia.convert(Interval(jnp.full((n, *shape), -0.1), jnp.full((n, *shape), 0.1)), kind)
    inner = MixedIntervalPolynomial.create(real, top, dim=dim)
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
            fixed_inner = MixedIntervalPolynomial.create(
                real, Interval(endpoint, endpoint), dim=dim
            )
            value = ia.lower(ipoly.eval(fixed_inner, z))
            truth = PRIMITIVES[primitive].native(value)
            check.observe(lower, upper, truth, msg=f"{primitive} {representation} affine={affine}")
    check.finish()


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("scalar", [False, True])
def test_public_api_reaches_specialized(monkeypatch, dim, dtype, representation, scalar):
    from jnp_bounds.jax_enclosures.composition import nodes

    implementation = Mock(wraps=nodes.path)
    monkeypatch.setattr(nodes, "path", implementation)

    def forward(x):
        return jax.nn.softplus(jax.nn.softplus(jnp.sum(x) if scalar else x))

    bound = autobounds.taylor_bounds(
        forward, 2, composition_algorithm="specialized", interval_representation=representation
    )
    x0 = jnp.full((dim,), 0.3, dtype=dtype)
    result = jax.jit(lambda x: bound(x, trust_region_size=jnp.array(1.0)))(x0)
    assert implementation.call_count >= 1
    assert result.polynomial_enclosure.data_shape == (() if scalar else x0.shape)
    np.testing.assert_array_equal(result.polynomial_enclosure.real_coeffs[0], jax.jit(forward)(x0))
    # Degree-one monomials are in reverse coordinate order (grlex).
    np.testing.assert_array_equal(
        result.polynomial_enclosure.real_coeffs[1:], jax.jit(jax.jacfwd(forward))(x0).T[::-1]
    )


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
    inner = MixedIntervalPolynomial.create(states.T, a, dim=1)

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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
def test_softplus_odd_public_api(dtype, degree, representation, implementation):
    """Native JAX forward/AD and public enclosure evaluation for both degrees."""

    forward = lambda x: jax.nn.softplus(jax.nn.softplus(x))
    bound = autobounds.taylor_bounds(
        forward,
        degree,
        composition_algorithm="specialized",
        interval_representation=representation,
        composition_implementation=implementation,
    )
    c = jnp.asarray([0.3], dtype)
    result = jax.jit(lambda x: bound(x, trust_region_size=jnp.asarray(0.5, dtype)))(c)
    p = result.polynomial_enclosure
    assert p.dtype == dtype and p.num_real_coeffs == degree
    if implementation == "jax":
        np.testing.assert_array_equal(p.real_coeffs[0], jax.jit(forward)(c))
    if degree == 3:
        np.testing.assert_allclose(
            p.real_coeffs[1],
            jax.jit(jax.jacfwd(forward))(c)[0],
            rtol=2 * np.finfo(np.dtype(dtype)).eps,
        )
        np.testing.assert_allclose(
            p.real_coeffs[2],
            jax.jit(jax.jacfwd(jax.jacfwd(forward)))(c)[0, 0] / 2,
            rtol=4 * np.finfo(np.dtype(dtype)).eps,
        )
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda x: result(x))
    for value in np.r_[float(c[0]), np.linspace(0.05, 0.55, 17)]:
        x = jnp.asarray([value], dtype)
        lo, hi = ia.endpoints(evaluate(x))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(jax.jit(forward)(x)),
            msg=f"public d={degree} {dtype} x={value}",
        )
    check.finish()


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree,dim", [(1, 1), (1, 2), (1, 3), (3, 1)])
@pytest.mark.parametrize("representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("implementation", ["warp", "warp_fused"])
def test_softplus_odd_warp_batched_layout(
    dtype, degree, dim, representation, implementation, monkeypatch
):
    """Independent query boxes, affine normalization, grlex and feature stride."""
    from jnp_bounds.warp_kernels import api as kernels

    calls = []
    original = kernels.compose_enclosure

    def observe(inner, region, **kwargs):
        calls.append((kwargs.get("batched"), inner.real_coeffs.shape[1:], region.shape))
        return original(inner, region, **kwargs)

    monkeypatch.setattr(kernels, "compose_enclosure", observe)
    w = jnp.asarray(np.linspace(-1.1, 1.3, dim * 4).reshape(dim, 4), dtype)
    bias = jnp.asarray([-0.2, 0.3, -0.4, 0.5], dtype)

    def forward(x):
        return jax.nn.softplus(jax.nn.softplus(jnp.dot(x, w, precision="highest") + bias))

    build = autobounds.taylor_bounds(
        forward,
        degree,
        batched=True,
        composition_algorithm="specialized",
        composition_implementation=implementation,
        interval_representation=representation,
    )
    centers = jnp.asarray(np.linspace(-0.7, 0.9, 3 * dim).reshape(3, dim), dtype)
    widths = jnp.asarray([[0.1], [0.3], [0.5]], dtype)
    bound = jax.jit(lambda c, widths: build(c, trust_region_size=widths))(centers, widths)
    polynomial = bound.polynomial_enclosure
    assert polynomial.real_coeffs.shape == (degree, 3, 4)
    assert polynomial.num_interval_coeffs == (dim if degree == 1 else 1)
    assert polynomial.dtype == dtype
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    evaluate = jax.jit(lambda b, x: b(x))
    reference = jax.jit(forward)
    for t in np.linspace(-0.5, 0.5, 11):
        signs = jnp.asarray((-1.0) ** np.arange(dim), dtype)
        points = centers + dtype(t) * widths * signs
        lo, hi = ia.endpoints(evaluate(bound, points))
        check.observe(
            np.asarray(lo),
            np.asarray(hi),
            np.asarray(reference(points)),
            msg=f"{implementation} {dtype} d={degree} dim={dim} {representation} t={t}",
        )
    # Outer vmap stacks complete FFI launches while preserving region_features.
    stacked = jax.jit(jax.vmap(lambda c: build(c, trust_region_size=widths)))(
        jnp.stack((centers, centers))
    )
    np.testing.assert_array_equal(
        stacked.polynomial_enclosure.real_coeffs[0], polynomial.real_coeffs
    )
    assert calls and all(call == (True, (3, 4), (3, dim)) for call in calls)
    check.finish()


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "primitive,degree,dim",
    [("softplus", 1, 1), ("softplus", 1, 3), ("softplus", 3, 1)]
    + [(primitive, 2, dim) for primitive in ("exp", "log") for dim in (1, 3)]
    + [("pow", 2, dim) for dim in (2, 3)],
)
def test_modular_thread_embedding(dtype, primitive, degree, dim):
    """An external Warp kernel can compose using only the public math stages."""
    import warp as wp

    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_coeff_len_cache
    from jnp_bounds.warp_kernels import get_enclosure
    from jnp_bounds.warp_kernels.api import (
        compose_enclosure,
        get_composition_functions,
    )

    scalar = wp.dtype_from_jax(dtype)
    selection = {
        "primitive": primitive,
        "algorithm": "specialized",
    }
    if primitive == "pow":
        selection["params"] = (("exponent", -1.0), ("native", "reciprocal"))
    stages = get_composition_functions(scalar, dim, degree=degree, **selection)
    prepare, enclose, compose = stages.checked.prepare, stages.enclose, stages.checked.compose
    restrict, image = stages.checked.restrict, stages.value_range
    assert enclose is get_enclosure(primitive, scalar, degree, params=selection.get("params", ()))
    assert stages.unchecked is None
    num_real = dim_degree_to_coeff_len_cache[(dim, degree - 1)]
    num_top = dim_degree_to_coeff_len_cache[(dim, degree)] - num_real
    real_t = wp.types.vector(length=num_real, dtype=scalar)
    top_t = wp.types.vector(length=2 * num_top, dtype=scalar)
    region_t = wp.types.vector(length=dim, dtype=scalar)
    interval_t = wp.types.vector(length=2, dtype=scalar)

    @wp.kernel(enable_backward=False, module="unique")
    def embedded(
        rs: wp.array(dtype=real_t),
        tops: wp.array(dtype=top_t),
        lows: wp.array(dtype=region_t),
        highs: wp.array(dtype=region_t),
        actuals: wp.array(dtype=interval_t),
        result: wp.array(dtype=real_t),
        top_result: wp.array(dtype=top_t),
        image_result: wp.array(dtype=interval_t),
    ):
        tid = wp.tid()
        # Capture annotation types under Python's deferred annotation semantics.
        r, a = real_t(rs[tid]), top_t(tops[tid])
        lo, hi = region_t(lows[tid]), region_t(highs[tid])
        ctx = prepare(r, a, lo, hi)
        if wp.static(restrict is not None):
            ctx = restrict(ctx, r[0], interval_t(actuals[tid]))
        outer = enclose(r[0], ctx.domain[0], ctx.domain[1])
        new_r, new_a, probe = compose(r, a, lo, hi, outer, ctx)
        result[tid] = new_r
        top_result[tid] = new_a
        if wp.static(image is not None):
            image_result[tid] = image(interval_t(actuals[tid]))

    real = np.linspace(0.3, -0.4, num_real).astype(dtype)
    if primitive in ("log", "pow"):
        real[0] += 2
    top = np.tile(np.asarray([-0.2, 0.3], dtype=dtype), num_top)
    lower, upper = np.full(dim, -0.3, dtype=dtype), np.full(dim, 0.7, dtype=dtype)
    actual = np.asarray([real[0] - 0.1, real[0] + 0.1], dtype=dtype)
    device_inputs = [
        wp.array(value[None], dtype=kind, device="cuda:0")
        for value, kind in zip(
            (real, top, lower, upper, actual),
            (real_t, top_t, region_t, region_t, interval_t),
            strict=True,
        )
    ]
    result = wp.zeros(1, dtype=real_t, device="cuda:0")
    top_result = wp.zeros(1, dtype=top_t, device="cuda:0")
    image_result = wp.empty(1, dtype=interval_t, device="cuda:0")
    wp.launch(
        embedded, 1, inputs=[*device_inputs, result, top_result, image_result], device="cuda:0"
    )
    inner = MixedIntervalPolynomial.create(
        jnp.asarray(real[:, None]),
        Interval(jnp.asarray(top[::2, None]), jnp.asarray(top[1::2, None])),
        dim=dim,
    )
    expected = compose_enclosure(
        inner,
        Interval(jnp.asarray(lower), jnp.asarray(upper)),
        degree=degree,
        fused=True,
        supplied_range=Interval(jnp.asarray(actual[0]), jnp.asarray(actual[1])),
        return_value_range=image is not None,
        **selection,
    )
    if image is not None:
        expected, expected_image = expected
        np.testing.assert_array_equal(
            image_result.numpy()[0], np.asarray(ia.endpoints(expected_image))[:, 0]
        )
    # Different compilation contexts may contract FMAs differently. This is
    # coefficient agreement, while separate quotient tests check containment.
    eps = np.finfo(np.dtype(dtype)).eps
    np.testing.assert_allclose(
        result.numpy()[0], np.asarray(expected.real_coeffs[:, 0]), rtol=8 * eps, atol=0
    )
    np.testing.assert_allclose(
        top_result.numpy()[0, ::2],
        np.asarray(expected.interval_coeffs.lower[:, 0]),
        rtol=8 * eps,
        atol=0,
    )
    np.testing.assert_allclose(
        top_result.numpy()[0, 1::2],
        np.asarray(expected.interval_coeffs.upper[:, 0]),
        rtol=8 * eps,
        atol=0,
    )


@pytest.mark.parametrize("factory", [autobounds.taylor_bounds, TaylorEnclosureArithmetic])
def test_composition_algorithm_is_required(factory):
    with pytest.raises(TypeError, match="composition_algorithm"):
        factory(None, None)


def test_default_composition_implementation_is_jax():
    arithmetic = _arithmetic()
    assert arithmetic.composition_implementation == "jax"


def test_composition_implementation_is_selectable():
    for implementation in ("jax", "warp", "warp_fused"):
        arithmetic = _arithmetic(composition_implementation=implementation)
        assert arithmetic.composition_implementation == implementation


def test_unknown_composition_implementation_is_rejected():
    with pytest.raises(ValueError, match="composition_implementation"):
        _arithmetic(composition_implementation="unknown")


@pytest.mark.parametrize("algorithm", ["unknown", "standard", None, ""])
def test_unknown_composition_algorithm_is_rejected(algorithm):
    with pytest.raises(ValueError, match="composition algorithm"):
        _arithmetic(composition_algorithm=algorithm)


@pytest.mark.parametrize("primitive", sorted({s.primitive for s in PRIMITIVES.values()}))
def test_generic_bypasses_jax_composers(primitive):
    from jnp_bounds.primitives import dispatch

    inner = MixedIntervalPolynomial.create(
        jnp.ones((2, 1)), Interval(jnp.zeros((1, 1)), jnp.ones((1, 1))), dim=1
    )
    params = next(spec.params for spec in PRIMITIVES.values() if spec.primitive == primitive)
    plan = dispatch.plan(primitive, inner, dispatch.Selection(2, 1, "generic"), params)
    assert plan.base == "generic" and not plan.candidates


@pytest.mark.parametrize("primitive", ["exp", "log"])
@pytest.mark.parametrize("algorithm", ["generic", "specialized"])
@pytest.mark.parametrize("mismatch", ["region", "range", "top"])
def test_composition_rejects_mixed_input_dtypes(primitive, algorithm, mismatch, implementation):
    region_dtype = jnp.float64 if mismatch == "region" else jnp.float32
    range_dtype = jnp.float64 if mismatch == "range" else jnp.float32
    top_dtype = jnp.float64 if mismatch == "top" else jnp.float32
    region = Interval(jnp.array([-0.25], region_dtype), jnp.array([0.25], region_dtype))
    actual = Interval(jnp.array(0.5, range_dtype), jnp.array(1.5, range_dtype))
    inner = MixedIntervalPolynomial.create(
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
    inner = MixedIntervalPolynomial.create(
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
    if gradient and implementation != "jax":
        assert np.all(np.isnan(ia.lower(output.interval_coeffs)))
        assert np.all(np.isnan(ia.upper(output.interval_coeffs)))
    else:
        assert np.all(np.isfinite(ia.lower(output.interval_coeffs)))
        assert np.all(np.isfinite(ia.upper(output.interval_coeffs)))
        points = jnp.linspace(-1.0, 1.0, 65, dtype=dtype)
        bounds = jax.jit(jax.vmap(lambda z: ipoly.eval(output, z[None])))(points)
        reference = jax.jit(lambda z: jnp.log(1 + gradient * z + 2 * z * z))(points)
        check = ContainmentCheck(dtype=jnp.float64, ulp_tolerance=4)
        check.observe(
            ia.lower(bounds), ia.upper(bounds), reference, msg="log positive admitted range"
        )
        check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_exp_composition_native_cancellation_limit(dtype, implementation):
    """Retain the small absolute / large output-ULP scaled-exp limitation.

    This is an ordinary containment check, including the known f32 failure;
    production integration does not change the four-output-ULP policy.
    """
    forward = lambda x: 0.25 - 0.25 * jnp.exp(x[0])
    build = autobounds.taylor_bounds(
        forward, 2, composition_algorithm="specialized", composition_implementation=implementation
    )
    bound = jax.jit(build)(jnp.zeros(1, dtype), trust_region_size=dtype(0.2))
    point = jnp.array([0.1 / 128], dtype)
    reference = jax.jit(forward)(point)
    bounds = jax.jit(lambda x: bound(x))(point)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(
        ia.lower(bounds),
        ia.upper(bounds),
        reference,
        msg=f"scaled exp native cancellation {dtype} {implementation}",
    )
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_softplus_scalar_supplied_range_width(dtype):
    region = Interval(jnp.array([-1], dtype), jnp.array([1], dtype))
    inner = MixedIntervalPolynomial.create(
        jnp.array([3, 5], dtype), Interval(jnp.array([8], dtype), jnp.array([8], dtype)), dim=1
    )
    supplied = Interval(jnp.array(71 / 32, dtype), jnp.array(16, dtype))
    arithmetic = TaylorEnclosureArithmetic(2, region, composition_algorithm="specialized")
    top = arithmetic.get_elementwise_fun("softplus")(inner, supplied).interval_coeffs
    width = np.asarray(top.upper - top.lower)
    # Fused Warp endpoint reference for the same stored polynomial and range.
    endpoints = (
        (7.620593070983887, 8.72048282623291)
        if dtype == jnp.float32
        else (7.620593014579466, 8.72048187622033)
    )
    reference = np.diff(np.asarray(endpoints, dtype=width.dtype))
    np.testing.assert_array_max_ulp(width, reference, maxulp=4)
