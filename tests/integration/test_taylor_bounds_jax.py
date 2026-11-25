"""JAX-only end-to-end soundness tests for TaylorBounds.

This module intentionally imports no Warp code.  Containment is directional:
the original strict check is retained. The chain regression uses the explicit
ULP deferral policy: positive misses up to the threshold xfail; larger misses fail.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jnp_bounds import autobounds as ab
from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.types import Interval
from tests._containment import ContainmentCheck
from tests._primitive_references import PRIMITIVES

jax.config.update("jax_enable_x64", True)

_BACKENDS = [
    "jax",
    pytest.param("warp", marks=pytest.mark.warp),
    pytest.param("warp_fused", marks=pytest.mark.warp),
]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("spelling", ["division", "reciprocal", "integer_pow", "float_pow"])
def test_public_reciprocal_spellings_and_native_coefficients(
    dtype, degree, compiled, spelling, monkeypatch
):
    """Check fixed terms and containment against compiled native JAX."""
    from unittest.mock import Mock

    from jnp_bounds.jax_enclosures.primitives.pow import candidates

    functions = {
        "division": lambda x: 1 / x,
        "reciprocal": jnp.reciprocal,
        "integer_pow": lambda x: x**-1,
        "float_pow": lambda x: x**-1.0,
    }
    forward = functions[spelling]
    implementation = Mock(wraps=candidates.reciprocal_quadratic_bounds)
    monkeypatch.setattr(candidates, "reciprocal_quadratic_bounds", implementation)
    bound_fn = ab.taylor_bounds(forward, degree, composition_algorithm="specialized")
    build = lambda center: bound_fn(center, trust_region_size=dtype(0.5))
    build = jax.jit(build) if compiled else build
    # Composition uses compiled native JAX even for an eager caller.
    # Eager f64 float pow can differ by one ULP at the center.
    reference = jax.jit(forward)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for center in (-1.25, 1.25):
        x0 = jnp.asarray([center], dtype)
        bound = build(x0)
        polynomial = bound.polynomial_enclosure
        np.testing.assert_array_equal(polynomial.real_coeffs[0], reference(x0))
        derivative = jax.jvp(reference, (x0,), (jnp.ones_like(x0),))[1]
        np.testing.assert_allclose(
            polynomial.real_coeffs[1], derivative, rtol=8 * np.finfo(np.dtype(dtype)).eps, atol=0
        )
        for offset in np.linspace(-0.25, 0.25, 9):
            x = x0 + dtype(offset)
            lower, upper = ia.endpoints(bound(x))
            check.observe(
                lower,
                upper,
                reference(x),
                msg=f"{spelling} d={degree} {dtype} jit={compiled} offset={offset}",
            )
    assert (implementation.call_count > 0) == (degree == 2)
    check.finish()


@pytest.mark.warp
@pytest.mark.parametrize("degree", [2, 3])
def test_float_pow_fixed_matches_compiled_native_at_reciprocal_centers(degree):
    if jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")

    def forward(x):
        return x**-1.0

    def builder(backend):
        bounds = ab.taylor_bounds(
            forward,
            degree,
            composition_algorithm="specialized",
            composition_implementation=backend,
        )
        return lambda x: bounds(x, trust_region_size=jnp.float64(0.5))

    eager = builder("jax")
    compiled = jax.jit(eager)
    warp = builder("warp")
    fused = builder("warp_fused")
    reference = jax.jit(forward)
    for center in (-1.25, 1.25):
        x = jnp.asarray([center], jnp.float64)
        fixed = np.asarray(eager(x).polynomial_enclosure.real_coeffs)
        np.testing.assert_array_equal(fixed[0], reference(x))
        for build in (compiled, warp, fused):
            other = np.asarray(build(x).polynomial_enclosure.real_coeffs)
            np.testing.assert_array_equal(other.view(np.uint64), fixed.view(np.uint64))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_specialized_preserves_mixed_reciprocal_activation_composers(dtype, monkeypatch):
    from jnp_bounds.jax_enclosures.composition import nodes

    def generic_was_not_selected(*args, **kwargs):
        raise AssertionError("The mixed specialized chain selected generic composition")

    monkeypatch.setattr(nodes, "generic", generic_was_not_selected)
    forward = lambda x: jax.nn.softplus(jax.nn.swish(1 / x))
    build = ab.taylor_bounds(forward, 2, composition_algorithm="specialized")
    x0 = jnp.asarray([1.25], dtype)
    bound = jax.jit(lambda x: build(x, trust_region_size=dtype(0.5)))(x0)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for offset in (-0.25, -0.125, 0, 0.125, 0.25):
        x = x0 + dtype(offset)
        lower, upper = ia.endpoints(bound(x))
        check.observe(lower, upper, forward(x), msg=f"mixed specialized {dtype} offset={offset}")
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("implementation", _BACKENDS)
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("shared_region", [False, True])
def test_specialized_reciprocal_public_query_batches(dtype, implementation, dim, shared_region):
    """Per-query regions broadcast independently across three output features."""
    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    shifts = jnp.asarray([0, 0.25, 0.5], dtype)
    weights = jnp.arange(1, dim + 1, dtype=dtype) / (dim * (dim + 1) / 2)
    forward = lambda x: 1 / ((x @ weights)[..., None] + shifts)
    centers = jnp.asarray([[-2], [-1], [1], [2], [3]], dtype)
    centers = jnp.broadcast_to(centers, (5, dim))
    widths = jnp.asarray(0.2 if shared_region else [[0.1], [0.15], [0.2], [0.25], [0.3]], dtype)
    build = ab.taylor_bounds(
        forward,
        2,
        batched=True,
        composition_algorithm="specialized",
        composition_implementation=implementation,
    )
    bound = jax.jit(lambda c, w: build(c, trust_region_size=w))(centers, widths)
    polynomial = bound.polynomial_enclosure
    assert polynomial.real_coeffs.shape == (dim + 1, 5, 3)
    assert polynomial.interval_coeffs.shape == (dim * (dim + 1) // 2, 5, 3)
    np.testing.assert_array_equal(polynomial.real_coeffs[0], jax.jit(forward)(centers))
    gradient = jax.jit(jax.vmap(jax.jacfwd(forward)))(centers)
    from jnp_bounds.polynomial_layout import quadratic_layout

    axes, _ = quadratic_layout(dim)
    gradient = jnp.moveaxis(gradient[..., list(axes)], -1, 0)
    np.testing.assert_allclose(
        polynomial.real_coeffs[1:], gradient, rtol=8 * np.finfo(np.dtype(dtype)).eps, atol=0
    )
    evaluate = jax.jit(lambda b, x: b(x))
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for fraction in np.linspace(-0.5, 0.5, 9):
        points = centers + dtype(fraction) * widths
        lower, upper = ia.endpoints(evaluate(bound, points))
        check.observe(
            lower,
            upper,
            jax.jit(forward)(points),
            msg=f"{implementation} {dtype} query batches fraction={fraction}",
        )
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "representation", ["endpoints", "midpoint_radius", "scalar_radius"], indirect=True
)
def test_scalar_vector_addition_preserves_coefficients(
    dtype, width, batched, compiled, representation
):
    """Scalar coefficients broadcast across outputs, including equal axis lengths."""
    shifts = jnp.arange(width, dtype=dtype)

    def forward(x):
        scalar = jax.nn.softplus(x[0])
        vector = jax.nn.softplus(x + shifts)
        return scalar + vector, scalar + shifts, shifts - scalar

    centers = jnp.asarray([[0.25], [1.25]] if batched else [0.25], dtype)
    region = ia.from_endpoints(centers - dtype(0.25), centers + dtype(0.25), like=representation)
    build = ab.taylor_bounds(forward, 2, composition_algorithm="generic", batched=batched)
    native = jax.vmap(forward) if batched else forward
    if compiled:
        build, native = jax.jit(build), jax.jit(native)
    bounds = build(centers, x_trust_region=region)
    values, derivatives = jax.jvp(native, (centers,), (jnp.ones_like(centers),))
    for bound, value, derivative in zip(bounds, values, derivatives, strict=True):
        poly = bound.polynomial_enclosure
        assert poly.real_coeffs.shape == (2, *value.shape)
        assert poly.interval_coeffs.shape == (1, *value.shape)
        assert type(poly.interval_coeffs) is representation
        np.testing.assert_array_equal(poly.real_coeffs[0], value)
        np.testing.assert_allclose(
            poly.real_coeffs[1], derivative, rtol=8 * np.finfo(np.dtype(dtype)).eps, atol=0
        )
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for offset in (-0.125, 0.0, 0.125):
        points = centers + dtype(offset)
        for bound, value in zip(bounds, native(points), strict=True):
            lower, upper = ia.endpoints(bound(points))
            check.observe(lower, upper, value, msg=f"width={width} offset={offset}")
    check.finish()


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(
    "representation", ["endpoints", "midpoint_radius", "scalar_radius"], indirect=True
)
def test_scalar_nonlinearity_after_reduction(degree, dtype, representation):
    """A scalar result still has a polynomial in every bounded input coordinate."""
    from jnp_bounds.polynomial_layout import MonomialLayout

    forward = lambda x: jnp.exp(jnp.sum(x))
    centers = jnp.asarray([[0.25, -0.5, 0.125], [0.5, 0.25, -0.25]], dtype)
    radii = jnp.asarray([[0.125], [0.25]], dtype)
    region = ia.from_endpoints(centers - radii, centers + radii, like=representation)
    build = jax.jit(
        ab.taylor_bounds(forward, degree, composition_algorithm="generic", batched=True)
    )
    bounds = build(centers, x_trust_region=region)
    poly = bounds.polynomial_enclosure
    fixed = MonomialLayout(3, degree - 1).coeff_len
    assert poly.real_coeffs.shape == (fixed, 2)
    assert poly.interval_coeffs.shape == (MonomialLayout(3, degree).coeff_len - fixed, 2)
    assert type(poly.interval_coeffs) is representation
    native = jax.jit(jax.vmap(forward))
    np.testing.assert_array_equal(poly.real_coeffs[0], native(centers))
    if degree >= 2:
        gradient = jax.jit(jax.vmap(jax.jacfwd(forward)))(centers)
        np.testing.assert_allclose(
            poly.real_coeffs[1:4], gradient.T, rtol=8 * np.finfo(np.dtype(dtype)).eps, atol=0
        )
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    evaluate = jax.jit(lambda b, x: b(x))
    for direction in ((0, 0, 0), (-0.5, 0.25, 0.5), (0.5, -0.25, -0.5)):
        points = centers + radii * jnp.asarray(direction, dtype)
        lower, upper = ia.endpoints(evaluate(bounds, points))
        check.observe(lower, upper, native(points), msg=f"degree={degree} direction={direction}")
    check.finish()


# Degrees each primitive registers in JAX; softplus also has a degree-0 range.
JAX_DEGREES = {
    "softplus": (0, 1, 2, 3),
    "exp": (1, 2, 3),
    "tanh": (1, 2, 3),
    "sigmoid": (1, 2, 3),
    "sin": (1, 2, 3),
    "cos": (1, 2, 3),
    "swish": (1, 2, 3),
    "log": (1, 2, 3),
    "gelu": (1, 2, 3),
    **{spec.name: (1, 2, 3) for spec in PRIMITIVES.values() if spec.primitive in ("pow", "ipow")},
}


@pytest.mark.parametrize("primitive", sorted(PRIMITIVES))
def test_registered_degrees(primitive):
    from jnp_bounds.primitives import catalog

    provider = catalog.get(PRIMITIVES[primitive].primitive)
    registered = {spec.degree for spec in provider.jax.enclosures}
    assert registered == set(JAX_DEGREES[primitive])


@pytest.mark.parametrize(
    "primitive,degree", [(p, d) for p in sorted(PRIMITIVES) for d in JAX_DEGREES[p] if d > 0]
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_registered_activation_dispatch(
    primitive, degree, dtype, compiled, wrapped, representation, monkeypatch
):
    """Provider dispatch covers vector outputs and wrapped scalar intermediates."""
    from jnp_bounds import interval_arithmetic as ia
    from jnp_bounds.primitives import catalog

    spec = PRIMITIVES[primitive]
    native = jax.jit(lambda x: spec.native(x[0])) if wrapped else spec.native
    center = jnp.asarray([0.25 + spec.origin], dtype)
    region = ia.from_endpoints(center - 0.5, center + 0.5, like=representation)
    provider = catalog.get(spec.primitive)
    expected = catalog.jax_enclosure(provider, degree, dtype, spec.params)(center, region)
    original = catalog.jax_enclosure
    calls = []

    def selected(provider, degree, dtype, params=()):
        enclosure = original(provider, degree, dtype, params)

        def recorded(c, r):
            calls.append(type(r))
            return enclosure(c, r)

        return recorded

    monkeypatch.setattr(catalog, "jax_enclosure", selected)
    scalar = catalog.jax_elemental(provider, spec.params)
    jax.tree.map(np.testing.assert_array_equal, scalar(center, region, degree), expected)
    calls.clear()
    build = ab.taylor_bounds(
        native,
        degree,
        composition_algorithm="generic",
        interval_representation="endpoints" if representation is Interval else "midpoint_radius",
    )
    evaluate = lambda x: build(x, trust_region_size=jnp.asarray(1, dtype))
    result = (jax.jit(evaluate) if compiled else evaluate)(center).polynomial_enclosure
    assert result.data_shape == (() if wrapped else center.shape)
    assert calls and all(t is representation for t in calls)
    assert type(result.interval_coeffs) is representation
    # Native AD is context-dependent: XLA may simplify the compiled JVP (sqrt
    # uses rsqrt) differently from eager evaluation of its division by sqrt.
    reference = jax.jit if compiled else lambda f: f
    np.testing.assert_array_equal(result.real_coeffs[0], reference(native)(center))
    if degree >= 2:
        derivative = reference(lambda x: jax.jvp(native, (x,), (jnp.ones_like(x),))[1])(center)
        np.testing.assert_array_equal(result.real_coeffs[1], derivative)


@pytest.mark.parametrize(
    "primitive,degree",
    [(p, d) for p in sorted(PRIMITIVES) for d in range(5) if d not in JAX_DEGREES[p]],
)
def test_migrated_activation_rejects_unsupported_degree(primitive, degree):
    """An unavailable provider degree raises instead of falling back."""
    from jnp_bounds.primitives import catalog

    spec = PRIMITIVES[primitive]
    center = jnp.asarray([0.25 + spec.origin], jnp.float32)
    region = Interval(center - 0.5, center + 0.5)
    native = spec.native
    for request in (
        lambda: catalog.jax_elemental(catalog.get(spec.primitive), spec.params)(
            center, region, degree
        ),
        lambda: ab.taylor_bounds(native, degree, composition_algorithm="generic")(
            center, trust_region_size=jnp.asarray(1, center.dtype)
        ),
    ):
        with pytest.raises(
            NotImplementedError,
            match=f"{spec.primitive} has no JAX degree-{degree} enclosure"
            "|max_degree=0 not implemented yet",
        ):
            request()


def test_pow_bindings_fix_exponent_and_native_chain():
    """Root primitives and static pow_p exponents bind the pow provider's parameters."""
    from jnp_bounds.primitives import bindings

    params = lambda p, native: (("exponent", p), ("native", native))
    registered = bindings.snapshot().primitives
    assert registered[jax.lax.sqrt_p].params == params(0.5, "sqrt")
    assert registered[jax.lax.rsqrt_p].params == params(-0.5, "rsqrt")
    # The real cube root, not float pow(x, 1/3), which is NaN for x < 0.
    assert registered[jax.lax.cbrt_p].params == params(1 / 3, "cbrt")
    literal = jnp.asarray(2.5, jnp.float32)
    assert bindings.pow_binding(literal) == bindings.Binding("pow", params(2.5, "pow"))
    assert bindings.pow_binding(np.full(3, 0.5)) == bindings.Binding("pow", params(0.5, "pow"))
    for rejected in (None, np.asarray([0.5, 2.0]), np.asarray(2)):
        with pytest.raises(NotImplementedError, match="exponent"):
            bindings.pow_binding(rejected)


@pytest.mark.parametrize(
    "implementation", [pytest.param("warp_fused", marks=pytest.mark.warp), "jax"]
)
@pytest.mark.parametrize(
    "forward,centers",
    [
        (jnp.square, (-1.25, 0.0)),
        (lambda x: x**-3, (-1.25, 1.25)),
        (lambda x: x**31, (-1.0, 0.0)),
        (lambda x: x**-7, (-1.25, 1.25)),
    ],
    ids=["square", "negative", "large_positive", "large_negative"],
)
def test_ipow_nested_query_batch_dispatch(implementation, forward, centers):
    dtype = jnp.float32
    points = jnp.asarray(centers, dtype)[:, None]
    width = jnp.asarray([[0.25], [0.5]], dtype)
    wrapped = jax.jit(forward)
    build = ab.taylor_bounds(
        wrapped,
        2,
        batched=True,
        composition_algorithm="specialized",
        composition_implementation=implementation,
    )
    bound = jax.jit(lambda x, size: build(x, trust_region_size=size))(points, width)
    value, derivative = jax.jvp(wrapped, (points,), (jnp.ones_like(points),))
    fixed = bound.polynomial_enclosure.real_coeffs
    np.testing.assert_array_equal(fixed[0], value)
    np.testing.assert_array_equal(fixed[1], derivative)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for t in (-0.5, 0.0, 0.5):
        x = points + dtype(t) * width
        check.observe(*ia.endpoints(bound(x)), wrapped(x), msg=f"{implementation} t={t}")
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_ipow_higher_degree_jax(dtype):
    x0 = jnp.array([1.0], dtype=dtype)
    build = ab.taylor_bounds(
        lambda x: x**5, 4, composition_algorithm="generic", composition_implementation="jax"
    )
    bound = build(x0, trust_region_size=jnp.array(0.5, dtype=x0.dtype))
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    for x in (x0 - 0.25, x0, x0 + 0.25):
        check.observe(*ia.endpoints(bound(x)), x**5, msg="degree-four ipow")
    check.finish()


@pytest.mark.parametrize("compiled", [False, True])
def test_pow_rejects_traced_exponents(compiled):
    """Runtime-parameter and input-dependent exponents are rejected; literals and
    closed-over constants bind."""
    x0, size = jnp.asarray([2.0]), jnp.asarray(0.5)
    by_argument = ab.taylor_bounds(lambda y, x: x**y, 2, composition_algorithm="generic")
    by_input = ab.taylor_bounds(lambda x: x**x, 2, composition_algorithm="generic")
    expected = ab.taylor_bounds(lambda x: x**2.5, 2, composition_algorithm="generic")(
        x0, trust_region_size=size
    )
    constant = jnp.full(1, 2.5)
    closed = ab.taylor_bounds(lambda x: x**constant, 2, composition_algorithm="generic")(
        x0, trust_region_size=size
    )
    jax.tree.map(
        np.testing.assert_array_equal, closed.polynomial_enclosure, expected.polynomial_enclosure
    )
    for request in (
        lambda: by_argument(jnp.asarray(2.5), x0, trust_region_size=size),
        lambda: by_input(x0, trust_region_size=size),
    ):
        with pytest.raises(NotImplementedError, match="static exponent"):
            (jax.jit(request) if compiled else request)()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("native,center", [(jnp.cbrt, -2.25), (lambda x: x**3.0, -2.25)])
def test_pow_negative_region_contains_native(native, center, degree, dtype):
    """Odd real roots and integer powers bound negative regions through the public API."""
    from jnp_bounds import interval_arithmetic as ia

    x0 = jnp.asarray([center], dtype)
    bound = jax.jit(
        lambda x: ab.taylor_bounds(native, degree, composition_algorithm="generic")(
            x, trust_region_size=dtype(1)
        )
    )(x0)
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for t in np.linspace(-0.5, 0.5, 11):
        x = x0 + dtype(t)
        lo, hi = (np.asarray(v) for v in ia.endpoints(bound(x)))
        check.observe(lo, hi, np.asarray(jax.jit(native)(x)), msg=f"d={degree} t={t}")
    check.finish()


@pytest.mark.parametrize("primitive", ["log"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_public_bounds_are_nan_outside_the_domain(primitive, dtype, degree):
    """taylor_bounds of f(x) on batched regions: one inside the domain, one
    touching its boundary and one crossing it. Invalid lanes retain native fixed
    terms and have NaN top and evaluated bounds.
    """
    spec = PRIMITIVES[primitive]
    edge = float(spec.domain[0])
    centers = jnp.asarray([[edge + 1.0], [edge + 0.5], [edge + 0.25]], dtype)
    sizes = jnp.asarray([[1.0], [1.0], [1.0]], dtype)
    build = ab.taylor_bounds(
        spec.native,
        degree,
        composition_algorithm="generic",
        batched=True,
        composition_implementation="jax",
    )
    bounds = jax.jit(lambda c, r: build(c, trust_region_size=r))(centers, sizes)
    polynomial = bounds.polynomial_enclosure
    lo, hi = (np.asarray(x) for x in ia.endpoints(polynomial.interval_coeffs))

    @jax.jit
    def fixed(arg):
        tangent = jnp.ones_like(arg)

        def derivative(x):
            return jax.jvp(spec.native, (x,), (tangent,))[1]

        coefficients = [
            spec.native(arg),
            derivative(arg),
            jax.jvp(derivative, (arg,), (tangent,))[1] / 2,
        ]
        return jnp.stack(coefficients[:degree])

    np.testing.assert_array_equal(polynomial.real_coeffs, fixed(centers))
    assert all(np.all(np.isfinite(v[:, 0])) for v in (lo, hi))
    assert all(np.all(np.isnan(v[:, 1:])) for v in (lo, hi))
    points = centers + jnp.asarray(0.25, dtype)
    evaluated = jax.jit(lambda b, x: b(x))(bounds, points)
    out_lo, out_hi = (np.asarray(x) for x in ia.endpoints(evaluated))
    assert np.all(np.isnan(out_lo[1:])) and np.all(np.isnan(out_hi[1:]))
    truth = np.asarray(jax.jit(spec.native)(points))
    assert np.all(out_lo[0] <= truth[0]) and np.all(truth[0] <= out_hi[0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("lifted", [False, True])
@pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU reduction-layout regression")
def test_batched_affine_coefficients_use_native_jvp_layout(dtype, lifted):
    """Fixed coefficients retain native batched contraction orientation."""
    rng = np.random.default_rng(4721)
    weights = jnp.asarray(rng.normal(size=(32, 32)), dtype)
    centers = jnp.asarray(rng.normal(size=(40, 32)), dtype)
    slopes = jnp.asarray(rng.normal(size=(40, 32)), dtype)
    zeros = jnp.zeros((40, 1), dtype)

    def forward(w, center, slope, t):
        return w @ (center + slope * t)

    def captured(center, slope, t):
        return forward(weights, center, slope, t)

    bound = ab.taylor_bounds(
        forward if lifted else captured,
        2,
        composition_algorithm="generic",
        composition_implementation="jax",
    )

    def build(w, center, slope, t):
        args = (w, center, slope, t) if lifted else (center, slope, t)
        return bound(*args, trust_region_size=jnp.asarray(0.02, dtype))

    bounds = jax.jit(jax.vmap(build, in_axes=(None, 0, 0, 0)))(weights, centers, slopes, zeros)

    def reference(w, center, slope, t):
        f = lambda t: forward(w, center, slope, t) if lifted else captured(center, slope, t)
        return jax.jvp(f, (t,), (jnp.ones_like(t),))

    value, tangent = jax.jit(jax.vmap(reference, in_axes=(None, 0, 0, 0)))(
        weights, centers, slopes, zeros
    )
    coeffs = bounds.polynomial_enclosure.real_coeffs
    assert coeffs.dtype == dtype
    np.testing.assert_array_equal(coeffs[:, 0], value)
    np.testing.assert_array_equal(coeffs[:, 1], tangent)


@pytest.mark.parametrize("native", [jnp.sin, jnp.cos, jax.nn.softplus, jax.nn.gelu])
@pytest.mark.parametrize("wrapper", [jax.jit, jax.checkpoint, lambda f: jax.jit(jax.jit(f))])
def test_fp64_nested_calls_are_handled_by_public_bound_api(native, wrapper) -> None:
    """Call boundaries preserve the registered primitive or composition route."""
    x0 = jnp.asarray([0.2], dtype=jnp.float64)
    bound_fn = ab.taylor_bounds(
        wrapper(native), 2, composition_algorithm="generic", composition_implementation="jax"
    )
    bounds = bound_fn(x0, trust_region_size=jnp.asarray(0.06, dtype=jnp.float64))
    evaluated = ipoly.eval(bounds.polynomial_enclosure, jnp.asarray([0.01], dtype=jnp.float64))
    assert isinstance(evaluated, Interval)
    truth = native(x0 + 0.01)
    assert np.all(np.asarray(evaluated.lower) <= np.asarray(truth))
    assert np.all(np.asarray(truth) <= np.asarray(evaluated.upper))


def _chain_cases():
    # The generic JAX composition compiles 40k+ StableHLO lines once dim >= 2
    # and depth >= 2 (about 100-425s of XLA compile at dim 3); the specialized
    # JAX path stays under ~20s and Warp under 2s at depth 8.
    for dim in (1, 2, 3):
        for algorithm, implementation in (
            (None, "jax"),
            ("specialized", "jax"),
            ("specialized", "warp"),
            ("specialized", "warp_fused"),
        ):
            for degree in (1, 2, 3) if implementation == "jax" or dim == 1 else (1, 2):
                for depth in (1, 2, 4, 8):
                    marks = [pytest.mark.warp] if implementation != "jax" else []
                    # Cubic multidimensional composition currently uses the
                    # generic path even when specialized is selected.
                    if (
                        implementation == "jax"
                        and dim >= 2
                        and depth >= 2
                        and (algorithm is None or degree == 3)
                    ):
                        marks.append(pytest.mark.slow)
                    if degree == 3 and dim == 1 and algorithm is None and depth >= 4:
                        marks.append(pytest.mark.slow)
                    yield pytest.param(
                        "softplus", degree, dim, algorithm, implementation, depth, marks=marks
                    )

    for primitive in ("exp", "log"):
        for dim in (1, 3):
            for implementation in ("jax", "warp", "warp_fused"):
                for depth in (2, 8) if primitive == "exp" else (2,):
                    marks = [] if implementation == "jax" else [pytest.mark.warp]
                    if depth == 8:
                        marks.append(pytest.mark.slow)
                    yield pytest.param(
                        primitive, 2, dim, "specialized", implementation, depth, marks=marks
                    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("ulp_tolerance", [4.0])
@pytest.mark.parametrize(
    "primitive,degree,dim,algorithm,implementation,depth", list(_chain_cases())
)
def test_public_primitive_chain_evaluation(
    dtype, depth, ulp_tolerance, algorithm, implementation, dim, degree, primitive
):
    """Compare the public point evaluator to a separately compiled JAX chain."""

    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")

    def forward(x):
        for _ in range(depth):
            x = PRIMITIVES[primitive].native(x)
            if primitive == "exp":
                x = 0.5 - 0.5 * x
            elif primitive == "log":
                x = 1 + x
        return x

    bound_fn = ab.taylor_bounds(
        forward,
        degree,
        composition_implementation=implementation,
        composition_algorithm=algorithm,
        batched=True,
    )
    build = jax.jit(lambda x0, radius: bound_fn(x0, trust_region_size=2 * radius[:, None]))

    @jax.jit
    def evaluate(bounds, points):
        if bounds.batched:
            return jax.vmap(bounds, in_axes=1, out_axes=1)(points)
        return jax.vmap(lambda bound, xs: jax.vmap(bound)(xs))(bounds, points)

    target = jax.jit(jax.vmap(jax.vmap(forward)))
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    # One compiled batch per depth/dtype; centers and radii are runtime inputs.
    centers, radii = np.meshgrid(
        np.asarray(
            [-120, -100, -40, -20, -2, -1, -0.37, 0, 0.37, 1, 2, 20, 40, 100, 120]
            if primitive == "softplus"
            else [1 if primitive == "log" else 0],
            dtype=np_dtype,
        ),
        np.asarray(
            [0.005, 0.02, 0.5, 1, 2]
            if primitive == "softplus"
            else [0.25 if primitive == "log" else 1],
            dtype=np_dtype,
        ),
        indexing="ij",
    )
    centers, radii = centers.ravel(), radii.ravel()
    witnesses = np.where(
        centers == np_dtype(0.37),
        np_dtype(0.3669529855251312),
        np.where(centers == 20, np_dtype(20.00122049490079), centers),
    )
    # Keep the saved witnesses wherever they lie inside the tested region.
    witnesses = np.where(np.abs(witnesses.astype(np.float64) - centers) < radii, witnesses, centers)
    points = np.concatenate(
        (
            centers[:, None]
            + np.linspace(-0.99 * radii, 0.99 * radii, 33, axis=-1).astype(np_dtype),
            witnesses[:, None],
            np.nextafter(centers, np_dtype(-np.inf))[:, None],
            np.nextafter(centers, np_dtype(np.inf))[:, None],
        ),
        axis=1,
    )[..., None]
    assert np.all(np.abs(points[..., 0].astype(np.float64) - centers[:, None]) < radii[:, None])
    # Independent coordinates exercise multidimensional dispatch and batching;
    # signed mixed terms are audited in the composition quotient test.
    points = np.repeat(points, dim, axis=-1)
    center_vectors = np.repeat(centers[:, None], dim, axis=-1)
    bounds = build(jnp.asarray(center_vectors), jnp.asarray(radii))
    result = evaluate(bounds, jnp.asarray(points))
    assert isinstance(result, Interval)
    lower, upper, truth = map(np.asarray, (result.lower, result.upper, target(jnp.asarray(points))))
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=ulp_tolerance)
    failures = []
    # Only diagnostics run on the host; all enclosure and function work is batched.
    for i, (center, radius) in enumerate(zip(centers, radii, strict=True)):
        try:
            check.observe(
                lower[i],
                upper[i],
                truth[i],
                msg=f"public {primitive} degree={degree} dim={dim} depth={depth} center={center} radius={radius}",
            )
        except AssertionError as exc:
            failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("degree", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("implementation", _BACKENDS)
def test_public_sin_affine_cos_contains_native(dtype, degree, dim, implementation):
    """cos(sin(x @ W1 + b1) @ W2 + b2) through the default path: the sin/cos
    quadratic/generic transfer. Signed weights mix coordinates, so cross terms
    and sign changes enter both compositions; radii span many periods.

    Reference: exact arithmetic on the stored weights and points (mpmath), not
    native forward evaluation. Native rounding of intermediates such as
    x @ W1 + b1 ~ 2000 at center 1000 moves sin by ~1e-5 in float32, and
    float32 GPU matmul defaults to reduced precision; neither is under test.

    Known failures (kept deliberately): misses of a few output ulps at radius
    0.01 (float32; float64 degree 1), and ~700 ulp float32 misses at center 1000
    and radius 0.01. Generic composition misses identically, and tanh graphs
    show the same few-ulp misses: fixed coefficients of the affine layers are
    rounded but not enclosed. At center 1000 the hidden pre-activation ~2000
    rounds by ~1e-4 in float32, which sin passes on with unit slope.
    """
    from mpmath import mp

    np_dtype = np.dtype(dtype)
    rng = np.random.default_rng(dim)
    w1, w2 = (rng.uniform(-2, 2, (dim, 3)), rng.uniform(-2, 2, (3, 2)))
    b1, b2 = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 2)
    w1, w2, b1, b2 = (jnp.asarray(v, dtype) for v in (w1, w2, b1, b2))
    exact = [[[mp.mpf(float(v)) for v in row] for row in np.atleast_2d(m)] for m in (w1, w2)]
    exact_b1, exact_b2 = ([mp.mpf(float(v)) for v in b] for b in (b1, b2))

    def reference(x):
        hidden = [
            mp.sin(sum(mp.mpf(float(xi)) * exact[0][i][j] for i, xi in enumerate(x)) + exact_b1[j])
            for j in range(3)
        ]
        return [
            mp.cos(sum(h * exact[1][j][k] for j, h in enumerate(hidden)) + exact_b2[k])
            for k in range(2)
        ]

    def forward(x):
        return jnp.cos(jnp.sin(x @ w1 + b1) @ w2 + b2)

    if implementation != "jax" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    bound_fn = ab.taylor_bounds(
        forward, degree, composition_algorithm="generic", composition_implementation=implementation
    )
    build = jax.jit(lambda x0, size: bound_fn(x0, trust_region_size=size))
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=4)
    failures = []
    offsets = rng.uniform(-1, 1, (64, dim))
    offsets[:4] = np.sign(rng.uniform(-1, 1, (4, dim)))  # Corners.
    with mp.workdps(50):
        for center in (0.0, 0.37, -3.0, 1000.0):
            for radius in (0.01, 0.5, 4.0, 40.0):
                x0 = np.full(dim, center, np_dtype)
                bounds = build(jnp.asarray(x0), jnp.asarray(2 * radius, dtype))
                # Clip to the region as rounded in dtype, x0 -/+ radius.
                r = np_dtype.type(radius)
                points = np.clip((x0 + radius * offsets).astype(np_dtype), x0 - r, x0 + r)
                result = jax.jit(jax.vmap(bounds))(jnp.asarray(points))
                truth = np.array([reference(x) for x in points], dtype=object)
                try:
                    check.observe(
                        np.asarray(result.lower).astype(object),
                        np.asarray(result.upper).astype(object),
                        truth,
                        msg=f"{implementation} degree={degree} dim={dim} center={center} "
                        f"radius={radius}",
                    )
                except AssertionError as exc:
                    failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("width", [1, 7])
def test_coefficient_major_batched_affine_matches_forward_ad(dtype, dim, width):
    """Exact dyadic affine graph isolates layout from reduction-rounding changes."""
    weights = (jnp.arange(dim * width, dtype=dtype).reshape(dim, width) - 3) / 8
    centers = jnp.arange(5 * dim, dtype=dtype).reshape(5, dim) / 16
    bias = jnp.arange(width, dtype=dtype) / 4

    def forward(w, b, x):
        return x @ w + b

    seen = []

    def trace(eqn, inputs, outputs, region):
        for output in outputs:
            if not output.is_constant():
                seen.append(output.enclosure.real_coeffs.shape)
                assert output.enclosure.real_coeffs.shape[1] == centers.shape[0]

    build = ab.taylor_bounds(
        forward, 2, composition_algorithm="generic", batched=True, trace_hook=trace
    )
    bounds = jax.jit(build)(weights, bias, centers, trust_region_size=jnp.asarray(0.125, dtype))
    value = jax.jit(jax.vmap(forward, in_axes=(None, None, 0)))(weights, bias, centers)
    derivative = jax.jit(jax.vmap(jax.jacfwd(forward, argnums=2), in_axes=(None, None, 0)))(
        weights, bias, centers
    )
    coeffs = bounds.polynomial_enclosure.real_coeffs
    assert seen
    assert coeffs.shape == (dim + 1, 5, width)
    np.testing.assert_array_equal(coeffs[0], value)
    # Monomial linear coefficient order follows the existing exponent table.
    exponents = np.asarray(bounds.polynomial_enclosure.exponents)[1:]
    np.testing.assert_array_equal(coeffs[1:], np.einsum("bhd,cd->cbh", derivative, exponents))
    points = centers + jnp.asarray(0.03125, dtype)
    np.testing.assert_array_equal(
        jax.jit(lambda b, x: b(x))(bounds, points),
        jax.vmap(forward, in_axes=(None, None, 0))(weights, bias, points),
    )
