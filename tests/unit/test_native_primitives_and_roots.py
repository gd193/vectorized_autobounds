"""Native primitive and register-stage contracts on CPU, CUDA, and offline PTX."""

from collections.abc import Iterator
from itertools import product
from typing import Literal, NotRequired, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds import polynomial_roots
from jnp_bounds.primitives import registry
from jnp_bounds.primitives.composition import working_coefficient_layout
from jnp_bounds.runtime import roots, stages
from jnp_bounds.runtime.compiler import compile_cuda_ptx
from jnp_bounds.runtime.compose import compose_enclosure, emit_compose_kernel, scalar_enclosure
from jnp_bounds.runtime.ffi import KernelSpec
from jnp_bounds.runtime.ptx_audit import audit_ptx
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from tests._containment import ContainmentCheck
from tests._polynomial_references import exact_range, layouts, operand, region
from tests._primitive_references import (
    PRIMITIVES,
    PrimitiveReference,
    _pow_reference,  # pyright: ignore[reportPrivateUsage]
)

Backend = Literal["cpu", "cuda"]
_DTYPES = (np.float32, np.float64)
_CODECS = (Interval, MidpointRadius)
_SHARP = ("sin", "cos", "swish", "gelu")
_PATH = ("tanh", "sigmoid", *_SHARP)
_BASE = ("exp", "softplus", *_PATH, "log")
_SCALAR_SHARP = ("tanh", "sigmoid", "log", "sqrt", "reciprocal", "pow_5_2", "ipow_3")
_CENTERED_PATH = ("log", "reciprocal", "ipow_m1", "sqrt", "pow_5_2", "ipow_3", "ipow_4")
_REFERENCES = dict(PRIMITIVES)
for name, exponent, native in (
    ("pow_3_2", 1.5, "pow"),
    ("pow_m2", -2.0, "pow"),
    ("ipow_3", 3, "ipow"),
    ("ipow_m1", -1, "ipow"),
):
    _REFERENCES[name] = _pow_reference(
        name,
        exponent,
        native,
        lambda x, p=exponent, op=native: jax.lax.integer_pow(x, int(p)) if op == "ipow" else x**p,
    )
_SCALARS = (
    *_BASE,
    "sqrt",
    "rsqrt",
    "cbrt",
    "reciprocal",
    "pow_5_2",
    "pow_3_2",
    "pow_m2",
    "ipow_0",
    "ipow_1",
    "ipow_2",
    "ipow_3",
    "ipow_4",
    "ipow_m1",
    "ipow_m2",
)


@pytest.fixture(params=("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
def backend(request: pytest.FixtureRequest) -> Iterator[Backend]:
    platform = request.param
    try:
        device = jax.local_devices(backend=platform)[0]
    except IndexError, RuntimeError, ValueError:
        if platform == "cpu":
            raise
        pytest.skip("CUDA device required")
    with jax.enable_x64(True), jax.default_device(device):
        yield platform


def _primitive(reference: PrimitiveReference) -> str:
    assert reference.primitive is not None
    return reference.primitive


def _target(name, dim, degree, *, algorithm="specialized", provider=None, dtype=np.float32):
    reference = _REFERENCES[name]
    return registry.select_target(
        _primitive(reference),
        algorithm,
        reference.params,
        dim=dim,
        degree=degree,
        dtype=np.dtype(dtype),
        provider=provider,
    )


def test_registered_primitives_and_sharp_providers():
    assert registry.primitives() == frozenset((*_BASE, "pow", "ipow"))
    selected = tuple((name, f"{name}/sharp") for name in sorted(_SHARP))
    assert registry.providers(dict(selected)) == selected
    for name, provider in selected:
        assert registry.get(name, provider).id == provider


@pytest.mark.parametrize("name", ("exp", "ipow_3"))
@pytest.mark.parametrize("algorithm", ("specialized", "generic"))
def test_native_rejects_degree_four(name, algorithm):
    with pytest.raises(NotImplementedError):
        _target(name, 1, 4, algorithm=algorithm)


_RULES = (
    ("exp", 1, 2, "specialized", "sharp", "SharpScalar"),
    *((name, 1, 2, "specialized", "sharp", "SharpScalar") for name in _SCALAR_SHARP),
    ("exp", 3, 2, "specialized", "path", "MonotonePath"),
    ("softplus", 2, 2, "specialized", "path", "PathConvex"),
    *((name, 2, 2, "specialized", "path", "Path") for name in _PATH),
    ("softplus", 1, 3, "specialized", "path", "Cubic"),
    ("log", 2, 2, "specialized", "centered", "LogPath"),
    ("reciprocal", 2, 2, "specialized", "centered", "Reciprocal"),
    ("ipow_m1", 2, 2, "specialized", "centered", "Reciprocal"),
    ("sqrt", 2, 2, "specialized", "centered", "PositivePower"),
    ("pow_5_2", 2, 2, "specialized", "centered", "PositivePower"),
    ("ipow_3", 2, 2, "specialized", "centered", "Centered"),
    ("ipow_4", 2, 2, "specialized", "centered", "Centered"),
    ("exp", 1, 2, "generic", "generic", "Generic"),
    ("exp", 3, 1, "specialized", "generic", "Generic"),
)


@pytest.mark.parametrize("name,dim,degree,algorithm,header,cpp_algorithm", _RULES)
def test_native_selects_owning_algorithm_header(
    name, dim, degree, algorithm, header, cpp_algorithm
):
    target = _target(name, dim, degree, algorithm=algorithm)
    assert target.algo_header == f"{header}.hpp"
    assert target.algorithm_name == cpp_algorithm


@pytest.mark.parametrize(
    "dtype,dim,header,cpp_algorithm,cpp_primitive",
    (
        (np.float32, 1, "sharp", "SharpScalar", "SinSharp"),
        (np.float64, 1, "path", "Path", "Sin<T>"),
        (np.float32, 2, "path", "Path", "Sin<T>"),
    ),
)
def test_sin_sharp_uses_fp32_scalar_specialization(
    dtype, dim, header, cpp_algorithm, cpp_primitive
):
    target = _target("sin", dim, 2, provider="sin/sharp", dtype=dtype)
    assert target.algo_header == f"{header}.hpp"
    assert target.algorithm_name == cpp_algorithm
    assert target.prim_cpp == f"jnp::prim::{cpp_primitive}"


def _scalar_centers(name, reference):
    if name in ("cbrt", "reciprocal", "ipow_m1", "ipow_m2", "pow_m2"):
        # Both signs in one call, with each box separated from the singularity.
        return (-1.25, 1.0)
    if reference.domain[0] == 0:
        return (0.75, 1.5)
    return (-0.5, 0.125)


def _observe(check, bounds, values, msg):
    lo, hi = (np.full(len(values), value, dtype=object) for value in bounds)
    check.observe(lo, hi, np.asarray(values, dtype=object), msg=msg)


@pytest.mark.parametrize("name", _SCALARS)
@pytest.mark.parametrize("degree", (1, 2, 3))
@pytest.mark.parametrize("dtype", _DTYPES)
def test_scalar_enclosure(backend, name, degree, dtype):
    reference = _REFERENCES[name]
    centers = _scalar_centers(name, reference)
    center = jnp.asarray(centers, dtype)
    box = Interval(center - dtype(0.25), center + dtype(0.5))
    actual = scalar_enclosure(
        _primitive(reference), center, box, degree=degree, params=reference.params
    )
    assert actual.real_coeffs.shape == (degree, len(centers))
    assert actual.interval_coeffs.shape == (1, len(centers))
    assert actual.dtype == np.dtype(dtype) and isinstance(actual.interval_coeffs, Interval)

    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    exponents = tuple((k,) for k in range(degree + 1))
    with mp.workdps(80):
        for lane, c in enumerate(centers):
            for z in np.linspace(-0.25, 0.5, 25):
                z_mp = mp.mpf(float(z))
                bounds = exact_range(actual, lane, exponents, (z_mp,))
                _observe(
                    check,
                    bounds,
                    [reference.math(mp.mpf(c) + z_mp)],
                    f"{name}, center={c}, absolute domain=({c - 0.25}, {c + 0.5}), degree={degree}, offset={z}",
                )
    check.finish()


@pytest.mark.parametrize("name,lower", (("log", -0.5), ("log", 0.0), ("sqrt", -0.5)))
def test_scalar_invalid_domain(backend, name, lower):
    reference = _REFERENCES[name]
    center = jnp.asarray([0.5], np.float32)
    box = Interval(jnp.full_like(center, lower), jnp.ones_like(center))
    actual = scalar_enclosure(_primitive(reference), center, box, degree=3, params=reference.params)
    if name == "log":
        assert np.all(np.isnan(actual.real_coeffs))
    for endpoint in ia.endpoints(actual.interval_coeffs):
        assert np.all(np.isnan(endpoint))


# Composition cases vary degree and dimension without a Cartesian product over providers.
# Each row gives name, provider, dimension, degree, selector, and clipping.
_COMPOSITIONS = (
    *((name, None, 1, 2, "specialized", name in ("tanh", "log", "sqrt")) for name in _SCALAR_SHARP),
    *((name, f"{name}/sharp", 1, 2, "specialized", name in ("sin", "swish")) for name in _SHARP),
    *((name, None, 2, 2, "specialized", False) for name in (*_PATH, *_CENTERED_PATH)),
    ("exp", None, 3, 2, "specialized", False),
    ("softplus", None, 2, 2, "specialized", False),
    ("softplus", None, 1, 3, "specialized", False),
    ("tanh", None, 3, 1, "specialized", False),
    *(
        (name, None, 1, degree, "generic", False)
        for name, degree in product(("tanh", "sin", "log", "sqrt", "ipow_3"), (1, 3))
    ),
    ("cos", None, 2, 2, "generic", False),
)


def _composition_input(name, dim, degree, codec, dtype):
    if name in ("reciprocal", "ipow_m1"):
        constants = (1.25, -1.25)
    elif _REFERENCES[name].domain[0] == 0:
        constants = (1.25, 1.5)
    else:
        constants = (0.125, -0.25)
    inner = operand(layouts(dim, degree)["top"], dtype, codec, 1, (2,), dim=dim)
    fixed = inner.real_coeffs.at[0].set(jnp.asarray(constants, dtype))
    if degree > 1:
        fixed = fixed.at[1].set(dtype(0.5))
    return MixedIntervalPolynomial(fixed, inner.interval_coeffs, dim=dim)


def _sample_points(lower, upper):
    return (
        *product(*zip(lower, upper, strict=True)),
        tuple(np.zeros_like(lower)),
        tuple((lower + upper) / 2),
        tuple((lower + 3 * upper) / 4),
    )


def _composition_truth(check, name, inner, actual, box, supplied, image):
    reference = _REFERENCES[name]
    interval_bounds = None if supplied is None else tuple(map(np.asarray, ia.endpoints(supplied)))
    image_bounds = None if image is None else tuple(map(np.asarray, ia.endpoints(image)))
    box_lower, box_upper = map(np.asarray, ia.endpoints(box))
    inner_exponents = np.asarray(inner.exponents)
    outer_exponents = np.asarray(actual.exponents)
    points = _sample_points(box_lower, box_upper)
    if supplied is not None:
        points += tuple(map(tuple, np.eye(inner.dim) / 32))
    with mp.workdps(80):
        for lane in range(inner.data_shape[0]):
            for point in points:
                offset = tuple(mp.mpf(float(z)) for z in point)
                lo, hi = exact_range(inner, lane, inner_exponents, offset)
                if interval_bounds is not None:
                    lo = max(lo, mp.mpf(float(interval_bounds[0][lane])))
                    hi = min(hi, mp.mpf(float(interval_bounds[1][lane])))
                if lo > hi:
                    continue
                args = [lo, (lo + hi) / 2, hi]
                args.extend(x for x in reference.extrema.get(0, ()) if lo < x < hi)
                truth = [reference.math(x) for x in args]
                msg = (
                    f"{name}, dim={inner.dim}, degree={actual.degree}, lane={lane}, offset={point}"
                )
                _observe(check, exact_range(actual, lane, outer_exponents, offset), truth, msg)
                if image_bounds is not None:
                    image_lo, image_hi = (mp.mpf(float(x[lane])) for x in image_bounds)
                    _observe(check, (image_lo, image_hi), truth, f"{msg}, composed image")


@pytest.mark.parametrize("name,provider,dim,degree,algorithm,clipped", _COMPOSITIONS)
def test_composition_enclosure(backend, name, provider, dim, degree, algorithm, clipped):
    reference = _REFERENCES[name]
    dtype = np.float32
    codec = MidpointRadius if clipped else Interval
    inner = _composition_input(name, dim, degree, codec, dtype)
    box = region(dim, dtype, codec)
    supplied = None
    if clipped:
        center = inner.real_coeffs[0]
        supplied = ia.from_endpoints(center - dtype(1 / 32), center + dtype(1 / 32), like=codec)
    actual, image = compose_enclosure(
        _primitive(reference),
        inner,
        box,
        supplied,
        degree=degree,
        algorithm=algorithm,
        provider=provider,
        params=reference.params,
        return_value_range=clipped,
    )
    assert isinstance(actual, MixedIntervalPolynomial)
    assert type(actual.interval_coeffs) is codec
    assert (actual.dim, actual.degree, actual.dtype) == (dim, degree, np.dtype(dtype))
    if clipped:
        assert image is not None
        assert type(image) is codec and image.shape == inner.data_shape
        _, unclipped = compose_enclosure(
            _primitive(reference),
            inner,
            box,
            degree=degree,
            algorithm=algorithm,
            provider=provider,
            params=reference.params,
            return_value_range=True,
        )
        assert unclipped is not None
        lo, hi = ia.endpoints(image)
        wide_lo, wide_hi = ia.endpoints(unclipped)
        assert np.all(hi - lo < wide_hi - wide_lo)
    else:
        assert image is None
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    _composition_truth(check, name, inner, actual, box, supplied, image)
    check.finish()


@pytest.mark.parametrize(
    "name,degree",
    (("tanh", 1), ("tanh", 2), ("exp", 2), ("log", 2), ("softplus", 2), ("softplus", 3)),
)
def test_affine_composition(backend, name, degree, subtests):
    # The same affine function in compact and working storage. Exactly
    # representable offsets keep the reference independent of range summation order.
    dim = 1 if degree == 3 else 2
    fixed = jnp.array([[1.0, 1.5], [0.5, 0.0], [-0.25, 0.0]], jnp.float32)[: dim + 1]
    empty = fixed[:0]
    affine = MixedIntervalPolynomial(fixed, Interval(empty, empty), dim=dim)
    n_fixed, n_top = working_coefficient_layout(dim, degree)
    expanded = jnp.zeros((n_fixed + n_top, 2), fixed.dtype).at[: dim + 1].set(fixed)
    top = expanded[n_fixed:]
    full = MixedIntervalPolynomial(expanded[:n_fixed], Interval(top, top), dim=dim)
    radius = jnp.full((dim,), 0.25, fixed.dtype)
    box = Interval(-radius, radius)
    supplied = Interval(fixed[0] - 0.0625, fixed[0] + 0.0625)

    def evaluate(inner):
        return compose_enclosure(
            name, inner, box, supplied, degree=degree, return_value_range=True
        )

    actual, image = evaluate(affine)
    with subtests.test(check="explicit zero remainder"):
        expected = evaluate(full)
        for a, b in zip(jax.tree.leaves((actual, image)), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(a, b)
    with subtests.test(check="sampled mathematical containment"):
        check = ContainmentCheck(dtype=np.float32, ulp_tolerance=4)
        _composition_truth(check, name, affine, actual, box, supplied, image)
        check.finish()


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_convex_path_affine_and_quadratic_lanes(backend, dtype):
    # On [-1, 1]^2 the two inner functions are z and z - 4 z².
    # Only the latter benefits from the tangent anchor at z = 0.
    fixed = jnp.array([[0, 0], [1, 1], [0, 0]], dtype=dtype)
    top = jnp.zeros((3, 2), dtype=dtype).at[0, 1].set(-4)
    box = Interval(-jnp.ones(2, dtype), jnp.ones(2, dtype))

    def compose(coefficients):
        inner = MixedIntervalPolynomial(fixed, Interval(coefficients, coefficients), dim=2)
        actual, _ = compose_enclosure("softplus", inner, box, degree=2)
        assert isinstance(actual, MixedIntervalPolynomial)
        return tuple(map(np.asarray, ia.endpoints(actual.interval_coeffs)))

    lo, hi = compose(top)
    affine_lo, affine_hi = compose(top[:0])
    np.testing.assert_array_equal(lo[:, 0], affine_lo[:, 0])
    np.testing.assert_array_equal(hi[:, 0], affine_hi[:, 0])
    assert 0 < lo[0, 0] <= np.log(np.cosh(0.5))
    assert hi[0, 0] == 0.125
    # For A=-4 the base lower bound is Q.lo - 4 sigmoid(1) < -2.
    # The convex candidate replaces it with f'(0) A and keeps the upper bound.
    # Host interval products step outward even for this exact product.
    anchor = np.nextafter(dtype(-2), dtype(-np.inf)) if backend == "cpu" else dtype(-2)
    assert lo[0, 1] == anchor
    assert -2 < hi[0, 1] < 0
    assert np.all(lo[1:] == 0) and np.all(hi[1:] == 0)


def _no_wider(actual, reference, dtype):
    lo, hi = map(np.asarray, ia.endpoints(actual))
    ref_lo, ref_hi = map(np.asarray, ia.endpoints(reference))
    slack = 8 * np.finfo(dtype).eps * np.maximum(np.abs(ref_lo), np.abs(ref_hi)).max()
    assert np.all(lo >= ref_lo - slack)
    assert np.all(hi <= ref_hi + slack)


@pytest.mark.parametrize(
    "dim,degree,left,right",
    (
        *((dim, degree, kind, kind) for dim, degree, kind in product((1, 2), (1, 2, 3), ("top", "fixed"))),
        (2, 2, "affine", "top"),
        (3, 2, "top", "affine"),
        (3, 2, "affine", "affine"),
        (2, 3, "affine", "affine"),
        (1, 3, "affine", "top"),
    ),
)
@pytest.mark.parametrize("codec", _CODECS)
def test_native_product(backend, dim, degree, codec, left, right):
    dtype = np.float32
    layout = layouts(dim, degree)
    a = operand(layout[left], dtype, codec, 0, (2,), dim=dim)
    b = operand(layout[right], dtype, codec, 1, (2,), dim=dim)
    box = region(dim, dtype, codec)
    assert stages.supported_product(a, b, degree)
    actual = stages.multiply_enclosures(a, b, box, degree=degree)
    reference = ipoly.enclose_in_trust_region(
        ipoly.multiply_interval_polynomials(a, b), box, degree
    )
    assert type(actual.interval_coeffs) is codec
    assert (actual.num_real_coeffs, actual.num_interval_coeffs) == working_coefficient_layout(
        dim, degree
    )
    if left == right == "affine":
        # The exact dyadic product is quadratic. At degree three it has no remainder.
        n = actual.num_real_coeffs
        np.testing.assert_array_equal(actual.real_coeffs, reference.real_coeffs[:n])
        lo, hi = ia.endpoints(actual.interval_coeffs)
        if degree == 2:
            # Even exact dyadic products step outward in host interval arithmetic.
            exact = reference.real_coeffs[n:]
            assert np.all(lo <= exact) and np.all(exact <= hi)
            promoted = []
            for poly in (a, b):
                zeros = jnp.zeros_like(exact)
                promoted.append(MixedIntervalPolynomial(
                    poly.real_coeffs, ia.from_endpoints(zeros, zeros, like=codec), dim=dim
                ))
            expanded = stages.multiply_enclosures(promoted[0], promoted[1], box, degree=degree)
            ref_lo, ref_hi = ia.endpoints(expanded.interval_coeffs)
            np.testing.assert_array_equal(lo, ref_lo)
            np.testing.assert_array_equal(hi, ref_hi)
        else:
            assert np.all(lo == 0) and np.all(hi == 0)
    else:
        np.testing.assert_array_equal(actual.real_coeffs, reference.real_coeffs)
        _no_wider(actual.interval_coeffs, reference.interval_coeffs, dtype)

    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    points = _sample_points(*(np.asarray(x) for x in ia.endpoints(box)))
    exponents = np.asarray(actual.exponents)
    with mp.workdps(80):
        for lane, point in product(range(2), points):
            z = tuple(mp.mpf(float(x)) for x in point)
            a_endpoints = exact_range(a, lane, exponents, z)
            b_endpoints = exact_range(b, lane, exponents, z)
            corners = [x * y for x, y in product(a_endpoints, b_endpoints)]
            _observe(
                check,
                exact_range(actual, lane, exponents, z),
                [min(corners), max(corners)],
                f"product, dim={dim}, degree={degree}, lane={lane}, offset={point}",
            )
    check.finish()


@pytest.mark.parametrize("dim,degree", tuple(product((1, 2, 3), repeat=2)))
@pytest.mark.parametrize("codec", _CODECS)
@pytest.mark.parametrize("batched", (False, True))
def test_native_polynomial_range(backend, dim, degree, codec, batched):
    dtype = np.float32
    shape = layouts(dim, degree)["top"]
    poly = operand(shape, dtype, codec, 2, (2,), dim=dim)
    box = region(dim, dtype, codec)
    if batched:
        lo, hi = ia.endpoints(box)
        second = ia.from_endpoints(lo / 2, hi * 2, like=codec)
        box = ia.stack((box, second))

    assert stages.supported_range(poly)
    actual = stages.polynomial_range(poly, box, batched=batched)
    assert type(actual) is codec and actual.shape == ((2, 2) if batched else (2,))
    reference = jax.vmap(lambda box: ipoly.eval(poly, box))(box) if batched else ipoly.eval(poly, box)
    _no_wider(actual, reference, dtype)

    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    ranges = [actual[i] for i in range(2)] if batched else [actual]
    boxes = [box[i] for i in range(2)] if batched else [box]
    exponents = np.asarray(poly.exponents)
    with mp.workdps(80):
        for query, (one_box, image) in enumerate(zip(boxes, ranges, strict=True)):
            points = _sample_points(*(np.asarray(x) for x in ia.endpoints(one_box)))
            lower, upper = map(np.asarray, ia.endpoints(image))
            for lane, point in product(range(2), points):
                bounds = (mp.mpf(float(lower[lane])), mp.mpf(float(upper[lane])))
                z = tuple(mp.mpf(float(x)) for x in point)
                _observe(
                    check,
                    bounds,
                    exact_range(poly, lane, exponents, z),
                    f"range, dim={dim}, degree={degree}, box={query}, lane={lane}, offset={point}",
                )
    check.finish()


def _roots_close(actual, expected, dtype):
    np.testing.assert_array_equal(actual.status, expected.status)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_allclose(
        actual.roots,
        expected.roots,
        rtol=32 * np.finfo(dtype).eps,
        atol=0,
        equal_nan=True,
    )


class _RayQuery(TypedDict):
    side: jax.Array
    domain: tuple[jax.Array | float, float]
    lower_open: NotRequired[bool]
    level: jax.Array


# Rotate layout and dtype through the full degree/dimension grid. The separate
# boundary test exercises both codecs and layouts with both lower-bound policies.
_RAY_CASES = (
    (1, 1, np.float32, Interval, True),
    (1, 2, np.float64, MidpointRadius, False),
    (1, 3, np.float32, MidpointRadius, True),
    (2, 1, np.float64, Interval, False),
    (2, 2, np.float32, MidpointRadius, False),
    (2, 3, np.float64, Interval, True),
    (3, 1, np.float32, Interval, True),
    (3, 2, np.float64, MidpointRadius, True),
    (3, 3, np.float32, Interval, False),
)


@pytest.mark.parametrize("dim,degree,dtype,codec,fixed_only", _RAY_CASES)
def test_native_ray_envelope_roots(backend, dim, degree, dtype, codec, fixed_only):
    fixed, top = working_coefficient_layout(dim, degree)
    shape = (fixed + top, 2)
    coefficients = np.full(shape, 1 / 32, dtype=dtype)
    coefficients[0] = (-1, -2)
    # Opposite cross-term signs in two rays, with the first axis dominating.
    directions = jnp.asarray(((1, 1), (-0.25, 0.125), (0.125, -0.5))[:dim], dtype)
    split = fixed + top if fixed_only else fixed
    lo = jnp.asarray(coefficients[split:])
    poly = MixedIntervalPolynomial(
        jnp.asarray(coefficients[:split]),
        ia.from_endpoints(lo, lo + dtype(1 / 64), like=codec),
        dim=dim,
    )
    query: _RayQuery = {
        "side": jnp.asarray([-1, 1]),
        "domain": (0.0, 256.0),
        "level": jnp.asarray(0.25, dtype),
    }
    actual = roots.ray_envelope_roots(poly, directions, **query)
    reference = polynomial_roots.envelope_roots(ipoly.restrict_to_line(poly, directions), **query)
    _roots_close(actual, reference, dtype)
    np.testing.assert_array_equal(actual.status, polynomial_roots.RootStatus.OK)
    assert np.all(np.any(np.asarray(actual.valid), axis=0))


@pytest.mark.parametrize("codec,fixed_only", ((Interval, False), (MidpointRadius, True)))
@pytest.mark.parametrize("lower_open", (False, True))
def test_native_ray_root_statuses(backend, codec, fixed_only, lower_open):
    dtype = np.float32
    # After subtracting level=1, lanes are t, zero, t with invalid side, t
    # with a negative lower domain, and (t-1)^2 with a repeated root.
    coefficients = jnp.asarray(((1, 1, 1, 1, 2), (1, 0, 1, 1, -2), (0, 0, 0, 0, 1)), dtype)
    split = 3 if fixed_only else 2
    tail = coefficients[split:]
    poly = MixedIntervalPolynomial(
        coefficients[:split],
        ia.from_endpoints(tail, tail, like=codec),
        dim=1,
    )
    direction = jnp.ones((1,), dtype)
    query: _RayQuery = {
        "side": jnp.asarray([1, -1, 0, 1, -1]),
        "domain": (jnp.asarray([0, 0, 0, -1, 0], dtype), 2.0),
        "lower_open": lower_open,
        "level": jnp.asarray(1.0, dtype),
    }
    actual = roots.ray_envelope_roots(poly, direction, **query)
    status = polynomial_roots.RootStatus
    np.testing.assert_array_equal(
        actual.status,
        [status.OK, status.IDENTICALLY_ZERO, status.INVALID_INPUT, status.INVALID_INPUT, status.OK],
    )
    assert bool(np.any(np.asarray(actual.valid)[:, 0])) is (not lower_open)
    assert float(polynomial_roots.first_root(actual)[1][-1]) == 1
    reference = polynomial_roots.envelope_roots(ipoly.restrict_to_line(poly, direction), **query)
    _roots_close(actual, reference, dtype)


def _distance_close(actual, expected, dtype):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=16 * np.finfo(dtype).eps,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_native_cubic_bound(backend, dtype):
    exponent = 90 if dtype == np.float32 else 900
    large, small = 2.0**exponent, 2.0**-exponent
    coefficients = jnp.asarray(
        (
            (1, 0, 1, -1, 1, 1, large, small),
            (2, 3, 0, 1, np.nan, -1, 0, 0),
            (1, 2, 0, 1, 1, 1, 0, 0),
            (1, 1, 0, 1, 1, 1, small, large),
        ),
        dtype,
    )
    actual = roots.solve_3rd_order_bound(*coefficients, steps=8)
    assert np.isfinite(actual[0])
    assert float(actual[1]) == 0 and bool(jnp.isposinf(actual[2]))
    assert np.all(np.isnan(actual[3:6]))
    root_exponent = 2 * exponent // 3
    _distance_close(actual[6:], np.asarray([2.0**root_exponent, 2.0**-root_exponent], dtype), dtype)
    radius = float(actual[0])
    residual = radius * (2 + radius * (1 + radius)) - 1
    assert abs(residual) <= 16 * np.finfo(dtype).eps


@pytest.mark.parametrize("dim", (1, 2, 3))
@pytest.mark.parametrize("dtype", _DTYPES)
def test_native_quadratic_distance(backend, dim, dtype):
    c = jnp.asarray([1, 0, 1, 1, -1, np.nan, 1, 1], dtype)
    gradient = np.zeros((dim, c.size), dtype)
    gradient[0, 0] = 2
    eigenvalues = np.ones_like(gradient)
    eigenvalues[0, 3] = -2  # Hard-case pole: no gradient in the lowest eigenspace.
    if dim > 1:
        gradient[1, 3] = 1
    error = jnp.asarray([0, 0, 0, 0, 0, 0, -1, np.nan], dtype)
    args = (c, jnp.asarray(gradient), jnp.asarray(eigenvalues), error)
    actual = roots.quadratic_distance_root(*args, steps=24)
    assert float(actual[0]) == 1 and float(actual[1]) == 0
    assert bool(jnp.isposinf(actual[2]))
    assert 0 < float(actual[3]) < 1
    assert np.all(np.isnan(actual[4:]))
    # On a sphere of radius r, the hard-case quadratic minimizes to
    # 1 - 2*r**2 + min_y(3*y**2 + y), with y=-1/6 when present.
    expected = dtype(np.sqrt(0.5 if dim == 1 else 11 / 24))
    _distance_close(actual[3], expected, dtype)


def _assert_offline_fp32(spec: KernelSpec):
    ptx = compile_cuda_ptx(spec.source, compute_arch="compute_90", fast_math=spec.fast_math)
    report = audit_ptx(ptx, arch="sm_90")
    assert report.registers is not None, f"{spec.name}: ptxas resource statistics required"
    assert not report.f64_instructions, f"{spec.name}: {report.f64_instructions}"
    assert report.spill_stores_bytes == report.spill_loads_bytes == 0, (spec.name, report)


_PTX_COMPOSITIONS = (
    *((name, None, 1, 2) for name in (*_BASE, "sqrt", "reciprocal", "pow_5_2", "ipow_3")),
    *((name, f"{name}/sharp", 1, 2) for name in _SHARP),
    *((name, None, 2, 2) for name in ("exp", "softplus", "sin", *_CENTERED_PATH)),
    ("softplus", None, 1, 3),
)


@pytest.mark.parametrize("name,provider,dim,degree", _PTX_COMPOSITIONS)
def test_composition_fp32_ptx(name, provider, dim, degree):
    target = _target(name, dim, degree, provider=provider)
    spec = emit_compose_kernel(
        target,
        dtype=np.dtype(np.float32),
        dim=dim,
        degree=degree,
        stored=working_coefficient_layout(dim, degree),
        has_bias=True,
        range_axes=1,
        return_value_range=True,
    )
    _assert_offline_fp32(spec)


@pytest.mark.parametrize("stage", ("product", "range", "ray", "cubic_bound", "quadratic_distance"))
def test_stages_and_roots_fp32_ptx(stage):
    dtype = np.dtype(np.float32)
    match stage:
        case "product":
            stored = working_coefficient_layout(2, 3)
            spec = stages.emit_product_kernel(
                dtype=dtype,
                dim=2,
                degree=3,
                stored_a=stored,
                stored_b=stored,
                representation=Interval,
            )
        case "range":
            spec = stages.emit_range_kernel(
                dtype=dtype,
                dim=3,
                degree=3,
                stored=working_coefficient_layout(3, 3),
                representation=Interval,
            )
        case "ray":
            spec = roots.emit_ray_root_kernel(
                dtype=dtype,
                dim=3,
                degree=3,
                stored=working_coefficient_layout(3, 3),
                representation=Interval,
                lower_open=True,
                broadcast_direction=False,
                broadcast_side=False,
                broadcast_lo=False,
                broadcast_hi=False,
                broadcast_level=False,
            )
        case "cubic_bound":
            spec = roots.emit_cubic_bound_kernel(dtype=dtype, steps=6)
        case "quadratic_distance":
            spec = roots.emit_quadratic_distance_kernel(dtype=dtype, dim=3, steps=24)
        case _:
            raise AssertionError(f"Unknown stage: {stage}")
    _assert_offline_fp32(spec)
