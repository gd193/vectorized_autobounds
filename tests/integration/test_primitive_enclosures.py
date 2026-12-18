"""Scalar enclosure and remainder-ratio checks against independent references."""

from collections import defaultdict
from functools import cache, partial
from itertools import product
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives import registry
from jnp_bounds.runtime.compose import scalar_enclosure
from jnp_bounds.runtime.ffi import KernelSpec, invoke_kernel
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial
from tests._composition import compose_enclosure
from tests._containment import ContainmentCheck
from tests._primitive_cases import ScalarGroup, scalar_groups, settings
from tests._primitive_references import (
    PRIMITIVES,
    critical_points,
    quadratic_composition_reference,
    remainder_ratio,
    top_coefficient_reference,
)

jax.config.update("jax_enable_x64", True)
REPRESENTATIONS = {"endpoints": Interval, "midpoint_radius": MidpointRadius}
DPS = 160
GROUPS = scalar_groups()
_COMPOSITION = settings()["quadratic_composition"]


@cache
def math_value(primitive: str, x: mp.mpf) -> mp.mpf:
    """Mathematical reference at an exact point, shared by every group that samples it."""
    with mp.workdps(DPS):
        return +PRIMITIVES[primitive].math(x)


@cache
def cached_ratio(primitive: str, center: float, x: float, degree: int) -> mp.mpf:
    with mp.workdps(180):
        return +remainder_ratio(PRIMITIVES[primitive], center, x, degree)


def exact_endpoints(interval) -> list[tuple[mp.mpf, mp.mpf]]:
    """Decode stored components per element, without rounded midpoint/radius arithmetic."""
    exact = lambda x: [mp.mpf(float(v)) for v in np.asarray(x).reshape(-1)]
    with mp.workdps(DPS):
        match interval:
            case MidpointRadius():
                m, r = exact(interval.midpoint), exact(interval.radius)
                return [(mi - ri, mi + ri) for mi, ri in zip(m, r, strict=True)]
            case _:
                lo, hi = (exact(x) for x in ia.endpoints(interval))
                return list(zip(lo, hi, strict=True))


def _scalar_enclosure(primitive, degree, centers, region):
    spec = PRIMITIVES[primitive]
    assert spec.primitive is not None
    return scalar_enclosure(spec.primitive, centers, region, degree=degree, params=spec.params)


def scalar_executions(cases=GROUPS):
    groups = defaultdict(list)
    for group in cases:
        key = (group.primitive, group.degree, group.dtype, group.backend, group.representation)
        groups[key].append(group)
    for (name, degree, dtype, backend, storage), profiles in groups.items():
        yield pytest.param(
            profiles,
            id=f"{name}-d{degree}-{dtype}-{backend}-{storage}",
            marks=pytest.mark.cuda if backend == "cuda" else (),
        )


def _device(backend):
    try:
        devices = jax.local_devices(backend=backend)
    except RuntimeError, ValueError:
        if backend == "cpu":
            raise
        pytest.skip("CUDA device required")
    if not devices:
        pytest.skip(f"{backend} device required")
    return devices[0]


@pytest.fixture
def scalar_device(groups):
    with jax.default_device(_device(groups[0].backend)):
        yield


def grouped_inputs(groups):
    columns = zip(*(g.inputs() for g in groups), strict=True)
    return tuple(np.concatenate(column) for column in columns)


def scalar_batch(groups):
    group = groups[0]
    primitive, degree, dtype = group.primitive, group.degree, group.dtype
    representation = group.representation
    centers, lower, upper = grouped_inputs(groups)
    # Pad to a power-of-two bucket by repeating the last valid case: eager JAX ops
    # compile per shape, so shared shapes reuse compilations across executions.
    n = len(centers)
    size = max(64, 1 << (n - 1).bit_length())
    centers, lower, upper = (
        np.concatenate([v, np.repeat(v[-1:], size - n)]) for v in (centers, lower, upper)
    )
    region = ia.from_endpoints(
        jnp.asarray(lower), jnp.asarray(upper), like=REPRESENTATIONS[representation]
    )
    enclosure = jax.jit(partial(_scalar_enclosure, primitive, degree))(jnp.asarray(centers), region)
    top = enclosure.interval_coeffs
    assert type(top) is REPRESENTATIONS[representation]
    fixed = np.asarray(enclosure.real_coeffs).T
    assert fixed.shape == (size, degree) and fixed.dtype == np.dtype(dtype)
    assert all(x.dtype == np.dtype(dtype) for x in jax.tree.leaves(top))
    native = native_coefficients(primitive, degree)(jnp.asarray(centers))
    return (
        centers[:n],
        fixed[:n],
        np.asarray(native)[:n],
        exact_endpoints(region)[:n],
        exact_endpoints(top)[:n],
    )


def stored_samples(group: ScalarGroup, c, lo, hi) -> list[mp.mpf]:
    """Sampling fractions, center and critical points, rounded to stored inputs.

    Rounding is monotone, so the stored points stay inside the stored region.
    """
    fractions = settings()["sampling"]["fractions"]
    points = [lo + mp.mpf(f) * (hi - lo) for f in fractions] + [c]
    points += critical_points(PRIMITIVES[group.primitive], group.degree, c, lo, hi)
    return [mp.mpf(float(np.asarray(float(x), dtype=group.dtype))) for x in points]


@pytest.mark.usefixtures("scalar_device")
@pytest.mark.parametrize("groups", scalar_executions())
def test_scalar_enclosure(groups, subtests):
    centers, fixed, native, regions, tops = scalar_batch(groups)
    group = groups[0]
    spec = PRIMITIVES[group.primitive]
    dtype, degree = group.dtype, group.degree
    labels = [(g.profile, label) for g in groups for label in g.labels()]
    with mp.workdps(DPS):
        centers = [mp.mpf(float(c)) for c in centers]
        samples = [stored_samples(group, c, *box) for c, box in zip(centers, regions, strict=True)]
        points = np.asarray([float(x) for xs in samples for x in xs], dtype=dtype)
        truth = np.asarray(jax.jit(spec.native)(jnp.asarray(points)))
        targets = np.split(truth, np.cumsum([len(xs) for xs in samples[:-1]]))
        for i, (profile, label) in enumerate(labels):
            c, (lo, hi), (a, b) = centers[i], regions[i], tops[i]
            case = {"profile": profile, "case": label}
            with subtests.test(check="containment", **case):
                for x in (lo, hi, c):
                    value = math_value(group.primitive, x)
                    assert mp.isfinite(value) and abs(value) <= float(np.finfo(dtype).max)
                coefficients = [mp.mpf(float(v)) for v in fixed[i]]
                corners = []
                for x in samples[i]:
                    z = x - c
                    base = sum(v * z**order for order, v in enumerate(coefficients))
                    corners.append(sorted((base + a * z**degree, base + b * z**degree)))
                lower, upper = np.asarray(corners, dtype=object).T
                check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
                check.observe(
                    lower, upper, targets[i].astype(object), msg="sampled native function"
                )
                check.finish()
            with subtests.test(check="fixed coefficients", **case):
                expected = {("exp", 0): (1, 1, 0.5), ("log", 1): (0, 1, -0.5)}.get(
                    (group.primitive, c)
                )
                if expected is not None:
                    np.testing.assert_array_equal(fixed[i, :3], expected[:degree])
                check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
                check.observe(fixed[i], fixed[i], native[i], msg="native forward/JVP")
                check.finish()
            if degree in settings()["sharpness"]["degrees"].get(group.primitive, ()):
                reference = top_coefficient_reference(spec, degree, c, lo, hi)
                with subtests.test(check="width", **case):
                    check_width(group, c, lo, hi, a, b, reference)
                if degree == 2:
                    with subtests.test(check="coefficient containment", **case):
                        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
                        check.observe([a, a], [b, b], reference[:2], msg="mathematical quotient")
                        check.finish()


@pytest.mark.usefixtures("scalar_device")
@pytest.mark.parametrize("groups", scalar_executions(g for g in GROUPS if g.degree == 1))
def test_actual_value_image_contains_native(groups, subtests):
    """Check value ranges from composition on the scalar input profiles."""
    group = groups[0]
    centers, lower, upper = map(jnp.asarray, grouped_inputs(groups))
    region = ia.from_endpoints(lower, upper, like=REPRESENTATIONS[group.representation])
    spec = PRIMITIVES[group.primitive]
    assert spec.primitive is not None
    representation = REPRESENTATIONS[group.representation]

    @jax.jit
    def run(value):
        # P(z) = lower + (upper - lower) * z over [0, 1] covers value.
        lower, upper = ia.endpoints(value)
        slope = ia.subtract(
            ia.from_point(upper[None], like=representation),
            ia.from_point(lower[None], like=representation),
        )
        inner = MixedIntervalPolynomial(lower[None], slope, dim=1)
        offset_box = ia.from_endpoints(
            jnp.array([0], value.dtype), jnp.array([1], value.dtype), like=representation
        )
        return compose_enclosure(
            spec.primitive,
            inner,
            offset_box,
            value,
            degree=1,
            algorithm="generic",
            params=spec.params,
            return_value_range=True,
        )[1]

    points = jnp.stack((ia.lower(region), centers, ia.upper(region)))
    box = run(region)
    point_images = run(ia.from_point(points, like=representation))
    assert box is not None and point_images is not None
    reference = np.asarray(jax.jit(PRIMITIVES[group.primitive].native)(points))
    box_lo, box_hi = (np.asarray(x) for x in ia.endpoints(box))
    point_lo, point_hi = (np.asarray(x) for x in ia.endpoints(point_images))
    labels = (f"{g.id} {label}" for g in groups for label in g.labels())
    for i, label in enumerate(labels):
        with subtests.test(msg=label):
            check = ContainmentCheck(dtype=group.dtype, ulp_tolerance=4)
            check.observe(
                np.full(3, box_lo[i]),
                np.full(3, box_hi[i]),
                reference[:, i],
                msg=f"{label}: interval image",
            )
            check.observe(
                point_lo[:, i],
                point_hi[:, i],
                reference[:, i],
                msg=f"{label}: point images",
            )
            check.finish()


def check_width(group, c, lo, hi, a, b, reference):
    """Maximum permitted top-coefficient excess at the far endpoint."""
    config = settings()["sharpness"]
    inner_lo, inner_hi, rule = reference
    reach = max(abs(lo - c), abs(hi - c)) ** group.degree
    excess = max(inner_lo - a, b - inner_hi, 0)
    magnitude = max(abs(math_value(group.primitive, x)) for x in (lo, hi, c))
    ulp = mp.mpf(float(np.spacing(np.asarray(float(magnitude), dtype=group.dtype))))
    effect, own = excess * reach, (inner_hi - inner_lo) * reach
    assert effect <= config["output_ulps"] * ulp + config["width_fraction"] * own, (
        f"top [{mp.nstr(a, 17)}, {mp.nstr(b, 17)}] exceeds {rule} "
        f"[{mp.nstr(inner_lo, 17)}, {mp.nstr(inner_hi, 17)}] by "
        f"{float(effect / ulp):.3g} output ulp, "
        f"{float(effect / own) if own else float('inf'):.3g} of its width"
    )


@cache
def native_coefficients(primitive: str, degree: int):
    def evaluate(center):
        derivative, values = PRIMITIVES[primitive].native, []
        for order in range(degree):
            values.append(derivative(center) / factorial(order))
            previous = derivative
            derivative = lambda x, previous=previous: jax.jvp(previous, (x,), (jnp.ones_like(x),))[
                1
            ]
        return jnp.stack(values, axis=-1)

    return jax.jit(evaluate)


@pytest.mark.parametrize(
    "case", settings()["native"], ids=lambda c: f"{c['primitive']}-{c['dtype']}-{c['expectation']}"
)
def test_native_range_behavior(case):
    points = np.asarray(case["points"], dtype=case["dtype"])
    spec = PRIMITIVES[case["primitive"]]
    mathematical, native = spec.math, spec.native
    with mp.workdps(160):
        reference = [mathematical(mp.mpf(float(x))) for x in points]
        match case["expectation"]:
            case "positive_infinity":
                assert all(x > float(np.finfo(case["dtype"]).max) for x in reference)
                assert np.all(np.isposinf(native(jnp.asarray(points))))
            case _:
                pytest.fail(f"Unknown native expectation: {case['expectation']}")


def ratio_bounds(primitive: str, degree: int, centers, points):
    """Call the registered native primitive's ratio helper on stored inputs."""
    spec = PRIMITIVES[primitive]
    assert spec.primitive is not None
    dtype = centers.dtype
    target = registry.select_target(
        spec.primitive, "generic", spec.params, dim=1, degree=degree, dtype=dtype
    )
    cpp_type = "float" if dtype == np.float32 else "double"
    source = f"""
#include "jnp/core/launch.hpp"
#include "jnp/primitives/{target.prim_header}"

using T = {cpp_type};
{target.extra_cpp}
using Prim = {target.prim_cpp};
using namespace jnp;

JNP_HD void body(const LaunchArgs& args, i64 i) {{
    const auto c = args.input_ptr<T>(0)[i];
    const auto x = args.input_ptr<T>(1)[i];
    const auto bounds = Prim::template ratio<{degree}>(c, x);
    args.output_ptr<T>(0)[i] = bounds.lo;
    args.output_ptr<T>(1)[i] = bounds.hi;
}}
JNP_DEFINE_KERNEL(body)
"""
    shape = jax.ShapeDtypeStruct(centers.shape, dtype)
    lower, upper = invoke_kernel(
        KernelSpec(f"ratio_{spec.primitive}", source),
        (jnp.asarray(centers), jnp.asarray(points)),
        (shape, shape),
        batch=centers.size,
        in_ranks=(1, 1),
        out_ranks=(1, 1),
    )
    return np.asarray(lower), np.asarray(upper)


def ratio_params(config_name):
    config = settings()[config_name]
    return [
        (primitive, dtype, degree)
        for primitive, degrees in config["degrees"].items()
        for dtype in config["dtypes"]
        for degree in degrees
    ]


@pytest.mark.parametrize("primitive,dtype,degree", ratio_params("ratio"))
def test_remainder_ratio(primitive, dtype, degree):
    """Outward ratio bounds at extreme centers and offsets down to 1e-12, incl. x = x0."""
    config = settings()["ratio"]
    if relative := config.get("relative", {}).get(primitive):
        # Positive domains: x = c*(1 + r), kept where both are in range and domain.
        with np.errstate(over="ignore", under="ignore"):
            pairs = np.asarray(
                [(c, c * (1 + r)) for c, r in product(relative["centers"], relative["ratios"])]
                + relative.get("pairs", [])
            ).astype(dtype)
        spec = PRIMITIVES[primitive]
        keep = [
            all(np.isfinite(v) and spec.domain[0] < mp.mpf(float(v)) < spec.domain[1] for v in pair)
            for pair in pairs
        ]
        inputs = pairs[keep]
    else:
        inputs = np.asarray(
            [(c, c + t) for c, t in product(config["centers"], config["offsets"])], dtype=dtype
        )
    _check_ratios(primitive, degree, dtype, inputs)


def _check_ratios(primitive, degree, dtype, inputs):
    lower, upper = ratio_bounds(primitive, degree, inputs[:, 0], inputs[:, 1])
    failures = [
        f"center={c}, x={x}, ratio={mp.nstr(value, 17)}, bounds=({lo},{hi})"
        for (c, x), lo, hi in zip(inputs, lower, upper, strict=True)
        if not float(lo)
        <= (value := cached_ratio(primitive, float(c), float(x), degree))
        <= float(hi)
    ]
    assert not failures, (
        f"{primitive} {dtype} degree={degree}: {len(failures)}/{len(inputs)} "
        f"ratios outside bounds; first: {failures[0]}"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_polynomial_ratio_tables_keep_distinct_coefficients(dtype):
    """Equal-size Horner tables (2,1) and (3,1) must not share generated code."""
    centers = np.asarray([0.5, 2, -0.5, -2], dtype=dtype)
    points = np.asarray([0.25, 4, -0.25, -4], dtype=dtype)
    for primitive, degree, factor in (("pow_2", 1, 1), ("pow_3", 2, 2), ("pow_2", 1, 1)):
        lower, upper = ratio_bounds(primitive, degree, centers, points)
        # Dyadic inputs make these polynomial divided differences exact.
        expected = factor * centers + points
        assert np.all(lower <= expected) and np.all(expected <= upper)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_turning_point_tables_keep_distinct_values(dtype):
    """Native turning-point ranges must retain every value in their tables."""
    cpp_type = "float" if dtype == np.float32 else "double"

    def evaluate(peak):
        source = f"""
#include "jnp/core/launch.hpp"
#include "jnp/math/scalar_rules.hpp"

using T = {cpp_type};
using namespace jnp;

JNP_HD void body(const LaunchArgs& args, i64) {{
    constexpr rules::TurningPoint<T> turns[] = {{
        {{-1, -1, {peak}, {peak}}},
        {{1, 1, 1, 1}},
    }};
    const auto ratio = [](T, T) {{ return Interval<T>::point(0); }};
    const auto range = rules::turning_point_range(T(0), T(-2), T(2), ratio, turns);
    args.output_ptr<T>(0)[0] = range.hi;
}}
JNP_DEFINE_KERNEL(body)
"""
        (value,) = invoke_kernel(
            KernelSpec("turning_point_range", source),
            (),
            (jax.ShapeDtypeStruct((1,), dtype),),
            batch=1,
            in_ranks=(),
            out_ranks=(1,),
        )
        return np.asarray(value).item()

    actual = np.asarray([evaluate(peak) for peak in (2, 3, 2)], dtype=dtype)
    expected = np.asarray([2, 3, 2], dtype=dtype)
    assert np.all(actual >= expected)
    np.testing.assert_allclose(actual, expected, rtol=64 * np.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pow_factory_preserves_dtype_of_static_exponents(dtype):
    """Distinct powers retain separate native jets and linear remainder bounds."""
    p = 2.5
    q = float(np.nextafter(dtype(p), dtype(np.inf))) if dtype == np.float32 else p + 2**-30
    expected = np.asarray([p, q], dtype=dtype)
    centers = jnp.asarray([1, 4], dtype=dtype)
    region = ia.from_point(centers, like=Interval)
    slopes, values, ratios = [], [], []
    for exponent in (p, q):
        params = (("exponent", exponent), ("native", "pow"))
        jet = scalar_enclosure("pow", centers, region, degree=2, params=params)
        linear = scalar_enclosure("pow", centers, region, degree=1, params=params)
        slopes.append(jet.real_coeffs[1, 0])
        values.append(np.asarray(jet.real_coeffs)[0, 1])
        ratios.append([side[0, 0] for side in ia.endpoints(linear.interval_coeffs)])
    np.testing.assert_array_equal(slopes, expected)
    lower, upper = np.asarray(ratios).T
    assert np.all(lower <= expected) and np.all(expected <= upper)

    # A non-unit center exercises the literal exponent in native pow.
    native = np.asarray(jax.jit(lambda exponents: jnp.power(dtype(4), exponents))(expected))
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(values, values, native, msg="static pow exponent at c=4")
    check.finish()


@pytest.mark.parametrize("primitive,dtype,degree", ratio_params("relative_ratio"))
def test_relative_remainder_ratio(primitive, dtype, degree):
    """Positive-domain ratio helpers at x = c*(1 + t), and at (-c, -x) where defined."""
    config = settings()["relative_ratio"]
    signs = (1, -1) if primitive in config["negative"] else (1,)
    inputs = np.asarray(
        [
            (s * c, s * c * (1 + t))
            for s, c, t in product(signs, config["centers"], config["offsets"])
        ],
        dtype=dtype,
    )
    _check_ratios(primitive, degree, dtype, inputs)


def _invalid_params():
    for case in settings().get("invalid", []):
        for dtype, degree, representation in product(
            case["dtypes"], case["degrees"], REPRESENTATIONS
        ):
            yield pytest.param(
                case,
                dtype,
                degree,
                representation,
                id=f"{case['primitive']}-{dtype}-d{degree}-{representation}",
            )


@pytest.mark.parametrize("case,dtype,degree,representation", list(_invalid_params()))
def test_invalid_domain_lanes_are_nan(case, dtype, degree, representation):
    """Invalid lanes have NaN top endpoints, and fixed coefficients where required.

    The valid regions share the batch and must stay finite: invalidity is per
    lane, not a batch-wide fallback. Ratio helpers also return NaN off the domain.
    """
    invalid, valid = case["regions"], case.get("valid", [])
    centers, lower, upper = np.asarray(invalid + valid, dtype=dtype).T
    region = ia.from_endpoints(
        jnp.asarray(lower), jnp.asarray(upper), like=REPRESENTATIONS[representation]
    )
    enclosure = jax.jit(partial(_scalar_enclosure, case["primitive"], degree))(
        jnp.asarray(centers), region
    )
    top = enclosure.interval_coeffs
    assert type(top) is REPRESENTATIONS[representation]
    fixed = np.asarray(enclosure.real_coeffs).T
    lo, hi = (np.asarray(x).reshape(-1) for x in ia.endpoints(top))
    values = np.column_stack([fixed, lo, hi])
    invalid_values = values if case.get("all_coefficients", False) else np.column_stack([lo, hi])
    n = len(invalid)
    assert np.all(np.isnan(invalid_values[:n])), (
        f"plausible bounds for invalid lanes:\n{values[:n]}"
    )
    assert np.all(np.isfinite(values[n:])), f"invalid lanes leaked into valid ones:\n{values[n:]}"
    if case.get("ratio_points") and representation == "endpoints":
        c, x = np.asarray(case["ratio_points"], dtype=dtype).T
        ratio = ratio_bounds(case["primitive"], degree, c, x)
        assert np.all(np.isnan(ratio)), f"ratio bounds off the domain: {ratio}"


@pytest.mark.parametrize(
    "dtype,dim,storage,primitive,supplied",
    [
        case
        for name in _COMPOSITION["cases"]
        for case in (
            pytest.param(jnp.float64, 1, None, name, False, id=f"float64-1-{name}"),
            (jnp.float32, 2, MidpointRadius, name, True),
            (jnp.float64, 2, Interval, name, True),
        )
    ]
    + [
        pytest.param(jnp.float64, 1, None, name, True, id=f"{name}-float64-1-clipped")
        for name in _COMPOSITION["sharp_scalar"]
        if name != "softplus"
    ]
    + [
        pytest.param(
            jnp.float32, 1, storage, name, storage is not None, id=f"{name}-float32-1-{label}"
        )
        for name in _COMPOSITION["sharp_scalar"] + _COMPOSITION["sharp_providers"]
        for storage, label in ((None, "None"), (MidpointRadius, "MidpointRadius"))
    ],
)
def test_quadratic_composition_quotient(primitive, dtype, dim, storage, supplied):
    """Exact mathematical quotient of stored inputs, not the rounded native function."""

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

    provider_case = primitive
    primitive, separator, _ = provider_case.partition("/")
    providers = {primitive: provider_case} if separator else None
    spec = PRIMITIVES[primitive]
    profiles = _COMPOSITION["primitives"]
    profile = _COMPOSITION | profiles.get(spec.primitive, {}) | profiles.get(primitive, {})

    if supplied and dim == 1 and "clipped" in profile:
        profile = profile | profile["clipped"]
    elif storage is not None and profile.get("restrict_storage", True):
        profile = profile | {"states": [[0.1, -4.0, 8.0]], "boxes": [[-1.0, 1.0]]}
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
            composition_algorithm="specialized",
            providers=providers,
        )
        return arithmetic.get_elementwise_fun(spec.primitive, params=spec.params)(inner, actual)

    @jax.jit
    def native_fixed_terms(c):
        # Compile the value and standalone tangent as one coefficient vector.
        # Keeping the joint JVP primal live can change the lowered sqrt tangent.
        tangent = jax.jvp(spec.native, (c,), (jnp.ones_like(c),))[1]
        return jnp.stack((spec.native(c), tangent))

    # Box endpoints are runtime inputs: compile once, not once per box.
    f = jax.jit(compose)
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    failures = []
    data = jnp.asarray(states, dtype)
    linear = data[:, 1][None] * jnp.arange(1, dim + 1, dtype=dtype)[:, None] / dim
    factors = ((-1.0) ** np.arange(dim * (dim + 1) // 2))[:, None]
    endpoints = jnp.asarray(factors, dtype) * data[:, 2:4].T[:, None, :]
    inner = MixedIntervalPolynomial(
        jnp.concatenate((data[:, 0][None], linear)),
        ia.from_endpoints(
            jnp.min(endpoints, axis=0), jnp.max(endpoints, axis=0), like=storage or Interval
        ),
        dim=dim,
    )
    actual = None
    if supplied:
        radius = jnp.linspace(*profile.get("clip_radii", (0.2, 0.4)), len(states), dtype=dtype)
        actual = ia.from_endpoints(
            data[:, 0] - radius, data[:, 0] + radius, like=storage or Interval
        )
    linear_host = np.asarray(linear)
    al_host, ah_host = map(np.asarray, ia.endpoints(inner.interval_coeffs))
    admitted = (
        tuple(np.asarray(v).tolist() for v in ia.endpoints(actual)) if actual is not None else None
    )
    for zl, zh in profile["boxes"]:
        region = ia.from_endpoints(
            jnp.full(dim, zl, dtype), jnp.full(dim, zh, dtype), like=storage or Interval
        )
        z_min, z_max = (float(side[0]) for side in ia.endpoints(region))
        grid = np.linspace(z_min, z_max, _COMPOSITION["samples"])
        out = f(inner, region, actual)
        assert out.dtype == dtype
        assert type(out.interval_coeffs) is type(inner.interval_coeffs)
        out_lo, out_hi = map(np.asarray, ia.endpoints(out.interval_coeffs))
        assert out.num_real_coeffs == dim + 1 and out.num_interval_coeffs == dim * (dim + 1) // 2
        assert np.all(np.isfinite(ia.lower(out.interval_coeffs)))
        native_value, native_slope = native_fixed_terms(inner.real_coeffs[0])
        expected_fixed = jnp.concatenate((native_value[None], native_slope * inner.real_coeffs[1:]))
        check.observe(
            out.real_coeffs,
            out.real_coeffs,
            expected_fixed,
            msg=f"{provider_case} fixed vs native JVP",
        )
        lows, highs, truths = [], [], []
        with mp.workdps(140):
            for direction in directions:
                # Mixed-sign diagonals stay inside the box for the full grid
                # only when the box is symmetric.
                if np.any(direction < 0) and zl != -zh:
                    continue
                linear_weights = np.prod(direction ** exponents[1 : dim + 1], axis=1)
                weights = np.prod(direction ** exponents[dim + 1 :], axis=1)
                for i, row in enumerate(np.asarray(data).tolist()):
                    c = mp.mpf(row[0])
                    _, slope, curvature = spec.coefficients(c)[:3]
                    g = sum(
                        mp.mpf(float(v)) * int(w) for v, w in zip(linear_host[:, i], linear_weights)
                    )

                    def project(lo, hi, upper):
                        return sum(
                            mp.mpf(float(h if (w > 0) == upper else l)) * int(w)
                            for l, h, w in zip(lo, hi, weights)
                        )

                    al = project(al_host[:, i], ah_host[:, i], False)
                    ah = project(al_host[:, i], ah_host[:, i], True)
                    low = project(out_lo[:, i], out_hi[:, i], False)
                    high = project(out_lo[:, i], out_hi[:, i], True)
                    for upper_endpoint in (False, True):
                        for z in grid:
                            z = mp.mpf(float(z))
                            lo_a, hi_a = al, ah
                            if admitted is not None and dim == 1:
                                yl, yu = (mp.mpf(endpoint[i]) for endpoint in admitted)
                                if z:
                                    lo_a = max(lo_a, (yl - c - g * z) / z**2)
                                    hi_a = min(hi_a, (yu - c - g * z) / z**2)
                                elif not g and z_min < z_max:
                                    lo_a = max(lo_a, 0) if yl == c else lo_a
                                    hi_a = min(hi_a, 0) if yu == c else hi_a
                                if lo_a > hi_a:
                                    continue
                            a = hi_a if upper_endpoint else lo_a
                            v = z * (g + a * z)
                            if admitted is not None and dim == 1 and z:
                                # Evaluate clipped boundaries at their supplied arguments.
                                # Reconstructing one from a divided coefficient can round
                                # the reference argument outside the domain at sqrt(0).
                                v = min(yu - c, max(yl - c, v))
                            if (
                                dim > 1
                                and admitted is not None
                                and not admitted[0][i] <= c + v <= admitted[1][i]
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
                            if dim == 1 and not upper_endpoint and z:
                                for level in profile.get("turning_levels", ()):
                                    v = mp.mpf(level) - c
                                    if z * (g + lo_a * z) <= v <= z * (g + hi_a * z):
                                        lows.append(low)
                                        highs.append(high)
                                        truths.append(
                                            (spec.difference(c, c + v) - slope * g * z) / z**2
                                        )
            try:
                # Check the whole region before raising: one earlier <=4-ULP
                # miss cannot hide a larger miss later in the batch.
                check.observe(
                    lows,
                    highs,
                    truths,
                    msg=f"{provider_case} quotient dim={dim} {dtype} Z=({zl},{zh}); "
                    f"index=(direction*states+state)*{2 * _COMPOSITION['samples']}+a_endpoint*{_COMPOSITION['samples']}+z_index",
                )
            except AssertionError as exc:
                failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


def test_sharp_quadratic_reference():
    """Analytic contacts including disconnected and isolated feasible sets."""
    with mp.workdps(90):
        ref = quadratic_composition_reference
        # Flat gradient and one-sided clipping force a <= 0 at every nonzero z.
        lo, hi = ref(PRIMITIVES["gelu"], 1, 0, (-1, 1), (-1, 1), (0, 1))
        assert lo == -(mp.ncdf(1) + mp.npdf(1)) and hi == 0
        # The only nonzero witness for q=z-z²=0 is z=1. The center
        # limit -1/2 is infeasible and would widen the upper endpoint.
        assert ref(PRIMITIVES["exp"], 0, 1, (-1, -1), (0, 2), (0, 0)) == (-1, -1)
        with pytest.raises(ValueError, match="No feasible"):
            ref(PRIMITIVES["exp"], 0, 1, (0, 0), (0, 1), (-1, 0))
        # The lower endpoint is twice the slope of a tangent through
        # (1, cos(1)). The upper endpoint is the limit on the other arc.
        lo, hi = ref(PRIMITIVES["cos"], 1, 0, (-2, 2), (0, 1))
        y = mp.findroot(lambda x: mp.cos(x) - mp.cos(1) + (x - 1) * mp.sin(x), 2)
        assert mp.almosteq(lo, -2 * mp.sin(y), abs_eps=mp.mpf("1e-50"))
        assert mp.almosteq(hi, 2 * mp.sin(1))


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_path_indefinite_projection(backend, dtype):
    """For x+y+x²-y² the search moves the initial mixed coefficient 1/4 to zero."""
    with jax.default_device(_device(backend)):
        fixed = jnp.array([[0], [1], [1]], dtype=dtype)
        top = jnp.array([[-1], [0], [1]], dtype=dtype)
        inner = MixedIntervalPolynomial(fixed, Interval(top, top), dim=2)
        h = jnp.ones(2, dtype)
        out, _ = compose_enclosure("softplus", inner, Interval(-h, h), degree=2)
        assert isinstance(out, MixedIntervalPolynomial)
        lo, hi = map(np.asarray, ia.endpoints(out.interval_coeffs))
        assert lo[1, 0] == hi[1, 0] == 0
        np.testing.assert_array_equal(lo[:, 0], [-0.5, 0, 0.5])

        # K(3) = log cosh(3/2). At zero mixed entry the upper correction
        # dominates both matrices [[M±u,M],[M,M∓u]]. Their common largest
        # eigenvalue is the optimal correction on each diagonal by symmetry.
        k = np.log(np.cosh(1.5))
        u = 2 * k / (3 + np.sqrt(9 - 8 * k))
        correction = 0.125 + np.hypot(0.125, u)
        np.testing.assert_allclose(
            (hi - lo)[[0, 2], 0], correction, rtol=settings()["sharpness"]["width_fraction"]
        )


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [2, 3])
def test_shared_path_cancellation_width(backend, dtype, dim):
    """The signed gradient corner forces the optimal maximum width on a cube."""
    config = _COMPOSITION["shared_path"]
    spec = PRIMITIVES["softplus"]
    with jax.default_device(_device(backend)), mp.workdps(90):
        centers = np.array(config["centers"], dtype=dtype)
        alpha = np.array(
            [(2 * spec.coefficients(mp.mpf(float(c)))[1] - 1) / 6 for c in centers], dtype=dtype
        )
        # Gradient in native (reversed axis) order, with unit L1 norm.
        g = np.array([-0.5, 0.5] if dim == 2 else [0.25, -0.5, 0.25], dtype=dtype)
        fixed = jnp.asarray(np.vstack([centers, g[:, None] * np.ones_like(centers)]))
        pairs = [(i, j) for i in range(dim) for j in range(i + 1)]
        top = jnp.asarray(np.stack([alpha * g[i] * g[j] * (1 if i == j else 2) for i, j in pairs]))
        inner = MixedIntervalPolynomial(fixed, Interval(top, top), dim=dim)
        for h in config["half_widths"]:
            radius = jnp.full((dim,), h, dtype)
            out, _ = compose_enclosure("softplus", inner, Interval(-radius, radius), degree=2)
            assert isinstance(out, MixedIntervalPolynomial)
            lo, hi = map(np.asarray, ia.endpoints(out.interval_coeffs))
            mixed = [k for k, (i, j) in enumerate(pairs) if i != j]
            np.testing.assert_array_equal(lo[mixed], hi[mixed])
            assert np.all(lo <= hi)
            for i, (c, a) in enumerate(zip(centers, alpha, strict=True)):
                # Independent 1D stationary-point solver on the stored coefficients.
                low, high = quadratic_composition_reference(
                    spec, float(c), 1, (float(a), float(a)), (-h, h)
                )
                width = sum(float(y) - float(x) for x, y in zip(lo[:, i], hi[:, i], strict=True))
                assert abs(width - float(high - low)) <= 16 * np.finfo(dtype).eps, (
                    c,
                    h,
                    width,
                    high - low,
                )


_AFFINE = _COMPOSITION["affine"]


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", _AFFINE["activations"] + _AFFINE["positive"])
def test_sharp_affine_composition(backend, dtype, name):
    """Fixed-only inputs must realize s² times the admitted scalar quotient hull."""
    spec = PRIMITIVES[name]
    rows = _AFFINE["positive_rows" if name in _AFFINE["positive"] else "rows"]
    with jax.default_device(_device(backend)), mp.workdps(90):
        c, s, yl, yu = jnp.asarray(rows, dtype).T
        empty = jnp.empty((0, len(rows)), dtype)
        inner = MixedIntervalPolynomial(jnp.stack([c, s]), Interval(empty, empty), dim=1)
        box = Interval(jnp.array([-2.0], dtype), jnp.array([1.0], dtype))
        assert spec.primitive is not None
        out, image = compose_enclosure(
            spec.primitive,
            inner,
            box,
            Interval(yl, yu),
            degree=2,
            params=spec.params,
            return_value_range=True,
        )
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        assert isinstance(out, MixedIntervalPolynomial) and image is not None
        native = native_coefficients(name, 2)(c).T
        fixed = jnp.stack([native[0], native[1] * s])
        check.observe(out.real_coeffs, out.real_coeffs, fixed, msg=f"{name} native JVP")
        config = settings()["sharpness"]
        for row, (low, high), (im_lo, im_hi) in zip(
            rows, exact_endpoints(out.interval_coeffs), exact_endpoints(image), strict=True
        ):
            center, slope, lower, upper = map(mp.mpf, row)
            left, right = sorted((center - 2 * slope, center + slope))
            left, right = max(left, lower), min(right, upper)
            a, b, _ = top_coefficient_reference(spec, 2, center, left, right)
            a, b = slope**2 * a, slope**2 * b
            label = f"{name} {dtype} {row}"
            check.observe([low, low], [high, high], [a, b], msg=label)
            images = [spec.math(x) for x in (left, center, right)]
            check.observe([im_lo] * 3, [im_hi] * 3, images, msg=f"{label} image")
            ulp = float(np.spacing(dtype(max(map(abs, images)))))
            # The far endpoint z=-2 multiplies the coefficient by four.
            excess = max(a - low, high - b, 0)
            budget = config["output_ulps"] * ulp / 4 + config["width_fraction"] * (b - a)
            assert excess <= budget, f"{label} computed [{low}, {high}], sharp [{a}, {b}]"
            if not slope:
                assert low == high == 0
        check.finish()


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("provider", _COMPOSITION["contacts"]["providers"])
@pytest.mark.parametrize("clipped", [False, True])
def test_sharp_quadratic_contacts(backend, provider, clipped):
    """Check moving and fixed contacts independently of the grid-based sweep."""
    name = provider.partition("/")[0]
    spec = PRIMITIVES[name]
    rows = _COMPOSITION["contacts"]["rows"]
    with jax.default_device(_device(backend)), mp.workdps(90):
        c, s, al, au, yl, yu = jnp.asarray(rows, jnp.float32).T
        inner = MixedIntervalPolynomial(jnp.stack([c, s]), Interval(al[None], au[None]), dim=1)
        radius = jnp.ones(1, jnp.float32)
        out, _ = compose_enclosure(
            name,
            inner,
            Interval(-radius, radius),
            Interval(yl, yu) if clipped else None,
            degree=2,
            provider=provider,
        )
        assert isinstance(out, MixedIntervalPolynomial)
        check = ContainmentCheck(dtype=np.float32, ulp_tolerance=4)
        for row, (low, high) in zip(rows, exact_endpoints(out.interval_coeffs), strict=True):
            a, b = quadratic_composition_reference(
                spec, row[0], row[1], row[2:4], (-1, 1), row[4:] if clipped else None
            )
            check.observe([low, low], [high, high], [a, b], msg=f"{provider} {row}")
            assert max(a - low, high - b) <= settings()["sharpness"]["width_fraction"] * (b - a)
        check.finish()


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("name", ["exp", "cos"])
def test_affine_center_only(backend, name):
    """Distinguish a point box from a nontrivial box with no admissible offsets."""
    with jax.default_device(_device(backend)):
        fixed = jnp.array([[0.0, 0.0], [1.0, 0.0]], jnp.float32)
        inner = MixedIntervalPolynomial(fixed, Interval(fixed[:0], fixed[:0]), dim=1)
        point = Interval(fixed[0], fixed[0])
        zero = jnp.zeros(1, jnp.float32)
        for end in (zero, zero + 1):
            out, _ = compose_enclosure(name, inner, Interval(zero, end), point, degree=2)
            assert isinstance(out, MixedIntervalPolynomial)
            (lo, hi), constant = exact_endpoints(out.interval_coeffs)
            assert constant == (0, 0)
            if float(end[0]):
                assert mp.isnan(lo) and mp.isnan(hi)
            else:
                assert lo <= PRIMITIVES[name].coefficients(mp.mpf(0))[2] <= hi


@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("exponent", _AFFINE["integer_exponents"])
def test_affine_integer_power(backend, exponent):
    """The quotient of (1+z)^n is minimal at z=-2 and maximal at z=1.

    For even n the convex quotient has a stationary point at the reflection.
    For odd n the third derivative is nonnegative, so the quotient increases.
    """
    with jax.default_device(_device(backend)):
        fixed = jnp.ones((2, 1), jnp.float32)
        inner = MixedIntervalPolynomial(fixed, Interval(fixed[:0], fixed[:0]), dim=1)
        box = Interval(-2 * fixed[0], fixed[0])
        out, _ = compose_enclosure("ipow", inner, box, degree=2, params=(("exponent", exponent),))
        assert isinstance(out, MixedIntervalPolynomial)
        ((lo, hi),) = exact_endpoints(out.interval_coeffs)
        lower = ((-1) ** exponent - 1 + 2 * exponent) / 4
        upper = 2**exponent - 1 - exponent
        assert lo <= lower <= upper <= hi
        assert max(lower - lo, hi - upper) <= settings()["sharpness"]["width_fraction"] * (
            upper - lower
        )
