"""Scalar enclosure and remainder-ratio checks against independent references."""

import functools
from collections import defaultdict
from functools import cache
from itertools import product
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.primitives import catalog
from jnp_bounds.types import Interval, MidpointRadius
from tests._containment import ContainmentCheck
from tests._helpers import warp_plan
from tests._primitive_cases import ScalarGroup, scalar_groups, settings
from tests._primitive_references import (
    PRIMITIVES,
    critical_points,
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


def jax_scalar(primitive: str, degree: int, dtype: str):
    spec = PRIMITIVES[primitive]
    return catalog.jax_enclosure(catalog.get(spec.primitive), degree, np.dtype(dtype), spec.params)


def warp_batch(group: ScalarGroup, centers, lower, upper):
    import warp as wp

    from jnp_bounds.warp_kernels import build_enclosure_kernel

    dtype = wp.float32 if group.dtype == "float32" else wp.float64
    spec = PRIMITIVES[group.primitive]
    assert spec.primitive is not None
    kernel = build_enclosure_kernel(spec.primitive, dtype, group.degree, params=spec.params, interval_representation="endpoints")
    n = len(centers)
    inputs = [wp.array(x, dtype=dtype, device="cuda:0") for x in (centers, lower, upper)]
    outputs = [
        wp.empty(shape, dtype=dtype, device="cuda:0")
        for shape in ((group.degree, n), (1, n), (1, n))
    ]
    wp.launch(kernel, dim=n, inputs=inputs, outputs=outputs, device="cuda:0")
    fixed, lo, hi = (x.numpy() for x in outputs)
    return fixed.T, Interval(lo.reshape(-1), hi.reshape(-1))


def scalar_executions(cases=GROUPS):
    groups = defaultdict(list)
    for group in cases:
        key = (group.primitive, group.degree, group.dtype, group.backend, group.representation)
        groups[key].append(group)
    for (name, degree, dtype, backend, storage), profiles in groups.items():
        yield pytest.param(
            profiles,
            id=f"{name}-d{degree}-{dtype}-{backend}-{storage}",
            marks=pytest.mark.warp if backend == "warp" else (),
        )


def grouped_inputs(groups):
    columns = zip(*(g.inputs() for g in groups), strict=True)
    return tuple(np.concatenate(column) for column in columns)


def scalar_batch(groups):
    group = groups[0]
    primitive, degree, dtype = group.primitive, group.degree, group.dtype
    backend, representation = group.backend, group.representation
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
    if backend == "warp":
        fixed, top = warp_batch(groups[0], centers, lower, upper)
    else:
        batched = jax.vmap(jax_scalar(primitive, degree, dtype))
        if backend == "jax_jit":
            batched = jax.jit(batched)
        enclosure = batched(jnp.asarray(centers), region)
        top = enclosure.interval_coeffs
        assert type(top) is REPRESENTATIONS[representation]
        fixed = np.asarray(enclosure.real_coeffs).reshape(len(centers), degree)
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
                with subtests.test(check="width", **case):
                    check_width(group, c, lo, hi, a, b)


@pytest.mark.parametrize("groups", scalar_executions(g for g in GROUPS if g.degree == 1))
def test_actual_value_image_contains_native(groups, subtests):
    """Audit independent range construction using the existing scalar input profiles."""
    group = groups[0]
    centers, lower, upper = map(jnp.asarray, grouped_inputs(groups))
    region = ia.from_endpoints(lower, upper, like=REPRESENTATIONS[group.representation])
    spec = PRIMITIVES[group.primitive]
    params = dict(spec.params)
    provider = catalog.get(spec.primitive)
    if group.backend == "warp":
        import warp as wp

        from jnp_bounds.types import MixedIntervalPolynomial
        from jnp_bounds.warp_kernels.api import compose_enclosure

        image = catalog.warp_implementation(provider).value_range
        if image is None or image(wp.dtype_from_jax(region.dtype), **params) is None:
            pytest.skip("Provider has no independent image for these parameters")

        @jax.jit
        def run(value):
            # P(z) = lower + (upper - lower) * z over [0, 1] covers the test interval.
            lower, upper = ia.endpoints(value)
            slope = ia.subtract(ia.from_point(upper[None]), ia.from_point(lower[None]))
            inner = MixedIntervalPolynomial(lower[None], slope, dim=1)
            return compose_enclosure(
                warp_plan(
                    inner,
                    degree=1,
                    primitive=spec.primitive,
                    params=spec.params,
                    algorithm="generic",
                ),
                inner,
                Interval(jnp.array([0], value.dtype), jnp.array([1], value.dtype)),
                supplied_range=value,
                return_value_range=True,
            )[1]

    else:
        if provider.jax.value_range is None:
            pytest.skip("Provider has no independent image")
        image = functools.partial(provider.jax.value_range, **params)
        run = jax.jit(image) if group.backend == "jax_jit" else image

    points = jnp.stack((ia.lower(region), centers, ia.upper(region)))
    box = run(region)
    if box is None:
        pytest.skip("Provider has no independent image for these parameters")
    point_images = run(ia.from_point(points, like=REPRESENTATIONS[group.representation]))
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


def check_width(group, c, lo, hi, a, b):
    """Maximum permitted top-coefficient excess at the far endpoint."""
    config = settings()["sharpness"]
    inner_lo, inner_hi, rule = top_coefficient_reference(
        PRIMITIVES[group.primitive], group.degree, c, lo, hi
    )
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


def ratio_bounds(backend: str, primitive: str, degree: int, centers, points):
    """Evaluate the provider's registered ratio helper on arrays; returns (lower, upper).

    The helper is (x0, x) -> Interval in JAX and a (c, x) -> vec2 Warp function,
    both bound to the reference's static parameters.
    """
    spec = PRIMITIVES[primitive]
    provider, params = catalog.get(spec.primitive), dict(spec.params)
    if backend == "jax":
        helper = functools.partial(provider.jax.spec(degree).ratio, **params)
        bounds = jax.jit(helper)(jnp.asarray(centers), jnp.asarray(points))
        return np.asarray(bounds.lower), np.asarray(bounds.upper)
    import warp as wp

    dtype = wp.float32 if centers.dtype == np.float32 else wp.float64
    ratio = catalog.warp_implementation(provider).spec(degree).ratio(dtype, **params)
    arr = wp.array(dtype=dtype)

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(c: arr, x: arr, lower: arr, upper: arr):
        i = wp.tid()
        bounds = ratio(c[i], x[i])
        lower[i] = bounds[0]
        upper[i] = bounds[1]

    inputs = [wp.array(v, dtype=dtype, device="cuda:0") for v in (centers, points)]
    outputs = [wp.empty(len(centers), dtype=dtype, device="cuda:0") for _ in range(2)]
    wp.launch(kernel, dim=len(centers), inputs=inputs, outputs=outputs, device="cuda:0")
    return tuple(v.numpy() for v in outputs)


@pytest.mark.parametrize(
    "backend,primitive,dtype,degree",
    [
        pytest.param(
            backend,
            primitive,
            dtype,
            degree,
            marks=[pytest.mark.warp] if backend == "warp" else [],
        )
        for primitive, degrees in settings()["ratio"]["degrees"].items()
        for backend in settings()["ratio"]["backends"][primitive]
        for dtype in settings()["ratio"]["dtypes"]
        for degree in degrees
    ],
)
def test_remainder_ratio(backend, primitive, dtype, degree):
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
    _check_ratios(backend, primitive, degree, dtype, inputs)


def _check_ratios(backend, primitive, degree, dtype, inputs):
    lower, upper = ratio_bounds(backend, primitive, degree, inputs[:, 0], inputs[:, 1])
    failures = [
        f"center={c}, x={x}, ratio={mp.nstr(value, 17)}, bounds=({lo},{hi})"
        for (c, x), lo, hi in zip(inputs, lower, upper, strict=True)
        if not float(lo)
        <= (value := cached_ratio(primitive, float(c), float(x), degree))
        <= float(hi)
    ]
    assert not failures, (
        f"{backend} {primitive} {dtype} degree={degree}: {len(failures)}/{len(inputs)} "
        f"ratios outside bounds; first: {failures[0]}"
    )


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_polynomial_ratio_tables_keep_distinct_coefficients(dtype):
    """Equal-size Horner tables (2,1) and (3,1) must not share generated code."""
    centers = np.asarray([0.5, 2, -0.5, -2], dtype=dtype)
    points = np.asarray([0.25, 4, -0.25, -4], dtype=dtype)
    for primitive, degree, factor in (("pow_2", 1, 1), ("pow_3", 2, 2), ("pow_2", 1, 1)):
        lower, upper = ratio_bounds("warp", primitive, degree, centers, points)
        # Dyadic inputs make these polynomial divided differences exact.
        expected = factor * centers + points
        assert np.all(lower <= expected) and np.all(expected <= upper)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_turning_point_tables_keep_distinct_values(dtype):
    """Shared range factories must retain every value in a static turning-point table."""
    import warp as wp

    from jnp_bounds.warp_kernels.common.scalar_enclosures import turning_point_range_function
    from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map

    wd = wp.float32 if dtype == np.float32 else wp.float64
    interval = dtype_to_vec2_map[wd]

    @wp.func
    def ratio(c: wd, x: wd) -> interval:
        return interval(wd(0), wd(0))

    first = turning_point_range_function(wd, ratio, ((-1.0, 2.0), (1.0, 1.0)))
    second = turning_point_range_function(wd, ratio, ((-1.0, 3.0), (1.0, 1.0)))
    arr = wp.array(dtype=wd)

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(output: arr):
        output[0] = first(wd(0), wd(-2), wd(2))[1]
        output[1] = second(wd(0), wd(-2), wd(2))[1]
        output[2] = first(wd(0), wd(-2), wd(2))[1]

    output = wp.empty(3, dtype=wd, device="cuda:0")
    wp.launch(kernel, dim=1, outputs=[output], device="cuda:0")
    actual = output.numpy()
    expected = np.asarray([2, 3, 2], dtype=dtype)
    assert np.all(actual >= expected)
    np.testing.assert_allclose(actual, expected, rtol=64 * np.finfo(dtype).eps, atol=0)


@pytest.mark.warp
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pow_factory_preserves_dtype_of_static_exponents(dtype):
    """Distinct f64 powers within one f32 binade retain separate device functions."""
    import warp as wp

    from jnp_bounds.warp_kernels.primitives.pow.enclosures import POW

    wd = wp.float32 if dtype == np.float32 else wp.float64
    p = 2.5
    q = float(np.nextafter(dtype(p), dtype(np.inf))) if dtype == np.float32 else p + 2**-30
    first = POW.functions(wd, 1, exponent=p, native="pow")["native"]
    second = POW.functions(wd, 1, exponent=q, native="pow")["native"]
    ratio_first = POW.ratio(wd, 1, exponent=p, native="pow")
    ratio_second = POW.ratio(wd, 1, exponent=q, native="pow")
    arr = wp.array2d(dtype=wd)

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(output: arr):
        _, slope_first, _ = first(wd(1))
        _, slope_second, _ = second(wd(1))
        value_first, _, _ = first(wd(4))
        value_second, _, _ = second(wd(4))
        bound_first = ratio_first(wd(1), wd(1))
        bound_second = ratio_second(wd(1), wd(1))
        output[0, 0] = slope_first
        output[0, 1] = bound_first[0]
        output[0, 2] = bound_first[1]
        output[0, 3] = value_first
        output[1, 0] = slope_second
        output[1, 1] = bound_second[0]
        output[1, 2] = bound_second[1]
        output[1, 3] = value_second

    output = wp.empty((2, 4), dtype=wd, device="cuda:0")
    wp.launch(kernel, dim=1, outputs=[output], device="cuda:0")
    actual = output.numpy()
    expected = np.asarray([p, q], dtype=dtype)
    # At c=1 both the native JVP and the linear ratio's center limit are p.
    np.testing.assert_array_equal(actual[:, 0], expected)
    assert np.all(actual[:, 1] <= expected) and np.all(expected <= actual[:, 2])
    # A non-unit center also exercises the literal exponent in native pow.
    native = np.asarray(jax.jit(lambda exponents: jnp.power(dtype(4), exponents))(expected))
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    check.observe(actual[:, 3], actual[:, 3], native, msg="static pow exponent at c=4")
    check.finish()


def _relative_ratio_params():
    config = settings()["relative_ratio"]
    return [
        pytest.param(
            backend, primitive, dtype, degree, marks=[pytest.mark.warp] if backend == "warp" else []
        )
        for primitive, degrees in config["degrees"].items()
        for backend in config["backends"][primitive]
        for dtype in config["dtypes"]
        for degree in degrees
    ]


@pytest.mark.parametrize("backend,primitive,dtype,degree", _relative_ratio_params())
def test_relative_remainder_ratio(backend, primitive, dtype, degree):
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
    _check_ratios(backend, primitive, degree, dtype, inputs)


def _invalid_params():
    for case in settings().get("invalid", []):
        for dtype, degree, backend in product(case["dtypes"], case["degrees"], case["backends"]):
            for representation in settings()["executions"][backend]:
                yield pytest.param(
                    case,
                    dtype,
                    degree,
                    backend,
                    representation,
                    id=f"{case['primitive']}-{dtype}-d{degree}-{backend}-{representation}",
                    marks=[pytest.mark.warp] if backend == "warp" else [],
                )


@pytest.mark.parametrize("case,dtype,degree,backend,representation", list(_invalid_params()))
def test_invalid_domain_lanes_are_nan(case, dtype, degree, backend, representation):
    """Invalid lanes have NaN top endpoints, and fixed coefficients where required.

    The valid regions share the batch and must stay finite: invalidity is per
    lane, not a batch-wide fallback. Ratio helpers also return NaN off the domain.
    """
    invalid, valid = case["regions"], case.get("valid", [])
    centers, lower, upper = np.asarray(invalid + valid, dtype=dtype).T
    if backend == "warp":
        group = ScalarGroup("invalid", case["primitive"], dtype, degree, backend, "endpoints", ())
        fixed, top = warp_batch(group, centers, lower, upper)
    else:
        region = ia.from_endpoints(
            jnp.asarray(lower), jnp.asarray(upper), like=REPRESENTATIONS[representation]
        )
        batched = jax.vmap(jax_scalar(case["primitive"], degree, dtype))
        if backend == "jax_jit":
            batched = jax.jit(batched)
        enclosure = batched(jnp.asarray(centers), region)
        top = enclosure.interval_coeffs
        assert type(top) is REPRESENTATIONS[representation]
        fixed = np.asarray(enclosure.real_coeffs).reshape(len(centers), degree)
    lo, hi = (np.asarray(x).reshape(-1) for x in ia.endpoints(top))
    values = np.column_stack([fixed, lo, hi])
    invalid_values = values if case.get("all_coefficients", False) else np.column_stack([lo, hi])
    n = len(invalid)
    assert np.all(np.isnan(invalid_values[:n])), (
        f"plausible bounds for invalid lanes:\n{values[:n]}"
    )
    assert np.all(np.isfinite(values[n:])), f"invalid lanes leaked into valid ones:\n{values[n:]}"
    if case.get("ratio_points") and backend != "jax_jit" and representation == "endpoints":
        c, x = np.asarray(case["ratio_points"], dtype=dtype).T
        ratio = ratio_bounds(
            "warp" if backend == "warp" else "jax", case["primitive"], degree, c, x
        )
        assert np.all(np.isnan(ratio)), f"ratio bounds off the domain: {ratio}"


@pytest.mark.parametrize(
    "dtype,dim,implementation,storage,primitive,supplied",
    [
        case
        for name in _COMPOSITION["cases"]
        for case in (
            pytest.param(
                jnp.float64, 1, "jax", None, name, False, id=f"float64-1-jax-None-{name}"
            ),
            (jnp.float32, 2, "jax", MidpointRadius, name, True),
            pytest.param(jnp.float64, 2, "warp", Interval, name, True, marks=pytest.mark.warp),
        )
    ] + [
        pytest.param(jnp.float64, 1, "jax", None, name, True, id=f"{name}-float64-1-jax-clipped")
        for name in _COMPOSITION["sharp_scalar"]
        if name != "softplus"
    ] + [
        pytest.param(
            jnp.float32, 1, "warp", storage, name, storage is not None,
            id=f"{name}-float32-1-warp-{label}", marks=pytest.mark.warp,
        )
        for name in _COMPOSITION["sharp_scalar"]
        for storage, label in ((None, "None"), (MidpointRadius, "MidpointRadius"))
    ],
)
def test_quadratic_composition_quotient(primitive, dtype, dim, implementation, storage, supplied):
    """Exact mathematical quotient of stored inputs, not the rounded native function."""

    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.types import MixedIntervalPolynomial
    from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents_cache

    spec = PRIMITIVES[primitive]
    profiles = _COMPOSITION["primitives"]
    profile = _COMPOSITION | profiles.get(spec.primitive, {}) | profiles.get(primitive, {})

    if supplied and dim == 1 and "clipped" in profile:
        profile = profile | profile["clipped"]
    elif storage is not None and profile.get("restrict_storage", True):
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
            composition_algorithm="specialized",
            composition_implementation=implementation,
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
        actual = ia.from_endpoints(data[:, 0] - radius, data[:, 0] + radius, like=storage or Interval)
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
            msg=f"{primitive} {implementation} fixed vs native JVP",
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
                            if (
                                dim > 1 and admitted is not None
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
            try:
                # Check the whole region before raising: one earlier <=4-ULP
                # miss cannot hide a larger miss later in the batch.
                check.observe(
                    lows,
                    highs,
                    truths,
                    msg=f"{primitive} {implementation} quotient dim={dim} {dtype} Z=({zl},{zh}); "
                    f"index=(ray*states+state)*{2 * _COMPOSITION['samples']}+a_endpoint*{_COMPOSITION['samples']}+z_index",
                )
            except AssertionError as exc:
                failures.append(str(exc))
    assert not failures, "\n".join(failures)
    check.finish()


@pytest.mark.parametrize(
    "implementation",
    ["jax", pytest.param("warp", marks=pytest.mark.warp)],
)
@pytest.mark.parametrize(
    "center,linear,quadratic,offset",
    [(2.0, 1.0, 512.0, 0.5), (0.0, -2.0, -7.5, 1.0), (-2.0, -2.0, -7.5, 0.5)],
)
def test_sigmoid_composition_normal_endpoint(implementation, center, linear, quadratic, offset):
    """Check a normal quotient whose inherited and curvature terms nearly cancel."""
    from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
    from jnp_bounds.types import MixedIntervalPolynomial

    if implementation == "warp" and jax.default_backend() != "gpu":
        pytest.skip("Warp JAX FFI requires CUDA")
    dtype = jnp.float64
    inner = MixedIntervalPolynomial(
        jnp.asarray([center, linear], dtype),
        ia.from_point(jnp.asarray([quadratic], dtype)),
        dim=1,
    )
    region = ia.from_endpoints(jnp.asarray([-0.02], dtype), jnp.asarray([offset], dtype))

    @jax.jit
    def compose(p, box):
        return TaylorEnclosureArithmetic(
            2, box, composition_algorithm="specialized", composition_implementation=implementation,
        ).get_elementwise_fun("sigmoid")(p, None)

    lo, hi = ia.endpoints(compose(inner, region).interval_coeffs)
    with mp.workdps(90):
        c, g, a, t = map(mp.mpf, (center, linear, quadratic, offset))
        displacement = t * (g + a * t)
        spec = PRIMITIVES["sigmoid"]
        slope = spec.coefficients(c)[1]
        quotient = (spec.difference(c, c + displacement) - slope * g * t) / t**2
        check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
        check.observe(lo, hi, [quotient], msg=f"sigmoid normal endpoint {implementation}")
        check.finish()
