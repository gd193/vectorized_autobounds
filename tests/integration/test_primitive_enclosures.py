"""Shared scalar-provider checks at the points configured in primitive_cases.toml.

Each pytest item is one ScalarGroup: every case of a profile for one dtype,
degree, backend and interval representation, evaluated with a single batched
call. Failures name the worst case. Mathematical reference values are cached
per point, so backends and representations share them.
"""

import functools
from dataclasses import dataclass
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
from tests._primitive_cases import ScalarGroup, group_params, scalar_groups, settings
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


@dataclass(frozen=True)
class Evaluated:
    """One group's enclosures: inputs, fixed coefficients and exact interval endpoints."""

    group: ScalarGroup
    centers: np.ndarray
    regions: list
    fixed: np.ndarray
    tops: list


def jax_scalar(primitive: str, degree: int, dtype: str):
    spec = PRIMITIVES[primitive]
    return catalog.jax_enclosure(catalog.get(spec.primitive), degree, np.dtype(dtype), spec.params)


def warp_batch(group: ScalarGroup, centers, lower, upper):
    import warp as wp

    from jnp_bounds.warp_kernels import build_enclosure_kernel

    dtype = wp.float32 if group.dtype == "float32" else wp.float64
    spec = PRIMITIVES[group.primitive]
    assert spec.primitive is not None
    kernel = build_enclosure_kernel(spec.primitive, dtype, group.degree, params=spec.params)
    n = len(centers)
    inputs = [wp.array(x, dtype=dtype, device="cuda:0") for x in (centers, lower, upper)]
    outputs = [
        wp.empty(shape, dtype=dtype, device="cuda:0")
        for shape in ((group.degree, n), (1, n), (1, n))
    ]
    wp.launch(kernel, dim=n, inputs=inputs, outputs=outputs, device="cuda:0")
    fixed, lo, hi = (x.numpy() for x in outputs)
    return fixed.T, Interval(lo.reshape(-1), hi.reshape(-1))


def _execution(group: ScalarGroup) -> tuple:
    return (group.primitive, group.degree, group.dtype, group.backend, group.representation)


@cache
def _evaluate_execution(execution: tuple) -> dict:
    """Evaluate every group sharing one execution in a single batched call.

    One eager dispatch sequence, JIT compilation or Warp launch per execution
    instead of per profile; results are sliced back into groups.
    """
    groups = [g for g in GROUPS if _execution(g) == execution]
    primitive, degree, dtype, backend, representation = execution
    centers, lower, upper = (
        np.concatenate(column) for column in zip(*(g.inputs() for g in groups), strict=True)
    )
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
    regions, tops = exact_endpoints(region)[:n], exact_endpoints(top)[:n]
    results, start = {}, 0
    for g in groups:
        stop = start + len(g.cases)
        results[g] = Evaluated(
            g, centers[start:stop], regions[start:stop], fixed[start:stop], tops[start:stop]
        )
        start = stop
    return results


@cache
def evaluate(group: ScalarGroup) -> Evaluated:
    result = _evaluate_execution(_execution(group))[group]
    # Check eligibility independently of the provider: exp overflow cannot pass
    # the finite suite merely because both its reference and bounds are infinite.
    limit = float(np.finfo(group.dtype).max)
    for label, c, (lo, hi) in zip(group.labels(), result.centers, result.regions, strict=True):
        for x in (lo, hi, mp.mpf(float(c))):
            truth = math_value(group.primitive, x)
            assert mp.isfinite(truth) and abs(truth) <= limit, (
                f"{label}: use a native range case for unrepresentable values"
            )
    return result


def native_values(primitive: str, dtype: str, points: list[mp.mpf]) -> list[mp.mpf]:
    """The enclosed function: native JAX, compiled on the default JAX backend.

    Points must be representable in dtype; outputs are exact stored values.
    """
    x = jnp.asarray(np.asarray([float(v) for v in points], dtype=dtype))
    return [mp.mpf(float(v)) for v in np.asarray(jax.jit(PRIMITIVES[primitive].native)(x))]


def stored_samples(group: ScalarGroup, c, lo, hi) -> list[mp.mpf]:
    """Sampling fractions, center and critical points, rounded to stored inputs.

    Rounding is monotone, so the stored points stay inside the stored region.
    """
    fractions = settings()["sampling"]["fractions"]
    points = [lo + mp.mpf(f) * (hi - lo) for f in fractions] + [c]
    points += critical_points(PRIMITIVES[group.primitive], group.degree, c, lo, hi)
    return [mp.mpf(float(np.asarray(float(x), dtype=group.dtype))) for x in points]


@pytest.mark.parametrize("group", group_params(GROUPS))
def test_scalar_contains_native_function(group, subtests):
    """The enclosure contains native JAX f at stored inputs, evaluated exactly in mpmath."""
    result = evaluate(group)
    degree = group.degree
    for label, c, row, (lo, hi), (a, b) in zip(
        group.labels(), result.centers, result.fixed, result.regions, result.tops, strict=True
    ):
        with subtests.test(msg=label), mp.workdps(DPS):
            c = mp.mpf(float(c))
            samples = stored_samples(group, c, lo, hi)
            coefficients = [mp.mpf(float(v)) for v in row]
            polynomial = [
                sum(v * (x - c) ** i for i, v in enumerate(coefficients)) for x in samples
            ]
            remainder = [(a * (x - c) ** degree, b * (x - c) ** degree) for x in samples]
            check = ContainmentCheck(dtype=group.dtype, ulp_tolerance=4)
            check.observe(
                np.array([p + min(r) for p, r in zip(polynomial, remainder)], dtype=object),
                np.array([p + max(r) for p, r in zip(polynomial, remainder)], dtype=object),
                np.array(native_values(group.primitive, group.dtype, samples), dtype=object),
                msg=f"{group.id} {label}: vs native",
            )
            check.finish()


@pytest.mark.parametrize(
    "group",
    group_params(
        [
            g
            for g in GROUPS
            if g.degree == 1
            and catalog.get(PRIMITIVES[g.primitive].primitive).jax.value_range is not None
        ]
    ),
)
def test_actual_value_image_contains_native(group, subtests):
    """Audit independent range construction using the existing scalar input profiles."""
    centers, lower, upper = (jnp.asarray(x) for x in group.inputs())
    region = ia.from_endpoints(lower, upper, like=REPRESENTATIONS[group.representation])
    spec = PRIMITIVES[group.primitive]
    params = dict(spec.params)
    if spec.primitive == "pow" and params["exponent"] < 0 and params["exponent"] != -1:
        pytest.skip("Independent negative-power images are implemented for reciprocal only")
    image = functools.partial(catalog.get(spec.primitive).jax.value_range, **params)
    run = jax.jit(image) if group.backend == "jax_jit" else image
    if group.backend == "warp":
        from jnp_bounds.types import Interval, MixedIntervalPolynomial
        from jnp_bounds.warp_kernels.api import compose_enclosure

        @jax.jit
        def run(value):
            zero = jnp.zeros((1, *value.shape), value.dtype)
            inner = MixedIntervalPolynomial.create(jnp.ones_like(zero), Interval(zero, zero), dim=1)
            return compose_enclosure(
                warp_plan(
                    inner,
                    degree=1,
                    primitive=spec.primitive,
                    params=spec.params,
                    algorithm="generic",
                    fused=True,
                    supplied_range=value,
                    image=True,
                ),
                inner,
                Interval(jnp.array([0], value.dtype), jnp.array([0], value.dtype)),
                supplied_range=value,
            )[1]

    points = jnp.stack((ia.lower(region), centers, ia.upper(region)))
    box = run(region)
    point_images = run(ia.from_point(points, like=REPRESENTATIONS[group.representation]))
    reference = np.asarray(jax.jit(PRIMITIVES[group.primitive].native)(points))
    box_lo, box_hi = (np.asarray(x) for x in ia.endpoints(box))
    point_lo, point_hi = (np.asarray(x) for x in ia.endpoints(point_images))
    for i, label in enumerate(group.labels()):
        with subtests.test(msg=label):
            check = ContainmentCheck(dtype=group.dtype, ulp_tolerance=4)
            check.observe(
                np.full(3, box_lo[i]),
                np.full(3, box_hi[i]),
                reference[:, i],
                msg=f"{group.id} {label}: interval image",
            )
            check.observe(
                point_lo[:, i],
                point_hi[:, i],
                reference[:, i],
                msg=f"{group.id} {label}: point images",
            )
            check.finish()


def _width_contract(group: ScalarGroup) -> bool:
    return group.degree in settings()["sharpness"]["degrees"].get(group.primitive, [])


@pytest.mark.parametrize("group", group_params([g for g in GROUPS if _width_contract(g)]))
def test_scalar_top_coefficient_width(group, subtests):
    """Containment alone accepts [-1, 1]; bound the top coefficient from outside too.

    Reference: top_coefficient_reference, sharp where Streeter & Dillon give a
    closed form (Theorem 1 on monotone pieces, Theorem 2 for even Hessians) and
    the exact derivative range elsewhere (Corollary 1). Excess width W enters the
    bound as W*|z|**d, largest at the far endpoint; see [sharpness] for the limit.
    """
    result = evaluate(group)
    config = settings()["sharpness"]
    for label, c, (lo, hi), (a, b) in zip(
        group.labels(), result.centers, result.regions, result.tops, strict=True
    ):
        with subtests.test(msg=label), mp.workdps(DPS):
            c = mp.mpf(float(c))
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


@pytest.mark.parametrize("group", group_params(GROUPS))
def test_scalar_native_forward_jvp_coefficients(group, subtests):
    result = evaluate(group)
    reference = np.asarray(
        native_coefficients(group.primitive, group.degree)(jnp.asarray(result.centers))
    )
    exact = {("exp", 0.0): (1.0, 1.0, 0.5), ("log", 1.0): (0.0, 1.0, -0.5)}
    for label, center, fixed, native in zip(
        group.labels(), result.centers, result.fixed, reference, strict=True
    ):
        with subtests.test(msg=label):
            # Exactly representable constants must not fall through to ULP xfails.
            if (expected := exact.get((group.primitive, center))) is not None:
                np.testing.assert_array_equal(fixed[:3], expected[: group.degree])
            check = ContainmentCheck(dtype=group.dtype, ulp_tolerance=4)
            check.observe(fixed, fixed, native, msg=f"{group.id} {label}: fixed vs native JVP")
            check.finish()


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
