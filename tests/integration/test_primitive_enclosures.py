"""Shared scalar-provider checks at the points configured in primitive_cases.toml.

Each pytest item is one ScalarGroup: every case of a profile for one dtype,
degree, backend and interval representation, evaluated with a single batched
call. Failures name the worst case. Mathematical reference values are cached
per point, so backends and representations share them.
"""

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
from jnp_bounds.jax_enclosures.api import get_enclosure
from jnp_bounds.types import Interval, MidpointRadius
from tests._containment import ContainmentCheck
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
    return get_enclosure(primitive, degree, dtype=np.dtype(dtype))


def warp_batch(group: ScalarGroup, centers, lower, upper):
    import warp as wp

    from jnp_bounds.warp_kernels import build_enclosure_kernel

    dtype = wp.float32 if group.dtype == "float32" else wp.float64
    kernel = build_enclosure_kernel(group.primitive, dtype, group.degree)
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
    for label, fixed, native in zip(group.labels(), result.fixed, reference, strict=True):
        with subtests.test(msg=label):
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


# Direct remainder-ratio helpers, by (primitive, degree), with signature
# (x0, x) -> Interval in JAX and (c, x) -> vec2 as a Warp function.
RATIO_HELPERS = {
    ("softplus", 1): (
        "jnp_bounds.jax_enclosures.primitives.softplus.enclosures",
        "softplus_linear_ratio_bounds",
    ),
    ("softplus", 2): (
        "jnp_bounds.jax_enclosures.primitives.softplus.enclosures",
        "softplus_ratio_bounds",
    ),
    ("softplus", 3): (
        "jnp_bounds.jax_enclosures.primitives.softplus.enclosures",
        "softplus_cubic_ratio_bounds",
    ),
    ("tanh", 1): (
        "jnp_bounds.jax_enclosures.primitives.tanh.enclosures",
        "tanh_linear_ratio_bounds",
    ),
    ("tanh", 2): ("jnp_bounds.jax_enclosures.primitives.tanh.enclosures", "tanh_ratio_bounds"),
    ("tanh", 3): (
        "jnp_bounds.jax_enclosures.primitives.tanh.enclosures",
        "tanh_cubic_ratio_bounds",
    ),
    ("sigmoid", 1): (
        "jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures",
        "sigmoid_linear_ratio_bounds",
    ),
    ("sigmoid", 2): (
        "jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures",
        "sigmoid_ratio_bounds",
    ),
    ("sigmoid", 3): (
        "jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures",
        "sigmoid_cubic_ratio_bounds",
    ),
    ("exp", 1): ("jnp_bounds.jax_enclosures.primitives.exp.enclosures", "exp_linear_ratio_bounds"),
    ("exp", 2): ("jnp_bounds.jax_enclosures.primitives.exp.enclosures", "exp_ratio_bounds"),
    ("exp", 3): ("jnp_bounds.jax_enclosures.primitives.exp.enclosures", "exp_cubic_ratio_bounds"),
    ("sin", 1): ("jnp_bounds.jax_enclosures.primitives.sin.enclosures", "sin_linear_ratio_bounds"),
    ("sin", 2): ("jnp_bounds.jax_enclosures.primitives.sin.enclosures", "sin_ratio_bounds"),
    ("cos", 1): ("jnp_bounds.jax_enclosures.primitives.cos.enclosures", "cos_linear_ratio_bounds"),
    ("cos", 2): ("jnp_bounds.jax_enclosures.primitives.cos.enclosures", "cos_ratio_bounds"),
}
WARP_RATIO_HELPERS = {
    ("softplus", 1): (
        "jnp_bounds.warp_kernels.primitives.softplus",
        "softplus_linear_ratio_function",
    ),
    ("softplus", 2): (
        "jnp_bounds.warp_kernels.primitives.softplus",
        "softplus_quadratic_ratio_function",
    ),
    ("softplus", 3): (
        "jnp_bounds.warp_kernels.primitives.softplus",
        "softplus_cubic_ratio_function",
    ),
    ("tanh", 1): ("jnp_bounds.warp_kernels.primitives.tanh", "tanh_linear_ratio_function"),
    ("tanh", 2): ("jnp_bounds.warp_kernels.primitives.tanh", "tanh_ratio_function"),
    ("tanh", 3): ("jnp_bounds.warp_kernels.primitives.tanh", "tanh_cubic_ratio_function"),
    ("sigmoid", 1): ("jnp_bounds.warp_kernels.primitives.sigmoid", "sigmoid_linear_ratio_function"),
    ("sigmoid", 2): ("jnp_bounds.warp_kernels.primitives.sigmoid", "sigmoid_ratio_function"),
    ("sigmoid", 3): ("jnp_bounds.warp_kernels.primitives.sigmoid", "sigmoid_cubic_ratio_function"),
    ("exp", 1): ("jnp_bounds.warp_kernels.primitives.exp", "exp_linear_ratio_function"),
    ("exp", 2): ("jnp_bounds.warp_kernels.primitives.exp", "exp_quadratic_ratio_function"),
    ("exp", 3): ("jnp_bounds.warp_kernels.primitives.exp", "exp_cubic_ratio_function"),
    ("sin", 1): ("jnp_bounds.warp_kernels.primitives.sin", "sin_linear_ratio_function"),
    ("sin", 2): ("jnp_bounds.warp_kernels.primitives.sin", "sin_quadratic_ratio_function"),
    ("cos", 1): ("jnp_bounds.warp_kernels.primitives.cos", "cos_linear_ratio_function"),
    ("cos", 2): ("jnp_bounds.warp_kernels.primitives.cos", "cos_quadratic_ratio_function"),
}


def ratio_bounds(backend: str, primitive: str, degree: int, centers, points):
    """Evaluate one direct ratio helper on arrays; returns (lower, upper) as numpy."""
    from importlib import import_module

    if backend == "jax":
        module, name = RATIO_HELPERS[(primitive, degree)]
        bounds = jax.jit(getattr(import_module(module), name))(
            jnp.asarray(centers), jnp.asarray(points)
        )
        return np.asarray(bounds.lower), np.asarray(bounds.upper)
    import warp as wp

    module, name = WARP_RATIO_HELPERS[(primitive, degree)]
    dtype = wp.float32 if centers.dtype == np.float32 else wp.float64
    ratio = getattr(import_module(module), name)(dtype)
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
    inputs = np.asarray(
        [(c, c + t) for c, t in product(config["centers"], config["offsets"])], dtype=dtype
    )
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
