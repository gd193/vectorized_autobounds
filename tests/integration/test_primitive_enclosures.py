"""Shared scalar-provider checks at the points configured in primitive_cases.toml."""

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
from tests._primitive_cases import ScalarCase, scalar_cases, settings
from tests._primitive_references import (
    SMOOTH_REFERENCES,
    critical_points,
    remainder_ratio,
    sigmoid,
    softplus,
    top_coefficient_reference,
)

jax.config.update("jax_enable_x64", True)
# Add an independent mathematical reference and native function for each primitive.
REFERENCES = {
    "softplus": (softplus, jax.nn.softplus),
    "exp": (mp.exp, jnp.exp),
    "tanh": (mp.tanh, jnp.tanh),
    "sigmoid": (sigmoid, jax.nn.sigmoid),
}
REPRESENTATIONS = {"endpoints": Interval, "midpoint_radius": MidpointRadius}


def exact_endpoints(interval):
    """Decode stored components without rounded midpoint/radius subtraction."""
    scalar = lambda x: mp.mpf(float(np.asarray(x).item()))
    match interval:
        case MidpointRadius():
            m, r = scalar(interval.midpoint), scalar(interval.radius)
            return m - r, m + r
        case _:
            return tuple(scalar(x) for x in ia.endpoints(interval))


@cache
def jax_builder(primitive: str, degree: int, dtype: str, backend: str):
    if primitive == "exp":
        # Explicit temporary adapter until exp has a new-API provider.
        from jnp_bounds.primitive_enclosures import exp_enclosure

        build = lambda c, r: exp_enclosure(c, r, degree)
    else:
        build = get_enclosure(primitive, degree, dtype=np.dtype(dtype))
    return jax.jit(build) if backend == "jax_jit" else build


def warp_enclosure(case: ScalarCase, center, lower, upper):
    import warp as wp

    from jnp_bounds.warp_kernels import build_enclosure_kernel

    dtype = wp.float32 if case.dtype == "float32" else wp.float64
    kernel = build_enclosure_kernel(case.primitive, dtype, case.degree)
    inputs = [wp.array([x], dtype=dtype, device="cuda:0") for x in (center, lower, upper)]
    outputs = [
        wp.empty(shape, dtype=dtype, device="cuda:0")
        for shape in ((case.degree, 1), (1, 1), (1, 1))
    ]
    wp.launch(kernel, dim=1, inputs=inputs, outputs=outputs, device="cuda:0")
    fixed, lo, hi = (x.numpy() for x in outputs)
    return fixed.reshape(-1), Interval(lo.squeeze(), hi.squeeze())


@pytest.fixture(scope="module", params=scalar_cases())
def scalar_enclosure(request):
    case, backend, representation = request.param
    center, lower, upper = case.inputs()
    region = ia.from_endpoints(
        jnp.asarray(lower), jnp.asarray(upper), like=REPRESENTATIONS[representation]
    )
    # Check eligibility independently of the provider: exp overflow cannot pass
    # the finite suite merely because both its reference and bounds are infinite.
    with mp.workdps(160):
        lo, hi = exact_endpoints(region)
        reference = REFERENCES[case.primitive][0]
        for x in (lo, hi, mp.mpf(float(center))):
            truth = reference(x)
            assert mp.isfinite(truth) and abs(truth) <= float(np.finfo(case.dtype).max), (
                "Use a native range case for unrepresentable values"
            )
    match backend:
        case "warp":
            fixed, top = warp_enclosure(case, center, lower, upper)
        case "jax" | "jax_jit":
            enclosure = jax_builder(case.primitive, case.degree, case.dtype, backend)(
                jnp.asarray(center), region
            )
            assert type(enclosure.interval_coeffs) is REPRESENTATIONS[representation]
            fixed, top = np.asarray(enclosure.real_coeffs).reshape(-1), enclosure.interval_coeffs
    assert fixed.shape == (case.degree,) and fixed.dtype == np.dtype(case.dtype)
    return case, center, region, fixed, top


def test_scalar_contains_mathematical_function(scalar_enclosure):
    case, center, region, fixed, top = scalar_enclosure
    check = ContainmentCheck(dtype=case.dtype, ulp_tolerance=4)
    with mp.workdps(160):
        lo, hi = exact_endpoints(region)
        a, b = exact_endpoints(top)
        center = mp.mpf(float(center))
        samples = [lo + mp.mpf(f) * (hi - lo) for f in settings()["sampling"]["fractions"]] + [
            center
        ]
        if case.primitive in SMOOTH_REFERENCES:
            samples += critical_points(case.primitive, case.degree, center, lo, hi)
        coefficients = [mp.mpf(float(c)) for c in fixed]
        for x in samples:
            z = x - center
            p = sum(c * z**i for i, c in enumerate(coefficients))
            remainder = (a * z**case.degree, b * z**case.degree)
            check.observe(
                p + min(remainder),
                p + max(remainder),
                REFERENCES[case.primitive][0](x),
                msg=f"x={x}, center={center}",
            )
    check.finish()


def test_scalar_top_coefficient_width(scalar_enclosure):
    """Containment alone accepts [-1, 1]; bound the top coefficient from outside too.

    Reference: top_coefficient_reference, sharp where Streeter & Dillon give a
    closed form (Theorem 1 on monotone pieces, Theorem 2 for even Hessians) and
    the exact derivative range elsewhere (Corollary 1). Excess width W enters the
    bound as W*|z|**d, largest at the far endpoint; see [sharpness] for the limit.
    """
    case, center, region, _, top = scalar_enclosure
    config = settings()["sharpness"]
    if case.degree not in config["degrees"].get(case.primitive, []):
        pytest.skip(f"No width contract configured for {case.primitive} degree {case.degree}")
    function = REFERENCES[case.primitive][0]
    with mp.workdps(160):
        lo, hi = exact_endpoints(region)
        a, b = exact_endpoints(top)
        c = mp.mpf(float(center))
        inner_lo, inner_hi, rule = top_coefficient_reference(case.primitive, case.degree, c, lo, hi)
        reach = max(abs(lo - c), abs(hi - c)) ** case.degree
        excess = max(inner_lo - a, b - inner_hi, 0)
        magnitude = max(abs(function(x)) for x in (lo, hi, c))
        ulp = mp.mpf(float(np.spacing(np.asarray(float(magnitude), dtype=case.dtype))))
        effect, own = excess * reach, (inner_hi - inner_lo) * reach
        allowed = config["output_ulps"] * ulp + config["width_fraction"] * own
        assert effect <= allowed, (
            f"top [{a}, {b}] exceeds {rule} [{inner_lo}, {inner_hi}]: excess*|z|^d = "
            f"{float(effect / ulp):.3g} output ulp, {float(effect / own) if own else float('inf'):.3g}"
            f" of the reference width; region=[{lo}, {hi}], center={c}"
        )


@cache
def native_coefficients(primitive: str, degree: int):
    def evaluate(center):
        derivative, values = REFERENCES[primitive][1], []
        for order in range(degree):
            values.append(derivative(center) / factorial(order))
            previous = derivative
            derivative = lambda x, previous=previous: jax.jvp(previous, (x,), (jnp.ones_like(x),))[
                1
            ]
        return jnp.stack(values)

    return jax.jit(evaluate)


def test_scalar_native_forward_jvp_coefficients(scalar_enclosure):
    case, center, _, fixed, _ = scalar_enclosure
    reference = np.asarray(native_coefficients(case.primitive, case.degree)(jnp.asarray(center)))
    check = ContainmentCheck(dtype=case.dtype, ulp_tolerance=4)
    check.observe(fixed, fixed, reference, msg="fixed coefficients vs native JAX forward/JVP")
    check.finish()


@pytest.mark.parametrize(
    "case", settings()["native"], ids=lambda c: f"{c['primitive']}-{c['dtype']}-{c['expectation']}"
)
def test_native_range_behavior(case):
    points = np.asarray(case["points"], dtype=case["dtype"])
    mathematical, native = REFERENCES[case["primitive"]]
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
    ("softplus", 1): ("jnp_bounds._softplus_enclosures", "softplus_linear_ratio_bounds"),
    ("softplus", 2): ("jnp_bounds._softplus_enclosures", "softplus_ratio_bounds"),
    ("softplus", 3): ("jnp_bounds._softplus_enclosures", "softplus_cubic_ratio_bounds"),
    ("tanh", 2): ("jnp_bounds._tanh_enclosures", "tanh_ratio_bounds"),
    ("sigmoid", 2): ("jnp_bounds._tanh_enclosures", "sigmoid_ratio_bounds"),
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
    ("tanh", 2): ("jnp_bounds.warp_kernels.primitives.tanh", "tanh_ratio_function"),
    ("sigmoid", 2): ("jnp_bounds.warp_kernels.primitives.sigmoid", "sigmoid_ratio_function"),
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
        for backend in settings()["ratio"]["backends"]
        for primitive, degrees in settings()["ratio"]["degrees"].items()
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
    with mp.workdps(180):
        for (c, x), lo, hi in zip(inputs, lower, upper, strict=True):
            value = remainder_ratio(primitive, float(c), float(x), degree)
            assert float(lo) <= value <= float(hi), (
                f"{backend} {primitive} {dtype} degree={degree}, center={c}, x={x}, "
                f"ratio={value}, bounds=({lo},{hi})"
            )
