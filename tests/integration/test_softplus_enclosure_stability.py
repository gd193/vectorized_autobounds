"""Numerical-accuracy tests for stable Softplus degree-1/2/3 enclosures."""

from __future__ import annotations

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mpmath import mp

from jnp_bounds import primitive_enclosures as pe
from jnp_bounds._softplus_enclosures import (
    softplus_cubic_ratio_bounds,
    softplus_linear_ratio_bounds,
)
from jnp_bounds.types import Interval
from tests._containment import ContainmentCheck

jax.config.update("jax_enable_x64", True)
mp.dps = 80
_DTYPES = [jnp.float32, jnp.float64]


def _mp_ratio_at(center: float, endpoint: float, degree: int):
    """Mathematical quotient at exact stored inputs, not native AD coefficients."""
    with mp.workdps(180):
        c, x = mp.mpf(center), mp.mpf(endpoint)
        flip = c > 0
        if flip:
            c, x = -c, -x
        t = x - c
        s = mp.exp(c) / (1 + mp.exp(c))
        if t == 0:
            value = s if degree == 1 else s * (1 - s) * (1 - 2 * s) / 6
        else:
            delta = max(x, 0) + mp.log1p(mp.exp(-abs(x))) - mp.log1p(mp.exp(c))
            value = delta / t if degree == 1 else (delta - s * t - s * (1 - s) * t * t / 2) / t**3
        return (1 - value if degree == 1 else -value) if flip else value


def _warp_odd_data(dtype, degree, centers, lower, upper=None):
    """Embed production per-thread functions in a raw kernel (no FFI)."""
    import warp as wp

    from jnp_bounds.warp_kernels.primitives.softplus import (
        softplus_functions,
        softplus_ratio_functions,
    )

    scalar = wp.dtype_from_jax(dtype)
    enclose, _ = softplus_functions(scalar, degree)
    _, cubic, linear, _, _ = softplus_ratio_functions(scalar)
    ratio = linear if degree == 1 else cubic

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        c: wp.array(dtype=scalar),
        lo: wp.array(dtype=scalar),
        hi: wp.array(dtype=scalar),
        fixed: wp.array2d(dtype=scalar),
        top: wp.array2d(dtype=scalar),
    ):
        i = wp.tid()
        fixed[i, 0] = scalar(0)  # Capture the annotation dtype under PEP 649.
        if wp.static(upper is None):
            bounds = ratio(c[i], lo[i])
            top[i, 0] = bounds[0]
            top[i, 1] = bounds[1]
        else:
            outer = enclose(c[i], lo[i], hi[i])
            fixed[i, 0] = outer.p0
            if wp.static(degree == 1):
                top[i, 0] = outer.p1_l
                top[i, 1] = outer.p1_u
            else:
                fixed[i, 1] = outer.p1
                fixed[i, 2] = outer.p2
                top[i, 0] = outer.p3_l
                top[i, 1] = outer.p3_u

    wp.init()
    inputs = [
        wp.array(x, dtype=scalar, device="cuda:0")
        for x in (centers, lower, lower if upper is None else upper)
    ]
    fixed = wp.zeros((len(centers), degree), dtype=scalar, device="cuda:0")
    top = wp.zeros((len(centers), 2), dtype=scalar, device="cuda:0")
    wp.launch(kernel, len(centers), inputs=[*inputs, fixed, top], device="cuda:0")
    return fixed.numpy(), top.numpy()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("backend", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_softplus_odd_ratio_stability(dtype, degree, backend):
    np_dtype = np.dtype(dtype)
    threshold = np_dtype.type(0.5)
    alpha = float(mp.acosh(2))
    cases = [
        (c, float(np_dtype.type(c + t)))
        for c in (
            -1000.0,
            -100.0,
            -40.0,
            -2.0,
            -alpha,
            -1e-7,
            0.0,
            1e-7,
            alpha,
            2.0,
            40.0,
            100.0,
            1000.0,
        )
        for t in (
            0.0,
            -1e-12,
            1e-12,
            -1e-6,
            1e-6,
            -0.1,
            0.1,
            -float(threshold),
            float(threshold),
            -float(np.nextafter(threshold, np_dtype.type(np.inf))),
            float(np.nextafter(threshold, np_dtype.type(np.inf))),
            -2.0,
            2.0,
            -10.0,
            10.0,
            -1000.0,
            1000.0,
        )
    ]
    centers = np.asarray([c for c, _ in cases], dtype=np_dtype)
    endpoints = np.asarray([x for _, x in cases], dtype=np_dtype)
    evaluator = softplus_linear_ratio_bounds if degree == 1 else softplus_cubic_ratio_bounds
    if backend == "jax":
        result = jax.jit(evaluator)(jnp.asarray(centers), jnp.asarray(endpoints))
    else:
        _, top = _warp_odd_data(dtype, degree, centers, endpoints)
        result = Interval(jnp.asarray(top[:, 0]), jnp.asarray(top[:, 1]))
    assert result.lower.dtype == result.upper.dtype == dtype
    assert np.all(np.asarray(result.lower) <= np.asarray(result.upper))
    for c, x, lo, hi in zip(
        centers, endpoints, np.asarray(result.lower), np.asarray(result.upper), strict=True
    ):
        expected = _mp_ratio_at(float(c), float(x), degree)
        assert mp.mpf(float(lo)) <= expected <= mp.mpf(float(hi)), (
            f"{dtype} d={degree} c={c} x={x}: [{lo}, {hi}] vs {expected}"
        )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("backend", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_softplus_odd_primitive_domains(dtype, degree, backend):
    """Monotone sharp branch, critical-point fallback and signed evaluation."""
    alpha = float(mp.acosh(2))
    domains = [
        (-3.0, -4.0, -2.0),
        (3.0, 2.0, 4.0),
        (0.0, -0.5, 0.5),
        (alpha, alpha - 0.01, alpha + 0.01),
        (-alpha, -alpha - 0.01, -alpha + 0.01),
        (0.0, -10.0, 10.0),
        (100.0, 0.0, 100.0),
        (-100.0, -100.0, 0.0),
        (0.0, 0.0, 0.0),
        (2.0, 2.0, 2.0),
    ]
    data = np.asarray(domains, dtype=np.dtype(dtype))
    f = jax.jit(jax.vmap(lambda c, lo, hi: pe.softplus_enclosure(c, Interval(lo, hi), degree)))
    if backend == "jax":
        out = f(*(jnp.asarray(data[:, i]) for i in range(3)))
        fixed, lower_values, upper_values = (
            out.real_coeffs,
            out.interval_coeffs.lower,
            out.interval_coeffs.upper,
        )
    else:
        fixed, top = _warp_odd_data(dtype, degree, *(data[:, i] for i in range(3)))
        lower_values, upper_values = top[:, :1], top[:, 1:]
    assert fixed.dtype == lower_values.dtype == dtype
    assert fixed.shape == (len(domains), degree)
    for index, (c, lo, hi) in enumerate(data):
        lower, upper = (float(np.asarray(x)[index, 0]) for x in (lower_values, upper_values))
        for x in np.linspace(float(lo), float(hi), 33):
            expected = _mp_ratio_at(float(c), float(x), degree)
            assert mp.mpf(lower) <= expected <= mp.mpf(upper)
        # On proven monotone domains, coefficient width must agree with the
        # mathematical endpoint hull up to the evaluator's outward budget.
        if index < 3 and lo != hi:
            expected = sorted(_mp_ratio_at(float(c), float(x), degree) for x in (lo, hi))
            excess = float((mp.mpf(upper) - mp.mpf(lower)) - (expected[1] - expected[0]))
            scale = max(abs(float(v)) for v in expected)
            assert excess <= 4096 * np.finfo(np.dtype(dtype)).eps * scale


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize("center", [-3.0, 0.0, 1.3169578969248167, -100.0, 100.0])
@pytest.mark.parametrize("backend", ["jax", pytest.param("warp", marks=pytest.mark.warp)])
def test_softplus_odd_stored_coefficients(dtype, degree, center, backend):
    """Exact stored-polynomial vs mathematical sp, including inherited FTZ.

    The -100/fp32 cases retain >4-ULP failures on CPU, where native JAX
    flushes the fixed constant to zero. Top-degree widening cannot fix z=0.
    """
    c = jnp.asarray(center, dtype)
    lo, hi = (
        (min(center, 0), max(center, 0)) if abs(center) == 100 else (center - 0.1, center + 0.1)
    )
    a, b = jnp.asarray(lo, dtype), jnp.asarray(hi, dtype)
    out = jax.jit(lambda c, a, b: pe.softplus_enclosure(c, Interval(a, b), degree))(c, a, b)
    if backend == "jax":
        fixed = np.asarray(out.real_coeffs)
        lower, upper = _scalar(out.interval_coeffs.lower), _scalar(out.interval_coeffs.upper)
    else:
        fixed, top = _warp_odd_data(
            dtype, degree, np.asarray([c]), np.asarray([a]), np.asarray([b])
        )
        fixed = fixed[0]
        lower, upper = map(float, top[0])
    coeffs = [mp.mpf(float(v)) for v in fixed]
    check = ContainmentCheck(dtype=np.dtype(dtype), ulp_tolerance=4)
    for x in np.r_[float(c), np.linspace(float(a), float(b), 33)]:
        t = mp.mpf(float(x)) - mp.mpf(float(c))
        poly = sum(v * t**i for i, v in enumerate(coeffs))
        ends = [mp.mpf(v) * t**degree for v in (lower, upper)]
        truth = mp.log1p(mp.exp(mp.mpf(float(x))))
        check.observe(
            poly + min(ends), poly + max(ends), truth, msg=f"{dtype} d={degree} c={c} x={x}"
        )
    check.finish()


def _scalar(value: Any) -> float:
    try:
        return float(np.asarray(value).reshape(-1)[0])
    except (IndexError, TypeError, ValueError, OverflowError) as exc:
        raise AssertionError("expected a scalar numeric value") from exc


def _mp_q_at(x0: Any, x: Any) -> Any:
    center, endpoint = mp.mpf(x0), mp.mpf(x)
    if center > 0:
        center, endpoint = -center, -endpoint
    t = endpoint - center
    e = mp.exp(center)
    s = e / (1 + e)
    if t == 0:
        return s * (1 - s) / 2

    def softplus(z: Any) -> Any:
        return max(z, 0) + mp.log1p(mp.exp(-abs(z)))

    return (softplus(endpoint) - softplus(center) - s * t) / (t**2)


def _mp_q(x0: float, t: float) -> Any:
    return _mp_q_at(x0, mp.mpf(x0) + mp.mpf(t))


def _ratio_bounds(x0: float, x: float, dtype: jnp.dtype) -> tuple[float, float]:
    x0_j = jnp.asarray(x0, dtype=dtype)
    result = pe.softplus_ratio_bounds(x0_j, jnp.asarray(x, dtype=dtype))
    return _scalar(result.lower), _scalar(result.upper)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_stable_softplus_ratio_matches_high_precision_reference(dtype: Any):
    eps = np.finfo(np.float32 if dtype == jnp.float32 else np.float64).eps
    deltas = [
        0.0,
        *[sign * m * eps ** (1 / 3) for m in (1e-3, 1e-2, 1e-1, 1.0) for sign in (-1, 1)],
    ]
    for x0 in (-40.0, -20.0, -1.0, 0.0, 1.0, 20.0, 40.0):
        for delta in deltas:
            x = _scalar(jnp.asarray(x0 + delta, dtype=dtype))
            t = x - _scalar(jnp.asarray(x0, dtype=dtype))
            expected = _scalar(_mp_q(x0, t))
            lower, upper = _ratio_bounds(x0, x, dtype)
            np_dtype = np.float32 if dtype == jnp.float32 else np.float64
            ulp = _scalar(np.spacing(np.asarray(expected, dtype=np_dtype)))
            ulp = max(abs(ulp), _scalar(np.finfo(np_dtype).tiny))
            assert lower <= expected <= upper, (
                f"{dtype} x0={x0} t={t}: [{lower}, {upper}] does not contain {expected}"
            )
            assert expected - lower <= 64 * ulp
            assert upper - expected <= 64 * ulp


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_theorem2_endpoints_are_outward_and_sharp(dtype: Any):
    eps = np.finfo(np.float32 if dtype == jnp.float32 else np.float64).eps
    radii = [eps ** (1 / 3) * m for m in (0.01, 0.1, 1.0, 10.0)] + [3.0, 10.0]
    for x0_value in (-20.0, -1.0, 0.0, 1.0, 20.0):
        x0 = jnp.asarray([x0_value], dtype=dtype)
        for radius in radii:
            a = jnp.asarray([x0_value - radius], dtype=dtype)
            b = jnp.asarray([x0_value + radius], dtype=dtype)
            enc = pe.get_elementwise_taylor_enclosure(
                pe.elementwise_functions.SOFTPLUS,
                x0,
                Interval(a, b),
                2,
            )
            lo = _scalar(enc.interval_coeffs.lower)
            hi = _scalar(enc.interval_coeffs.upper)
            x0_fp = _scalar(x0)
            a_fp = _scalar(a)
            b_fp = _scalar(b)
            critical = min(b_fp, max(-x0_fp, a_fp))
            exact_lo = min(_scalar(_mp_q(x0_fp, a_fp - x0_fp)), _scalar(_mp_q(x0_fp, b_fp - x0_fp)))
            exact_hi = _scalar(_mp_q(x0_fp, critical - x0_fp))
            np_dtype = np.float32 if dtype == jnp.float32 else np.float64
            scale = max(abs(exact_lo), abs(exact_hi), np.finfo(np_dtype).tiny)
            budget = 4096 * max(
                abs(_scalar(np.spacing(np.asarray(scale, dtype=np_dtype)))),
                _scalar(np.finfo(np_dtype).tiny),
            )
            assert lo <= exact_lo
            assert hi >= exact_hi
            assert exact_lo - lo <= budget
            assert hi - exact_hi <= budget


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_degenerate_region_reaches_ratio_limit(dtype: Any):
    for x0_value in (-20.0, -1.0, 0.0, 1.0, 20.0):
        x0 = jnp.asarray([x0_value], dtype=dtype)
        enc = pe.get_elementwise_taylor_enclosure(
            pe.elementwise_functions.SOFTPLUS,
            x0,
            Interval(x0, x0),
            2,
        )
        lo = _scalar(enc.interval_coeffs.lower)
        hi = _scalar(enc.interval_coeffs.upper)
        expected = _scalar(_mp_q(x0_value, 0.0))
        assert lo <= expected <= hi
        assert lo <= hi


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("ulp_tolerance", [4.0])
def test_softplus_enclosure_contains_high_precision_function_values(
    dtype: Any, ulp_tolerance: float
):
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    x0_value = 0.37
    radius = 0.8
    x0 = jnp.asarray([x0_value], dtype=dtype)
    a = jnp.asarray([x0_value - radius], dtype=dtype)
    b = jnp.asarray([x0_value + radius], dtype=dtype)
    enc = pe.get_elementwise_taylor_enclosure(
        pe.elementwise_functions.SOFTPLUS, x0, Interval(a, b), 2
    )
    c0 = mp.mpf(_scalar(enc.real_coeffs[0]))
    c1 = mp.mpf(_scalar(enc.real_coeffs[1]))
    p2_lo = mp.mpf(_scalar(enc.interval_coeffs.lower))
    p2_hi = mp.mpf(_scalar(enc.interval_coeffs.upper))
    x0_fp = _scalar(x0)
    check = ContainmentCheck(dtype=np_dtype, ulp_tolerance=ulp_tolerance)
    # Isolate coefficient construction: evaluate stored coefficients and the
    # mathematical function at high precision, including the exact center.
    for x_value in np.r_[x0_fp, np.linspace(_scalar(a), _scalar(b), 257)]:
        t = mp.mpf(x_value) - mp.mpf(x0_fp)
        truth = mp.log1p(mp.exp(mp.mpf(x_value)))
        p = c0 + c1 * t
        lower = p + min(p2_lo * t * t, p2_hi * t * t)
        upper = p + max(p2_lo * t * t, p2_hi * t * t)
        check.observe(lower, upper, truth, msg=f"{dtype} x={x_value} center={x0_fp}")
    check.finish()


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_p2_intervals_are_nested(dtype: Any):
    x0_value = 0.37
    x0 = jnp.asarray([x0_value], dtype=dtype)
    intervals = []
    for radius in (0.01, 0.1, 0.5, 1.0):
        r = jnp.asarray([radius], dtype=dtype)
        enc = pe.get_elementwise_taylor_enclosure(
            pe.elementwise_functions.SOFTPLUS,
            x0,
            Interval(x0 - r, x0 + r),
            2,
        )
        intervals.append((_scalar(enc.interval_coeffs.lower), _scalar(enc.interval_coeffs.upper)))
    for inner, outer in itertools.pairwise(intervals):
        assert outer[0] <= inner[0]
        assert outer[1] >= inner[1]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_ratio_extreme_centers_and_underflow(dtype: Any) -> None:
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    info = np.finfo(np_dtype)
    cases = [
        (center, endpoint)
        for center in (-1000.0, -800.0, -120.0, -100.0, -1e10)
        for endpoint in (-2.0, -0.25, 0.0, 0.25, 2.0)
    ]
    # Includes normal/subnormal boundaries and complete sigmoid underflow.
    cases += [
        (center, center + delta)
        for center in (-86.0, -88.0, -104.0, -708.0, -710.0, -746.0)
        for delta in (-2.0, -0.5, 0.0, 0.5, 2.0, 20.0)
    ]
    large = 1e20 if dtype == jnp.float32 else 1e200
    cases += [(-large, large), (-large, 0.25)]
    cases += [(-center, -endpoint) for center, endpoint in cases]
    centers = np.asarray([c for c, _ in cases], dtype=np_dtype)
    endpoints = np.asarray([x for _, x in cases], dtype=np_dtype)
    for evaluate in (pe.softplus_ratio_bounds, jax.jit(pe.softplus_ratio_bounds)):
        bounds = evaluate(jnp.asarray(centers), jnp.asarray(endpoints))
        assert bounds.lower.dtype == dtype
        assert bounds.upper.dtype == dtype
        lower, upper = np.asarray(bounds.lower), np.asarray(bounds.upper)
        assert np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))
        for c, x, lo, hi in zip(centers, endpoints, lower, upper, strict=True):
            expected = _mp_q_at(float(c), float(x))
            assert float(lo) <= expected <= float(hi), (
                f"{dtype} center={c} endpoint={x}: [{lo}, {hi}] misses {expected}"
            )
            budget = 2048 * float(info.eps) * expected + 16 * float(info.tiny)
            assert expected - float(lo) <= budget
            assert float(hi) - expected <= budget


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_ratio_series_boundary(dtype: Any) -> None:
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64
    one = np_dtype(1.0)
    steps = (np.nextafter(one, np_dtype(0)), one, np.nextafter(one, np_dtype(2)))
    centers = np.asarray([-20.0, -1.0, 0.0, 1.0, 20.0], dtype=np_dtype)
    endpoints = centers[:, None] + np.asarray([*steps, *(-s for s in steps)])
    bounds = jax.jit(pe.softplus_ratio_bounds)(
        jnp.asarray(centers[:, None]), jnp.asarray(endpoints)
    )
    for i, center in enumerate(centers):
        for j, endpoint in enumerate(endpoints[i]):
            expected = _mp_q_at(float(center), float(endpoint))
            assert float(bounds.lower[i, j]) <= expected <= float(bounds.upper[i, j])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_softplus_extreme_center_enclosure_crosses_origin(dtype: Any) -> None:
    def enclosure(x0: jax.Array, a: jax.Array, b: jax.Array):
        return pe.get_elementwise_taylor_enclosure(
            pe.elementwise_functions.SOFTPLUS, x0, Interval(a, b), 2
        )

    evaluate = jax.jit(enclosure)
    for center in (-1000.0, -120.0, -100.0):
        x0 = jnp.asarray([center], dtype=dtype)
        enc = evaluate(x0, x0, jnp.asarray([0.0], dtype=dtype))
        lo, hi = _scalar(enc.interval_coeffs.lower), _scalar(enc.interval_coeffs.upper)
        assert lo <= _mp_q_at(center, center)
        assert hi >= _mp_q_at(center, 0.0)
        # Evaluate the stored polynomial at zero in high precision. Rounding
        # of its real coefficients is separate from the remainder-ratio bound.
        c0, c1 = map(mp.mpf, (_scalar(enc.real_coeffs[0]), _scalar(enc.real_coeffs[1])))
        t = mp.mpf(-center)
        base = c0 + c1 * t
        assert base + lo * t**2 <= mp.log(2) <= base + hi * t**2
