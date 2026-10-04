"""Optimized Warp Softplus primitive tests."""

import numpy as np
import pytest
import warp as wp

from tests._containment import ContainmentCheck

pytestmark = pytest.mark.warp


def _build_launcher(wp_dtype, degree, enc_fn):
    from jnp_bounds.warp_kernels import build_enclosure_kernel, get_enclosure

    assert enc_fn is get_enclosure("softplus", wp_dtype, degree)
    kernel = build_enclosure_kernel("softplus", wp_dtype, degree)

    def launch(n, center, lower, upper):
        inputs = [wp.from_numpy(value, dtype=wp_dtype) for value in (center, lower, upper)]
        outputs = [wp.empty((degree, n), dtype=wp_dtype)] + [
            wp.empty((1, n), dtype=wp_dtype) for _ in range(2)
        ]
        wp.launch(kernel, dim=n, inputs=inputs, outputs=outputs)
        wp.synchronize()
        coeffs = np.concatenate([value.numpy().T for value in outputs], axis=1)
        return np.pad(coeffs, ((0, 0), (0, 3 - degree)))

    return launch


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stable_softplus_primitive(dtype):
    """Audit the port against the existing mathematical quotient oracle."""
    from mpmath import mp

    from jnp_bounds.warp_kernels.primitives.softplus import softplus_functions
    from tests.integration.test_softplus_enclosure_stability import _mp_q_at

    centers = np.repeat(np.array([-120, -100, -40, -2, -0.37, 0, 0.37, 2, 40, 100, 120], dtype), 6)
    radii = np.tile(np.array([0, 0.005, 0.02, 0.5, 2, 100], dtype), 11)
    lo, hi = centers - radii, centers + radii
    wd = wp.float32 if dtype == np.float32 else wp.float64
    enclose, _ = softplus_functions(wd)
    coeffs = _build_launcher(wd, 2, enclose)(len(centers), centers, lo, hi)
    assert np.all(np.isfinite(coeffs)) and np.all(coeffs[:, 2] <= coeffs[:, 3])
    check = ContainmentCheck(dtype=dtype, ulp_tolerance=4)
    with mp.workdps(140):
        truths, lowers, uppers = [], [], []
        for c, l, h, row in zip(centers, lo, hi, coeffs):
            for x in [l, c, h, np.clip(-c, l, h)]:
                truths.append(_mp_q_at(float(c), float(x)))
                lowers.append(float(row[2]))
                uppers.append(float(row[3]))
        check.observe(lowers, uppers, truths, msg="Warp Softplus mathematical remainder")
    # Closed-form oracle avoids cancellation for subnormal centers.
    threshold = dtype(2.0 ** (-12 if dtype == np.float32 else -26))
    info = np.finfo(dtype)
    positive = np.concatenate(
        [
            np.array(
                [
                    info.smallest_subnormal,
                    info.tiny,
                    threshold,
                    np.nextafter(threshold, dtype(0)),
                    np.nextafter(threshold, dtype(1)),
                ],
                dtype=dtype,
            ),
            np.geomspace(float(threshold), 120, 513).astype(dtype),
        ]
    )
    peak_centers = np.concatenate([-positive, np.array([0], dtype=dtype), positive])
    extent = np.maximum(dtype(1), dtype(2) * np.abs(peak_centers))
    peaks = _build_launcher(wd, 2, enclose)(len(peak_centers), peak_centers, -extent, extent)[:, 3]
    with mp.workdps(140):
        for c, upper in zip(peak_centers, peaks):
            a = mp.mpf(float(c))
            truth = mp.tanh(a / 2) / (4 * a) if a else mp.mpf(1) / 8
            assert mp.mpf(float(upper)) >= truth, (c, upper, truth)
    assert np.all(peaks <= dtype(0.125))
    # Finish last: a small quotient miss must not skip the peak audit.
    check.finish()
