"""Optimized Warp Softplus primitive tests."""

import numpy as np
import pytest
import warp as wp

pytestmark = pytest.mark.warp


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("primitive", ["softplus", "log"])
def test_scalar_radius_standalone_compact_buffers(dtype, degree, strided, primitive):
    """Standalone storage codec agrees with independent midpoint/radius math."""
    from jnp_bounds.warp_kernels import build_enclosure_kernel

    wd = wp.float32 if dtype == np.float32 else wp.float64
    queries, features = 2, 4
    center = np.linspace(-1.5, 1.5, queries * features).astype(dtype)
    if primitive == "log":
        # One invalid feature followed by valid features in the same group.
        center = 2 + np.abs(center)
        center[0] = -1
    midpoint = center.copy()
    radius = np.asarray([0.25, 0.5], dtype)

    def launch(representation, input_radius, group_features):
        step = 2 if strided and representation == "scalar_radius" else 1
        inputs = [
            wp.from_numpy(np.repeat(v, step), dtype=wd)[::step]
            for v in (center, midpoint, input_radius)
        ]
        outputs = [
            wp.empty((degree, center.size * step), dtype=wd)[:, ::step],
            wp.empty((1, center.size * step), dtype=wd)[:, ::step],
            wp.empty((1, center.size // group_features * step), dtype=wd)[:, ::step],
        ]
        kernel = build_enclosure_kernel(
            primitive,
            wd,
            degree,
            interval_representation=representation,
            vector_features=group_features,
        )
        wp.launch(kernel, dim=center.size // group_features, inputs=inputs, outputs=outputs)
        return tuple(v.numpy() for v in outputs)

    compact = launch("scalar_radius", radius, features)
    dense = launch("midpoint_radius", np.repeat(radius, features), 1)
    np.testing.assert_array_equal(compact[0], dense[0])
    np.testing.assert_array_equal(compact[1], dense[1])
    dense_radii = dense[2].reshape(1, queries, features)
    if primitive == "log":
        np.testing.assert_array_equal(np.isnan(dense[2]), [np.arange(center.size) == 0])
    np.testing.assert_array_equal(compact[2], dense_radii.max(-1))
    assert compact[2].nbytes * features == compact[1].nbytes


def _build_launcher(wp_dtype, degree):
    from jnp_bounds.warp_kernels import build_enclosure_kernel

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
def test_softplus_peak_upper(dtype):
    """Warp-only closed-form degree-2 peak, tanh(c/2)/(4c), against mpmath.

    Containment of the whole enclosure is covered for every backend by
    tests/integration/test_primitive_enclosures.py; this audits the Warp special
    function at subnormal, tiny and threshold-adjacent centers that profile omits.
    """
    from mpmath import mp

    wd = wp.float32 if dtype == np.float32 else wp.float64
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
    peaks = _build_launcher(wd, 2)(len(peak_centers), peak_centers, -extent, extent)[:, 3]
    with mp.workdps(140):
        for c, upper in zip(peak_centers, peaks):
            a = mp.mpf(float(c))
            truth = mp.tanh(a / 2) / (4 * a) if a else mp.mpf(1) / 8
            assert mp.mpf(float(upper)) >= truth, (c, upper, truth)
    assert np.all(peaks <= dtype(0.125))
