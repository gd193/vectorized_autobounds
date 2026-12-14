"""Unit tests for combinatorial/cache helper modules.

These helpers define coefficient layout, power expansion, bilinear exponent
coalescing, and degree-reduction metadata used by the polynomial arithmetic and
native kernels. They are mostly exercised indirectly by higher-level tests; this
file pins their small, reviewable contracts directly.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from jnp_bounds.utils.bilinear import exponents_bilinear_form_numpy
from jnp_bounds.utils.degree_reduction import (
    compute_dim_degree_to_reduction_degree,
    reduce_multi_index,
)
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents
from jnp_bounds.utils.numeric import get_indices_void_view


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_get_indices_void_view_maps_rows_from_b_into_a(dtype, strided):
    a = np.asarray([[2, 0], [0, 0], [1, 1], [0, 2]], dtype=dtype)
    b = np.asarray([[0, 2], [2, 0], [1, 1]], dtype=dtype)
    if strided:
        a, b = a[:, ::-1], b[:, ::-1]
    idx = get_indices_void_view(a, b)
    np.testing.assert_array_equal(a[idx], b)


def test_exponents_bilinear_form_numpy_coalesces_products_to_degree_sum_basis():
    new_exponents, ordered_exponents, inverse = exponents_bilinear_form_numpy((1, 1, 1))
    np.testing.assert_array_equal(new_exponents, np.asarray([[0], [1], [1], [2]]))
    np.testing.assert_array_equal(ordered_exponents, np.asarray([[0], [1], [2]]))
    np.testing.assert_array_equal(inverse, np.asarray([0, 1, 1, 2]))


def test_reduce_multi_index_dim1_degree4_to_degree2_metadata():
    orig = dim_degree_to_exponents((1, 4))[0]
    low = dim_degree_to_exponents((1, 2))[0]
    low_locs, factored = reduce_multi_index(orig, low, max_deg=2)
    factored_any = cast(Any, factored)
    np.testing.assert_array_equal(low_locs, np.asarray([0, 1]))
    assert len(factored_any) == 1
    target_idx, source_indices, residual_exponents = factored_any[0]
    assert int(target_idx) == 2  # x^2 absorbs all degree >= 2 terms in 1D.
    np.testing.assert_array_equal(source_indices, np.asarray([2, 3, 4]))
    np.testing.assert_array_equal(residual_exponents, np.asarray([[0], [1], [2]]))


def test_compute_dim_degree_to_reduction_degree_matches_direct_reduction():
    direct = reduce_multi_index(
        dim_degree_to_exponents((2, 2))[0],
        dim_degree_to_exponents((2, 1))[0],
        max_deg=1,
    )
    cached = compute_dim_degree_to_reduction_degree((2, 2, 1))
    np.testing.assert_array_equal(cached[0], direct[0])
    assert len(cached[1]) == len(direct[1])
    for got, expected in zip(cached[1], direct[1], strict=True):
        assert int(got[0]) == int(expected[0])
        np.testing.assert_array_equal(got[1], expected[1])
        np.testing.assert_array_equal(got[2], expected[2])
