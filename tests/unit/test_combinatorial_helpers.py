"""Unit tests for combinatorial/cache helper modules.

These helpers define coefficient layout, power expansion, bilinear exponent
coalescing, and degree-reduction metadata used by the polynomial arithmetic and
Warp kernels. They are mostly exercised indirectly by higher-level tests; this
file pins their small, reviewable contracts directly.
"""

from __future__ import annotations

from math import comb
from typing import Any, cast

import numpy as np
import pytest

from jnp_bounds.utils.addition import (
    indices_of_low_degree_coefficients_in_higher_degree,
)
from jnp_bounds.utils.bilinear import exponents_bilinear_form_numpy
from jnp_bounds.utils.degree_reduction import (
    compute_dim_degree_to_reduction_degree,
    reduce_multi_index,
)
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents
from jnp_bounds.utils.integer_power import (
    combinations,
    compute_sorted_k_vecs_numba,
    find_mapping_sort,
    generate_k_tuples_numba,
    get_n_real_coeffs,
    integer_power_helper_cache,
    iter_partitions_numba,
    precompute_integer_power_helpers,
)
from jnp_bounds.utils.numeric import get_indices_void_view, split_inverse_indices


@pytest.mark.parametrize("n,k", [(0, 0), (5, 0), (5, 2), (8, 3), (8, 9)])
def test_combinations_matches_math_comb(n: int, k: int) -> None:
    expected = comb(n, k) if 0 <= k <= n else 0
    assert combinations(n, k) == expected


@pytest.mark.parametrize("num_terms,total_sum", [(1, 3), (2, 3), (3, 2)])
def test_generate_k_tuples_numba_enumerates_compositions(num_terms: int, total_sum: int) -> None:
    rows = np.asarray(generate_k_tuples_numba(num_terms, total_sum))
    assert rows.shape == (comb(total_sum + num_terms - 1, num_terms - 1), num_terms)
    assert np.all(rows >= 0)
    assert np.all(rows.sum(axis=1) == total_sum)
    # The recursive generator emits lexicographic order in the first column.
    assert len({tuple(row) for row in rows}) == rows.shape[0]


def test_compute_sorted_k_vecs_numba_reverses_generator_order():
    generated = np.asarray(generate_k_tuples_numba(2, 3))
    sorted_rows = np.asarray(compute_sorted_k_vecs_numba(2, 3))
    np.testing.assert_array_equal(sorted_rows, generated[::-1])


@pytest.mark.xfail(
    reason="iter_partitions_numba currently fails Numba nopython typing on Python 3.14"
)
def test_iter_partitions_numba_rows_satisfy_partition_equation():
    rows = np.asarray(iter_partitions_numba(3, 3, 2))
    assert rows.shape[1] == 2
    assert np.all(rows >= 0)
    # Contract from _fill_partitions: sum((k-i) * row[i]) == n, sum(row) <= m.
    weights = np.arange(rows.shape[1], 0, -1)
    assert np.all(rows @ weights == 3)
    assert np.all(rows.sum(axis=1) <= 3)


def test_find_mapping_sort_maps_rows_from_b_into_a():
    a = np.asarray([[2, 0], [0, 0], [1, 1], [0, 2]], dtype=np.int64)
    b = np.asarray([[0, 2], [2, 0], [1, 1]], dtype=np.int64)
    idx = find_mapping_sort(a, b)
    np.testing.assert_array_equal(a[idx], b)


def test_get_indices_void_view_maps_rows_from_b_into_a():
    a = np.asarray([[0, 0], [0, 1], [1, 0], [0, 2]], dtype=np.int64)
    b = np.asarray([[1, 0], [0, 2], [0, 0]], dtype=np.int64)
    idx = get_indices_void_view(a, b)
    np.testing.assert_array_equal(a[idx], b)


def test_split_inverse_indices_splits_and_rebases_interval_indices():
    real, interval = split_inverse_indices(3, (0, 2, 3, 5, 1, 4))
    assert real == (0, 2, 1)
    assert interval == (0, 2, 1)


def test_precompute_integer_power_helpers_maps_expanded_terms_to_basis():
    key = (2, 1, 2)  # dim=2, square of a degree-1 polynomial.
    k_vecs, unique_exponents, inverse_indices, multinomial = precompute_integer_power_helpers(key)
    basis = dim_degree_to_exponents((2, 1))[0]
    expanded = k_vecs @ basis
    np.testing.assert_array_equal(unique_exponents[inverse_indices], expanded)
    assert np.all(k_vecs.sum(axis=1) == 2)
    # Multinomial coefficients for squaring sum to (number of coeffs)^2.
    assert np.isclose(multinomial.sum(), basis.shape[0] ** 2)


def test_get_n_real_coeffs_all_real_input_keeps_all_power_coeffs_real():
    key = (1, 2, 2)
    _, unique_exponents, _, _ = integer_power_helper_cache.np[key]
    assert get_n_real_coeffs(poly_num_real_coeffs=3, key=key) == len(unique_exponents)


def test_indices_of_low_degree_coefficients_are_prefix_stable():
    (idx,) = indices_of_low_degree_coefficients_in_higher_degree((2, 1, 3))
    low = dim_degree_to_exponents((2, 1))[0]
    high = dim_degree_to_exponents((2, 3))[0]
    np.testing.assert_array_equal(high[idx], low)
    np.testing.assert_array_equal(idx, np.arange(low.shape[0]))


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


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("power", [0, 1, 2, 3])
@pytest.mark.parametrize("centered", [False, True])
def test_sparse_power_plan_preserves_order_and_layout(dim, power, centered):
    from jnp_bounds.utils.integer_power import integer_power_plan_cache

    key = (dim, 2, power)
    vectors, exponents, destinations, multipliers = integer_power_helper_cache.np[key]
    for num_real in (0, dim + 1, (dim + 1) * (dim + 2) // 2):
        plan_key = (*key, num_real, centered)
        plan = integer_power_plan_cache[plan_key]
        assert integer_power_plan_cache[plan_key] is plan
        n_real, groups = plan
        assert n_real == get_n_real_coeffs(num_real, key)
        assert len(groups) == len(exponents)
        for destination, group in enumerate(groups):
            expected = [
                (float(m), tuple((j, int(e)) for j, e in enumerate(v) if e))
                for v, d, m in zip(vectors, destinations, multipliers, strict=True)
                if d == destination and not (centered and v[0])
            ]
            assert group == tuple(expected)
