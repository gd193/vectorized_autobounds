"""Keep the small user-edited test configuration honest."""

from dataclasses import replace

import numpy as np
import pytest

from tests._primitive_cases import ScalarCase, scalar_groups, settings


def test_width_and_expansion_center_are_separate():
    case = ScalarCase("float32", 2.0, 1.0, 0.25)
    assert case.inputs() == (1.75, 1.5, 2.5)
    assert replace(case, width=0).inputs() == (2, 2, 2)


@pytest.mark.parametrize("width,fraction", [(-1, 0.5), (1, -0.1), (1, 1.1), (1e-20, 0.5)])
def test_bad_geometry_is_not_silently_skipped(width, fraction):
    with pytest.raises(ValueError):
        ScalarCase("float32", 80.0, width, fraction).inputs()


def test_profiles_expand_to_unique_explicit_groups():
    groups = scalar_groups()
    assert groups and len({group.id for group in groups}) == len(groups)
    fractions = settings()["sampling"]["fractions"]
    assert 0 in fractions and 1 in fractions
    assert all(0 <= f <= 1 for f in fractions)
    assert {(group.backend, group.representation) for group in groups} == {
        ("cpu", "endpoints"),
        ("cpu", "midpoint_radius"),
        ("cuda", "endpoints"),
        ("cuda", "midpoint_radius"),
    }
    for group in groups:
        assert group.dtype in ("float32", "float64")
        assert group.degree in (1, 2, 3)
        assert len(set(group.labels())) == len(group.cases)
        centers, lower, upper = group.inputs()
        assert centers.dtype == np.dtype(group.dtype) and np.all(lower <= upper)
