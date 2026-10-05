"""Keep the small user-edited test configuration honest."""

from dataclasses import replace

import pytest

from tests._primitive_cases import ScalarCase, scalar_cases, settings


def test_width_and_expansion_center_are_separate():
    case = ScalarCase("exp", "float32", 2, 2.0, 1.0, 0.25)
    assert case.inputs() == (1.75, 1.5, 2.5)
    assert replace(case, width=0).inputs() == (2, 2, 2)


@pytest.mark.parametrize("width,fraction", [(-1, 0.5), (1, -0.1), (1, 1.1), (1e-20, 0.5)])
def test_bad_geometry_is_not_silently_skipped(width, fraction):
    with pytest.raises(ValueError):
        ScalarCase("exp", "float32", 2, 80.0, width, fraction).inputs()


def test_profiles_expand_to_unique_explicit_cases():
    cases = scalar_cases()
    assert cases and len({case.id for case in cases}) == len(cases)
    fractions = settings()["sampling"]["fractions"]
    assert 0 in fractions and 1 in fractions
    assert all(0 <= f <= 1 for f in fractions)
    for param in cases:
        case, backend, representation = param.values[0]
        assert case.dtype in ("float32", "float64")
        assert backend != "warp" or representation == "endpoints"
