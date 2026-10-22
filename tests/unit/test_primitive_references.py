"""Each PrimitiveReference is internally consistent, so specs cannot weaken the suite."""

from itertools import pairwise

import pytest
from mpmath import mp

from tests._primitive_cases import settings
from tests._primitive_references import PRIMITIVES, remainder_ratio, turning_points

SPECS = list(PRIMITIVES.values())
POINTS = [-3.5, -1.3, -0.2, 0.0, 0.37, 2.0, 5.0]


def inside(spec, points):
    """Points in the reference's open sampling domain."""
    lower, upper = spec.domain
    return sorted({p for x in points for p in (x, x + spec.origin) if lower < p < upper})


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_coefficients_and_difference_match_definitions(spec):
    with mp.workdps(50):
        for c in map(mp.mpf, inside(spec, POINTS)):
            for k, value in enumerate(spec.coefficients(c)):
                assert mp.almosteq(value, mp.diff(spec.math, c, k) / mp.factorial(k), 1e-40)
            for x in map(mp.mpf, inside(spec, POINTS)):
                literal = spec.math(x) - spec.math(c)
                assert mp.almosteq(spec.difference(c, x), literal, 1e-40, 1e-45)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_extrema_are_sign_changing_zeros_of_next_derivative(spec):
    with mp.workdps(50):
        # Dense grid around the origin, offset so no listed point is a grid node.
        grid = inside(spec, [(i + mp.mpf(1) / 2) / 8 for i in range(-80, 80)])
        for degree in spec.extrema:
            points = turning_points(spec, degree, grid[0], grid[-1])
            derivative = lambda x, d=degree: mp.diff(spec.math, x, d + 1)
            for p in points:
                assert abs(derivative(p)) < mp.mpf(10) ** -35, (spec.name, degree, p)
                assert derivative(p - 0.01) * derivative(p + 0.01) < 0, (spec.name, degree, p)
            # No unlisted turning point on the grid.
            signs = [mp.sign(derivative(x)) for x in grid]
            changes = sum(a * b < 0 for a, b in pairwise(signs))
            assert changes == len(points), (spec.name, degree, changes)


@pytest.mark.parametrize("spec", [s for s in SPECS if s.reflect], ids=lambda s: s.name)
def test_reflection_agrees_with_direct_ratio(spec):
    with mp.workdps(60):
        # Remainder ratios have degree >= 1; extrema[0] locates turns of f itself.
        for degree in (d for d in spec.extrema if d > 0):
            for c, x in [(0.5, -1.0), (2.0, 0.3), (1.0, 4.0)]:
                c, x = mp.mpf(c), mp.mpf(x)
                z = x - c
                a = spec.coefficients(c)
                direct = (spec.math(x) - sum(a[i] * z**i for i in range(degree))) / z**degree
                assert mp.almosteq(remainder_ratio(spec, c, x, degree), direct, 1e-40)


@pytest.mark.parametrize(
    "spec",
    [PRIMITIVES[name] for name in settings()["relative_ratio"]["negative"]],
    ids=lambda s: s.name,
)
def test_negative_branch_matches_definitions(spec):
    """References sampled on x < 0 (real cube root, integer powers) stay real there."""
    with mp.workdps(50):
        points = [-p for p in inside(spec, POINTS)]
        for c in map(mp.mpf, points):
            for k, value in enumerate(spec.coefficients(c)):
                assert mp.almosteq(value, mp.diff(spec.math, c, k) / mp.factorial(k), 1e-40)
            for x in map(mp.mpf, points):
                assert mp.almosteq(spec.difference(c, x), spec.math(x) - spec.math(c), 1e-40)
