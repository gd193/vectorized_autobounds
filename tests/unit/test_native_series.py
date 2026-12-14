"""Verify native constants against rational series and high-precision functions."""

import re
import shutil
import subprocess
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

import numpy as np
import pytest
from mpmath import mp

from tests._primitive_references import GELU, SOFTPLUS, SWISH, TANH

_HEADERS = Path(__file__).parents[2] / "src/jnp_bounds/native/include/jnp"


def _bernoulli(m: int) -> list[Fraction]:
    numbers = [Fraction(1)]
    for n in range(1, m + 1):
        numbers.append(-sum((comb(n + 1, k) * numbers[k] for k in range(n)), Fraction(0)) / (n + 1))
    return numbers


def _tables(header, function, dtype):
    source = (_HEADERS / f"{header}.hpp").read_text()
    body = source.split(f" {function}(", 1)[1].split("\n}", 1)[0]
    tables = re.findall(r"constexpr T table\[\] = \{([^}]+)\}", body)
    assert tables and len(tables) % 2 == 0
    single = dtype == np.float32
    for table in tables[0 if single else 1 :: 2]:
        literals = [x.strip() for x in table.split(",") if x.strip()]
        assert all(x.endswith("f") == single for x in literals)
        yield [float.fromhex(x.removesuffix("f")) for x in literals]


def _check(header, function, dtype, *expected):
    for actual, terms in zip(_tables(header, function, dtype), expected, strict=True):
        rounded = [float(dtype(float(x))) for x in terms]
        assert actual == rounded, (header, function)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exponential_and_logarithmic_series(dtype):
    single = dtype == np.float32
    _check(
        "primitives/exp",
        "exp_series",
        dtype,
        [Fraction(1, factorial(i)) for i in range(1, 16 if single else 23)],
    )
    _check(
        "primitives/softplus",
        "softplus_cubic_exp",
        dtype,
        [Fraction(1, factorial(i)) for i in range(4, 13 if single else 19)],
    )
    _check(
        "primitives/log",
        "log_atanh_horner",
        dtype,
        *([Fraction(1, 2 * i + offset) for i in range(14 if single else 28)] for offset in (1, 3)),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trigonometric_series(dtype):
    compiler = shutil.which("clang++")
    if not compiler:
        pytest.skip("Static coefficient checks require Clang")
    scalar = "float" if dtype == np.float32 else "double"
    terms = 7 if dtype == np.float32 else 11
    cases = [(first, 0, terms) for first in (2, 3, 4)]
    if dtype == np.float32:
        cases += [(2, 0, 6), (3, 0, 5), (3, 1, 5), (4, 1, 5), (4, 2, 5), (5, 2, 4)]
    source = [
        '#include "jnp/primitives/sin_cos.hpp"',
        "using jnp::prim::detail::trig_coefficients;",
    ]
    for first, derivative, count in cases:
        for i in range(count):
            order = first + 2 * i
            factor = factorial(order - 2) // factorial(order - 2 - derivative)
            expected = Fraction((-1) ** (order // 2) * factor, factorial(order))
            literal = float(dtype(float(expected))).hex() + ("f" if scalar == "float" else "")
            source.append(
                f"static_assert(trig_coefficients<{scalar}, {first}, {derivative}, {count}>()"
                f"[{i}] == {literal});"
            )
    subprocess.run(
        [
            compiler,
            "-std=c++23",
            "-nostdinc++",
            "-fsyntax-only",
            "-I",
            str(_HEADERS.parent),
            "-x",
            "c++",
            "-",
        ],
        input="\n".join(source),
        text=True,
        check=True,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hyperbolic_series(dtype):
    single = dtype == np.float32
    count = 10 if single else 19
    numbers = _bernoulli(2 * count)
    coth = [numbers[2 * k] / factorial(2 * k) for k in range(1, count + 1)]
    _check("math/coth", "exp_coth_series", dtype, coth)
    _check(
        "primitives/tanh",
        "tanh_coth_derivative",
        dtype,
        [(2 * i + 1) * c for i, c in enumerate(coth)],
    )
    _check(
        "primitives/tanh",
        "tanh_series",
        dtype,
        [
            4**k * (4**k - 1) * numbers[2 * k] / factorial(2 * k)
            for k in range(2, 11 if single else 19)
        ],
    )


def _turn_rows(header, function, dtype):
    source = (_HEADERS / f"primitives/{header}.hpp").read_text()
    body = source.split(f" {function}()", 1)[1].split("} else {", 1)
    branch = body[int(dtype == np.float64)].split(";", 1)[0]
    for row in re.findall(r"\{([^{}]+)\}", branch):
        yield tuple(mp.mpf(float.fromhex(x.strip().removesuffix("f"))) for x in row.split(","))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_turning_points(dtype):
    """Stored brackets must enclose the mathematical turns and scaled derivatives."""
    with mp.workdps(100):
        for ref, function, order in (
            (TANH, "alpha", 2),
            (TANH, "beta", 3),
            (SOFTPLUS, "softplus_turn", 3),
        ):
            ((lo, hi),) = _turn_rows(ref.name, function, dtype)
            assert lo <= ref.extrema[order][-1] <= hi

        for ref in (GELU, SWISH):
            slope, *turns, minimum = _turn_rows(ref.name, f"{ref.name}_turns", dtype)
            assert minimum[0] <= ref.extrema[0][0] <= minimum[1]
            assert slope[1] <= ref.extrema[1][-1] <= slope[2]
            expected = [(k, x) for k in (1, 2, 3) for x in ref.extrema[k]]
            for (lo, hi, lower, upper), (k, x) in zip(turns, expected, strict=True):
                assert lo <= x <= hi, (ref.name, k, x)
                value = ref.coefficients(x)[k]
                assert lower <= value <= upper, (ref.name, k, x, value)
                if k == 1:
                    assert slope[3] <= value <= slope[4]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tail", ["q_exp", "q_log", "cubic_log"])
def test_softplus_fitted_tails(dtype, tail):
    """Sample stored polynomials in high precision, independently of kernel rounding."""
    (coefficients,) = _tables("primitives/softplus", f"softplus_{tail}", dtype)
    with mp.workdps(100):
        # Reflection gives s in [0, 1/2], so v = s*expm1(t) ranges between
        # the two extreme values at s = 1/2. Include both ends and zero.
        radius = mp.mpf("0.5") if tail == "cubic_log" else mp.mpf(1)
        for i in range(-128, 129):
            t = radius * i / 128
            if tail == "q_exp":
                x = t
                reference = (mp.expm1(x) - x - x**2 / 2) / x**3 if x else mp.mpf(1) / 6
            else:
                x = mp.expm1(t) / 2
                remainder = mp.log1p(x) - x + x**2 / 2
                if tail == "q_log":
                    reference = remainder / x**3 if x else mp.mpf(1) / 3
                else:
                    reference = (remainder - x**3 / 3) / x**4 if x else -mp.mpf(1) / 4
            actual = mp.polyval(coefficients[::-1], x)
            assert abs(actual / reference - 1) <= 2 * float(np.finfo(dtype).eps), x
