"""Regenerate native Taylor tables from exact rationals, independently of codegen."""

import re
import shutil
import subprocess
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

import numpy as np
import pytest

_HEADERS = Path(__file__).parents[2] / "src/jnp_bounds/native/include/jnp"


def _bernoulli(m: int) -> list[Fraction]:
    numbers = [Fraction(1)]
    for n in range(1, m + 1):
        numbers.append(-sum((comb(n + 1, k) * numbers[k] for k in range(n)), Fraction(0)) / (n + 1))
    return numbers


def _check(header, function, dtype, *expected):
    source = (_HEADERS / f"{header}.hpp").read_text()
    body = source.split(f" {function}(", 1)[1].split("\n}", 1)[0]
    tables = re.findall(r"constexpr T table\[\] = \{([^}]+)\}", body)
    assert len(tables) == 2 * len(expected)
    single = dtype == np.float32
    for table, terms in zip(tables[0 if single else 1 :: 2], expected, strict=True):
        literals = [x.strip() for x in table.split(",") if x.strip()]
        assert all(x.endswith("f") == single for x in literals)
        actual = [float.fromhex(x.removesuffix("f")) for x in literals]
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
