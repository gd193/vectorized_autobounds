"""Generate the static policy for the freestanding power primitive."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from fractions import Fraction
from functools import cache
from math import prod
from typing import Any, cast

import numpy as np

from jnp_bounds.primitive_constants import pow as source
from jnp_bounds.primitives.composition import Params
from jnp_bounds.runtime.constants import FloatValue, stored_neighbors_hex
from jnp_bounds.runtime.constants import hexfloat as cpp_literal

_NATIVE = {
    "pow": "Pow",
    "ipow": "IPow",
    "sqrt": "Sqrt",
    "rsqrt": "Rsqrt",
    "cbrt": "Cbrt",
    "reciprocal": "Reciprocal",
}
_DOMAIN = {
    "all": "All",
    "nonnegative_or_nonpositive": "NonnegativeOrNonpositive",
    "sign_consistent": "SignConsistent",
    "sqrt": "Sqrt",
    "positive": "Positive",
}


def specialize(dtype: np.dtype, degree: int, params: Params) -> tuple[Params, str]:
    """Normalize stored parameters before generating or looking up the policy."""
    values = dict(params)
    native = cast(str, values.get("native", "ipow"))
    exponent = source.validate(cast("float | int", values["exponent"]), native, dtype)
    # The setup formulas and native special cases treat both zeros identically.
    if native != "ipow" and exponent == 0:
        exponent = 0.0
    values["exponent"] = exponent
    return tuple(sorted(values.items())), _emit_config(dtype, degree, exponent, native)


class _Members:
    def __init__(self, dtype: np.dtype[Any]) -> None:
        self.dtype = dtype
        self.lines: list[str] = []

    def member(self, ctype: str, name: str, value: str | int) -> None:
        self.lines.append(f"static constexpr {ctype} {name} = {value};")

    def flag(self, name: str, value: bool) -> None:
        self.member("bool", name, "true" if value else "false")

    def scalar(self, name: str, value: FloatValue) -> None:
        self.member("Scalar", name, cpp_literal(value, self.dtype))

    def array(self, name: str, values: Sequence[FloatValue]) -> None:
        literals = ", ".join(cpp_literal(value, self.dtype) for value in values)
        self.lines.append(f"static constexpr Scalar {name}[{len(values)}] = {{{literals}}};")

    def integer_exponent(self, name: str, value: int) -> None:
        # Large integer_pow exponents remain exact in the binary template policy.
        fits = -(2**31) <= value < 2**31
        self.member("int", name, value if fits else 0)
        if not fits:
            bits = ", ".join(f"{abs(value):b}")
            negative = "true" if value < 0 else "false"
            self.lines.append(
                f"using {name}_wide = jnp::prim::detail::PowWideExponent<{negative}, {bits}>;"
            )

    def struct(self, name: str, inner: _Members) -> None:
        self.lines.append(f"struct {name} {{")
        self.lines.extend(f"    {line}" for line in inner.lines)
        self.lines.append("};")


def _emit_plan(members: _Members, degree: int, plan: source.PowPlan | None) -> None:
    out = _Members(members.dtype)
    out.flag("available", plan is not None)
    if plan is not None:
        out.member("jnp::prim::PowKind", "kind", f"jnp::prim::PowKind::{plan.kind.capitalize()}")
        out.member(
            "jnp::prim::PowDomain", "domain", f"jnp::prim::PowDomain::{_DOMAIN[plan.domain]}"
        )
        out.flag("increasing", plan.increasing)
        out.flag(
            "flips",
            plan.negative_increasing is not None and plan.increasing != plan.negative_increasing,
        )
        out.scalar("top_const", plan.top)
        lo, hi = stored_neighbors_hex(plan.top, members.dtype)
        out.member("Scalar", "deriv_lo", lo)
        out.member("Scalar", "deriv_hi", hi)
        out.integer_exponent(
            "deriv_exp", int(plan.exponent) - degree if plan.kind == "derivative" else 0
        )
        out.scalar("t_series", plan.t_series)
        out.scalar("tail", plan.tail)
        out.scalar("exp_minus_deg", plan.exponent - degree)
        for name, values in (("series", plan.series), ("weights", plan.weights)):
            values = values or (0.0,)
            out.member("int", f"n_{name}", len(values))
            out.array(name, values)
        if degree >= 2:
            weights = tuple((2 + 2 * degree + i) * abs(c) for i, c in enumerate(plan.lower))
            out.array("lower", (*plan.lower, 0.0)[:2])
            out.array("lower_weights", (*weights, 0.0)[:2])
    members.struct(f"Plan{degree}", out)


def _emit_inverse(
    out: _Members, exponent: float | int, native: str, integer: bool, degree: int
) -> None:
    params = (
        source.inverse_parameters(exponent, native, out.dtype)
        if degree == 2 and exponent > 0 and not integer
        else None
    )
    out.flag("has_inverse_params", params is not None)
    if params is None:
        return
    for name, (lo, hi) in zip("pkmn", params, strict=True):
        out.scalar(f"{name}_lo", lo)
        out.scalar(f"{name}_hi", hi)
    m_lo, m_hi = params[2]
    convex = m_hi <= 0 or m_lo >= 1
    out.flag("convex_power", exponent > 1)
    out.flag("ratio_increasing", (exponent - 1) * (exponent - 2) > 0)
    out.flag("m_convex", convex)
    out.flag("refine", (m_lo, m_hi) != (0.0, 0.0) and (convex or 0 <= m_lo <= m_hi <= 1))


def _emit_sharp(out: _Members, plan: source.PowPlan | None) -> None:
    out.flag("sharp_affine_remainder", plan is not None and plan.kind != "derivative")
    if plan is None:
        out.flag("has_sharp", False)
        return
    p = Fraction(1, 3) if plan.kind == "cbrt" else Fraction(plan.exponent)
    integer = p.denominator == 1
    closed = plan.kind == "sqrt" or (integer and -1 <= p <= 3)
    radical = plan.kind in ("rsqrt", "cbrt") or abs(p) == Fraction(5, 2)
    direct = reverse = None
    try:
        deriv_scales = tuple(float(abs(prod(p - j for j in range(k)))) for k in (2, 3, 4))
        if not closed and not integer and plan.kind not in ("cbrt", "rsqrt"):
            direct = source.stationary_series(p, out.dtype)
            reverse = None if radical else source.stationary_series(p - 1, out.dtype)
    except NotImplementedError, OverflowError:
        out.flag("has_sharp", False)
        return
    if direct is not None:
        out.scalar("sharp_radius", direct[0])
        out.array("sharp_series", direct[1])
        out.array("sharp_series_prime", direct[2])
    if reverse is not None:
        out.array("sharp_reverse", reverse[1])
        out.array("sharp_reverse_prime", reverse[2])
    out.flag("has_sharp", True)
    out.flag("sharp_closed", closed)
    out.flag("sharp_radical", radical)
    out.flag("sharp_even", integer and int(p) % 2 == 0)
    out.flag("sharp_subtract", abs(p - 1) >= Fraction(1, 4))
    out.flag("sharp_reverse_subtract", abs(p - 2) >= Fraction(1, 4))
    out.flag("sharp_is_neg_two", p == -2)
    out.flag("sharp_is_three", p == 3)
    out.member("int", "sharp_bands", 2 if integer and (p >= 4 or p == 2) else 1)
    if integer:
        for i in (1, 2):
            out.integer_exponent(f"sharp_int{i}", int(p) - i)
    out.scalar("sharp_p_minus_one", float(p - 1))
    out.scalar("sharp_p_minus_two", float(p - 2))
    out.scalar("sharp_curvature_scale", float(4 * p - 2))
    out.array("sharp_deriv_exponents", tuple(float(p - k) for k in (2, 3, 4)))
    out.array("sharp_deriv_scales", deriv_scales)
    out.scalar("sharp_second_scale", float(p * (p - 1)))


@cache
def _emit_config(dtype: np.dtype, degree: int, exponent: float | int, native: str) -> str:
    """Emit a C++ policy after including jnp/primitives/pow.hpp."""
    plan = source.plan(exponent, native, degree, dtype)
    plans = {degree: plan}
    if degree != 1:
        with suppress(NotImplementedError):
            plans[1] = source.plan(exponent, native, 1, dtype)

    out = _Members(dtype)
    cpp_type = "float" if dtype == np.dtype(np.float32) else "double"
    out.lines.append(f"using Scalar = {cpp_type};")
    out.member("jnp::prim::PowNative", "native_op", f"jnp::prim::PowNative::{_NATIVE[native]}")
    integer = native == "ipow" or exponent.is_integer()
    out.integer_exponent("int_exponent", int(exponent) if integer else 0)
    out.flag("is_integer", integer)
    for name, value in (
        ("zero", exponent == 0),
        ("one", exponent == 1),
        ("two", exponent == 2),
        ("neg_one", exponent == -1),
        ("gt_one", exponent > 1),
        ("negative", exponent < 0),
        ("even_pos_int", integer and exponent > 0 and int(exponent) % 2 == 0),
        ("odd_pow_ge3", native == "pow" and integer and exponent >= 3 and int(exponent) % 2 == 1),
    ):
        out.flag(f"exponent_is_{name}", value)
    out.flag("has_image", exponent >= 0 or exponent == -1)

    scalar = dtype.type
    with np.errstate(over="ignore", invalid="ignore"):
        p = scalar(exponent)
        p1 = p - scalar(1)
        p2 = p1 - scalar(1)
        half = scalar(0.5)
        third = scalar(1 / 3)
        out.scalar("exponent", p)
        out.scalar("power_scale_0", p)
        out.scalar("power_scale_1", scalar(exponent - 1) if native == "ipow" else (p * p1) * half)
        for i, value in enumerate((p, p1, p2)):
            out.scalar(f"p{i}_exp", value)
            if native == "ipow" and i:
                out.integer_exponent(f"ipow_exp{i}", int(exponent) - i)
        out.scalar("third_0", third)
        out.scalar("third_1", third * half)

    out.flag("has_deg1", 1 in plans)
    for d in (1, 2, 3):
        _emit_plan(out, d, plans.get(d))
    _emit_inverse(out, exponent, native, integer, degree)
    _emit_sharp(out, plans.get(2))
    return "\n".join(["struct PowCfg {", *(f"    {line}" for line in out.lines), "};"])
