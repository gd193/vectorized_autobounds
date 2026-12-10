"""Backend-neutral fitted Softplus tables and error-budget constants."""

from math import factorial

import numpy as np

_T_SERIES = 1.0

# Minimax coefficients for the order-2 tails, fitted offline by
# scratch_space/remez.py and pasted here as literals. One set per dtype: float32
# coefficients cannot beat their own 6e-8 rounding, so a float64-grade table
# there is nine dead digits and twice the Horner length (A 12 -> 6, B 24 -> 12).
# Taylor would need degree 230 for B on this range; that gap is why the fits
# exist at all.
_A_COEFFS_F64 = (
    0.16666666666666666,
    0.04166666666666652,
    0.008333333333333484,
    0.001388888888893097,
    0.00019841269841106924,
    2.4801587267731666e-05,
    2.7557319284363667e-06,
    2.755733087900299e-07,
    2.5052099721885732e-08,
    2.087480926186211e-09,
    1.605928029194286e-10,
    1.1626703822105773e-11,
    7.69274171089364e-13,
)
_B_COEFFS_F64 = (
    0.33333333333333337,
    -0.24999999999999842,
    0.19999999999996862,
    -0.16666666666722316,
    0.14285714286405643,
    -0.12499999994849666,
    0.11111111050035091,
    -0.10000000161972199,
    0.09090911772418794,
    -0.08333333527379141,
    0.07692245868785473,
    -0.07142735657990074,
    0.06667351628046332,
    -0.06252799277800544,
    0.05881019189685607,
    -0.055299667726907684,
    0.052213806714383325,
    -0.050604535542919646,
    0.050795168157480565,
    -0.04961588605025418,
    0.04194471521392114,
    -0.027405520433108413,
    0.012505019340052237,
    -0.003495400419647006,
    0.0004479631609458161,
)
_A_COEFFS_F32 = (
    0.1666666716337204,
    0.04166669771075249,
    0.008333323523402214,
    0.0013886471278965473,
    0.00019842393521685153,
    2.5286501113441773e-05,
    2.777592726488365e-06,
)
_B_COEFFS_F32 = (
    0.3333333432674408,
    -0.24999995529651642,
    0.1999998837709427,
    -0.16667048633098602,
    0.14286905527114868,
    -0.12490655481815338,
    0.11071453988552094,
    -0.1004757434129715,
    0.09541276842355728,
    -0.08901486545801163,
    0.06725998222827911,
    -0.03245072811841965,
    0.007078911177814007,
)


# Outward widening, as a multiple of eps applied relatively: k*eps*|q| is
# between k and 2k ulp, so k bounds the covered error in ulp. Branch-dependent
# because the two paths fail differently.
#
# Series: scratch-space measurements found worst errors of 3.9 ulp (float32)
# and 5.0 (float64). Backend/FMA differences still require regression coverage.
#
# Direct: measured 11 ulp on GPU but 252 on CPU, because JAX's CPU log1p/expm1
# are far looser than the GPU's (numpy's own are exact here). The bound has to
# cover the worst supported backend. It costs nothing: this branch runs only for
# |t| > _T_SERIES, where the sharp width is ~1e-2 and 512 ulp is ~7e-15.
_K_SERIES = 8
_K_DIRECT = 512

# Degree-1 secant (softplus_secant, relative to its value): 20k center/offset
# pairs per dtype (|x0| <= 1000, 1e-12 <= |t| <= 1000) measured worst errors of
# 3.1 eps on JAX CPU, 2.8 on JAX GPU and 2.8 on Warp GPU. Shared by both backends.
_K_LINEAR = 8


_CUBIC_T_SERIES = 0.5
_ACOSH_2 = 1.3169578969248167
_CUBIC_PEAK = 0.016037507477489603  # sqrt(3)/108
_EXP_TAIL = tuple(1 / factorial(i) for i in range(4, 19))
# B4(v) = (log1p(v)-v+v²/2-v³/3)/v⁴. Offline 100-digit
# Chebyshev fits on [(exp(-1/2)-1)/2, (exp(1/2)-1)/2]. Estimated
# absolute fitting errors: 1.82e-11 / 1.41e-22 (before dtype rounding).
_B4_F32 = (
    -0.2500000000061109,
    0.19999999940953028,
    -0.16666666002217218,
    0.14285731739841423,
    -0.1250013200890463,
    0.11109810377015474,
    -0.09990301918047155,
    0.0911951833898822,
    -0.08623055629725421,
    0.07811233234162064,
    -0.04386242156309289,
)
_B4_F64 = (
    -0.25,
    0.2,
    -0.16666666666666666,
    0.14285714285714285,
    -0.12499999999999979,
    0.11111111111111538,
    -0.1000000000000641,
    0.09090909090840728,
    -0.0833333333231883,
    0.0769230769753624,
    -0.07142857235251372,
    0.06666666510491445,
    -0.06249994971404997,
    0.058823495150819874,
    -0.05555716494583445,
    0.052635704675891175,
    -0.04997293204615231,
    0.04749126103434116,
    -0.045578957585400606,
    0.04517252349436072,
    -0.04411911046910989,
    0.03401799870812416,
    -0.013559241857914728,
)


def _coeffs(dtype: np.dtype) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(A, B) tables for the working dtype, resolved at trace time."""
    if dtype == np.float32:
        return _A_COEFFS_F32, _B_COEFFS_F32
    return _A_COEFFS_F64, _B_COEFFS_F64


def _cubic_tables(single: bool):
    """Exponential tail, logarithmic tail, and absolute log-tail fitting error."""
    if single:
        return _EXP_TAIL[:9], _B4_F32, 2e-11
    return _EXP_TAIL, _B4_F64, 2e-22
