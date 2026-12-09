"""Backend-neutral exact-GELU series lengths, error-budget constants and turning points."""

# --- Gaussian CDF remainder ratios ------------------------------------------------

# Series branch where |t|*max(1, |c|) <= _GELU_T_SERIES (c <= 0 after reflection).
# There every term of exp(-c*s - s**2/2) = sum b_k s**k is at most the matching
# term of exp(|c|*|s| + s**2/2), so the n-th series term is bounded by
# 0.5**k-weighted majorants. With these lengths the majorant tail beyond the last
# term stays below eps/16 of the majorant sum S_d for d = 1, 2, 3 (mpmath, for
# |c| in [0, 1e4] on the branch boundary).
_GELU_T_SERIES = 0.5
_GELU_SERIES_TERMS_F32 = 14
_GELU_SERIES_TERMS_F64 = 23

# |c| and |y| are clamped here before squaring or entering the series recurrence.
# Beyond it phi(c) = exp(-c**2/2) and erfc(|y|/sqrt(2)) are zero in both dtypes,
# so the clamp changes no value and only keeps unused products finite.
_GELU_CLAMP = 64.0

# --- Padding -------------------------------------------------------------------

# Relative error of Phi(-|y|) = erfc(|y|*sqrt(1/2))/2 through XLA's erfc, in
# multiples of eps: _K_GELU_ERFC + _K_GELU_ERFC_ARG*y**2. The y**2 term is the
# condition number of erfc applied to the rounded argument and to the rounded
# square inside exp(-w**2). On 9k random arguments per dtype (CPU and GPU), the
# worst measured errors were 6.5 eps for |y| < 2 and 1.04*y**2 eps beyond.
_K_GELU_ERFC = 16
_K_GELU_ERFC_ARG = 2
# phi(c) = exp(-(c*c)/2)/sqrt(2*pi): one product, exp and one product, plus the
# c**2/2 condition of exp on the rounded square: (_K_GELU_DENSITY + c**2)*eps.
_K_GELU_DENSITY = 8
# Multiples of eps on the series majorant S_d (series), and the factor on the
# first-order propagated error of the direct difference quotients (direct); see
# jax_enclosures.primitives.gelu.enclosures._cdf_ratios. Against mpmath on 3.8k
# center/offset pairs per dtype and degree (|x0| <= 1000, 1e-12 <= |t| <= 1000,
# both sides of the series switch), the worst actual error of R_Phi,d was 0.46
# of the modeled bound with a direct factor of 1. Sampled evidence, not a proof.
_K_GELU_SERIES = 8
_K_GELU_DIRECT = 1
# x0*R_Phi,d + R_Phi,d-1: one product and one sum on the summed term magnitudes.
_K_GELU_COMBINE = 4

# --- Turning points of the top-coefficient derivative ----------------------------
# Closed forms evaluated in mpmath at 60 digits (tests._primitive_references.GELU)
# and rounded to binary64; callers pad outward. gelu(x) = x + gelu(-x), so f' - 1/2
# is odd and f'' = (2 - x**2)*phi is even: the points come in +/- pairs.

# Degree 1: zeros of f'' are +/- sqrt(2). f' = Phi + x*phi has its minimum
# Q = 1 - P at -sqrt(2) and its maximum P at sqrt(2); every secant slope lies in [Q, P].
_GELU_A = 1.4142135623730951
_GELU_SLOPE_PEAK = 1.1289041451851547
_GELU_SLOPE_TROUGH = -0.12890414518515478
# Zero of Phi(y) + y*phi(y), rounded from a high-precision root.
_GELU_MINIMUM = -0.7517915246935645
_GELU_MINIMUM_VALUE = -0.16997120747990366  # m*Phi(m) at this root

# Degree 2: zeros of f''' = x*(x**2 - 4)*phi are 0 and +/- 2. f''/2 peaks at
# phi(0) = 1/sqrt(2*pi) at 0 and has minimum -phi(2) at +/- 2. f'' is even and
# decreasing on [0, 2], so Theorem 2 about 0 applies to regions inside [-2, 2].
_GELU_B = 2.0
_GELU_HESSIAN_PEAK = 0.3989422804014327
_GELU_HESSIAN_TROUGH = -0.05399096651318805

# Degree 3: zeros of f'''' = (-x**4 + 7*x**2 - 4)*phi are +/- c1 and +/- c2 with
# c1**2, c2**2 = (7 -/+ sqrt(33))/2. f'''/6 is odd, with local maxima at -c1 and
# c2 and local minima at c1 and -c2.
_GELU_C1 = 0.7922869913932613
_GELU_C2 = 2.5243377989621387
_GELU_CUBIC_C1 = 0.1297949391759554  # f'''(-c1)/6 = -f'''(c1)/6
_GELU_CUBIC_C2 = 0.016456943101911606  # f'''(c2)/6 = -f'''(-c2)/6

SLOPE_TURNS = ((-_GELU_A, _GELU_SLOPE_TROUGH), (_GELU_A, _GELU_SLOPE_PEAK))
HESSIAN_TURNS = (
    (-_GELU_B, _GELU_HESSIAN_TROUGH),
    (0.0, _GELU_HESSIAN_PEAK),
    (_GELU_B, _GELU_HESSIAN_TROUGH),
)
CUBIC_TURNS = (
    (-_GELU_C2, -_GELU_CUBIC_C2),
    (-_GELU_C1, _GELU_CUBIC_C1),
    (_GELU_C1, -_GELU_CUBIC_C1),
    (_GELU_C2, _GELU_CUBIC_C2),
)
