"""Backend-neutral swish error-budget constants and turning points."""

# --- Padding -------------------------------------------------------------------

# Outward widening in multiples of eps. sigmoid(x) takes one exp, one add and
# one division; combining x0*R_sigmoid,d + R_sigmoid,d-1 takes one product and
# one sum, padded on the summed term magnitudes because the swish ratio has
# genuine zeros. Each budget is about twice the worst-case rounding count.
_K_SWISH_SIGMOID = 8
_K_SWISH_COMBINE = 4

# --- Turning points of the top-coefficient derivative ----------------------------
# Points and values are computed in mpmath (tests._primitive_references.SWISH)
# and rounded to binary64; callers pad outward. swish(x) = x + swish(-x), so
# f' - 1/2 is odd and f'' is even: the points come in +/- pairs.

# Degree 1: zeros of f'' = d_s*(2 - x*tanh(x/2)) are +/- a. f' has its minimum
# Q = 1 - P at -a and its maximum P at a; every secant slope lies in [Q, P].
_SWISH_A = 2.3993572805154675
_SWISH_SLOPE_PEAK = 1.099839320128867
_SWISH_SLOPE_TROUGH = -0.09983932012886691
# Zero of 1 + y*(1-sigmoid(y)), rounded from a high-precision root.
_SWISH_MINIMUM = -1.2784645427610738

# Degree 2: zeros of f''' are 0 and +/- b. f''/2 peaks at 1/4 at 0 and has
# minimum _SWISH_HESSIAN_TROUGH at +/- b. f'' is even and decreasing on [0, b],
# so Theorem 2 about 0 applies to regions inside [-b, b].
_SWISH_B = 3.435840993535111
_SWISH_HESSIAN_PEAK = 0.25
_SWISH_HESSIAN_TROUGH = -0.018457186599946593

# Degree 3: zeros of f'''' are +/- c1 and +/- c2. f'''/6 is odd, with local
# maxima at -c1 and c2 and local minima at c1 and -c2.
_SWISH_C1 = 1.0319582417807491
_SWISH_C2 = 4.429235100557228
_SWISH_CUBIC_C1 = 0.05136358596607985  # f'''(-c1)/6 = -f'''(c1)/6
_SWISH_CUBIC_C2 = 0.00231038294257839  # f'''(c2)/6 = -f'''(-c2)/6

SLOPE_TURNS = ((-_SWISH_A, _SWISH_SLOPE_TROUGH), (_SWISH_A, _SWISH_SLOPE_PEAK))
HESSIAN_TURNS = (
    (-_SWISH_B, _SWISH_HESSIAN_TROUGH),
    (0.0, _SWISH_HESSIAN_PEAK),
    (_SWISH_B, _SWISH_HESSIAN_TROUGH),
)
CUBIC_TURNS = (
    (-_SWISH_C2, -_SWISH_CUBIC_C2),
    (-_SWISH_C1, _SWISH_CUBIC_C1),
    (_SWISH_C1, -_SWISH_CUBIC_C1),
    (_SWISH_C2, _SWISH_CUBIC_C2),
)
