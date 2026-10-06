"""Mathematical references independent of production enclosure formulas."""

from mpmath import mp


def softplus(x):
    return max(x, 0) + mp.log1p(mp.exp(-abs(x)))


def sigmoid(x):
    return 1 / (1 + mp.exp(-x))


def softplus_coefficients(center):
    """Taylor coefficients f^(k)(c)/k! of softplus for k = 0..3.

    s*(1-s) = sigmoid(c)*sigmoid(-c) and 1 - 2s = -tanh(c/2), without cancellation.
    """
    c = mp.mpf(center)
    d = sigmoid(c) * sigmoid(-c)
    return (softplus(c), sigmoid(c), d / 2, -d * mp.tanh(c / 2) / 6)


def tanh_coefficients(center):
    """Taylor coefficients f^(k)(c)/k! of tanh for k = 0..3.

    S = sech(c)**2 directly, never 1 - tanh(c)**2, which cancels in the tails.
    """
    c = mp.mpf(center)
    t, d = mp.tanh(c), mp.sech(c) ** 2
    return (t, d, -t * d, -d * (3 * d - 2) / 3)


def sigmoid_coefficients(center):
    """Taylor coefficients f^(k)(c)/k! of the logistic sigmoid for k = 0..3."""
    c = mp.mpf(center)
    d = sigmoid(c) * sigmoid(-c)
    return (sigmoid(c), d, -d * mp.tanh(c / 2) / 2, d * (1 - 6 * d) / 6)


def softplus_difference(c, x):
    """softplus(x) - softplus(c) = log1p(sigmoid(c)*expm1(x - c)), from 1 + e^x = (1 + e^c)(...)."""
    return mp.log1p(sigmoid(c) * mp.expm1(x - c))


def tanh_difference(c, x):
    """tanh(x) - tanh(c) = sinh(x - c)/(cosh(x)*cosh(c)), without cancellation at any scale."""
    return mp.sinh(x - c) / (mp.cosh(x) * mp.cosh(c))


def sigmoid_difference(c, x):
    """sigmoid(x) - sigmoid(c) = (tanh(x/2) - tanh(c/2))/2."""
    return tanh_difference(c / 2, x / 2) / 2


SMOOTH_REFERENCES = {
    "softplus": (softplus, softplus_coefficients, softplus_difference),
    "tanh": (mp.tanh, tanh_coefficients, tanh_difference),
    "sigmoid": (sigmoid, sigmoid_coefficients, sigmoid_difference),
}


def remainder_ratio(primitive: str, center, endpoint, degree: int):
    """(f(x) - T_{degree-1}(x; c)) / (x - c)**degree, with its limit at x = c.

    f(x) - f(c) comes from an exact identity, so tails keep every digit.
    Subtracting the Taylor terms then cancels about 2*log10(1/|x - c|) digits,
    which are added to the working precision of the caller.
    """
    _, coefficients, difference = SMOOTH_REFERENCES[primitive]
    c, x = mp.mpf(center), mp.mpf(endpoint)
    if primitive == "softplus" and c > 0:
        # softplus(x) = x + softplus(-x): for c > 0 both sigmoid(c) -> 1 and the
        # subtraction of sigmoid(c)*z cancel exponentially many digits.
        value = remainder_ratio(primitive, -c, -x, degree)
        return 1 - value if degree == 1 else (-1) ** degree * value
    z = x - c
    if not z:
        return coefficients(c)[degree]
    with mp.workdps(mp.dps + 20 + 2 * max(0, int(-mp.log10(abs(z))))):
        a = coefficients(c)
        value = (difference(c, x) - sum(a[i] * z**i for i in range(1, degree))) / z**degree
    return +value


def _extrema(primitive: str, degree: int):
    """Zeros of f^(degree+1): the only points where f^(degree) can turn."""
    alpha = mp.atanh(1 / mp.sqrt(3))  # 1 - 3*tanh**2 = 0; sigmoid doubles it: acosh(2)
    return {
        ("softplus", 1): (),
        ("softplus", 2): (mp.mpf(0),),
        ("softplus", 3): (-2 * alpha, 2 * alpha),
        ("tanh", 2): (-alpha, alpha),
        ("sigmoid", 2): (-2 * alpha, 2 * alpha),
    }[(primitive, degree)]


def critical_points(primitive: str, degree: int, center, lower, upper):
    """Interior points where the remainder ratio is extremal or changes regime.

    Softplus degree 2: the Theorem 2 maximum at clip(-center). Otherwise the
    turning points of f^(degree) inside the region.
    """
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    if (primitive, degree) == ("softplus", 2):
        return [min(max(-c, a), b)]
    return [p for p in _extrema(primitive, degree) if a < p < b]


def top_coefficient_reference(primitive: str, degree: int, center, lower, upper):
    """Reference interval for the top coefficient and the rule that produced it.

    Softplus degree 2: Theorem 2 of Streeter & Dillon (even-symmetric Hessian),
    sharp on every region. Otherwise their Corollary 1: where f^(degree) has no
    turning point in the region it is monotone and the endpoint ratios are the
    sharp interval; else (1/degree!) times the exact range of f^(degree), which
    is a valid but not sharp interval. Assumes lower <= center <= upper.
    """
    _, coefficients, _ = SMOOTH_REFERENCES[primitive]
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    ratio = lambda x: remainder_ratio(primitive, c, x, degree)
    if (primitive, degree) == ("softplus", 2):
        return min(ratio(a), ratio(b)), ratio(min(max(-c, a), b)), "Theorem 2"
    inside = critical_points(primitive, degree, c, a, b)
    if not inside:
        ends = (ratio(a), ratio(b))
        return min(ends), max(ends), "monotone endpoint ratios"
    values = [coefficients(p)[degree] for p in (a, b, *inside)]
    return min(values), max(values), f"f^({degree})/{degree}! range"
