"""Mathematical references independent of production enclosure formulas."""

from mpmath import mp


def softplus(x):
    return max(x, 0) + mp.log1p(mp.exp(-abs(x)))


def softplus_ratio(center, endpoint, degree: int):
    """Normalized remainder, reflected before subtraction to retain tail precision."""
    c, x = mp.mpf(center), mp.mpf(endpoint)
    reflected = c > 0
    if reflected:
        c, x = -c, -x
    z, s = x - c, mp.exp(c) / (1 + mp.exp(c))
    coefficients = (
        mp.log1p(mp.exp(c)),
        s,
        s * (1 - s) / 2,
        s * (1 - s) * (1 - 2 * s) / 6,
    )
    value = (
        (softplus(x) - sum(coefficients[i] * z**i for i in range(degree))) / z**degree
        if z
        else coefficients[degree]
    )
    if reflected:
        value = 1 - value if degree == 1 else (-1) ** degree * value
    return value
