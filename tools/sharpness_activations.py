"""Argument extrema and scalar quadratic transfers for Table 1 of composition_sharpness."""

from functools import cache
from itertools import pairwise
from math import factorial, floor, log10

import jax
import jax.numpy as jnp
from mpmath import mp

from tests._primitive_references import PRIMITIVES, PrimitiveReference, pow_reference


@cache
def activation(name):
    if name == "ipow":
        return PRIMITIVES["ipow_2"]
    if name in PRIMITIVES:
        return PRIMITIVES[name]
    family, _, parameter = name.partition(":")
    if family == "power":
        p = float(parameter)
        return pow_reference(name, p, "pow", lambda x: x**p)
    if family in ("relu", "leaky_relu"):
        slope = 0.0 if family == "relu" else float(parameter or 0.125)
        if not 0 <= slope < 1:
            raise ValueError("Leaky slope must lie in [0,1)")
        value = lambda x: max(x, slope * x)
        return PrimitiveReference(
            name,
            value,
            lambda x: jax.nn.leaky_relu(x, slope),
            lambda x: (value(x), mp.mpf(slope if x < 0 else 1), 0, 0),
            lambda c, x: value(x) - value(c),
            {0: (0,), 1: (0,), 2: (), 3: ()},
        )
    if family == "squareplus":
        tau = mp.mpf(float(parameter or 2))
        if not tau > 0:
            raise ValueError("Squareplus requires tau > 0")

        def value(x):
            r = mp.hypot(x, tau)
            return (x + r) / 2 if x >= 0 else tau**2 / (2 * (r - x))

        def coeff(x):
            r = mp.hypot(x, tau)
            return value(x), value(x) / r, tau**2 / (4 * r**3), -(tau**2) * x / (4 * r**5)

        return PrimitiveReference(
            name,
            value,
            lambda x: (x + jnp.hypot(x, float(tau))) / 2,
            coeff,
            lambda c, x: value(x) - value(c),
            {1: (), 2: (0,), 3: (-tau / 2, tau / 2)},
            hessian_peak=lambda lo, hi: 0,
        )
    raise ValueError(f"Unknown activation {name}")


def kink(ref):
    return ref.name.partition(":")[0] in ("relu", "leaky_relu")


def check_domain(ref, lo, hi):
    if lo > hi:
        raise ValueError("Empty admitted slice")
    if ref.name in ("reciprocal", "cbrt") or (
        ref.primitive == "ipow" and dict(ref.params)["exponent"] < 0
    ):
        if lo <= 0 <= hi:
            raise ValueError(f"{ref.name} requires one smooth nonzero branch")
    elif lo <= ref.domain[0] or hi >= ref.domain[1]:
        raise ValueError(f"{ref.name} outside its smooth domain")


def levels(ref, order, lo, hi):
    """Include every periodic turning level, also across many full periods."""
    if ref.primitive == "ipow" and lo < 0 < hi:
        degree = dict(ref.params)["exponent"] - order
        return [mp.mpf(0)] if degree > 0 and degree % 2 == 0 else []
    points = ref.extrema.get(order, ())
    if ref.period is None:
        return [v for v in points if lo < v < hi]
    return [
        v + n * ref.period
        for v in points
        for n in range(
            int(mp.floor((lo - v) / ref.period)) + 1, int(mp.ceil((hi - v) / ref.period))
        )
    ]


def derivative_range(ref, order, lo, hi):
    check_domain(ref, lo, hi)
    points = [lo, hi, *levels(ref, order, lo, hi)]
    vals = [
        ref.math(x) if order == 0 else factorial(order) * ref.coefficients(x)[order] for x in points
    ]
    if kink(ref) and order == 1 and lo <= 0 <= hi:
        vals.extend((ref.coefficients(-1)[1], 1))
    return min(vals), max(vals)


def derivative_bounds(ref, lo, hi):
    """Supremum bounds for the first four absolute derivatives on a smooth interval."""
    r = max(abs(lo), abs(hi))
    if ref.name == "softplus":
        return (1.0, 0.25, 0.25, 0.25)
    if ref.name in ("sin", "cos"):
        return (1.0,) * 4
    first = [max(map(abs, derivative_range(ref, k, lo, hi))) for k in (1, 2, 3)]
    if ref.name == "gelu":
        fourth = (r**4 + 7 * r * r + 4) / mp.sqrt(2 * mp.pi)
    elif ref.name == "swish":
        fourth = r / 2 + 1  # x*s''''+4*s''', |s''''|<=1/2, |s'''|<=1/4
    elif ref.name in ("sigmoid", "tanh"):
        fourth = 0.5 if ref.name == "sigmoid" else 16
    elif ref.name.startswith("squareplus"):
        tau = float(ref.name.partition(":")[2] or 2)
        fourth = 7.5 / tau**3
    else:
        # exp, log, and powers on a single smooth branch: monotone |f''''|.
        fourth = max(abs(mp.diff(ref.math, x, 4)) for x in (lo, hi))
    return tuple(map(float, [*first, fourth]))


def _crossings(f, knots):
    """Bracket sign changes. Callers retain the partition knots as candidates."""
    out = []
    for a, b in pairwise(knots):
        if mp.sign(f(a)) * mp.sign(f(b)) < 0:
            out.append(
                mp.findroot(
                    f,
                    (a, b),
                    solver="bisect",
                    maxsteps=155,
                    tol=mp.mpf("1e-40") * (b - a) / max(1, abs(a), abs(b)),
                    verify=False,
                )
            )
    return out


def _exp_poly_cuts(terms, lo, hi):
    """Rolle isolation of sum P_k(y) exp(k*y), P_k in ascending order.

    Divide by the lowest exponential and differentiate. This removes one
    polynomial degree or term at every recursion. Extra derivative roots are
    harmless partition points and retain multiple roots without sign tests.
    """
    terms = [(k, p) for k, p in terms if any(p)]
    if not terms:
        return []
    base = terms[0][0]
    reduced = [(k - base, p) for k, p in terms]
    derivative = [
        (k, [k * u + ((j + 1) * p[j + 1] if j + 1 < len(p) else 0) for j, u in enumerate(p)])
        for k, p in reduced
    ]
    cuts = _exp_poly_cuts(derivative, lo, hi)

    def value(x):
        return sum(mp.polyval(p[::-1], x) * mp.exp(k * x) for k, p in reduced)

    return sorted(set(cuts + _crossings(value, [lo, *cuts, hi])))


def _third_cuts(ref, c, s, a, lo, hi):
    """Argument levels partitioning the zeros of L f''' + 6a f'' (Appendix A.3)."""
    if lo == hi:
        return []
    if not a:
        return levels(ref, 2, lo, hi)
    u, v = s * s - 4 * a * c, 4 * a  # L = u+v*y
    name = ref.name
    if name in ("sin", "cos"):
        poles = levels(ref, 2, lo, hi)

        def value(y):
            _, _, b, d = ref.coefficients(y)
            return (u + v * y) * d + 2 * a * b

        return sorted(set(poles + _crossings(value, [lo, *poles, hi])))
    if name in ("softplus", "sigmoid", "tanh", "gelu"):
        # Appendix A.3: on each curvature interval every eligible crossing
        # of L*(f'''/f'')=-6a is decreasing, so one bracket suffices.
        partition = sorted([lo, *levels(ref, 1, lo, hi), hi])
        vertex = c - s * s / (4 * a)
        common = vertex in ref.extrema.get(1, ())

        def equation(y):
            _, _, b, d = ref.coefficients(y)
            if common and y == vertex:
                return 10 * a * d
            value = (u + v * y) * d + 2 * a * b
            return value / (y - vertex) if common else value

        return sorted(set(partition[1:-1] + _crossings(equation, partition)))
    if name == "swish":
        # Multiply by (1+exp(y))^4 / exp(y).
        terms = [
            (0, [3 * u + 12 * a, u + 3 * v + 6 * a, v]),
            (1, [24 * a, -4 * u, -4 * v]),
            (2, [-3 * u + 12 * a, u - 3 * v - 6 * a, v]),
        ]
        return _exp_poly_cuts(terms, lo, hi)
    elif name.startswith("squareplus"):
        tau = mp.mpf(float(name.partition(":")[2] or 2))
        return [y for y in _preimages(0, u, 2 * a, 2 * a * tau**2) if lo < y < hi and a * y > 0]
    elif name == "exp":
        y = -(u + 6 * a) / v
        return [y] if lo < y < hi else []
    else:
        p = 0 if name == "log" else dict(ref.params)["exponent"]
        if name == "cbrt":
            p = mp.mpf(1) / 3
        divisor = (p - 2) * v + 6 * a
        roots = [-(p - 2) * u / divisor] if divisor else []
        if ref.primitive == "ipow" and p >= 3:
            roots.append(0)
        return [y for y in roots if lo < y < hi]


def _preimages(c, s, a, y):
    if not a:
        return [(y - c) / s] if s else []
    disc = s * s - 4 * a * (c - y)
    if disc < 0:
        return []
    r = mp.sqrt(disc)
    q = -(s + (r if s >= 0 else -r)) / 2
    return [q / a, (c - y) / q] if q else [mp.mpf(0)]


def _closed_offsets(ref, c, s, a, lo, hi):
    """Stationary offsets of a moving quotient, or None if Rolle isolation is needed."""
    p = dict(ref.params).get("exponent")
    if p == -1:
        # Derivative numerator (at+s)(2ca-s²-sat). Zero factors that
        # vanish identically give a constant quotient on the branch.
        return ([-s / a] if a else []) + ([(2 * c * a - s * s) / (s * a)] if s * a else [])
    if p in (0, 1, 2):
        return [-s / a] if p == 2 and a else []
    # With u=t², the quotient is a secant of f(c+a*u).
    if not s and not levels(ref, 1, min(c, lo), max(c, hi)):
        return []
    if not a:
        if not s:
            return []
        # The affine quotient is s² times the elemental quadratic remainder.
        low, high = min(c, lo), max(c, hi)
        peak = ref.hessian_peak(low, high) if ref.hessian_peak else None
        if peak is not None:
            return [2 * (peak - c) / s]
        if not levels(ref, 2, low, high):
            return []
    return None


def scalar_line(ref, center, slope, A, left, right, clip=()):
    """Quadratic witness hull over an offset interval, with optional pointwise clipping."""
    if not left < 0 < right:
        raise ValueError("Zero must be interior to the offset interval")
    # N(t) starts at order t^3. Keep its leading digits even on tiny boxes.
    digits = max(0, -floor(log10(min(-left, right))) - 4)
    with mp.workdps(75 + 3 * digits):
        c, s, left, right = map(mp.mpf, (center, slope, left, right))
        al, au = map(mp.mpf, A)
        if al > au:
            raise ValueError("Reversed top coefficient interval")
        check_domain(ref, c, c)
        if kink(ref) and not c and s:
            raise ValueError("Transverse center crossing has no common linear Taylor prefix")
        k, m, b, _ = ref.coefficients(c)
        clip = list(map(mp.mpf, clip))
        cuts = {left, mp.mpf(0), right}
        for a in (al, au):
            if a and left < -s / (2 * a) < right:
                cuts.add(-s / (2 * a))

        def q(t, a):
            return c + t * (s + t * a)

        qmin = min(q(t, al) for t in cuts)
        qmax = max(q(t, au) for t in cuts)
        if clip and (
            max(q(t, al) for t in cuts) > clip[1] or min(q(t, au) for t in cuts) < clip[0]
        ):
            raise ValueError("Empty admitted slice")
        yl, yu = (max(qmin, clip[0]), min(qmax, clip[1])) if clip else (qmin, qmax)
        image = derivative_range(ref, 0, yl, yu)
        turns = levels(ref, 0, yl, yu)
        for y in [*turns, *clip]:
            for a in (al, au):
                cuts.update(t for t in _preimages(c, s, a, y) if left < t < right)
        values = []
        for l, h in pairwise(sorted(cuts)):
            mid = (l + h) / 2
            lower, upper = q(mid, al), q(mid, au)
            branches = [(True, al), (True, au)]
            if clip:
                if lower < clip[0]:
                    branches[0] = (False, clip[0])
                if upper > clip[1]:
                    branches[1] = (False, clip[1])
                lower, upper = max(lower, clip[0]), min(upper, clip[1])
            branches.extend((False, y) for y in turns if lower <= y <= upper)
            for moving, a in set(branches):
                arg = (lambda t, a=a: q(t, a)) if moving else (lambda t, a=a: a)
                knots = {l, h}
                if not moving or kink(ref):
                    # On each side of the knot f(q) is quadratic; N is affine.
                    slope_local = ref.coefficients(arg(mid))[1] if moving else 0
                    offset = slope_local * c if moving else ref.math(a)
                    delta = (slope_local - m) * s
                    if delta:
                        t = -2 * (offset - k) / delta
                        if l < t < h:
                            knots.add(t)
                else:
                    qa, qb = sorted((arg(l), arg(h)))
                    closed = _closed_offsets(ref, c, s, a, qa, qb)
                    if closed is not None:
                        knots.update(t for t in closed if l < t < h)
                    else:
                        for y in _third_cuts(ref, c, s, a, qa, qb):
                            knots.update(t for t in _preimages(c, s, a, y) if l < t < h)

                        def prime(t, arg=arg, a=a):
                            _, f1, f2, _ = ref.coefficients(arg(t))
                            qp = s + 2 * a * t
                            return t * (2 * f2 * qp**2 + 2 * a * f1) - (f1 * qp - m * s)

                        def stat(t, arg=arg, a=a):
                            f1 = ref.coefficients(arg(t))[1]
                            return t * (f1 * (s + 2 * a * t) - m * s) - 2 * (
                                ref.difference(c, arg(t)) - m * s * t
                            )

                        knots.update(_crossings(prime, sorted(knots)))
                        knots.update(_crossings(stat, sorted(knots)))
                for t in knots:
                    if moving and dict(ref.params).get("exponent") == -1:
                        values.append((s * s - c * a + s * a * t) / (c * c * q(t, a)))
                    elif t:
                        if abs(t) < mp.mpf("1e-20"):
                            # Clip/turn preimages may be much nearer zero than the box ends.
                            with mp.workdps(max(mp.dps, 75 - 3 * int(mp.log10(abs(t))))):
                                slope_at_center = ref.coefficients(c)[1]
                                values.append(
                                    (ref.difference(c, arg(t)) - slope_at_center * s * t) / t**2
                                )
                        else:
                            values.append((ref.difference(c, arg(t)) - m * s * t) / t**2)
                    elif moving:
                        values.append(ref.math(a) if kink(ref) and not c else m * a + b * s * s)
                    else:
                        values.append(mp.mpf(0))
        return min(values), max(values), image
