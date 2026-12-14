"""Host reference prototypes for Theorems 1.1 and 1.2 of the companion sharp-composition paper.

Paper source: ~/sharp-composition-paper/composition_sharpness.tex.
Run with JAX_PLATFORMS=cpu PYTHONPATH=src python -m tools.composition_sharpness.
Inputs are single scalar outputs in binary64 endpoint storage, with all working rows
present. Scalar boxes can be asymmetric. The multivariate experiment normalizes a
centered rectangle to the unit cube. All cases use zero as the offset center.

The comparison prints W = sum(h**alpha * width(J_alpha)). For each nonlinear net
it reports the relaxed LP objective and the width after interpolation error is
included. The smooth face interpolation bound is an extension of Appendix B's
finite-direction argument. The host solver uses nearest-rounded endpoints and a
floating-point LP. Its reported bounds carry no directed-rounding certificate.

For square-xy the exact optimum is 1/2. With q=x-2y+a*x*y, factor the residual
after squaring as x*y*(2*a*(x-2*y)+a*a*x*y) relative to (x-2*y)**2. The bracket
is bilinear in x,y, so it suffices to check corners. For a in [-1/2,1] its
range is [-17/8,15/8] on the tested rectangle, giving width 4*(1/2)*(1/4).
The corner line (x,y)=(t/2,-t/4) already requires that much width at a=1.

Sampled misses compare evaluated enclosures against native JAX at both incoming
endpoints and at every admitted turning level. Prefix checks use forward-mode JAX AD.

The remaining-activation sweep uses degree two, one query, and complete endpoint
storage. Run with --suite remaining for the TSV, or filter by --activation and
--method. The 1D offsets use 513 samples and the ND boxes use 33 per axis.
Squareplus (tau=2), leaky ReLU (slope 1/8), and ReLU use composite repository
baselines through square, square root, and affine operations. For nonlinear nets
the unclipped arguments must be on one smooth domain for the coverage bound,
with a separate Lipschitz bound at a ReLU knot. The scalar solver allows a
supplied range to remove otherwise inadmissible arguments.
"""

import argparse
import csv
import sys
from functools import cache
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import sympy as sp
from mpmath import mp
from scipy.optimize import linprog

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.enclosure_arithmetic import TaylorEnclosureArithmetic
from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.types import IntermediateEnclosure, Interval, MixedIntervalPolynomial
from jnp_bounds.utils.dim_degree_coefficients import dim_degree_to_exponents
from tools.sharpness_activations import (
    activation,
    derivative_bounds,
    derivative_range,
    kink,
    levels,
    scalar_line,
)


def _result(prefix, lower, upper, image, dim):
    def arr(x):
        return jnp.asarray(np.asarray(x, dtype=np.float64))

    return (
        MixedIntervalPolynomial(arr(prefix), Interval(arr(lower), arr(upper)), dim=dim),
        Interval(*map(arr, image)),
    )


def _square_range(lo, hi):
    return (max(lo, -hi, 0) ** 2, max(lo**2, hi**2))


def scalar_square(P, X, Y):
    """Polynomial branch enumeration at arbitrary degree, exact until conversion to float."""
    if P.dim != 1 or P.num_interval_coeffs != 1 or P.data_shape:
        raise ValueError("Expected one scalar univariate enclosure with a single top interval")
    t = sp.Symbol("t", real=True)
    rat = lambda x: sp.Rational(float(x))
    degree = P.num_real_coeffs
    if degree < 1:
        raise ValueError("A fixed constant coefficient is required")
    p = sum(rat(v) * t**i for i, v in enumerate(P.real_coeffs))
    prefix = sp.Poly(p * p, t)
    fixed = [prefix.nth(i) for i in range(degree)]
    T = sum(v * t**i for i, v in enumerate(fixed))
    ends = [p + rat(v[0]) * t**degree for v in ia.endpoints(P.interval_coeffs)]
    left, right = (rat(v[0]) for v in ia.endpoints(X))
    if not left < 0 < right:
        raise ValueError("Zero must be interior to the offset interval")
    clip = [] if Y is None else list(map(rat, ia.endpoints(Y)))
    levels = [sp.S.Zero, *clip]
    cuts = {left, sp.S.Zero, right}

    def add_roots(expr):
        poly = sp.Poly(expr, t)
        if poly.degree() > 0:
            cuts.update(r for r in poly.real_roots() if left < r < right)

    for y in ends:
        add_roots(y.diff(t))  # range of the incoming polynomial
        for level in levels:
            add_roots(y - level)
    for y in [*ends, *levels]:
        residue = (y * y - T).expand()
        add_roots(t * residue.diff(t) - degree * residue)

    def active(x):
        low, high = sorted(ends, key=lambda y: y.subs(t, x))
        if clip:
            low = max(low, clip[0], key=lambda y: y.subs(t, x))
            high = min(high, clip[1], key=lambda y: y.subs(t, x))
        if low.subs(t, x) > high.subs(t, x):
            raise ValueError("Empty admitted slice")
        branches = [low, high]
        if low.subs(t, x) <= 0 <= high.subs(t, x):
            branches.append(sp.S.Zero)
        return branches

    values, image = [], []
    ordered = sorted(cuts)
    for x in ordered:
        for y in active(x):
            val = y.subs(t, x) ** 2
            image.append(val)
            if x:
                values.append((val - T.subs(t, x)) / x**degree)
    zero = ordered.index(0)
    for neighbor in (ordered[zero - 1], ordered[zero + 1]):
        for y in active(neighbor / 2):
            values.append(sp.Poly(y * y, t).nth(degree))
    return _result(fixed, [min(values)], [max(values)], [min(image), max(image)], 1)


def scalar_composer(outer):
    ref = activation(outer)
    if outer == "ipow":
        return scalar_square

    def compose(P, X, Y):
        if (P.dim, P.num_real_coeffs, P.num_interval_coeffs, P.data_shape) != (1, 2, 1, ()):
            raise ValueError("Expected a complete scalar quadratic")
        c, s = map(float, P.real_coeffs)
        left, right = (float(x[0]) for x in ia.endpoints(X))
        A = [float(x[0]) for x in ia.endpoints(P.interval_coeffs)]
        clip = [] if Y is None else list(map(float, ia.endpoints(Y)))
        lower, upper, img = scalar_line(ref, c, s, A, left, right, clip)
        with mp.workdps(75):
            k, m, *_ = ref.coefficients(mp.mpf(c))
            return _result([k, m * s], [lower], [upper], img, 1)

    return compose


def _quadratic_data(P, X):
    axes, pairs = quadratic_layout(P.dim)
    if (P.num_real_coeffs, P.num_interval_coeffs, P.data_shape) != (1 + P.dim, len(pairs), ()):
        raise ValueError("Expected a complete quadratic with scalar output")
    left, h = map(np.asarray, ia.endpoints(X))
    if not np.all(left == -h) or not np.all(h > 0):
        raise ValueError("Expected a centered rectangle with positive radii")
    s = np.empty(P.dim)
    s[list(axes)] = P.real_coeffs[1:]
    i, j = np.asarray(pairs).T
    scale = h[i] * h[j]
    return (
        float(P.real_coeffs[0]),
        s * h,
        np.array(ia.endpoints(P.interval_coeffs)) * scale,
        i,
        j,
        scale,
    )


def _square_lines(c, slope, low, high):
    """Exact quadratic square hull on |t|<=1 in real arithmetic.

    Minimize 2ca+(s+at)^2 in t first. The remaining piecewise quadratic
    in a has knots at +-abs(s) and stationary points at +-abs(s)-c.
    The maximum is convex in a and attained at an endpoint.
    """
    s = abs(slope)
    lower = np.full_like(s, np.inf)
    upper = np.maximum(2 * c * low + (s + abs(low)) ** 2, 2 * c * high + (s + abs(high)) ** 2)
    for candidate in (low, high, -s, s, -s - c, s - c):
        a = np.clip(candidate, low, high)
        lower = np.minimum(lower, 2 * c * a + np.maximum(0, s - abs(a)) ** 2)
    return lower, upper


def _direction_net(P, X, Y, divisions, outer):
    """Finite-direction LP in normalized coordinates and an all-direction repair."""
    c, s, A, i, j, scale = _quadratic_data(P, X)
    if divisions < 1 or type(divisions) is not int:
        raise ValueError("divisions must be a positive integer")
    grid = np.arange(-divisions, divisions + 1) / divisions
    # Positive faces suffice since each line also covers its antipode.
    directions = []
    for axis in range(P.dim):
        for free in product(grid, repeat=P.dim - 1):
            directions.append((*free[:axis], 1.0, *free[axis:]))
    v = np.unique(directions, axis=0)
    mon = v[:, i] * v[:, j]
    pos, neg = np.maximum(mon, 0), np.minimum(mon, 0)
    slopes, amin, amax = v @ s, pos @ A[0] + neg @ A[1], neg @ A[0] + pos @ A[1]
    ref = activation(outer)
    if outer == "ipow":
        line_lo, line_hi = _square_lines(c, slopes, amin, amax)
    else:
        hulls = [
            scalar_line(ref, c, float(sv), (al, au), -1, 1, [])[:2]
            for sv, al, au in zip(slopes, amin, amax, strict=True)
        ]
        line_lo, line_hi = np.asarray(hulls, dtype=float).T
    # The paper's finite-net coverage argument assumes unclipped witnesses.
    # Fit the supplied slices, then account for the full-box residual at the grid
    # nodes in the smooth interpolation bound used between them.
    full_lo, full_hi = line_lo, line_hi
    if Y is not None:
        clip = tuple(map(float, ia.endpoints(Y)))
        clipped = []
        unit = Interval(jnp.array([-1.0]), jnp.array([1.0]))
        for sv, al, au in zip(slopes, amin, amax, strict=True):
            if outer != "ipow":
                clipped.append(scalar_line(ref, c, float(sv), (al, au), -1, 1, clip)[:2])
            else:
                line = MixedIntervalPolynomial(
                    jnp.array([c, sv]), Interval(jnp.array([al]), jnp.array([au])), dim=1
                )
                coeff = scalar_square(line, unit, Y)[0].interval_coeffs
                clipped.append((float(coeff.lower[0]), float(coeff.upper[0])))
        line_lo, line_hi = np.asarray(clipped, dtype=float).T
    n = len(i)
    constraints = np.block([[pos, neg], [-neg, -pos], [np.eye(n), -np.eye(n)]])
    targets = np.r_[line_lo, -line_hi, np.zeros(n)]
    lp = linprog(
        np.r_[-np.ones(n), np.ones(n)],
        A_ub=constraints,
        b_ub=targets,
        bounds=(None, None),
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    lower, upper = lp.x.reshape(2, n).copy()
    upper = np.maximum(lower, upper)
    miss = max(
        0.0, np.max(constraints[: 2 * len(v)] @ np.r_[lower, upper] - np.r_[full_lo, -full_hi])
    )

    # Multilinearly interpolate directional constraint residuals on each face cell.
    # For frozen coefficients and t, R(v)=2c a(v)+(s.v+t a(v))^2.
    # Each endpoint of the output is polynomial on this sign-constant cell.
    # Tensor linear interpolation error <= step^2/8 * sum of pure Hessian bounds.
    mag = abs(A).max(axis=0)
    pure = i == j
    natural = abs(s).sum() + mag.sum()
    yl, yu = c - natural, c + natural
    if Y is not None:
        hint_lo, hint_hi = map(float, ia.endpoints(Y))
        yl, yu = max(yl, hint_lo), min(yu, hint_hi)
    crosses_knot = kink(ref) and abs(c) <= natural
    if outer == "ipow":
        slopes = np.bincount(i, mag, minlength=P.dim) + np.bincount(j, mag, minlength=P.dim)
        curvature = 2 * (abs(s) + slopes) ** 2
        curvature[i[pure]] += 4 * (abs(c) + natural) * mag[pure]
        prefix = np.r_[c * c, 2 * c * np.asarray(P.real_coeffs[1:])]
        image = _square_range(yl, yu)
    else:
        # For F=f(q), the quotient is the integral of (1-u) D²F(utv)[v,v] du.
        # Integrate the second directional partial of this expression termwise.
        with mp.workdps(75):
            x = mp.mpf(c)
            k, m, *_ = ref.coefficients(x)
            prefix = [k, *(m * float(x) for x in P.real_coeffs[1:])]
            image = derivative_range(ref, 0, mp.mpf(yl), mp.mpf(yu))
            if not crosses_knot:
                f1, f2, f3, f4 = derivative_bounds(ref, x - natural, x + natural)
                L, Q = abs(s).sum() + 2 * mag.sum(), 2 * mag.sum()
                M2 = f2 * L**2 + f1 * Q
                M3 = f3 * L**3 + 3 * f2 * L * Q
                M4 = f4 * L**4 + 6 * f3 * L**2 * Q + 3 * f2 * Q**2
                curvature = np.full(P.dim, M2 + 2 * M3 / 3 + M4 / 12)
    size = np.maximum(abs(lower), abs(upper))
    if crosses_knot:
        # In a cell, |partial_i a(v)| is bounded by the monomial slope sum.
        # A slope change requires |t| >= |c|/natural. The kink therefore
        # contributes at most (1-lambda)*|s_i|*natural/|c| to |partial_i R|.
        # At c=s=0, positive homogeneity gives R(v,t)=f(a(v)).
        weights = size + mag
        lipschitz = np.bincount(i, weights, minlength=P.dim) + np.bincount(
            j, weights, minlength=P.dim
        )
        if c:
            lipschitz += (1 - float(ref.coefficients(-1)[1])) * abs(s) * natural / abs(c)
        error_by_axis = lipschitz / (2 * divisions)
    else:
        curvature[i[pure]] += 2 * size[pure]
        error_by_axis = curvature / (8 * divisions**2)
    for row in np.flatnonzero(pure):
        error = miss + sum(error_by_axis[k] for k in range(P.dim) if k != i[row])
        lower[row] -= error
        upper[row] += error
    return _result(prefix, lower / scale, upper / scale, image, P.dim), lp.fun


def on_direction_net(outer, divisions):
    affine = path_composer(outer)

    def compose(P, X, Y):
        if np.all(np.asarray(ia.endpoints(P.interval_coeffs)) == 0):
            return affine(P, X, Y)
        result, _ = _direction_net(P, X, Y, divisions, outer)
        return result

    return compose


def path_composer(outer):
    """Appendix A.2, with sharp affine factor from the same scalar transfer."""
    ref = activation(outer)

    def compose(P, X, Y):
        c, s, A, i, j, scale = _quadratic_data(P, X)
        with mp.workdps(75):
            c = mp.mpf(c)
            k, m, b, _ = ref.coefficients(c)
            H = mp.mpf(float(abs(s).sum()))
            if kink(ref) and not c and H:
                raise ValueError("Transverse center crossing has no common linear Taylor prefix")
            V = [c - H, c + H]
            rad = abs(A).max(axis=0).sum()
            U = [V[0] - rad, V[1] + rad]
            if Y is not None:
                yl, yu = map(float, ia.endpoints(Y))
                U = [max(U[0], yl), min(U[1], yu)]
            image = derivative_range(ref, 0, *U)
            D = derivative_range(ref, 1, min(V[0], U[0]), max(V[1], U[1]))
            if ref.name == "reciprocal":
                # f[v,u] = -1/(v*u), for v and u on one nonzero branch.
                secants = [-1 / (v * u) for v in V for u in U]
                D = min(secants), max(secants)
            B = scalar_line(ref, c, 1, (0, 0), -H, H)[:2] if H else (b, b)
            rows = []
            for n, weight in enumerate(s[i] * s[j] * np.where(i == j, 1, 2)):
                path = [d * a for d in D for a in A[:, n]]
                curve = [weight * b for b in B]
                rows.append(
                    ((min(path) + min(curve)) / scale[n], (max(path) + max(curve)) / scale[n])
                )
            lo, hi = zip(*rows, strict=True)
            return _result([k, *(m * float(x) for x in P.real_coeffs[1:])], lo, hi, image, P.dim)

    return compose


def _check(P, X, Y, outer, out):
    """Native JAX endpoint witnesses, including y=0 for square. Return worst output miss."""
    degree = P.degree
    (exps,) = dim_degree_to_exponents((P.dim, degree))
    axes = [
        np.linspace(l, u, 33 if P.dim > 1 else 513) for l, u in zip(X.lower, X.upper, strict=True)
    ]
    z = np.array(list(product(*axes)))
    mon = jnp.prod(jnp.asarray(z)[:, None, :] ** exps, axis=-1)

    def evaluate(poly):
        fixed = mon[:, : poly.num_real_coeffs] @ poly.real_coeffs
        top = mon[:, poly.num_real_coeffs :]
        x, y = top * poly.interval_coeffs.lower, top * poly.interval_coeffs.upper
        return fixed + jnp.minimum(x, y).sum(-1), fixed + jnp.maximum(x, y).sum(-1)

    lo, hi = evaluate(P)
    if Y is not None:
        lo, hi = jnp.maximum(lo, Y.lower), jnp.minimum(hi, Y.upper)
        assert jnp.all(lo <= hi)
    native = activation(outer).native
    a, b = evaluate(out)
    miss = []
    turns = (
        [0.0] if outer == "ipow" else levels(activation(outer), 0, float(lo.min()), float(hi.max()))
    )
    for arg in (lo, hi, *(jnp.clip(float(v), lo, hi) for v in turns)):
        truth = native(arg)
        err = np.maximum(0, np.maximum(a - truth, truth - b))
        with np.errstate(divide="ignore", invalid="ignore"):
            miss.append(
                (
                    err.max(),
                    np.max(err / np.maximum(np.abs(truth), np.finfo(float).tiny)),
                    np.max(err / np.maximum(np.abs(np.spacing(truth)), np.nextafter(0.0, 1.0))),
                )
            )
    return np.max(miss, axis=0)


@cache
def _repository_compose(outer, name):
    ref = activation(outer)

    def compose(P, X, Y):
        arithmetic = TaylorEnclosureArithmetic(
            P.degree, X, composition_algorithm=name
        )
        if outer.startswith("squareplus") or kink(ref):
            # Real-algebraic decomposition into the repo's registered square
            # and square-root providers: alpha*y + beta*sqrt(y^2+tau^2).
            tau = float(outer.partition(":")[2] or 2.0) if not kink(ref) else 0.0
            slope = float(ref.coefficients(-1)[1]) if kink(ref) else 0.0
            alpha, beta = (1 + slope) / 2, (1 - slope) / 2

            def constant(x):
                return MixedIntervalPolynomial(jnp.array([x]), P.interval_coeffs[:0], dim=P.dim)

            def element(spec, poly, hint):
                return arithmetic.get_elementwise_fun(
                    spec.primitive, params=spec.params, return_intermediate=True
                )(poly, hint)

            squared = element(activation("ipow"), P, Y)
            shifted = (
                arithmetic.add(squared.enclosure, constant(tau**2)) if tau else squared.enclosure
            )
            hint = ia.add(squared.trust_region, tau**2) if tau else squared.trust_region
            root = element(activation("sqrt"), shifted, hint)
            poly = arithmetic.add(
                arithmetic.multiply(constant(alpha), P),
                arithmetic.multiply(constant(beta), root.enclosure),
            )
            arg_range = arithmetic.value_range(P) if Y is None else Y
            return IntermediateEnclosure(
                poly, ia.add(ia.multiply(alpha, arg_range), ia.multiply(beta, root.trust_region))
            )
        return arithmetic.get_elementwise_fun(
            ref.primitive, params=ref.params, return_intermediate=True
        )(P, Y)

    return jax.jit(compose)


def main():
    jax.config.update("jax_enable_x64", True)

    def interval(lo, hi):
        return Interval(jnp.asarray(lo, dtype=float), jnp.asarray(hi, dtype=float))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "original", "remaining"], default="all")
    parser.add_argument("--activation", help="Run the cases for a single activation")
    parser.add_argument("--method", help="Run one method, e.g. sharp, net64, or specialized")
    args = parser.parse_args()
    # Mixed terms follow the repository's graded lexicographic storage order.
    cases = [
        ("square-paper", "ipow", [0, 1], [1], [1], [1], None),
        ("square-clipped", "ipow", [0, 1], [-1], [1], [1], [-1, 1]),
        ("square-cubic", "ipow", [1, -0.5, 0.25], [-0.5], [0.25], [0.5], None),
        ("softplus-paper", "softplus", [0, 0], [-1], [2], [1], None),
        ("softplus-turn", "softplus", [0.5, -2], [-0.75], [0.25], [0.75], None),
        ("softplus-clipped", "softplus", [0, 0], [-1], [2], [1], [-0.5, 0.5]),
        ("softplus-affine", "softplus", [0, -2, 1], [0] * 3, [0] * 3, [0.5, 0.25], None),
        ("softplus-xy", "softplus", [0, -2, 1], [0, -0.5, 0], [0, 1, 0], [0.5, 0.25], None),
        ("square-xy", "ipow", [0, -2, 1], [0, -0.5, 0], [0, 1, 0], [0.5, 0.25], None),
        (
            "square-3d",
            "ipow",
            [0.5, -0.5, 1, 2],
            [0, -0.5, 0, 0, 0.25, 0],
            [0, 0.5, 0, 0, 0.5, 0],
            [0.25, 0.5, 0.25],
            None,
        ),
    ]
    if args.suite == "remaining":
        cases = []
    if args.suite != "original":
        for outer in (
            "sigmoid",
            "tanh",
            "sin",
            "cos",
            "gelu",
            "swish",
            "squareplus",
            "leaky_relu",
            "relu",
            "exp",
            "log",
            "reciprocal",
            "sqrt",
            "rsqrt",
            "cbrt",
            "power:2.5",
            "power:-2.5",
        ):
            positive = outer in ("log", "reciprocal", "sqrt", "rsqrt", "cbrt") or outer.startswith(
                "power:"
            )
            c = (
                2.0
                if positive
                else ({"sin": 1.5, "cos": 0.25, "gelu": -0.625, "swish": -1.0}.get(outer, 0.5))
            )
            cases.extend(
                [
                    (outer + "-scalar", outer, [c, 1.25], [-0.75], [0.5], [0.75], None),
                    (outer + "-xy", outer, [c, -2, 1], [0, -0.5, 0], [0, 1, 0], [0.5, 0.25], None),
                ]
            )
        cases.extend(
            [
                ("sin-clipped", "sin", [1.5, 0.25], [-2], [2], [1], [1.375, 1.625]),
                ("reciprocal-negative", "reciprocal", [-2, 1.25], [-0.75], [0.5], [0.75], None),
                ("relu-tangent", "relu", [0, 0], [-1], [2], [1], None),
                (
                    "gelu-3d",
                    "gelu",
                    [-0.625, -0.5, 1, 2],
                    [0, -0.5, 0, 0, 0.25, 0],
                    [0, 0.5, 0, 0, 0.5, 0],
                    [0.25, 0.5, 0.25],
                    None,
                ),
            ]
        )
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "case",
            "method",
            "worst_pointwise_width",
            "relaxed_lp_width",
            "max_abs_miss",
            "max_rel_miss",
            "max_output_ulp_miss",
            "max_prefix_ulp_difference",
        ]
    )
    for label, outer, fixed, lo, hi, h, supplied in cases:
        if args.activation and outer != args.activation:
            continue
        dim = len(h)
        P = MixedIntervalPolynomial(jnp.array(fixed, dtype=float), interval(lo, hi), dim=dim)
        X = interval(-np.array(h), h)
        Y = None if supplied is None else interval(*supplied)
        exps = dim_degree_to_exponents((dim, P.degree))[0][P.num_real_coeffs :]
        weights = np.prod(np.array(h) ** exps, axis=1)
        if dim == 1:
            methods = [("sharp", scalar_composer(outer))]
        elif outer != "ipow":
            methods = [("path", path_composer(outer))]
            if any(lo) or any(hi):
                methods.extend(
                    (f"net{n}", on_direction_net(outer, n))
                    for n in (
                        (4, 16) if outer == "softplus" else ((8, 16) if dim == 3 else (16, 64))
                    )
                )
        else:
            methods = [
                (f"net{n}", on_direction_net(outer, n))
                for n in ((4, 16, 64) if dim == 2 else (4, 16))
            ]
        baselines = [("generic", None), ("specialized", None)]
        for name, prototype in [*methods, *baselines]:
            composite = not prototype and (
                kink(activation(outer)) or outer.startswith("squareplus")
            )
            method = "composite-" + name if composite else name
            if args.method and args.method not in (name, method):
                continue
            objective = ""
            if prototype:
                if name.startswith("net"):
                    (out, _), objective = _direction_net(P, X, Y, int(name[3:]), outer)
                else:
                    out, _ = prototype(P, X, Y)
                jax.block_until_ready(out)
            else:
                apply = _repository_compose(outer, name)
                result = apply(P, X, Y)
                out = result.enclosure
            native = activation(outer).native
            c = P.real_coeffs[0]
            value, slope = jax.jvp(native, (c,), (jnp.ones_like(c),))
            prefix = [value, *(slope * P.real_coeffs[1 : dim + 1])]
            if P.degree == 3:
                # Scalar cubic case in this experiment.
                grad = jax.jacfwd(native)
                _, curvature = jax.jvp(grad, (c,), (jnp.ones_like(c),))
                prefix.append(slope * P.real_coeffs[2] + curvature * P.real_coeffs[1] ** 2 / 2)
            prefix = np.asarray(prefix)
            prefix_error = np.max(
                np.abs(np.asarray(out.real_coeffs) - prefix)
                / np.maximum(np.abs(np.spacing(prefix)), np.nextafter(0.0, 1.0))
            )
            a, b = map(np.asarray, ia.endpoints(out.interval_coeffs))
            width = weights @ (b - a)
            miss = _check(P, X, Y, outer, out)
            writer.writerow(
                [
                    label,
                    method,
                    width,
                    objective,
                    *miss,
                    prefix_error,
                ]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
