#pragma once

#include "jnp/composition/parts.hpp"
#include "jnp/composition/shared_bounds.hpp"

namespace jnp::concepts {

template <class P, int Dim>
concept SharedPathPrimitive =
    PathPrimitive<P> && requires(typename P::Scalar c, typename P::Scalar slope,
                                 Interval<typename P::Scalar> v, Interval<typename P::Scalar> u,
                                 const comp::shared::Input<typename P::Scalar, Dim> &input) {
        {
            P::shared_bounds(c, slope, v, u, input)
        } -> same_as<comp::shared::Bounds<typename P::Scalar>>;
        { P::path_convex_curve(v) } -> same_as<Interval<typename P::Scalar>>;
    };

} // namespace jnp::concepts

namespace jnp::comp::shared {

// Half the support cost of a pair of 2x2 matrices with correlation rho.
// f(rho) = base + slope*rho + scale*sqrt((mean+b*rho)^2+det*(1-rho^2)).
// A semidefinite pair reduces to a line, including the zero pair.
template <Scalar T> struct Arc {
    T base, slope, scale, mean, b, det;

    JNP_HD JNP_FORCEINLINE static Arc make(T a, T d, T mixed, T center, T radius, T fixed,
                                           T cross) {
        const T x = (a + d) * T(.5), k = math::fmax(T(0), mixed * mixed - a * d);
        if (k == 0) {
            center += x < 0 ? -radius : radius;
            radius = 0;
        }
        return {fixed + center * x, cross + center * mixed, radius, x, mixed, k};
    }

    // For the lower side retain the tangent whenever f >= 0.
    template <bool lower> JNP_HD JNP_FORCEINLINE T derivative(T rho, T slack) const {
        const T x = mean + b * rho, square = x * x + det * slack;
        const T numerator = b * x - det * rho;
        T rate;
#if defined(__CUDA_ARCH__)
        if constexpr (same_as<T, float>)
            rate = square > 0 ? numerator * ::rsqrtf(square) : T(0);
        else
#endif
            rate = square > 0 ? numerator / math::sqrt(square) : T(0);
        const T value = slope + scale * rate;
        if constexpr (lower) {
            const T line = base + slope * rho;
            return line < 0 && line * line > scale * scale * square ? value : T(0);
        }
        return value;
    }

    // Minimize max_r [t*f(r) + z*r] over 0 <= t <= 1. Start at the
    // endpoint favored by z and move inward to the first zero of f.
    JNP_HD JNP_FORCEINLINE T weight(T z) const {
        const T sign = z < 0 ? T(-1) : T(1);
        const T delta = sign * slope, a = base + delta;
        const T v = sign * b, x = mean + v;
        if (a + scale * math::fabs(x) >= 0)
            return 0;
        if (scale == 0)
            return base - delta <= 0 ? T(1) : math::fmin(T(1), math::fabs(z) / (-delta));

        // In the inward coordinate w=1-sign*r, the squared equation
        // is C-2*B*w+A*w*w=0. Only its first positive root is relevant.
        const T s = scale * scale;
        const T C = (a + scale * math::fabs(x)) * (a - scale * math::fabs(x));
        const T B = a * delta + s * (det - x * v);
        const T A = delta * delta - s * (v * v - det);
        const T disc = B * B - A * C;
        if (disc <= 0)
            return 1;
        const T D = math::sqrt(disc);
        // Rationalize the numerator on the side that avoids cancellation.
        const T w = B >= 0 ? C / (B + D) : (A < 0 ? (B - D) / A : T(3));
        if (w >= 2)
            return 1;
        return math::fmin(T(1), math::fabs(z) * math::fmax(T(0), delta * w - a) / D);
    }
};

template <Scalar T> struct Choice {
    T shift, weight;
};

// Every derivative comparison also gives an interval containing an
// optimal mixed coefficient. Projection improves the primal objective
// even on the last iteration or at a switch to the tangent.
template <Scalar T>
JNP_HD JNP_FORCEINLINE Choice<T> choose(const Arc<T> &upper, const Arc<T> &lower, T z) {
    T rho = 0, step = T(.5);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 10; ++i) {
        const T slack = (1 - rho) * (1 + rho);
        const T u = upper.template derivative<false>(rho, slack);
        const T l = -lower.template derivative<true>(rho, slack);
        z = math::clamp(z, math::fmin(u, l), math::fmax(u, l));
        rho += u > l ? step : -step;
        step *= T(.5);
    }
    return {z, lower.weight(z)};
}

// At a fixed mixed coefficient choose the minimum-trace diagonal
// dominating the two endpoint matrices with diagonal delta*(a,b)
// and mixed entry v+delta*e. Return the two diagonal increments.
template <Scalar T> struct Squares {
    T x, y;
};
template <Scalar T> JNP_HD JNP_FORCEINLINE Squares<T> complete(T a, T b, T v, T e, T lo, T hi) {
    const T mean = (a + b) * T(.5), diff = (a - b) * T(.5);
    // Endpoint 1 has the higher mean. x measures distance from its center.
    const T s = mean >= 0 ? hi : lo, r = mean >= 0 ? lo : hi;
    const T D = math::fabs((s - r) * diff), gap = (s - r) * mean;
    const T c = math::fabs(v + s * e), f = math::fabs(v + r * e);
    const T B = (D * D + (f - c) * (f + c) - gap * gap) * T(.5);
    const T u = math::fmax(T(0), B - gap * c) * (B + gap * c);
    const T den = D * B + gap * math::sqrt(u + D * D * c * c);
    const T x = den > 0 ? math::fmin(D, u / den) : T(0);
    const T h = s * diff + ((s - r) * diff < 0 ? x : -x);
    const T z = math::fmax(s * mean + math::sqrt(x * x + c * c),
                           r * mean + math::sqrt((D - x) * (D - x) + f * f));
    return {z + h, z - h};
}

template <Scalar T, int Dim> struct Fit {
    Vec<Interval<T>, Dim> diag;
    Vec<T, Input<T, Dim>::pairs> mixed;
};

// max_delta [delta*a + |q + delta*b - z|] = radius + |mid-z|.
template <Scalar T> JNP_HD JNP_FORCEINLINE Entry<T> row(T a, T b, T q, T left, T right) {
    const auto support = [&](T x) { return math::fmax(-left * x, right * x); };
    const T plus = support(a + b), minus = support(a - b);
    return {q + (plus - minus) * T(.5), (plus + minus) * T(.5)};
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> tangent(T mid, T rad, T p) {
    return {interval::mul_raw<false>(mid - rad, p), interval::mul_raw<true>(mid + rad, p)};
}

template <Scalar T>
JNP_HD JNP_FORCEINLINE Fit<T, 2> fit(const Input<T, 2> &q, T p, Bounds<T> bounds) {
    const auto [alpha, curve, left, right] = bounds;
    const auto [m, M] = curve;
    const T gx = q.g[0], gy = q.g[1], v = gx * gy;
    const T a = q.diag[0].mid - alpha * (gx * gx), d = q.diag[1].mid - alpha * (gy * gy),
            b = q.mixed[0].mid - alpha * v;
    // Transfer the mixed uncertainty once using 2|xy| <= x^2+y^2.
    const T radius = q.mixed[0].radius, sa = q.diag[0].radius + radius,
            sb = q.diag[1].radius + radius;
    const T norm = (gx * gx + gy * gy) * T(.5);
    const auto upper = Arc<T>::make(a + sa, d + sb, b, (right.upper - left.upper) * T(.5),
                                    (right.upper + left.upper) * T(.5), 0, M * v);
    const auto lower = Arc<T>::make(a - sa, d - sb, b, (left.lower - right.lower) * T(.5),
                                    (left.lower + right.lower) * T(.5), -m * norm, -m * v);
    // Start at the center of the upper mixed interval, excluding p*q.mixed[0].
    const T start = row(radius, b, M * v, left.upper, right.upper).mid;
    const auto [shift, t] = choose(upper, lower, start);
    const auto top = complete(sa + a, sb + d, M * v - shift, b, -left.upper, right.upper);
    const auto bot =
        complete(sa - a, sb - d, t * m * v - shift, b, -t * left.lower, t * right.lower);
    // Restore p*alpha*s^2 after fitting the residual. Only the residual
    // entries need to stay live across the correlation search.
    const auto diagonal = [&](T mid, T rad, T g, T lo, T hi) {
        // Round the tangent and the following sums outward, especially
        // when the tangent and the curvature nearly cancel.
        const auto base = interval::add(tangent(mid, rad, p), {t * m * g * g, M * g * g});
        const auto covered = interval::add(base, {-lo, hi});
        return interval::add(covered, Interval<T>::point(p * alpha * (g * g)));
    };
    return {{{diagonal(a, sa, gx, bot.x, top.x), diagonal(d, sb, gy, bot.y, top.y)}},
            {{p * b + shift + p * alpha * v}}};
}

// Minimize slope*t + sum max(0,a_k+b_k*t) on [0,1] by finding the
// first breakpoint where the right derivative is nonnegative.
template <Scalar T> struct Blend {
    T slope{};
    Vec<T, 3> knot{}, jump{};

    JNP_HD JNP_FORCEINLINE void add(int k, T a, T b) {
        slope += math::fmin(T(0), b);
        knot[k] = b == 0 ? T(0) : math::clamp(-a / b, T(0), T(1));
        jump[k] = math::fabs(b);
    }

    JNP_HD JNP_FORCEINLINE T minimum() const {
        T best = slope >= 0 ? T(0) : T(1);
        for (int i = 0; i < 3; ++i) {
            T after = slope;
            for (int j = 0; j < 3; ++j)
                after += knot[j] <= knot[i] ? jump[j] : T(0);
            if (after >= 0)
                best = math::fmin(best, knot[i]);
        }
        return best;
    }
};

template <Scalar T>
JNP_HD JNP_FORCEINLINE Fit<T, 3> fit(const Input<T, 3> &q, T p, Bounds<T> bounds) {
    const auto [alpha, curve, left, right] = bounds;
    const auto [m, M] = curve;
    const auto &g = q.g;
    Vec<T, 3> a{}, b{}, upper{}, lower{};
    Blend<T> mix{};
    for (int i = 0; i < 3; ++i) {
        a[i] = q.diag[i].mid - alpha * (g[i] * g[i]);
        const T d = q.diag[i].radius - a[i];
        mix.slope += math::fmax(-left.lower * d, right.lower * d) - m * g[i] * g[i];
    }
    for (int k = 0; k < 3; ++k) {
        const auto [i, j] = pair(k);
        const T v = g[i] * g[j], r = q.mixed[k].radius;
        b[k] = q.mixed[k].mid - alpha * v;
        upper[k] = row(r, b[k], M * v, left.upper, right.upper).mid;
        const auto l = row(r, b[k], m * v, left.lower, right.lower);
        lower[k] = l.mid;
        mix.slope += 2 * (l.radius + l.mid);
        mix.add(k, 4 * upper[k], -4 * l.mid);
    }
    const T t = mix.minimum();
    Fit<T, 3> out{};
    Vec<T, 3> shift{};
    for (int k = 0; k < 3; ++k) {
        const auto [i, j] = pair(k);
        shift[k] = (upper[k] + t * lower[k]) * T(.5);
        out.mixed[k] = p * b[k] + shift[k] + p * alpha * (g[i] * g[j]);
    }

    // Cover one common slope per row. If the three residual edge signs
    // multiply to -1, their smallest magnitude can be removed from every
    // row sum by splitting off a positive semidefinite rank-one matrix.
    const auto cover = [&](T sign, T curvature, T delta) {
        Vec<T, 3> edge{}, cost{};
        for (int k = 0; k < 3; ++k) {
            const auto [i, j] = pair(k);
            edge[k] = sign * (curvature * g[i] * g[j] + delta * b[k] - shift[k]);
        }
        const bool odd = (edge[0] < 0) ^ (edge[1] < 0) ^ (edge[2] < 0);
        const T credit = odd ? math::fmin(math::fabs(edge[0]),
                                          math::fmin(math::fabs(edge[1]), math::fabs(edge[2])))
                             : T(0);
        for (int i = 0; i < 3; ++i) {
            const auto [k, j] = pair(i);
            const T s = sign * a[i] + q.diag[i].radius + q.mixed[k].radius + q.mixed[j].radius;
            cost[i] = sign * curvature * g[i] * g[i] + delta * s + math::fabs(edge[k]) +
                      math::fabs(edge[j]) - credit;
        }
        return cost;
    };
    const auto ul = cover(1, M, -left.upper), ur = cover(1, M, right.upper);
    const auto ll = cover(-1, t * m, -t * left.lower), lr = cover(-1, t * m, t * right.lower);
    for (int i = 0; i < 3; ++i) {
        const auto [k, j] = pair(i);
        const T r = q.diag[i].radius + q.mixed[k].radius + q.mixed[j].radius;
        const auto covered = interval::add(tangent(a[i], r, p),
                                           {-math::fmax(ll[i], lr[i]), math::fmax(ul[i], ur[i])});
        out.diag[i] = interval::add(covered, Interval<T>::point(p * alpha * (g[i] * g[i])));
    }
    return out;
}

template <class Prim, Form F, Scalar T, int Dim>
JNP_HD JNP_FORCEINLINE auto transfer(const Prepared<T, Dim, 2> &parts, T p) {
    constexpr QuadraticLayout<Dim> layout{};
    constexpr int count = MonomialBasis<Dim, 2>::n_top;
    const T c = parts.r[0];
    const auto v = include_center(c, parts.V);
    Vec<T, Dim> h{};
    Input<T, Dim> q{};
    const auto axis = [&]<usize I>() {
        h[I] = axis_extent(parts.X[I]);
        q.g[I] = h[I] * parts.r[detail::gradient_row<Dim, I>()];
    };
    [&]<usize... I>(index_sequence<I...>) {
        (axis.template operator()<I>(), ...);
    }(make_index_sequence<Dim>{});
    if constexpr (F == Form::Taylor) {
        const auto read = [&]<usize K>() {
            constexpr int i = layout.pair_a[K], j = layout.pair_b[K];
            const T factor = h[i] * h[j] * (i == j ? T(.5) : T(.25));
            const auto [lo, hi] = parts.a[K];
            auto &entry = i == j ? q.diag[i] : q.mixed[i + j - 1];
            entry = {factor * (hi + lo), factor * (hi - lo)};
        };
        [&]<usize... K>(index_sequence<K...>) {
            (read.template operator()<K>(), ...);
        }(make_index_sequence<count>{});
    }
    const auto result = [&]() -> Fit<T, Dim> {
        if constexpr (F == Form::Affine) {
            // The minimizing tangent weight is one. In 2D the upper
            // endpoint sets the shared entry. In 3D split the cost evenly.
            const auto [m, M] = Prim::path_convex_curve(Prim::template top_coeff<2>(c, v));
            Fit<T, Dim> out{};
            for (int i = 0; i < Dim; ++i)
                out.diag[i] = {m * q.g[i] * q.g[i], M * q.g[i] * q.g[i]};
            for (int k = 0; k < q.pairs; ++k) {
                const auto [i, j] = pair(k);
                const T cross = q.g[i] * q.g[j], lo = m * cross, hi = M * cross;
                const T z = Dim == 2 ? hi : (lo + hi) * T(.5);
                out.mixed[k] = z;
                const Interval<T> delta{-math::fabs(lo - z), math::fabs(hi - z)};
                out.diag[i] = interval::add(out.diag[i], delta);
                out.diag[j] = interval::add(out.diag[j], delta);
            }
            return out;
        } else
            return fit(q, p, Prim::shared_bounds(c, p, v, parts.U, q));
    }();
    Vec<Interval<T>, count> out{};
    const auto write = [&]<usize K>() {
        constexpr int i = layout.pair_a[K], j = layout.pair_b[K];
        const T scale = h[i] * h[j];
        if (scale == 0)
            out[K] = Interval<T>::point(0);
        else if constexpr (i == j)
            out[K] = {result.diag[i].lo / scale, result.diag[i].hi / scale};
        else
            out[K] = Interval<T>::point(2 * result.mixed[i + j - 1] / scale);
    };
    [&]<usize... K>(index_sequence<K...>) {
        (write.template operator()<K>(), ...);
    }(make_index_sequence<count>{});
    return out;
}

} // namespace jnp::comp::shared

namespace jnp::algo {

struct SharedPath {
    template <class Prim, Scalar T, int Dim, Form F>
        requires(Dim == 2 || Dim == 3) && concepts::SharedPathPrimitive<Prim, Dim> &&
                same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, Dim, 2>
    compose(const Enclosure<T, Dim, 2, F> &P, const Box<T, Dim> &X, Interval<T> Y) {
        const auto parts = comp::prepare_parts(P, X, Y);
        const auto jet = Prim::template native_jet<2>(parts.r[0]);
        const auto top = comp::shared::transfer<Prim, F>(parts, jet.coeffs[1]);
        const Enclosure<T, Dim, 2> out{comp::assemble_fixed<T, Dim>(parts.r, jet), top};
        return {out, comp::output_range<Prim>(out, X, parts.U)};
    }
};

} // namespace jnp::algo
