#pragma once

#include "jnp/composition/parts.hpp"
#include "jnp/composition/shared_bounds.hpp"

namespace jnp::concepts {

template <class P>
concept SharedPathPrimitive =
    PathPrimitive<P> &&
    requires(typename P::Scalar c, typename P::Scalar slope, Interval<typename P::Scalar> v,
             Interval<typename P::Scalar> u, const comp::shared::Input<typename P::Scalar> &input) {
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

template <Scalar T> struct Fit {
    Interval<T> xx, yy;
    T xy;
};

template <Scalar T> JNP_HD JNP_FORCEINLINE Fit<T> fit(const Input<T> &q, T p, Bounds<T> bounds) {
    const auto [alpha, curve, left, right] = bounds;
    const auto [m, M] = curve;
    const T gx = q.gx, gy = q.gy, v = gx * gy;
    const T a = q.xx.mid - alpha * (gx * gx), d = q.yy.mid - alpha * (gy * gy),
            b = q.xy.mid - alpha * v;
    // Transfer the mixed uncertainty once using 2|xy| <= x^2+y^2.
    const T radius = q.xy.radius, sa = q.xx.radius + radius, sb = q.yy.radius + radius;
    const T norm = (gx * gx + gy * gy) * T(.5);
    const auto upper = Arc<T>::make(a + sa, d + sb, b, (right.upper - left.upper) * T(.5),
                                    (right.upper + left.upper) * T(.5), 0, M * v);
    const auto lower = Arc<T>::make(a - sa, d - sb, b, (left.lower - right.lower) * T(.5),
                                    (left.lower + right.lower) * T(.5), -m * norm, -m * v);
    // Start at the center of the upper mixed interval, excluding p*q.xy.
    const auto support = [&](T x) { return math::fmax(-left.upper * x, right.upper * x); };
    const T start = M * v + (support(radius + b) - support(radius - b)) * T(.5);
    const auto [shift, t] = choose(upper, lower, start);
    const auto top = complete(sa + a, sb + d, M * v - shift, b, -left.upper, right.upper);
    const auto bot =
        complete(sa - a, sb - d, t * m * v - shift, b, -t * left.lower, t * right.lower);
    // Restore p*alpha*s^2 after fitting the residual. Only the residual
    // entries need to stay live across the correlation search.
    const auto diagonal = [&](T mid, T rad, T g, T lo, T hi) {
        // Round the tangent and the following sums outward, especially
        // when the tangent and the curvature nearly cancel.
        const Interval<T> tangent{interval::mul_raw<false>(mid - rad, p),
                                  interval::mul_raw<true>(mid + rad, p)};
        const auto base = interval::add(tangent, {t * m * g * g, M * g * g});
        const auto covered = interval::add(base, {-lo, hi});
        return interval::add(covered, Interval<T>::point(p * alpha * (g * g)));
    };
    return {diagonal(a, sa, gx, bot.x, top.x), diagonal(d, sb, gy, bot.y, top.y),
            p * b + shift + p * alpha * v};
}

template <class Prim, Form F, Scalar T>
JNP_HD JNP_FORCEINLINE Vec<Interval<T>, 3> transfer(const Prepared<T, 2, 2> &parts, T p) {
    constexpr QuadraticLayout<2> layout{};
    const T c = parts.r[0];
    const auto v = include_center(c, parts.V);
    const Vec<T, 2> h{{axis_extent(parts.X[0]), axis_extent(parts.X[1])}};
    const T gx = h[0] * parts.r[detail::gradient_row<2, 0>()],
            gy = h[1] * parts.r[detail::gradient_row<2, 1>()];
    const auto result = [&]() -> Fit<T> {
        if constexpr (F == Form::Affine) {
            // With q=0 both support arcs are lines. The upper endpoint
            // sets the mixed entry and the lower side pays its discrepancy.
            const auto [m, M] = Prim::path_convex_curve(Prim::template top_coeff<2>(c, v));
            const T cross = gx * gy;
            const T cost = math::fabs(m * cross - M * cross);
            return {{interval::add_endpoint<false>(m * gx * gx, -cost), M * gx * gx},
                    {interval::add_endpoint<false>(m * gy * gy, -cost), M * gy * gy},
                    M * cross};
        } else {
            Input<T> q{gx, gy, {}, {}, {}};
            const auto read = [&]<usize K>() {
                constexpr int i = layout.pair_a[K], j = layout.pair_b[K];
                const T factor = h[i] * h[j] * (i == j ? T(.5) : T(.25));
                const auto [lo, hi] = parts.a[K];
                auto &entry = i != j ? q.xy : (i == 0 ? q.xx : q.yy);
                entry = {factor * (hi + lo), factor * (hi - lo)};
            };
            [&]<usize... K>(index_sequence<K...>) {
                (read.template operator()<K>(), ...);
            }(make_index_sequence<3>{});
            return fit(q, p, Prim::shared_bounds(c, p, v, parts.U, q));
        }
    }();
    Vec<Interval<T>, 3> out{};
    const auto write = [&]<usize K>() {
        constexpr int i = layout.pair_a[K], j = layout.pair_b[K];
        const T scale = h[i] * h[j];
        if (scale == 0)
            out[K] = Interval<T>::point(0);
        else if constexpr (i == j) {
            const auto square = i == 0 ? result.xx : result.yy;
            out[K] = {square.lo / scale, square.hi / scale};
        } else
            out[K] = Interval<T>::point(2 * result.xy / scale);
    };
    [&]<usize... K>(index_sequence<K...>) {
        (write.template operator()<K>(), ...);
    }(make_index_sequence<3>{});
    return out;
}

} // namespace jnp::comp::shared

namespace jnp::algo {

struct SharedPath {
    template <class Prim, Scalar T, Form F>
        requires concepts::SharedPathPrimitive<Prim> && same_as<T, typename Prim::Scalar>
    JNP_HD JNP_FORCEINLINE static ComposeResult<T, 2, 2>
    compose(const Enclosure<T, 2, 2, F> &P, const Box<T, 2> &X, Interval<T> Y) {
        const auto parts = comp::prepare_parts(P, X, Y);
        const auto jet = Prim::template native_jet<2>(parts.r[0]);
        const auto top = comp::shared::transfer<Prim, F>(parts, jet.coeffs[1]);
        const Enclosure<T, 2, 2> out{comp::assemble_fixed<T, 2>(parts.r, jet), top};
        return {out, comp::output_range<Prim>(out, X, parts.U)};
    }
};

} // namespace jnp::algo
