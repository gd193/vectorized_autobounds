#pragma once

#include "jnp/math/root_finding.hpp"

namespace jnp::comp::gate {

// Extremize (f(q(t)) - f(c) - t*s*f'(c))/t^2 over the admitted box
// for each quadratic endpoint q(t) = c + t*(s + a*t).
struct GateQuery {
    float c, s, al, au, l, u, yl, yu;
};
struct GatePolicy {
    static constexpr Inline root = Inline::Force, eval = Inline::No, partition_end = Inline::No,
                            level = Inline::No;
};
template <class State> JNP_HD JNP_FORCEINLINE float fprime(State p) {
    return p.base + p.tail_slope;
}

template <class Activation, class Policy = GatePolicy> struct GateSearch : Activation {
    using T = float;
    using Query = GateQuery;
    using State = typename Activation::State;
    using Level = Dispatch<Policy::level, Activation::level>;
    using Activation::centered_residual;
    using Activation::constant_coefficient;
    using Activation::near_center;
    using Activation::ratio;
    using Activation::root_sqrt;
    using Activation::state;
    using Activation::tailgate;
    using AtNumeratorDerivative = Dispatch<Policy::eval, Activation::at_numerator_derivative>;
    using AtFirstDerivative = Dispatch<Policy::eval, Activation::at_first_derivative>;
    using AtCoefficient = Dispatch<Policy::eval, Activation::at_coefficient>;
    enum Residual {
        first_derivative = 1,
        numerator_derivative,
        curvature_level,
        centered_stationary
    };

    JNP_HD JNP_FORCEINLINE static T residual(int kind, State p, T x) {
        if (kind == curvature_level)
            return Level::call(p, x);
        if (kind == centered_stationary)
            return centered_residual(p, x);
        if (kind == first_derivative)
            return AtFirstDerivative::call(p, x);
        return AtNumeratorDerivative::call(p, x);
    }
    JNP_HD JNP_FORCEINLINE static T root_impl(int kind, State p, T l, T r, T fl, T fr) {
        const auto evaluate = [=](T x) { return residual(kind, p, x); };
        return math::illinois_root<40, 16>(evaluate, l, r, fl, fr);
    }
    using Root = Dispatch<Policy::root, root_impl>;
    JNP_HD JNP_FORCEINLINE static void include_moving_point(Hull<float> &out, Query q, State p,
                                                          T t) {
        if (t != 0 && q.l <= t && t <= q.u) {
            T d = math::disp(p.s, p.a, t);
            if (q.yl - q.c <= d && d <= q.yu - q.c)
                out.add(AtCoefficient::call(p, t));
        }
    }
    JNP_HD JNP_FORCEINLINE static void level_preimages(State p, T d, T &x, T &y) {
        x = y = pos_inf<float>();
        if (p.a == 0) {
            if (p.s != 0)
                x = math::fast_div(d, p.s);
            return;
        }
        if (d == 0) {
            x = 0;
            y = math::fast_div(-p.s, p.a);
            return;
        }
        T disc = math::fma(4 * p.a, d, p.s * p.s);
        if (disc >= 0) {
            T k = (p.s + math::copysign(root_sqrt(disc), p.s)) / 2;
            x = math::fast_div(d, k);
            y = math::fast_div(-k, p.a);
        }
    }
    JNP_HD JNP_FORCEINLINE static void nextcut(T &u, T l, T cut) {
        if (cut > l)
            u = math::fmin(u, cut);
    }
    // N'' has one sign on [l,u]. Split at the sole possible zero of N',
    // then isolate a zero of N on each monotone piece.
    JNP_HD JNP_FORCEINLINE static void refine_segment(Query q, State p, Hull<float> &out, T l,
                                                     T r, T yl, T yr, T gl, T gr) {
        T cut = r;
        if (math::crosses(gl, gr)) {
            T target;
            if (p.a == 0) {
                constexpr T alpha = T(Activation::inflection), beta = T(Activation::hessian_turn);
                T mid = yl / 2 + yr / 2;
                target = mid < -alpha ? -beta : mid > alpha ? beta : T(0);
            } else if (yl < yr)
                target = Root::call(curvature_level, p, yl, yr, gl, gr);
            else
                target = Root::call(curvature_level, p, yr, yl, gr, gl);
            T x, y;
            level_preimages(p, target - p.c, x, y);
            nextcut(cut, l, x);
            nextcut(cut, l, y);
        }
        for (int i = 0; i < 2; ++i) {
            T left = i ? cut : l, right = i ? r : cut;
            math::refine_monotone<true>(
                left, right, [=](int n, float x) { return residual(n, p, x); },
                [=](int n, float a, float b, float fa, float fb) {
                    return Root::call(n, p, a, b, fa, fb);
                },
                [&](float x) { include_moving_point(out, q, p, x); });
        }
    }
    JNP_HD JNP_FORCEINLINE static bool screen_segment(Query q, State p, Hull<float> &out, T l,
                                                     T r, T mid, T h, T yl, T yr, T gl, T gr) {
        if (h == 0.0f || gl == 0.0f || gr == 0.0f)
            return false;
        bool bend = math::crosses(gl, gr), center = (l == 0 || r == 0);
        if (!bend && center)
            return true;
        T vl = AtFirstDerivative::call(p, l), vr = AtFirstDerivative::call(p, r);
        if (vl == 0.0f || vr == 0.0f)
            return false;
        bool crossing = math::crosses(vl, vr);
        bool Nleft = math::signbit(mid) ^ math::signbit(vl);
        bool Nsecond_left = (math::signbit(mid) != math::signbit(h)) != math::signbit(gl);
        // A center endpoint supplies a double zero of N. Otherwise count
        // possible crossings of N' and N using the endpoint derivative signs.
        bool unique = center || (!bend && crossing) || (crossing && Nleft != Nsecond_left);
        if (!unique && !bend && Nleft != Nsecond_left)
            return true;
        if (!unique) {
            T dl = AtNumeratorDerivative::call(p, l), dr = AtNumeratorDerivative::call(p, r);
            if (dl == 0.0f || dr == 0.0f)
                return false;
            const int derivative_crossings =
                1 + static_cast<int>(bend) - static_cast<int>(math::signbit(dl) == Nsecond_left) -
                static_cast<int>(math::signbit(dr) != (Nsecond_left ^ bend));
            const int k1 = derivative_crossings > 0 ? derivative_crossings : 0;
            const int numerator_crossings =
                k1 + 1 - static_cast<int>(Nleft == math::signbit(dl)) -
                static_cast<int>((Nleft ^ crossing) != math::signbit(dr));
            const int k = numerator_crossings > 0 ? numerator_crossings : 0;
            if (k >= (crossing ? 3 : 2))
                return false;
        }
        if (crossing) {
            bool ismax = vl > 0, upper = p.a == q.au;
            constexpr T minimum = T(Activation::minimum);
            bool useful = q.al == q.au || (upper == ismax ? math::fmax(yl, yr) >= minimum
                                                          : math::fmin(yl, yr) <= minimum);
            T ret = p.a == 0 ? T(0) : math::fast_div(-p.s, p.a);
            if (useful && !(p.a != 0 && l < ret && ret < r && ratio(p, 0) != 0))
                include_moving_point(out, q, p, Root::call(first_derivative, p, l, r, vl, vr));
        }
        return true;
    }
    // Keep the four preimages local to the partition step on SM90.
    JNP_HD JNP_FORCEINLINE static T partition_end_impl(State p, T l, T r) {
        constexpr T alpha = T(Activation::inflection);
        T vertex = p.a != 0 ? math::fast_div(-p.s, 2 * p.a) : T(0);
        T x1, y1, x2, y2;
        level_preimages(p, -alpha - p.c, x1, y1);
        level_preimages(p, alpha - p.c, x2, y2);
        nextcut(r, l, 0);
        nextcut(r, l, vertex);
        nextcut(r, l, x1);
        nextcut(r, l, x2);
        nextcut(r, l, y1);
        nextcut(r, l, y2);
        return r;
    }
    using PartitionEnd = Dispatch<Policy::partition_end, partition_end_impl>;
    JNP_HD JNP_FORCEINLINE static void stationary_points(Query q, State p, Hull<float> &out) {
        // N'' = t*q'(t)*gate_derivative(q(t))*Level::call(p,q(t)). Split at zero,
        // the vertex, and the preimages of the inflections of the activation. On
        // each piece q is monotone and level has at most one sign change.
        T l = q.l;
        while (l < q.u) {
            T r = PartitionEnd::call(p, l, q.u);
            T mid = l / 2 + r / 2;
            T h = math::fma(2 * p.a, mid, p.s);
            T yl = math::fma(l, math::fma(l, p.a, p.s), p.c);
            T yr = math::fma(r, math::fma(r, p.a, p.s), p.c);
            T gl = Level::call(p, yl), gr = Level::call(p, yr);
            if (!screen_segment(q, p, out, l, r, mid, h, yl, yr, gl, gr))
                refine_segment(q, p, out, l, r, yl, yr, gl, gr);
            include_moving_point(out, q, p, r);
            l = r;
        }
    }
    JNP_HD JNP_FORCEINLINE static void branch(Query q, State p, Hull<float> &out) {
        include_moving_point(out, q, p, q.l);
        include_moving_point(out, q, p, q.u);
        math::add_center_limit(out, p.s, p.a, q.al, q.au, q.l, q.u, q.yl, q.yu, q.c, [=](T a) {
            return math::fma(p.s * p.s, ratio(p, 0), a * fprime(p));
        });
        if (p.a != 0)
            include_moving_point(out, q, p, math::fast_div(-p.s, p.a));
        if (p.c == 0) {
            if (p.s != 0 && p.a != 0) {
                T xl = math::fma(math::fast_div(p.a, p.s), q.l, T(1));
                T xu = math::fma(math::fast_div(p.a, p.s), q.u, T(1));
                T x = math::fmax(xl, xu);
                if (x > 1) {
                    constexpr T peak = T(Activation::peak_bound);
                    T k = math::fast_div(p.s * p.s, math::fabs(p.a));
                    T hi = math::fmin(k * x * (x - 1),
                                      math::fmin(math::fast_div(peak, k),
                                                 math::cbrt(math::fast_div(peak * peak, k))));
                    T fhi = residual(centered_stationary, p, hi);
                    if (fhi >= 0) {
                        T d = Root::call(centered_stationary, p, T(0), hi, T(-1), fhi);
                        include_moving_point(
                            out, q, p,
                            math::fast_div(math::copysign(T(1), p.a) * 2 * d,
                                           p.s * (1 + root_sqrt(1 + math::fast_div(4 * d, k)))));
                    }
                }
            }
            return;
        }
        if (p.s != 0 || p.a != 0)
            stationary_points(q, p, out);
    }
    // At a fixed argument level the quotient has just one possible
    // interior stationary point. Include it only if the level is reachable.
    JNP_HD JNP_FORCEINLINE static void include_constant_branch(Query q, State p, Hull<float> &out,
                                                              T d, T t, T difference) {
        if (!math::check_constant_level(q.s, q.al, q.au, q.l, q.u, d, t))
            return;
        T h = math::fast_div(d, t), a = math::fast_div(h - q.s, t);
        if (near_center(p, d))
            out.add(constant_coefficient(p, t, h, a, d, difference));
        else
            out.add(math::fast_div(math::fast_div(difference, t) - p.tail_slope * p.s, t) +
                    p.base * a);
    }
    JNP_HD JNP_FORCEINLINE static Interval<float> compose(GateQuery q) {
        auto out = Hull<float>::empty();
        State p = state(q.c, q.s);
        for (int b = 0; b < 2; b++) {
            if (b && q.al == q.au)
                break;
            p.a = b ? q.au : q.al;
            branch(q, p, out);
        }
        for (int j = 0; j < 3; j++) {
            T y = j == 0 ? q.yl : j == 1 ? q.yu : T(Activation::minimum);
            if (!math::isfinite(y) || y < q.yl || y > q.yu)
                continue;
            T d = y - q.c;
            bool near = near_center(p, d);
            T difference = near ? ratio(p, d) : y * tailgate(y, p.base) - p.tail_value;
            // At the activation minimum the constant and moving quotients have
            // the same derivative (f'(y)=0). A stationary contact is already
            // tested on the constant face. Only clipping levels need switch cuts.
            if (j < 2) {
                for (int b = 0; b < 2; b++) {
                    if (b && q.al == q.au)
                        break;
                    p.a = b ? q.au : q.al;
                    T x, z;
                    level_preimages(p, d, x, z);
                    // At an endpoint preimage the level value equals the moving value.
                    if (q.l <= x && x <= q.u && x != 0)
                        out.add(AtCoefficient::call(p, x));
                    if (q.l <= z && z <= q.u && z != 0)
                        out.add(AtCoefficient::call(p, z));
                }
            }
            include_constant_branch(q, p, out, d, q.l, difference);
            include_constant_branch(q, p, out, d, q.u, difference);
            T change = near ? d * math::fma(d, difference, fprime(p)) : difference + p.base * d;
            T slope = fprime(p) * q.s;
            if (slope != 0) {
                include_constant_branch(q, p, out, d, math::fast_div(2 * change, slope),
                                        difference);
            }
        }
        return out.interval();
    }
};

} // namespace jnp::comp::gate
