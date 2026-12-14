#pragma once

#include "jnp/core/config.hpp"
#include "jnp/core/types.hpp"
#include "jnp/math/scalar.hpp"

namespace jnp::math {

template <Scalar T> JNP_HD JNP_FORCEINLINE T disp(T s, T a, T t) { return t * math::fma(a, t, s); }

template <Scalar T> JNP_HD JNP_FORCEINLINE bool crosses(T x, T y) {
    return (x < T(0) && y > T(0)) || (x > T(0) && y < T(0));
}

template <Scalar T>
JNP_HD JNP_FORCEINLINE bool check_constant_level(T s, T al, T au, T l, T r, T d, T t) {
    return t != T(0) && l <= t && t <= r && disp(s, al, t) <= d && d <= disp(s, au, t);
}

template <int Iterations, int Interpolations, Scalar T, class Residual>
JNP_HD JNP_FORCEINLINE T illinois_root(Residual residual, T l, T r, T fl, T fr) {
    int previous = 0;
    for (int i = 0; i < Iterations; ++i) {
        T m = l / T(2) + r / T(2);
        if (i < Interpolations) {
            const T sec = math::fabs(fl) < math::fabs(fr)
                              ? math::fma(fast_div(fl, fl - fr), r - l, l)
                              : math::fma(fast_div(fr, fr - fl), l - r, r);
            if (l < sec && sec < r) {
                m = sec;
            }
        }
        if (m == l || m == r) {
            return m;
        }
        const T v = residual(m);
        if (v == T(0)) {
            return m;
        }

        // Halve the retained endpoint's weight after consecutive replacements.
        if (math::signbit(v) == math::signbit(fl)) {
            l = m;
            fl = v;
            if (previous == 1) {
                fr *= T(0.5);
            }
            previous = 1;
        } else {
            r = m;
            fr = v;
            if (previous == -1) {
                fl *= T(0.5);
            }
            previous = -1;
        }
        if (r - l <= T(4) * machine_eps<T>() * math::fabs(m)) {
            break;
        }
    }
    return l / T(2) + r / T(2);
}

template <int Steps, Scalar T, class Residual>
JNP_HD JNP_FORCEINLINE Interval<T> bisect(Residual residual, T lo, T hi, bool left_positive) {
    int remaining = Steps;
    while (remaining > 0) {
        const T mid = T(0.5) * lo + T(0.5) * hi;
        const bool left = (residual(mid) >= T(0)) == left_positive;
        lo = left ? mid : lo;
        hi = left ? hi : mid;
        --remaining;
    }
    return {lo, hi};
}

// On a piece where N' is monotone, split at its possible zero and isolate zeros of N.
template <bool IncludeEnds, Scalar T, class Eval, class Root, class Include>
JNP_HD JNP_FORCEINLINE void refine_monotone(T l, T r, Eval eval, Root root, Include include) {
    if (!(l < r)) {
        return;
    }
    const T dl = eval(2, l);
    const T dr = eval(2, r);
    const T k = crosses(dl, dr) ? root(2, l, r, dl, dr) : r;
    if (k < r) {
        include(k);
    }
    if constexpr (IncludeEnds) {
        include(r);
    }
    for (int i = 0; i < 2; ++i) {
        const T a = i == 0 ? l : k;
        const T b = i == 0 ? k : r;
        if (a < b) {
            const T fl = eval(1, a);
            const T fr = eval(1, b);
            if (crosses(fl, fr)) {
                include(root(1, a, b, fl, fr));
            } else if constexpr (!IncludeEnds) {
                if (fl == T(0) || fr == T(0)) {
                    include(fl == T(0) ? a : b);
                }
            }
        }
    }
}

// Closure of the feasible a-slices at zero. A flat path can approach
// a clipping boundary only with the corresponding sign of a. A nonzero
// slope admits the entire slice if either side of the box approaches c.
// For a point box the library keeps the unrestricted local Taylor jet.
template <Scalar T>
JNP_HD JNP_FORCEINLINE bool center_limit(T s, T &a, T al, T au, T l, T r, T yl, T yu, T c) {
    const bool flat = s == T(0);
    const bool left = s < T(0);
    const bool feasible =
        flat ? ((yl < c || au >= T(0)) && (c < yu || al <= T(0)))
             : ((l < T(0) && (left ? c < yu : c > yl)) || (r > T(0) && (left ? c > yl : c < yu)));
    if ((feasible || l == r) && yl <= c && c <= yu) {
        if (flat && l != r && ((a < T(0) && yl == c) || (a > T(0) && yu == c))) {
            a = T(0);
        }
        return true;
    }
    return false;
}

template <Scalar T, class Limit>
JNP_HD JNP_FORCEINLINE void add_center_limit(Hull<T> &out, T s, T a, T al, T au, T l, T r, T yl,
                                             T yu, T c, Limit limit) {
    if (center_limit(s, a, al, au, l, r, yl, yu, c)) {
        out.add(limit(a));
    }
}

} // namespace jnp::math
