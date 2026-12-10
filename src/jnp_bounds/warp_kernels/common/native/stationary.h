#pragma once

namespace jnp {
#ifndef __CUDA_ARCH__
// Warp's host compiler supplies these libm operations as Clang builtins.
inline float expm1f(float x) { return __builtin_expm1f(x); }
inline float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
inline float fminf(float x, float y) { return __builtin_fminf(x, y); }
inline float fmaxf(float x, float y) { return __builtin_fmaxf(x, y); }
inline bool signbit(float x) { return __builtin_signbit(x); }
#endif

enum class Inline { Force, Auto, No };

// The function is a compile-time value. Only the selected call boundary
// survives.
template <Inline, auto Fn, class Signature = decltype(Fn)> struct Dispatch;
template <class R, class... Args, R (*Fn)(Args...)>
struct Dispatch<Inline::Force, Fn, R (*)(Args...)> {
    CUDA_CALLABLE WP_FORCEINLINE static R call(Args... args) {
        return Fn(static_cast<Args &&>(args)...);
    }
};
template <class R, class... Args, R (*Fn)(Args...)>
struct Dispatch<Inline::Auto, Fn, R (*)(Args...)> {
    CUDA_CALLABLE inline static R call(Args... args) { return Fn(static_cast<Args &&>(args)...); }
};
template <class R, class... Args, R (*Fn)(Args...)>
struct Dispatch<Inline::No, Fn, R (*)(Args...)> {
    CUDA_CALLABLE WP_NOINLINE static R call(Args... args) {
        return Fn(static_cast<Args &&>(args)...);
    }
};

CUDA_CALLABLE WP_FORCEINLINE float fast_divide(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdividef(a, b);
#else
    return a / b;
#endif
}

struct Hull {
    float lo, hi;
    CUDA_CALLABLE WP_FORCEINLINE void add(float v) {
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
};

CUDA_CALLABLE WP_FORCEINLINE float disp(float s, float a, float t) { return t * fmaf(a, t, s); }
CUDA_CALLABLE WP_FORCEINLINE bool crosses(float x, float y) {
    return (x < 0 && y > 0) || (x > 0 && y < 0);
}

template <int Iterations, int Interpolations, class Residual>
CUDA_CALLABLE WP_FORCEINLINE float illinois_root(Residual residual, float l, float r, float fl,
                                                 float fr) {
    int previous = 0;
    for (int i = 0; i < Iterations; ++i) {
        // Illinois interpolation halves the retained endpoint weight after
        // consecutive replacements. Finish with bisection on difficult roots.
        float m = l / 2 + r / 2;
        if (i < Interpolations) {
            float sec = fabsf(fl) < fabsf(fr) ? fmaf(fast_divide(fl, fl - fr), r - l, l)
                                              : fmaf(fast_divide(fr, fr - fl), l - r, r);
            if (l < sec && sec < r)
                m = sec;
        }
        if (m == l || m == r)
            return m;
        float v = residual(m);
        if (v == 0)
            return m;
        if (signbit(v) == signbit(fl)) {
            l = m;
            fl = v;
            if (previous == 1)
                fr *= .5f;
            previous = 1;
        } else {
            r = m;
            fr = v;
            if (previous == -1)
                fl *= .5f;
            previous = -1;
        }
        if (r - l <= 4.76837158203125e-7f * fabsf(m))
            break;
    }
    return l / 2 + r / 2;
}

template <class Limit>
CUDA_CALLABLE WP_FORCEINLINE void add_center_limit(Hull &out, float s, float a, float al, float au,
                                                   float l, float r, float yl, float yu, float c,
                                                   Limit limit) {
    bool flat = s == 0, left = s < 0;
    bool feasible =
        flat ? ((yl < c || au >= 0) && (c < yu || al <= 0))
             : ((l < 0 && (left ? c < yu : c > yl)) || (r > 0 && (left ? c > yl : c < yu)));
    if ((feasible || l == r) && yl <= c && c <= yu) {
        if (flat && l != r && ((a < 0 && yl == c) || (a > 0 && yu == c)))
            a = 0;
        out.add(limit(a));
    }
}

CUDA_CALLABLE WP_FORCEINLINE bool check_constant_level(float s, float al, float au, float l,
                                                       float r, float d, float t) {
    return t != 0 && l <= t && t <= r && disp(s, al, t) <= d && d <= disp(s, au, t);
}

// On a piece where N' is monotone, split at its possible zero and isolate zeros
// of N.
template <bool IncludeEnds, class Eval, class Root, class Include>
CUDA_CALLABLE WP_FORCEINLINE void refine_monotone(float l, float r, Eval eval, Root root,
                                                  Include include) {
    if (!(l < r))
        return;
    float dl = eval(2, l), dr = eval(2, r);
    float k = crosses(dl, dr) ? root(2, l, r, dl, dr) : r;
    if (k < r)
        include(k);
    if constexpr (IncludeEnds)
        include(r);
    for (int i = 0; i < 2; ++i) {
        float a = i ? k : l, b = i ? r : k;
        if (a < b) {
            float fl = eval(1, a), fr = eval(1, b);
            if (crosses(fl, fr))
                include(root(1, a, b, fl, fr));
            else if constexpr (!IncludeEnds) {
                if (fl == 0 || fr == 0)
                    include(fl == 0 ? a : b);
            }
        }
    }
}
template <class State> CUDA_CALLABLE WP_FORCEINLINE float fprime(State p) {
    return p.base + p.tail_slope;
}
} // namespace jnp
