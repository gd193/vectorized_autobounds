#pragma once

#include "common/native/stationary.h"

namespace jnp {
struct Gelu {
    static constexpr float inflection = 1.4142135623730951f, hessian_turn = 2.0f,
                           minimum = -0.7517915246935645f, peak_bound = 6;
    struct State {
        float c, s, a;
        float tail_slope, base, tail_value;
    };
    CUDA_CALLABLE static WP_FORCEINLINE float root_sqrt(float x) {
#ifdef __CUDA_ARCH__
        float result;
        asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(result) : "f"(x));
        return x > 0 && isfinite(x) ? x * result : x;
#else
        return sqrtf(x);
#endif
    }
    // log2(phi(x)) = -x^2/(2 ln 2) - log2(2 pi)/2.
    CUDA_CALLABLE static WP_FORCEINLINE float density(float x) {
#ifdef __CUDA_ARCH__
        return exp2f(fmaf(-.7213475204444817f * x, x, -1.3257480647361592f));
#else
        return .3989422804014327f * expf(-.5f * x * x);
#endif
    }
    CUDA_CALLABLE static WP_FORCEINLINE float gate(float x) {
        return .5f * erfcf(-.7071067811865475f * x);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float tailgate(float x, float base) {
        return base != 0.0f ? -gate(-x) : gate(x);
    }
    CUDA_CALLABLE static WP_FORCEINLINE State state(float c, float s) {
        float base = c > 0, z = tailgate(c, base);
        float slope = fmaf(c, density(c), z);
        constexpr float m = -0.7517915246935645f;
        if (fabsf(c - m) < .125f) {
            // Recover the low part of the root, then integrate f'' from it to c.
            float dx = (c - m) - 1.211444944360096e-08f;
            float mid = fmaf(-.5f, dx, c), delta = dx * .3872983346207417f;
            float l = mid - delta, r = mid + delta;
            slope = dx * ((5.f / 18.f) *
                              (density(l) * fmaf(-l, l, 2.f) + density(r) * fmaf(-r, r, 2.f)) +
                          (4.f / 9.f) * density(mid) * fmaf(-mid, mid, 2.f));
        }
        return {c, s, 0, slope, base, c * z};
    }
    CUDA_CALLABLE static WP_FORCEINLINE bool near_center(State p, float d) {
        return fabsf(d) * fmaxf(1.f, fabsf(p.c)) <= 2.f;
    }
    // Four-point Gauss-Jacobi rule for the weight 1-u on [0,1].
    // The integrand combines f''(c+ud), u*f''' and u^2*f'''' for the
    // second divided difference and its first two argument derivatives.
    CUDA_CALLABLE static WP_FORCEINLINE float integral(State p, float d, float w0, float w1,
                                                       float w2) {
        float val = 0;
        constexpr float nodes[] = {0.05710419611f, 0.2768430136f, 0.5835904324f, 0.8602401357f};
        constexpr float weights[] = {0.1355069134f, 0.203464568f, 0.1298475476f, 0.03118097095f};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float u = nodes[i], y = fmaf(u, d, p.c), yy = y * y;
            float bend = fmaf(-y, y, 2.f), jerk = u * y * (yy - 4);
            float v = fmaf(w1, jerk, w0 * bend);
            if (w2 != 0)
                v = fmaf(w2 * u * u, fmaf(yy, 7 - yy, -4.f), v);
            val = fmaf(weights[i] * v, density(y), val);
        }
        return val;
    }
    CUDA_CALLABLE static WP_FORCEINLINE float ratio(State p, float d) {
        if (d == 0)
            return .5f * fmaf(-p.c, p.c, 2.f) * density(p.c);
        return integral(p, d, 1, 0, 0);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float at_coefficient(State p, float t) {
        float h = fmaf(p.a, t, p.s), d = t * h;
        if (p.c == 0 && fabsf(d) < .5f) {
            // Evaluate a/2+h^2*phi(0)*(1-d^2/6+...) with the affine
            // cancellation performed before the small Gaussian corrections.
            float z = d * d, phi = .3989422804014327f, hh = h * h;
            float v = fmaf(z, -1.f / 42240.f, 1.f / 3456.f);
            v = fmaf(z, v, -1.f / 336.f);
            v = fmaf(z, v, 1.f / 40.f);
            float delta = fmaf(z, fmaf(z, v, -1.f / 6.f) * phi, -1.133517008e-8f);
            float hl = fmaf(p.a, t, p.s - h);
            float hhl = fmaf(2 * h, hl, fmaf(h, h, -hh));
            return fmaf(hh, delta, fmaf(hhl, phi, fmaf(hh, phi, .5f * p.a)));
        }
        if (near_center(p, d))
            return fmaf(h * h, ratio(p, d), p.a * fprime(p));
        float y = fmaf(t, h, p.c);
        if (p.base != 0.0f && y < 0)
            return fast_divide(
                fast_divide(fmaf(-t, p.s * fprime(p), fmaf(y, gate(y), -(p.c + p.tail_value))), t),
                t);
        float change = fmaf(y, tailgate(y, p.base), -p.tail_value);
        return p.base * p.a + fast_divide(fast_divide(change, t) - p.tail_slope * p.s, t);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float at_first_derivative(State p, float t) {
        float h = fmaf(p.a, t, p.s), v = fmaf(p.a, t, h), d = t * h, y = fmaf(t, h, p.c);
        if (near_center(p, d))
            return h * integral(p, d, 2 * p.a, h * v, 0);
        float z = tailgate(y, p.base), change = fmaf(y, z, -p.tail_value);
        return copysignf(1.f, t) *
               fmaf(t, fmaf(v, fmaf(y, density(y), z), p.tail_slope * p.s), -2 * change);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float at_numerator_derivative(State p, float t) {
        float h = fmaf(p.a, t, p.s), v = fmaf(p.a, t, h), d = t * h, y = fmaf(t, h, p.c);
        if (near_center(p, d)) {
            return integral(p, d, 2 * p.a * (3 * h + t * p.a),
                            h * (3 * h * v + 2 * t * p.a * (2 * v + h)), t * h * h * v * v);
        }
        float ph = density(y), slope = fmaf(y, ph, tailgate(y, p.base));
        return fmaf(t * v * v, (2 - y * y) * ph, p.s * (p.tail_slope - slope));
    }
    // Removing the positive Gaussian density from F''' leaves a quartic
    // in y apart from the quadratic path velocity.
    CUDA_CALLABLE static WP_FORCEINLINE float level(State p, float y) {
        float yy = y * y;
        return fmaf(fmaf(4 * p.a, y - p.c, p.s * p.s), y * (yy - 4), 6 * p.a * (2 - yy));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float centered_residual(State p, float x) {
        if (x < float(.125)) {
            float z = x * x;
            return x * fmaf(z, fmaf(z, 4.f / 63.f, 11.f / 45.f), 2.f / 3.f) -
                   fast_divide(4 * fabsf(p.a), p.s * p.s);
        }
        return .5f * erff(.7071067811865475f * x) -
               x * density(x) * root_sqrt(1 + fast_divide(4 * x * fabsf(p.a), p.s * p.s));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float constant_coefficient(State p, float, float h, float a,
                                                                   float, float difference) {
        return fmaf(h * h, difference, a * fprime(p));
    }
};
} // namespace jnp
