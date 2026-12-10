#pragma once

#include "common/native/stationary.h"

namespace jnp {
struct Swish {
    static constexpr float inflection = 2.3993572805154675f, hessian_turn = 3.435840993535111f,
                           minimum = -1.2784645427610738f, peak_bound = 12;
    struct State {
        float c, s, a;
        float sigmoid, sigmoid_derivative, tail_slope, base, tail_value;
    };
    CUDA_CALLABLE static WP_FORCEINLINE float root_sqrt(float x) { return sqrtf(x); }
    CUDA_CALLABLE static WP_FORCEINLINE bool near_center(State, float d) { return fabsf(d) <= 2; }
    CUDA_CALLABLE static WP_FORCEINLINE float gate(float x) {
        float e = expf(-fabsf(x));
        return fast_divide(x < 0 ? e : float(1), 1 + e);
    }
    // Subtract the affine asymptote at the center before forming residuals.
    CUDA_CALLABLE static WP_FORCEINLINE float tailgate(float x, float base) {
        return base != 0.0f ? -gate(-x) : gate(x);
    }
    CUDA_CALLABLE static WP_FORCEINLINE State state(float c, float s) {
        float e = expf(-fabsf(c)), den = 1 + e, d = fast_divide(e, den * den);
        float base = c > 0, tail = fast_divide(e, den), z = base != 0.0f ? -tail : tail;
        float slope = fmaf(c, d, z);
        if (fabsf(c + float(1.2784645427610737)) < float(.125)) {
            constexpr float m = float(-1.2784645427610737);
            constexpr float ml = float(1.2979282650203141e-8);
            float dx = (c - m) - ml;
            slope = d * fmaf(float(.2784645427610738), expm1f(dx), dx);
        }
        return {c, s, float(0), c < 0 ? tail : fast_divide(1, den), d, slope, base, c * z};
    }
    // Even series for (coth(d/2)/2 - 1/d)/d on |d| <= 2.
    CUDA_CALLABLE static WP_FORCEINLINE float coth_series(float d) {
        float z = d * d, c = 0;
        c = fmaf(z, c, -2.174868698558e-16f);
        c = fmaf(z, c, 8.586062056278e-15f);
        c = fmaf(z, c, -3.389680296323e-13f);
        c = fmaf(z, c, 1.338253653068e-11f);
        c = fmaf(z, c, -5.284190138687e-10f);
        c = fmaf(z, c, 2.087675698787e-08f);
        c = fmaf(z, c, -8.267195767196e-07f);
        c = fmaf(z, c, 3.306878306878e-05f);
        c = fmaf(z, c, -1.388888888889e-03f);
        c = fmaf(z, c, 8.333333333333e-02f);
        return c;
    }
    CUDA_CALLABLE static WP_FORCEINLINE float ratio(State p, float d) {
        float A = fmaf(-d, coth_series(d), float(.5) - p.sigmoid);
        return fast_divide(p.sigmoid_derivative * fmaf(p.c, A, float(1)), fmaf(-d, A, float(1)));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float at_coefficient(State p, float t) {
        float h = fmaf(p.a, t, p.s), d = t * h;
        if (fabsf(d) <= 2)
            return fmaf(h * h, ratio(p, d), p.a * fprime(p));
        float y = fmaf(t, h, p.c);
        if (p.c > 0 && y < 0) {
            float rem = fmaf(y, gate(y), -p.c * p.sigmoid);
            return fast_divide(fast_divide(fmaf(-t, p.s * fprime(p), rem), t), t);
        }
        float dy = y * tailgate(y, p.base) - p.tail_value;
        return p.a * p.base + fast_divide(fast_divide(dy, t) - p.tail_slope * p.s, t);
    }
    // With F(t)=SiLU(q(t)), N=t*F'-2*(F-F(0))+t*F'(0)=t^3 R'.
    CUDA_CALLABLE static WP_FORCEINLINE float at_first_derivative(State p, float t) {
        float h = fmaf(p.a, t, p.s), d = t * h, v = fmaf(p.a, t, h), y = fmaf(t, h, p.c);
        if (fabsf(d) <= 2) {
            // R' times K^2 / sigmoid'(c), with j = (d*C)'.
            float C = coth_series(d), A = fmaf(-d, C, float(.5) - p.sigmoid),
                  B = fmaf(p.c, A, float(1));
            float j = fmaf(-d * d, C * C, fmaf(-2.f, C, .25f));
            return h * fmaf(B, fmaf(p.s * h, A, 2 * p.a), -h * v * y * j);
        }
        float e = expf(-fabsf(y)), gd = fast_divide(e, (1 + e) * (1 + e)), z = tailgate(y, p.base);
        float dy = y * z - p.tail_value, slope = z + y * gd;
        return copysignf(float(1), t) * fmaf(t, fmaf(v, slope, p.tail_slope * p.s), -2 * dy);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float at_numerator_derivative(State p, float t) {
        float h = fmaf(p.a, t, p.s), d = t * h, y = fmaf(t, h, p.c);
        if (fabsf(d) <= 2) {
            // Reverse the divided difference of SiLU' about y and clear its
            // denominators. W/K = 1-2*sigmoid(y), J/K^2 = sigmoid'(y)/sigmoid'(c).
            // The result is (N'/t^2)*K^3/sigmoid'(c), including its limit at zero.
            float C = coth_series(d), A = fmaf(-d, C, float(.5) - p.sigmoid),
                  K = fmaf(-d, A, float(1));
            float M = fmaf(d * d, C, float(1)), w = 1 - 2 * p.sigmoid;
            float W = fmaf(w, M, -d / 2), J = (M + d / 2) * (M - d / 2);
            float Ar = fmaf(d, fmaf(C, M, -.25f), w / 2);
            float second = fmaf(fmaf(y, W, K), Ar, K * fmaf(-p.c, p.sigmoid_derivative, W));
            return fmaf(p.s * h * h, second,
                        p.a * fmaf(4 * p.a, t, 3 * p.s) * fmaf(y, W, 2 * K) * J);
        }
        float v = fmaf(p.a, t, h), e = expf(-fabsf(y)), gd = fast_divide(e, (1 + e) * (1 + e));
        float slope = tailgate(y, p.base) + y * gd;
        return fmaf(t * v * v, gd * (2 - y * tanhf(y / 2)), p.s * (p.tail_slope - slope));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float level(State p, float y) {
        float e = expf(-fabsf(y)), inv = fast_divide(1, 1 + e), w = copysignf((1 - e) * inv, y),
              d = e * inv * inv;
        // Divide the third derivative and curvature by the strictly positive gate
        // derivative.
        float g = 2 - y * w;
        return fmaf(fmaf(4 * p.a, y - p.c, p.s * p.s), -w * g - w - 2 * y * d, 6 * p.a * g);
    }
    CUDA_CALLABLE static WP_FORCEINLINE float centered_residual(State p, float x) {
        if (x < float(.125)) {
            float z = x * x;
            return x * (float(1) / 3 +
                        z * (float(2) / 45 + z * (float(1) / 315 + z * (float(2) / 14175)))) -
                   fast_divide(4 * fabsf(p.a), p.s * p.s);
        }
        return -expm1f(-2 * x) -
               2 * x * expf(-x) * sqrtf(1 + fast_divide(4 * x * fabsf(p.a), p.s * p.s));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float constant_coefficient(State p, float t, float h, float,
                                                                   float d, float difference) {
        return fast_divide(fmaf(h, fmaf(d, difference, fprime(p)), -p.s * fprime(p)), t);
    }
};
} // namespace jnp
