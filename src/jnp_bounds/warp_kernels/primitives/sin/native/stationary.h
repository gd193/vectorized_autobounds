#pragma once

#include "common/native/stationary.h"
#include "common/native/trigonometry.h"

namespace jnp {
struct PeriodicPolicy {
    static constexpr Inline root = Inline::Auto, eval = Inline::No, band = Inline::No,
                            trig = Inline::No;
};
template <class Policy = PeriodicPolicy> struct PeriodicSearch {
    static constexpr float pi = 3.14159265358979323846f;
    CUDA_CALLABLE static WP_FORCEINLINE void sc(float f, float k, float d, float &y, float &dy) {
        float sn, cs;
#ifdef __CUDA_ARCH__
        if (wp::abs(d) < 4.f) {
            __sincosf(d, &sn, &cs);
        } else {
            auto v = Dispatch<Policy::trig, sincos<false>>::call(d);
            sn = v[0];
            cs = v[1];
        }
#else
        sn = wp::sin(d);
        cs = wp::cos(d);
#endif
        y = fmaf(k, sn, f * cs);
        dy = fmaf(-f, sn, k * cs);
    }
    // G(d)=(f(c+d)-f(c)-k*d)/d^2 and its derivatives at fixed c.
    CUDA_CALLABLE static WP_FORCEINLINE float series0(float f, float k, float d) {
        float z = d * d;
        return fmaf(
            k * d,
            fmaf(z,
                 fmaf(z,
                      fmaf(z, fmaf(z, -2.50521083854417e-08f, 2.75573192239859e-06f),
                           -1.98412698412698e-04f),
                      8.33333333333333e-03f),
                 -1.66666666666667e-01f),
            f * fmaf(z,
                     fmaf(z,
                          fmaf(z,
                               fmaf(z, fmaf(z, 2.08767569878681e-09f, -2.75573192239859e-07f),
                                    2.48015873015873e-05f),
                               -1.38888888888889e-03f),
                          4.16666666666667e-02f),
                     -5.00000000000000e-01f));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float series1(float f, float k, float d) {
        float z = d * d;
        return fmaf(f * d,
                    fmaf(z,
                         fmaf(z,
                              fmaf(z, fmaf(z, 2.08767569878681e-08f, -2.20458553791887e-06f),
                                   1.48809523809524e-04f),
                              -5.55555555555556e-03f),
                         8.33333333333333e-02f),
                    k * fmaf(z,
                             fmaf(z,
                                  fmaf(z, fmaf(z, -2.25468975468975e-07f, 1.92901234567901e-05f),
                                       -9.92063492063492e-04f),
                                  2.50000000000000e-02f),
                             -1.66666666666667e-01f));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float series2(float f, float k, float d) {
        float z = d * d;
        return fmaf(k * d,
                    fmaf(z,
                         fmaf(z, fmaf(z, -1.80375180375180e-06f, 1.15740740740741e-04f),
                              -3.96825396825397e-03f),
                         5.00000000000000e-02f),
                    f * fmaf(z,
                             fmaf(z,
                                  fmaf(z, fmaf(z, 1.87890812890813e-07f, -1.54320987654321e-05f),
                                       7.44047619047619e-04f),
                                  -1.66666666666667e-02f),
                             8.33333333333333e-02f));
    }
    CUDA_CALLABLE static WP_FORCEINLINE float eval_impl(float f, float k, float s, int n, float a,
                                                        float t) {
        float h = fmaf(a, t, s), v = fmaf(2 * a, t, s), d = t * h;
        if (n == 3) {
            float y, dy;
            sc(f, k, d, y, dy);
            return -fmaf(v * v, dy, 6 * a * y);
        }
        if (wp::abs(d) <= 1.f) {
            float g = series0(f, k, d);
            if (n == 0)
                return fmaf(h * h, g, a * k);
            float gd = series1(f, k, d), first = h * fmaf(h * v, gd, 2 * a * g);
            if (n == 1)
                return first;
            return fmaf(
                t, fmaf(h * h * v * v, series2(f, k, d), 2 * a * fmaf(h * (2 * v + h), gd, a * g)),
                3 * first);
        }
        float y, dy;
        sc(f, k, d, y, dy);
        if (n == 0)
            return fast_divide(fast_divide(y - f, t) - k * s, t);
        if (n == 1)
            return wp::sign(t) * fmaf(t, fmaf(v, dy, k * s), -2 * (y - f));
        return fmaf(-t * v * v, y, s * (k - dy));
    }
    using Eval = Dispatch<Policy::eval, eval_impl>;
    CUDA_CALLABLE static WP_FORCEINLINE float root_impl(float f, float k, float s, int n, float a,
                                                        float x, float z, float fx, float fz) {
        return illinois_root<32, 14>([=](float t) { return Eval::call(f, k, s, n, a, t); }, x, z,
                                     fx, fz);
    }
    using Root = Dispatch<Policy::root, root_impl>;
    CUDA_CALLABLE static WP_FORCEINLINE void segment(float f, float k, float s, Hull &o, float a,
                                                     float x, float z) {
        float gl = Eval::call(f, k, s, 3, a, x), gr = Eval::call(f, k, s, 3, a, z);
        bool bend = crosses(gl, gr);
        if (!bend && (x == 0 || z == 0))
            return;
        float vl = Eval::call(f, k, s, 1, a, x), vr = Eval::call(f, k, s, 1, a, z);
        if (vl != 0 && vr != 0 && gl != 0 && gr != 0) {
            bool cross = crosses(vl, vr), neg = x < 0, nl = neg ^ (vl < 0);
            bool second = (neg != (fmaf(2 * a, (x + z) * .5f, s) < 0)) != (gl < 0);
            bool unique = x == 0 || z == 0 || (!bend && cross) || (cross && nl != second);
            if (!unique && !bend && nl != second)
                return;
            if (unique) {
                if (cross)
                    o.add(Eval::call(f, k, s, 0, a, Root::call(f, k, s, 1, a, x, z, vl, vr)));
                return;
            }
        }
        float cut = bend ? Root::call(f, k, s, 3, a, x, z, gl, gr) : z;
        for (int i = 0; i < 2; ++i) {
            float b = i ? cut : x, e = i ? z : cut;
            refine_monotone<false>(
                b, e, [=](int n, float t) { return Eval::call(f, k, s, n, a, t); },
                [=](int n, float l, float r, float fl, float fr) {
                    return Root::call(f, k, s, n, a, l, r, fl, fr);
                },
                [&](float t) { o.add(Eval::call(f, k, s, 0, a, t)); });
            if (cut < z)
                o.add(Eval::call(f, k, s, 0, a, cut));
        }
    }
    // Stable inverse on the selected side of the vertex.
    CUDA_CALLABLE static WP_FORCEINLINE float inv(float s, float a, float d, bool positive) {
        if (a == 0)
            return fast_divide(d, s);
        float v = wp::sqrt(wp::max(0.f, fmaf(4 * a, d, s * s)));
        if (!positive)
            v = -v;
        return (s >= 0) == positive && s + v != 0 ? fast_divide(2 * d, s + v)
                                                  : fast_divide(v - s, 2 * a);
    }
    // The displacement is monotone between x and z.
    CUDA_CALLABLE static WP_FORCEINLINE wp::vec2f clip_face(float s, float a, float x, float z,
                                                            float yl, float yu) {
        float dx = disp(s, a, x), dz = disp(s, a, z);
        bool up = dx < dz;
        float low = wp::min(dx, dz), high = wp::max(dx, dz);
        if (yl > high || yu < low)
            return wp::vec2f(INFINITY, -INFINITY);
        if (yl > low) {
            float t = inv(s, a, yl, up);
            if (up)
                x = t;
            else
                z = t;
        }
        if (yu < high) {
            float t = inv(s, a, yu, up);
            if (up)
                z = t;
            else
                x = t;
        }
        return wp::vec2f(x, z);
    }
    // Return the first active interval after the cursor on this monotone piece.
    // Search one complete period on each side of the two envelope turning points
    // and at each boundary. An intervening period attains both envelope levels.
    CUDA_CALLABLE static WP_FORCEINLINE wp::vec2f band_impl(float f, float k, float s, float a,
                                                            float x, float z, float yl, float yu,
                                                            float cursor) {
        auto clipped = clip_face(s, a, x, z, yl, yu);
        x = clipped[0];
        z = clipped[1];
        if (x > z)
            return clipped;
        float dx = disp(s, a, x), dz = disp(s, a, z);
        bool up = dx < dz;
        float b = wp::max(x, cursor), e = z;
        if (wp::abs(dz - dx) > 6 * pi) {
            b = z;
            e = z;
            for (int j = 0; j < 4; ++j) {
                float t = j == 0   ? x
                          : j == 1 ? z
                                   : fast_divide(2 * ((j == 2 ? 1.f : -1.f) - f), k * s);
                if (!(x <= t && t <= z))
                    continue;
                float d = disp(s, a, t), ld = wp::max(wp::min(dx, dz), d - 2 * pi),
                      ud = wp::min(wp::max(dx, dz), d + 2 * pi);
                float start =
                    up ? (ld <= dx ? x : inv(s, a, ld, up)) : (ud >= dx ? x : inv(s, a, ud, up));
                float stop =
                    up ? (ud >= dz ? z : inv(s, a, ud, up)) : (ld <= dz ? z : inv(s, a, ld, up));
                start = wp::max(start, cursor);
                if (stop > start && (start < b || (start == b && stop > e))) {
                    b = start;
                    e = stop;
                }
            }
        }
        return wp::vec2f(b, e);
    }
    using Band = Dispatch<Policy::band, band_impl>;
    CUDA_CALLABLE static WP_FORCEINLINE bool has(float f, float k, float low, float high,
                                                 float sign) {
        if (low > high)
            return false;
        float y, dy;
        sc(f, k, low, y, dy);
        float dist = wp::atan2(sign * dy, sign * y);
        if (dist < 0)
            dist += 2 * pi;
        return dist <= high - low;
    }
    CUDA_CALLABLE static WP_FORCEINLINE bool reaches(float maximum, float f, float k, float low,
                                                     float high, float sign) {
        if (low > high)
            return false;
        if (wp::abs(maximum) < 8 && low >= -4 && high <= 4) {
            float phase = sign > 0 ? maximum : maximum - pi;
            // The nearest occurrence to the midpoint is also nearest to this
            // interval.
            float mid = (low + high) * .5f;
            float turns = wp::round((mid - phase) * (0.5f / pi));
            float target = fmaf(turns, 2 * pi, phase);
            float reach = wp::min(target - low, high - target);
            if (wp::abs(reach) > 3.e-6f)
                return reach >= 0;
        }
        return has(f, k, low, high, sign);
    }
    // Value and derivative of the moving-face quotient, including its center
    // limit.
    CUDA_CALLABLE static WP_FORCEINLINE wp::vec2f jet(float f, float k, float s, float a, float t) {
        float h = fmaf(a, t, s), v = fmaf(2 * a, t, s), d = t * h;
        if (wp::abs(d) <= 1) {
            float g = series0(f, k, d);
            return wp::vec2f(fmaf(h * h, g, a * k), h * fmaf(h * v, series1(f, k, d), 2 * a * g));
        }
        float y, dy;
        sc(f, k, d, y, dy);
        float value = fast_divide(fast_divide(y - f, t) - k * s, t);
        return wp::vec2f(value, fast_divide(fast_divide(fmaf(v, dy, -k * s), t) - 2 * value, t));
    }
    CUDA_CALLABLE static WP_FORCEINLINE void cubic(float f, float k, float s, float a, float x,
                                                   float z, Hull &o) {
        if (x == z) {
            if (x != 0)
                o.add(jet(f, k, s, a, x)[0]);
            return;
        }
        float step = (z - x) * .25f;
        float v =
            wp::max(wp::abs(s), wp::max(wp::abs(fmaf(2 * a, x, s)), wp::abs(fmaf(2 * a, z, s))));
        float vv = v * v, A = wp::abs(a);
        float third = v * (vv * (vv + 20 * A) + 60 * A * A) * .05f;
        float sixth = vv * (vv * (vv + 30 * A) + 180 * A * A) + 120 * A * A * A;
        float t0 = x;
        auto left = jet(f, k, s, a, x);
        o.add(left[0]);
        for (int i = 1; i <= 4; ++i) {
            float t = i == 4 ? z : fmaf(static_cast<float>(i), step, x);
            auto right = jet(f, k, s, a, t);
            float h = t - t0, h2 = h * h, margin = h2 * third * .125f;
            o.add(right[0]);
            if (wp::min(left[1], right[1]) <= margin && wp::max(left[1], right[1]) >= -margin) {
                float err = sixth * h2 * h2 * (1.f / 11520.f);
                // Keep the Hermite derivative in displacement units until evaluation.
                float d0 = left[1] * h, d2 = right[1] * h, span = right[0] - left[0];
                float d1 = 3 * span - (d0 + d2), B = d1 - d0, C = d0 - 2 * d1 + d2;
                float low = wp::min(left[0], right[0]), high = wp::max(left[0], right[0]);
                if (wp::min(wp::min(d0, d2), d1) < 0 && wp::max(wp::max(d0, d2), d1) > 0) {
                    float disc = fmaf(-C, d0, B * B);
                    if (disc >= 0) {
                        float q = -B - wp::copysign(wp::sqrt(disc), B);
                        for (int j = 0; j < 2; ++j) {
                            float u = j ? (q != 0 ? fast_divide(d0, q) : 0)
                                        : (C != 0 ? fast_divide(q, C) : 0);
                            if (u > 0 && u < 1) {
                                float val = fmaf(u, fmaf(u, fmaf(u, C / 3, B), d0), left[0]);
                                low = wp::min(low, val);
                                high = wp::max(high, val);
                            }
                        }
                    }
                }
                o.add(low - err);
                o.add(high + err);
            }
            t0 = t;
            left = right;
        }
    }
    CUDA_CALLABLE static WP_FORCEINLINE wp::vec2f run(float maximum, float f, float k, float s,
                                                      float al, float au, float l, float r,
                                                      float yl, float yu) {
        Hull o = {INFINITY, -INFINITY};
        for (int b = 0; b < 2; ++b) {
            if (b && al == au)
                break;
            float a = b ? au : al;
            add_center_limit(o, s, a, al, au, l, r, yl, yu, 0,
                             [=](float ac) { return fmaf(-.5f * f, s * s, ac * k); });
            float vmax = wp::max(wp::abs(fmaf(2 * a, l, s)), wp::abs(fmaf(2 * a, r, s)));
            if ((r - l) * vmax < 12 && (r - l) * (r - l) * wp::abs(a) < 12) {
                float v = a != 0 ? wp::clamp(fast_divide(-s, 2 * a), l, r) : r;
                for (int i = 0; i < 2; ++i) {
                    float x = i ? v : l, z = i ? r : v;
                    if (x >= z)
                        continue;
                    auto active = clip_face(s, a, x, z, yl, yu);
                    x = active[0];
                    z = active[1];
                    if (x <= z)
                        cubic(f, k, s, a, x, z, o);
                }
                continue;
            }
            float vertex = a != 0 ? fast_divide(-s, 2 * a) : 0, x = l;
            while (x < r) {
                float z = x < 0 ? 0 : r;
                if (x < vertex && vertex < z)
                    z = vertex;
                float cursor = x;
                while (cursor < z) {
                    auto active = Band::call(f, k, s, a, x, z, yl, yu, cursor);
                    float t = active[0], end = active[1];
                    if (!(t < end)) {
                        if (t == end && t != 0)
                            o.add(Eval::call(f, k, s, 0, a, t));
                        break;
                    }
                    float db = disp(s, a, t), de = disp(s, a, end), y, dy, ye, dye;
                    bool up = db < de;
                    sc(f, k, db, y, dy);
                    sc(f, k, de, ye, dye);
                    bool one = wp::abs(de - db) < pi && !crosses(y, ye);
                    float ph = one ? 0 : wp::atan2(y, dy), step = up ? pi : -pi;
                    float d = up ? (ph < 0 ? -ph : pi - ph) : (ph > 0 ? -ph : -pi - ph);
                    o.add(Eval::call(f, k, s, 0, a, t));
                    for (int i = 0; i < 9; ++i) {
                        float delta = fmaf(static_cast<float>(i), step, d), next = end;
                        if (!one && (up ? delta < de - db : delta > de - db)) {
                            next = wp::min(end, inv(s, a, db + delta, up));
                            if (next <= t)
                                continue;
                        }
                        segment(f, k, s, o, a, t, next);
                        o.add(Eval::call(f, k, s, 0, a, next));
                        if (next == end)
                            break;
                        t = next;
                    }
                    cursor = end;
                    if (cursor < z && wp::abs(disp(s, a, z) - disp(s, a, x)) <= 6 * pi)
                        break;
                }
                x = z;
            }
        }
        for (int j = 0; j < 2; ++j) {
            float d = j == 0 ? yl : yu;
            if (!wp::isfinite(d))
                continue;
            float y, dy;
            sc(f, k, d, y, dy);
            bool small = wp::abs(d) <= 1;
            float g = small ? series0(f, k, d) : 0;
            float diff = small ? d * fmaf(d, g, k) : y - f;
            for (int i = 0; i < 3; ++i) {
                float t = i == 0 ? l : i == 1 ? r : fast_divide(2 * diff, k * s);
                if (check_constant_level(s, al, au, l, r, d, t)) {
                    if (small) {
                        float h = fast_divide(d, t);
                        o.add(fmaf(h * h, g, k * fast_divide(fast_divide(fmaf(-s, t, d), t), t)));
                    } else
                        o.add(fast_divide(fast_divide(diff, t) - k * s, t));
                }
            }
        }
        // Along a trigonometric crest, the stationary quotient has a minimum.
        // Along a trough, it has a maximum. Both are saddles in the face interior.
        for (int i = 0; i < 2; ++i) {
            float t = i ? r : l;
            if (t == 0)
                continue;
            float low = wp::max(yl, disp(s, al, t)), high = wp::min(yu, disp(s, au, t));
            for (int j = 0; j < 2; ++j) {
                float sign = j ? 1.f : -1.f;
                float diff = sign * f > 0 ? sign * fast_divide(k * k, 1 + sign * f) : sign - f;
                float val = fast_divide(fast_divide(diff, t) - k * s, t);
                if ((j ? val > o.hi : val < o.lo) && reaches(maximum, f, k, low, high, sign)) {
                    if (j)
                        o.hi = val;
                    else
                        o.lo = val;
                }
            }
        }
        // If the supplied range admits only the center, the fixed term
        // encloses its image for every choice of quadratic coefficient.
        if (o.lo > o.hi)
            return wp::vec2f(0.f, 0.f);
        return wp::vec2f(o.lo, o.hi);
    }
};
template <int Order, class Policy = PeriodicPolicy>
CUDA_CALLABLE WP_FORCEINLINE wp::vec2f periodic(float c, float s, float al, float au, float l,
                                                float r, float yl, float yu) {
    auto sc = sincos(c);
    return PeriodicSearch<Policy>::run((Order == 0 ? 1.5707963267948966f : 0.f) - c, sc[Order],
                                       Order == 0 ? sc[1] : -sc[0], s, al, au, l, r, yl - c,
                                       yu - c);
}
} // namespace jnp
