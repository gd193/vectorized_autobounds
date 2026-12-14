#pragma once

#include "jnp/composition/centered.hpp"
#include "jnp/composition/sharp.hpp"
#include "jnp/math/interval.hpp"
#include "jnp/math/native_jax.hpp"
#include "jnp/math/scalar.hpp"
#include "jnp/math/scalar_rules.hpp"

namespace jnp::prim {

enum class PowKind : i32 {
    Constant = 0,
    Polynomial = 1,
    General = 2,
    Derivative = 3,
    Reciprocal = 4,
    Sqrt = 5,
    Rsqrt = 6,
    Cbrt = 7,
};
enum class PowNative : i32 { Pow = 0, IPow = 1, Sqrt = 2, Rsqrt = 3, Cbrt = 4, Reciprocal = 5 };
enum class PowDomain : i32 {
    All = 0,
    NonnegativeOrNonpositive = 1,
    SignConsistent = 2,
    Sqrt = 3,
    Positive = 4,
};

namespace detail {

template <int Exp> struct PowExponent {
    static constexpr bool negative = Exp < 0;
    static constexpr u64 magnitude = negative ? u64(-i64(Exp)) : u64(Exp);

    JNP_HD static consteval int count_bits() {
        int bits = 0;
        for (u64 n = magnitude; n != 0; n >>= 1u) {
            ++bits;
        }
        return bits;
    }

    static constexpr int count = count_bits();

    JNP_HD JNP_FORCEINLINE static constexpr bool bit(int i) {
        return ((magnitude >> static_cast<u32>(i)) & u64(1)) != 0;
    }
};

template <bool Negative, int... Bits> struct PowWideExponent {
    static constexpr bool negative = Negative;
    static constexpr int count = sizeof...(Bits);
    static constexpr bool bits[] = {bool(Bits)...};

    JNP_HD JNP_FORCEINLINE static constexpr bool bit(int i) { return bits[count - i - 1]; }
};

template <class Exp> JNP_HD consteval int pow_first_bit() {
    int i = 0;
    while (!Exp::bit(i)) {
        ++i;
    }
    return i;
}

template <class Exp, Scalar T> JNP_HD JNP_FORCEINLINE T pow_native_integer(T x) {
    using N = math::NativeJax<T>;
    if constexpr (Exp::count == 0) {
        return T(1);
    } else {
        constexpr int first = pow_first_bit<Exp>();
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; i < first; ++i) {
            x = N::mul(x, x);
        }
        T result = x;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = first + 1; i < Exp::count; ++i) {
            x = N::mul(x, x);
            if (Exp::bit(i)) {
                result = N::mul(result, x);
            }
        }
        if constexpr (Exp::negative) {
            return N::div(T(1), result);
        }
        return result;
    }
}

template <class Exp, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> pow_wide_interval(Interval<T> region) {
    const auto lo = Interval<T>::point(region.lo);
    const auto hi = Interval<T>::point(region.hi);
    auto left = lo;
    auto right = hi;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = Exp::count - 2; i >= 0; --i) {
        left = interval::square(left);
        right = interval::square(right);
        if (Exp::bit(i)) {
            left = interval::mul(left, lo);
            right = interval::mul(right, hi);
        }
    }
    Interval<T> result{left.lo, right.hi};
    if constexpr (!Exp::bit(0)) {
        const bool crosses_zero = region.lo <= T(0) && region.hi >= T(0);
        result = {crosses_zero ? T(0) : math::fmin(left.lo, right.lo),
                  math::fmax(left.hi, right.hi)};
    }
    if constexpr (Exp::negative) {
        return interval::reciprocal(result);
    }
    return result;
}

template <class Plan, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> pow_derivative_image(Interval<T> region) {
    Interval<T> power;
    if constexpr (requires { typename Plan::deriv_exp_wide; }) {
        power = pow_wide_interval<typename Plan::deriv_exp_wide>(region);
    } else if constexpr (Plan::deriv_exp < 0) {
        // The signed template parameter for int_pow cannot hold the magnitude of INT_MIN.
        if constexpr (Plan::deriv_exp == (-2147483647 - 1)) {
            using Exp = PowExponent<Plan::deriv_exp>;
            power = pow_wide_interval<Exp>(region);
        } else {
            power = interval::reciprocal(interval::int_pow<-Plan::deriv_exp>(region));
        }
    } else {
        power = interval::int_pow<Plan::deriv_exp>(region);
    }
    const auto result = interval::mul(power, Interval<T>{Plan::deriv_lo, Plan::deriv_hi});
    return math::isnan(result.lo) || math::isnan(result.hi) ? Interval<T>::unconstrained() : result;
}

template <class Config, int Deg>
using PowPlan =
    conditional_t<Deg == 1, typename Config::Plan1,
                  conditional_t<Deg == 2, typename Config::Plan2, typename Config::Plan3>>;

template <class C, int I> JNP_HD JNP_FORCEINLINE consteval auto pow_ipow_exponent() {
    if constexpr (I == 0) {
        if constexpr (requires { typename C::int_exponent_wide; }) {
            return typename C::int_exponent_wide{};
        } else {
            return PowExponent<C::int_exponent>{};
        }
    } else if constexpr (I == 1) {
        if constexpr (requires { typename C::ipow_exp1_wide; }) {
            return typename C::ipow_exp1_wide{};
        } else {
            return PowExponent<C::ipow_exp1>{};
        }
    } else {
        if constexpr (requires { typename C::ipow_exp2_wide; }) {
            return typename C::ipow_exp2_wide{};
        } else {
            return PowExponent<C::ipow_exp2>{};
        }
    }
}

template <class C, int I> JNP_HD JNP_FORCEINLINE consteval auto pow_sharp_exponent() {
    if constexpr (I == 0) {
        return pow_ipow_exponent<C, 0>();
    } else if constexpr (I == 1) {
        if constexpr (requires { typename C::sharp_int1_wide; }) {
            return typename C::sharp_int1_wide{};
        } else {
            return PowExponent<C::sharp_int1>{};
        }
    } else {
        if constexpr (requires { typename C::sharp_int2_wide; }) {
            return typename C::sharp_int2_wide{};
        } else {
            return PowExponent<C::sharp_int2>{};
        }
    }
}

template <int I, Scalar T, class C> JNP_HD JNP_FORCEINLINE T pow_literal(T x) {
    using N = math::NativeJax<T>;
    constexpr T e = I == 0 ? C::p0_exp : I == 1 ? C::p1_exp : C::p2_exp;
    if constexpr (e == T(0)) {
        return T(1);
    } else if constexpr (e == T(1)) {
        return x;
    } else if constexpr (e == T(2)) {
        return N::mul(x, x);
    } else if constexpr (e == T(3)) {
        return N::mul(x, N::mul(x, x));
    } else if constexpr (e == T(-1)) {
        return N::div(T(1), x);
    } else {
        return N::pow(x, e);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> pow_padded(T value, T pad) {
    if (math::isfinite(value) && math::isfinite(pad)) {
        return {value - pad, value + pad};
    }
    return Interval<T>::unconstrained();
}

template <int Deg, PowKind Kind, Scalar T> JNP_HD JNP_FORCEINLINE T pow_root_ratio(T c, T x) {
    using N = math::NativeJax<T>;
    if constexpr (Kind == PowKind::Reciprocal) {
        const T b = T(1) / c;
        const T a = T(1) / x;
        if constexpr (Deg == 1) {
            return -a * b;
        } else if constexpr (Deg == 2) {
            return b * b * a;
        } else {
            return -(b * b) * b * a;
        }
    } else if constexpr (Kind == PowKind::Cbrt) {
        const T u = N::cbrt(x);
        const T v = N::cbrt(c);
        const T r = T(1) / (u * (u + v) + v * v);
        const T b = T(1) / v;
        if constexpr (Deg == 1) {
            return r;
        } else if constexpr (Deg == 2) {
            return -((u + T(2) * v) * r) * (r * b * b) / T(3);
        } else {
            const T numerator = ((u + T(3) * v) * u + T(6) * (v * v)) * u + T(5) * (v * v) * v;
            return (numerator * r) * (r * b) * (r * b) * (b * b * b) / T(9);
        }
    } else {
        const T u = N::sqrt(x);
        const T v = N::sqrt(c);
        const T r = T(1) / (u + v);
        const T b = T(1) / v;
        if constexpr (Kind == PowKind::Sqrt) {
            if constexpr (Deg == 1) {
                return r;
            } else if constexpr (Deg == 2) {
                return -(r * (r * b)) / T(2);
            } else {
                return ((u + T(3) * v) * r) * (r * b) * (r * b) * b / T(8);
            }
        } else {
            const T g = (T(1) / u * b) * r;
            if constexpr (Deg == 1) {
                return -g;
            } else if constexpr (Deg == 2) {
                return ((u + T(2) * v) * r) * g * (b * b) / T(2);
            } else {
                const T numerator = (T(3) * u + T(9) * v) * u + T(8) * (v * v);
                return -(numerator * r * r) * g * ((b * b) * (b * b)) / T(8);
            }
        }
    }
}

template <class P, Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> pow_polynomial_ratio(T c, T x) {
    if (c == T(0) && x == T(0)) {
        return Interval<T>::point(T(0));
    }
    const T z = x - c;
    T center_power = T(1);
    T value = P::series[P::n_series - 1];
    T scale = math::fabs(value);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = P::n_series - 2; i >= 0; --i) {
        center_power *= c;
        const T coefficient = P::series[i] * center_power;
        value = value * z + coefficient;
        scale = scale * math::fabs(z) + math::fabs(coefficient);
    }
    const T pad = (T(8 * P::n_series) * machine_eps<T>()) * scale;
    return pow_padded(value, pad + guard_tiny<T>());
}

template <class C, int Deg, Scalar T>
JNP_HD JNP_FORCEINLINE Interval<T> pow_general_ratio(T c, T x) {
    using P = PowPlan<C, Deg>;
    const T t = (x - c) / c;
    const T abs_t = math::fabs(t);
    T factor, pad;
    if (abs_t <= P::t_series) {
        factor = math::horner(t, P::series);
        const T weight = math::horner(abs_t, P::weights);
        pad = (T(8) * machine_eps<T>()) * weight + P::tail;
    } else {
        const T log_ratio = math::log(x / c);
        const T change = math::expm1(C::exponent * log_ratio);
        factor = change;
        T magnitude = T(1 + 2 * Deg) * math::fabs(change);
        if constexpr (Deg >= 2) {
            T term = T(1);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int i = 0; i < Deg - 1; ++i) {
                term *= t;
                factor -= P::lower[i] * term;
                magnitude += P::lower_weights[i] * math::fabs(term);
            }
        }
        magnitude +=
            (change + T(1)) * math::fabs(C::exponent) * (T(1) + T(2) * math::fabs(log_ratio));
        pad = (T(2) * machine_eps<T>()) * magnitude;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int i = 0; i < Deg; ++i) {
            factor /= t;
            pad /= abs_t;
        }
    }
    const T scale = math::NativeJax<T>::pow(c, P::exp_minus_deg);
    const T value = scale * factor;
    pad = math::fabs(scale) * pad + (T(8) * machine_eps<T>()) * math::fabs(value) + guard_tiny<T>();
    return pow_padded(value, pad);
}

template <class C, int Deg, Scalar T> JNP_HD JNP_FORCEINLINE bool pow_valid(T c, T lo, T hi) {
    using P = PowPlan<C, Deg>;
    if (!(math::isfinite(c) && math::isfinite(lo) && math::isfinite(hi))) {
        return false;
    }
    if constexpr (P::domain == PowDomain::All) {
        return true;
    } else if constexpr (P::domain == PowDomain::NonnegativeOrNonpositive) {
        return C::native_op == PowNative::IPow || lo >= T(0) || hi <= T(0);
    } else if constexpr (P::domain == PowDomain::SignConsistent) {
        return lo > T(0) || hi < T(0);
    } else if constexpr (P::domain == PowDomain::Sqrt) {
        return lo >= T(0) && c > T(0);
    } else {
        return lo > T(0);
    }
}

template <Scalar T> JNP_HD JNP_FORCEINLINE Interval<T> pow_outward_image(T lo, T hi) {
    constexpr T tolerance = T(8) * machine_eps<T>();
    return {lo == pos_inf<T>() ? max_finite<T>()
                               : lo - (tolerance * math::fabs(lo) + tiny_normal<T>()),
            hi == -pos_inf<T>() ? -max_finite<T>()
                                : hi + (tolerance * math::fabs(hi) + tiny_normal<T>())};
}

template <Scalar T, class C> struct PowSharpPolicy;

} // namespace detail

// primitives/power.py emits the static Config policy. Scalar must match T.
// - Native: native_op, exponent, int_exponent, is_integer, has_image, power_scale_{0,1},
//   p{0,1,2}_exp, third_{0,1}, and exponent_is_{zero,one,two,neg_one,gt_one,negative,
//   even_pos_int,odd_pow_ge3}. IPow adds ipow_exp{1,2}. For any integer exponent field,
//   a corresponding *_wide type carries the exact binary expansion if it exceeds int.
// - Scalar: Plan1, Plan2 and Plan3 each have an available flag. Active plans supply kind,
//   domain, increasing, flips, top_const, deriv_{lo,hi,exp}, t_series, tail, exp_minus_deg,
//   n_series, n_weights, series and weights. Active Plans 2 and 3 add lower and lower_weights.
//   has_deg1 identifies an active Plan1.
// - Positive power: has_inverse_params enables p/k/m/n_{lo,hi}, convex_power, ratio_increasing,
//   refine and m_convex.
// - Sharp: has_sharp enables sharp_{bands,closed,radical,even,is_neg_two,is_three,subtract,
//   reverse_subtract,p_minus_one,p_minus_two,curvature_scale,deriv_exponents,deriv_scales,
//   second_scale}. Integer policies add sharp_int{1,2}. Nonradical fractional searches use
//   sharp_radius, sharp_series and sharp_series_prime and their sharp_reverse counterparts.
//   The half-integer radical searches use only the forward series for coefficient evaluation.
template <Scalar T, class Config> struct Pow {
    using Scalar = T;

  private:
    using N = math::NativeJax<T>;
    template <int Deg> using Plan = detail::PowPlan<Config, Deg>;
    using I = Interval<T>;

    template <int Dim> using Top = Vec<I, MonomialBasis<Dim, 2>::n_top>;
    template <int Dim> using Fixed = Vec<T, MonomialBasis<Dim, 2>::n_fixed>;

    static constexpr bool fractional_centered =
        !Config::exponent_is_negative && !Config::exponent_is_zero && !Config::is_integer;

    template <int Dim> JNP_HD JNP_FORCEINLINE static Top<Dim> invalid_top() {
        Top<Dim> result{};
        for (int k = 0; k < MonomialBasis<Dim, 2>::n_top; ++k) {
            result[k] = I::nan();
        }
        return result;
    }

    template <int Dim, usize K>
    JNP_HD JNP_FORCEINLINE static I gradient_product(const Prepared<T, Dim, 2> &p) {
        static constexpr QuadraticLayout<Dim> layout{};
        constexpr int i = comp::detail::gradient_row<Dim, layout.pair_a[K]>();
        constexpr int j = comp::detail::gradient_row<Dim, layout.pair_b[K]>();
        const auto gg = interval::mul_points(p.r[i], p.r[j]);
        if constexpr (i != j) {
            return interval::mul_point(gg, T(2));
        }
        return gg;
    }

  public:
    template <int Deg>
        requires(Deg >= 1 && Deg <= 3 && Plan<Deg>::available)
    JNP_HD JNP_FORCEINLINE static Jet<T, Deg> native_jet(T c) {
        Jet<T, Deg> result{};
        constexpr auto op = Config::native_op;
        if constexpr (op == PowNative::Sqrt) {
            const T s = N::sqrt(c);
            constexpr T half = T(0.5f);
            result.coeffs[0] = s;
            if constexpr (Deg >= 2) {
                result.coeffs[1] = N::mul(half, N::rsqrt(c));
            }
            if constexpr (Deg >= 3) {
                result.coeffs[2] = N::mul(
                    N::mul(N::mul(-N::div(half, s), half), N::div(T(1), N::mul(s, s))), half);
            }
        } else if constexpr (op == PowNative::Rsqrt) {
            const T r = N::rsqrt(c);
            result.coeffs[0] = r;
            if constexpr (Deg >= 2) {
                const T q = N::mul(N::div(r, c), T(-0.5f));
                result.coeffs[1] = q;
                if constexpr (Deg >= 3) {
                    result.coeffs[2] = N::mul(
                        N::add(N::div(q, c), N::mul(N::mul(r, T(-1)), N::div(T(1), N::mul(c, c)))),
                        T(-0.25f));
                }
            }
        } else if constexpr (op == PowNative::Cbrt) {
            const T u = N::cbrt(c);
            result.coeffs[0] = u;
            if constexpr (Deg >= 2) {
                const T uu = N::mul(u, u);
                const T p1 = N::mul(N::div(T(1), uu), Config::third_0);
                result.coeffs[1] = p1;
                if constexpr (Deg >= 3) {
                    result.coeffs[2] = N::mul(
                        N::mul(p1, N::mul(N::div(T(1), N::mul(u, uu)), T(-2))), Config::third_1);
                }
            }
        } else if constexpr (op == PowNative::Reciprocal) {
            result.coeffs[0] = N::div(T(1), c);
            if constexpr (Deg >= 2) {
                const T square = N::mul(c, c);
                result.coeffs[1] = -N::div(T(1), square);
                if constexpr (Deg >= 3) {
                    result.coeffs[2] = N::div(T(1), N::mul(c, square));
                }
            }
        } else if constexpr (op == PowNative::IPow) {
            result.coeffs[0] =
                detail::pow_native_integer<decltype(detail::pow_ipow_exponent<Config, 0>())>(c);
            if constexpr (Deg >= 2 && !Config::exponent_is_zero) {
                if constexpr (Config::exponent_is_one) {
                    result.coeffs[1] = T(1);
                } else {
                    const T first = detail::pow_native_integer<
                        decltype(detail::pow_ipow_exponent<Config, 1>())>(c);
                    result.coeffs[1] = N::mul(Config::power_scale_0, first);
                    if constexpr (Deg >= 3) {
                        if constexpr (Config::exponent_is_two) {
                            result.coeffs[2] = T(1);
                        } else {
                            const T second = detail::pow_native_integer<
                                decltype(detail::pow_ipow_exponent<Config, 2>())>(c);
                            result.coeffs[2] = N::mul(N::mul(Config::power_scale_0,
                                                             N::mul(Config::power_scale_1, second)),
                                                      T(0.5f));
                        }
                    }
                }
            }
        } else {
            result.coeffs[0] = detail::pow_literal<0, T, Config>(c);
            if constexpr (Deg >= 2) {
                result.coeffs[1] =
                    N::mul(detail::pow_literal<1, T, Config>(c), Config::power_scale_0);
            }
            if constexpr (Deg >= 3) {
                result.coeffs[2] =
                    N::mul(detail::pow_literal<2, T, Config>(c), Config::power_scale_1);
            }
        }
        return result;
    }

    template <int Deg>
        requires(Deg >= 1 && Deg <= 3 && Plan<Deg>::available)
    JNP_HD JNP_FORCEINLINE static I ratio(T c, T x) {
        using P = Plan<Deg>;
        if constexpr (P::kind == PowKind::Constant) {
            return I::point(P::top_const);
        } else if constexpr (P::kind == PowKind::Polynomial) {
            return detail::pow_polynomial_ratio<P>(c, x);
        } else if constexpr (P::kind == PowKind::General) {
            return detail::pow_general_ratio<Config, Deg>(c, x);
        } else if constexpr (P::kind == PowKind::Derivative) {
            return detail::pow_derivative_image<P>(I{math::fmin(c, x), math::fmax(c, x)});
        } else {
            const T value = detail::pow_root_ratio<Deg, P::kind>(c, x);
            const T pad = (T(64) * machine_eps<T>()) * math::fabs(value) + guard_tiny<T>();
            return detail::pow_padded(value, pad);
        }
    }

    template <int Deg>
        requires(Deg >= 1 && Deg <= 3 && Plan<Deg>::available)
    JNP_HD JNP_FORCEINLINE static I top_coeff(T c, I dom) {
        using P = Plan<Deg>;
        if (!detail::pow_valid<Config, Deg>(c, dom.lo, dom.hi)) {
            return I::nan();
        }
        if constexpr (P::kind == PowKind::Derivative) {
            return detail::pow_derivative_image<P>(dom);
        } else {
            const auto left = ratio<Deg>(c, dom.lo);
            const auto right = ratio<Deg>(c, dom.hi);
            if constexpr (Config::native_op == PowNative::IPow &&
                          P::domain == PowDomain::NonnegativeOrNonpositive) {
                if (dom.lo < T(0) && dom.hi > T(0)) {
                    if constexpr (Deg == 2) {
                        // For positive even powers the fourth derivative is nonnegative,
                        // so the remainder is convex in x and minimized at x = -c.
                        const auto minimum = ratio<2>(c, math::clamp(-c, dom.lo, dom.hi));
                        return {math::fmax(T(0), minimum.lo), math::fmax(left.hi, right.hi)};
                    } else {
                        return {T(0), math::fmax(left.hi, right.hi)};
                    }
                }
            }
            bool increasing = P::increasing;
            if constexpr (P::flips) {
                increasing = increasing != (dom.hi <= T(0) && dom.lo < T(0));
            }
            return rules::endpoint_rule(left, right, increasing);
        }
    }

    JNP_HD JNP_FORCEINLINE static I image(I dom)
        requires(Config::has_image)
    {
        if (math::isnan(dom.lo) || math::isnan(dom.hi) || dom.lo > dom.hi) {
            return I::nan();
        }
        if constexpr (Config::exponent_is_neg_one) {
            return interval::reciprocal(dom);
        } else if constexpr (Config::native_op == PowNative::IPow) {
            if constexpr (requires { typename Config::int_exponent_wide; }) {
                return detail::pow_wide_interval<typename Config::int_exponent_wide>(dom);
            } else {
                return interval::int_pow<Config::int_exponent>(dom);
            }
        } else if constexpr (Config::exponent_is_zero || Config::exponent_is_one ||
                             Config::exponent_is_two) {
            return interval::int_pow<Config::int_exponent>(dom);
        } else {
            constexpr bool nonnegative =
                !Config::is_integer && Config::native_op != PowNative::Cbrt;
            if constexpr (nonnegative) {
                if (dom.lo < T(0)) {
                    return I::nan();
                }
            }
            const auto evaluate = [](T x) {
                if constexpr (Config::native_op == PowNative::Sqrt) {
                    return N::sqrt(x);
                } else if constexpr (Config::native_op == PowNative::Cbrt) {
                    return N::cbrt(x);
                } else {
                    return detail::pow_literal<0, T, Config>(x);
                }
            };
            const T x = evaluate(dom.lo);
            const T y = evaluate(dom.hi);
            auto result = detail::pow_outward_image(math::fmin(x, y), math::fmax(x, y));
            if constexpr (Config::exponent_is_even_pos_int) {
                if (dom.lo <= T(0) && dom.hi >= T(0)) {
                    result.lo = T(0);
                }
            }
            if constexpr (nonnegative) {
                result.lo = math::fmax(result.lo, T(0));
            }
            return result;
        }
    }

    template <int Dim>
    JNP_HD JNP_FORCEINLINE static bool reciprocal_valid(const Prepared<T, Dim, 2> &p, T slope,
                                                        const Fixed<Dim> &out_fixed) {
        using interval::normal::is_normal;
        const T c = p.r[0];
        bool good = is_normal(p.U) && p.U.lo <= c && c <= p.U.hi && is_normal(I::point(c)) &&
                    is_normal(I::point(out_fixed[0])) && is_normal(I::point(slope)) &&
                    (slope != T(0) || Config::exponent_is_zero ||
                     (c == T(0) && Config::exponent_is_gt_one));
        const auto axis = [&]<usize Axis>() {
            constexpr int row = comp::detail::gradient_row<Dim, Axis>();
            const T g = p.r[row];
            const I z = p.X[Axis];
            good = good && is_normal(z) && z.lo <= T(0) && z.hi >= T(0) && is_normal(I::point(g)) &&
                   is_normal(I::point(out_fixed[row])) &&
                   interval::normal::normal_product(slope, g) &&
                   (slope == T(0) || g == T(0) || out_fixed[row] != T(0));
        };
        [&]<usize... Axes>(index_sequence<Axes...>) {
            (axis.template operator()<Axes>(), ...);
        }(make_index_sequence<Dim>{});
        for (int k = 0; k < MonomialBasis<Dim, 2>::n_top; ++k) {
            good = good && is_normal(p.a[k]) && p.a[k].lo <= p.a[k].hi;
        }
        return good;
    }

    template <int Dim>
    JNP_HD JNP_FORCEINLINE static bool centered_valid(const Prepared<T, Dim, 2> &p, T slope,
                                                      const Fixed<Dim> &out_fixed, I curve) {
        if constexpr (fractional_centered) {
            return p.U.lo <= p.r[0] && p.r[0] <= p.U.hi && !math::isnan(curve.lo);
        } else {
            return reciprocal_valid<Dim>(p, slope, out_fixed);
        }
    }

  private:
    template <int Dim> struct CenteredHooks {
        JNP_HD JNP_FORCEINLINE static I add(I a, I b) {
            if constexpr (fractional_centered) {
                return interval::add(a, b);
            } else {
                return interval::normal::add(a, b);
            }
        }

        JNP_HD JNP_FORCEINLINE static I mul(I a, I b) {
            if constexpr (fractional_centered) {
                return interval::mul(a, b);
            } else {
                return interval::normal::mul(a, b);
            }
        }

        JNP_HD JNP_FORCEINLINE static I mul_points(T a, T b) {
            if constexpr (fractional_centered) {
                return interval::mul_points(a, b);
            } else {
                return interval::normal::mul_points(a, b);
            }
        }

        JNP_HD JNP_FORCEINLINE static I mul_point(I a, T b) {
            if constexpr (fractional_centered) {
                return interval::mul_point(a, b);
            } else {
                return interval::normal::mul_point(a, b);
            }
        }

        JNP_HD JNP_FORCEINLINE static I ratios(T c, I dom, I curve) {
            if constexpr (fractional_centered && !Config::has_deg1) {
                const auto center = I::point(c);
                const auto derivative =
                    mul(mul_point(image(center), Config::exponent), interval::reciprocal(center));
                return add(derivative, mul(curve, add(dom, I::point(-c))));
            } else {
                const auto value = top_coeff<1>(c, dom);
                if constexpr (Config::exponent_is_odd_pow_ge3) {
                    if (!interval::normal::is_normal(value)) {
                        return add(top_coeff<1>(c, I::point(c)),
                                   mul(curve, add(dom, I::point(-c))));
                    }
                }
                return value;
            }
        }

        JNP_HD JNP_FORCEINLINE static I offset(const Prepared<T, Dim, 2> &p) {
            if constexpr (fractional_centered) {
                return add(p.V, I::point(-p.r[0]));
            } else {
                return p.offset;
            }
        }

        JNP_HD JNP_FORCEINLINE static comp::CenteredTerms<T>
        active_terms(const Prepared<T, Dim, 2> &p, T gi, T gj, I q, I a, I factor, I secant) {
            if constexpr (fractional_centered) {
                if (gi == T(0) || gj == T(0)) {
                    q = I{};
                }
                if (!has_gradient(p)) {
                    factor = secant;
                }
                if (a.lo == T(0) && a.hi == T(0)) {
                    return {q, I{}};
                }
            }
            return {q, mul(factor, a)};
        }

        JNP_HD JNP_FORCEINLINE static bool valid(const Prepared<T, Dim, 2> &p, T slope,
                                                 const Fixed<Dim> &out_fixed, I curve) {
            return centered_valid<Dim>(p, slope, out_fixed, curve);
        }
    };

    template <int Dim>
    JNP_HD JNP_FORCEINLINE static bool has_gradient(const Prepared<T, Dim, 2> &p) {
        bool nonzero = false;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int row = 1; row <= Dim; ++row) {
            nonzero = nonzero || p.r[row] != T(0);
        }
        return nonzero;
    }

    template <bool Weight, bool Upper> JNP_HD JNP_FORCEINLINE static T power_side(I x) {
        constexpr T lo = Weight ? Config::m_lo : Config::n_lo;
        constexpr T hi = Weight ? Config::m_hi : Config::n_hi;
        constexpr bool use_hi = (lo >= T(0)) == Upper;
        const T t = use_hi ? x.hi : x.lo;
        if constexpr (lo == T(0) && hi == T(0)) {
            return T(1);
        } else if constexpr (lo == T(1) && hi == T(1)) {
            return t;
        } else if constexpr (lo == T(2) && hi == T(2)) {
            const auto result = interval::square(I::point(t));
            return Upper ? result.hi : result.lo;
        } else if constexpr (lo == T(-1) && hi == T(-1)) {
            const auto result = interval::reciprocal(I::point(t));
            return Upper ? result.hi : result.lo;
        } else {
            const T e = (t >= T(1)) == Upper ? hi : lo;
            T value;
            if constexpr (lo == T(3) && hi == T(3)) {
                value = N::mul(t, N::mul(t, t));
            } else {
                value = N::pow(t, e);
            }
            const auto result = detail::pow_outward_image(value, value);
            if constexpr (Upper) {
                return result.hi;
            } else {
                return lo != hi || math::round(lo) != lo ? math::fmax(T(0), result.lo) : result.lo;
            }
        }
    }

    JNP_HD JNP_FORCEINLINE static I slope_bound(T x, T y) {
        if constexpr (Config::has_deg1) {
            return ratio<1>(x, y);
        } else {
            const I segment{math::fmin(x, y), math::fmax(x, y)};
            return interval::mul(I{Config::p_lo, Config::p_hi},
                                 interval::mul(image(segment), interval::reciprocal(segment)));
        }
    }

    struct Spine {
        I value, weight;
    };

    JNP_HD JNP_FORCEINLINE static Spine spine(T c, T k, I offset) {
        const auto w = interval::add(I::point(T(1)), interval::mul_point(offset, k));
        return {interval::add(I::point(c), interval::mul(offset, w)), w};
    }

    struct CurvatureEndpoint {
        T x;
        I weight, span;
    };

    template <bool Upper>
    JNP_HD JNP_FORCEINLINE static CurvatureEndpoint endpoint_argument(T c, T k, I offset) {
        auto [v, w] = spine(c, k, offset);
        const auto [va, wa] = spine(c, k, I::point(offset.lo));
        const auto [vb, wb] = spine(c, k, I::point(offset.hi));
        const I one = I::point(T(1));
        const auto deriv =
            interval::add(one, interval::mul_point(interval::mul_point(offset, k), T(2)));
        if (deriv.lo >= T(0) || deriv.hi <= T(0)) {
            v = interval::hull(va, vb);
        }
        I span = v;
        I weight = w;
        const auto pm = interval::add(I{Config::p_lo, Config::p_hi}, I::point(T(-0.5f)));
        const auto base = interval::add(interval::mul_point(interval::mul_points(c, k), T(6)),
                                        I::point(T(-1.5f)));
        const auto sign =
            interval::mul(deriv, interval::add(interval::mul(pm, interval::square(deriv)), base));
        if (sign.lo >= T(0) || sign.hi <= T(0)) {
            const bool increasing = (sign.lo >= T(0)) == Config::convex_power;
            span = increasing == Upper ? vb : va;
            weight = increasing == Upper ? wb : wa;
        }
        return {Upper == Config::ratio_increasing ? span.hi : span.lo, interval::square(weight), v};
    }

  public:
    template <int Dim>
        requires(Plan<2>::available)
    JNP_HD JNP_FORCEINLINE static Top<Dim> centered_top(const Prepared<T, Dim, 2> &p, I curve,
                                                        T slope, const Fixed<Dim> &out_fixed) {
        return comp::centered_transfer<CenteredHooks<Dim>>(p, curve, slope, out_fixed);
    }

    template <int Dim>
        requires(Config::has_inverse_params)
    JNP_HD JNP_FORCEINLINE static Top<Dim> inverse_map_candidate(const Prepared<T, Dim, 2> &p) {
        const T c = p.r[0];
        const I offset = interval::add(p.V, I::point(-c));
        const I cp = I::point(c);
        const I invc = interval::reciprocal(cp);
        const I s = image(cp);
        const I y = interval::mul(image(p.U), interval::reciprocal(s));
        const I one = I::point(T(1));
        const I power{Config::p_lo, Config::p_hi};
        const I w = interval::add(one, interval::mul(interval::mul(offset, invc), power));
        if (!has_gradient(p) || !(w.lo > T(0) && y.lo > T(0))) {
            return invalid_top<Dim>();
        }
        I weight;
        if constexpr (Config::refine) {
            const I neg = I::point(T(-1));
            const I inv3 = interval::reciprocal(I::point(T(3)));
            const I center = interval::add(one, interval::mul(interval::add(w, neg), inv3));
            const T endpoint = power_side<true, Config::m_convex>(w);
            const I chord =
                interval::add(one, interval::mul(interval::add(I::point(endpoint), neg), inv3));
            if constexpr (Config::m_convex) {
                weight = {power_side<true, false>(center), chord.hi};
            } else {
                weight = {chord.lo, power_side<true, true>(center)};
            }
        } else {
            const I span{math::fmin(T(1), w.lo), math::fmax(T(1), w.hi)};
            weight = {power_side<true, false>(span), power_side<true, true>(span)};
        }
        const I curve_weight =
            interval::mul(interval::mul(invc, weight), I{Config::k_lo, Config::k_hi});
        const I segment{math::fmin(w.lo, y.lo), math::fmax(w.hi, y.hi)};
        const I sec{power_side<false, false>(segment), power_side<false, true>(segment)};
        const I scale = interval::mul(interval::mul(interval::mul(s, invc), sec), power);
        Top<Dim> result{};
        const auto coefficient = [&]<usize K>() {
            const I shift = interval::mul(gradient_product<Dim, K>(p), curve_weight);
            result[K] = interval::mul(scale, interval::sub(p.a[K], shift));
        };
        [&]<usize... K>(index_sequence<K...>) {
            (coefficient.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        return result;
    }

    template <int Dim>
        requires(Config::has_inverse_params)
    JNP_HD JNP_FORCEINLINE static Top<Dim>
    endpoint_curvature_candidate(const Prepared<T, Dim, 2> &p) {
        const T c = p.r[0];
        const I offset = interval::add(p.V, I::point(-c));
        if (!(p.U.lo > T(0))) {
            return invalid_top<Dim>();
        }
        T low = pos_inf<T>();
        T high = -pos_inf<T>();
        bool coupled = true;
        static constexpr QuadraticLayout<Dim> layout{};
        const auto coupling = [&]<usize K>() {
            constexpr int i = comp::detail::gradient_row<Dim, layout.pair_a[K]>();
            constexpr int j = comp::detail::gradient_row<Dim, layout.pair_b[K]>();
            const auto a = p.a[K];
            if (p.r[i] != T(0) && p.r[j] != T(0)) {
                const auto b = interval::mul(a, interval::reciprocal(gradient_product<Dim, K>(p)));
                low = math::fmin(low, b.lo);
                high = math::fmax(high, b.hi);
                coupled = coupled && math::isfinite(b.lo) && math::isfinite(b.hi);
            } else {
                coupled = coupled && a.lo == T(0) && a.hi == T(0);
            }
        };
        [&]<usize... K>(index_sequence<K...>) {
            (coupling.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        if (!coupled || low > high) {
            return invalid_top<Dim>();
        }
        const auto [xl, wl, vl] = endpoint_argument<false>(c, low, offset);
        const auto [xu, wu, vu] = endpoint_argument<true>(c, high, offset);
        const I derivative = slope_bound(c, c);
        const T ql = interval::add(interval::mul_point(derivative, low),
                                   interval::mul_point(wl, ratio<2>(c, xl).lo))
                         .lo;
        const T qu = interval::add(interval::mul_point(derivative, high),
                                   interval::mul_point(wu, ratio<2>(c, xu).hi))
                         .hi;
        const T sx = Config::convex_power ? math::fmax(vl.hi, vu.hi) : math::fmin(vl.lo, vu.lo);
        const T sy = Config::convex_power ? p.U.hi : p.U.lo;
        const T transport = slope_bound(sx, sy).hi;
        const I demand =
            interval::mul_point(interval::sub(I::point(high), I::point(low)), transport);
        const I width = interval::sub(I::point(qu), I::point(ql));
        const T pad =
            math::fmax(T(0), interval::mul_point(interval::sub(demand, width), T(0.5f)).hi);
        if (!(vl.lo > T(0) && vu.lo > T(0) && offset.lo <= T(0) && offset.hi >= T(0) &&
              math::isfinite(transport) && math::isfinite(demand.hi) && math::isfinite(ql) &&
              math::isfinite(qu) && ql <= qu)) {
            return invalid_top<Dim>();
        }
        const I both = interval::add(I{ql, qu}, I{-pad, pad});
        Top<Dim> result{};
        const auto coefficient = [&]<usize K>() {
            result[K] = interval::mul(gradient_product<Dim, K>(p), both);
        };
        [&]<usize... K>(index_sequence<K...>) {
            (coefficient.template operator()<K>(), ...);
        }(make_index_sequence<MonomialBasis<Dim, 2>::n_top>{});
        return result;
    }

    // Large integer powers use a derivative image in the standalone
    // rule. Their composition policy has the sharper divided differences.
    static constexpr bool sharp_affine_remainder = Config::sharp_affine_remainder;

    JNP_HD JNP_FORCEINLINE static I sharp_quadratic(const Prepared<T, 1, 2> &p)
        requires(Config::has_sharp)
    {
        return comp::sharp::transfer<detail::PowSharpPolicy<T, Config>>(p);
    }
};

namespace detail {

template <Scalar T, class C> struct PowSharpPolicy : comp::sharp::DefaultSharpPolicy<T> {
    using N = math::NativeJax<T>;
    using Plan = PowPlan<C, 2>;
    static constexpr int bands = C::sharp_bands;
    static constexpr int steps = same_as<T, float> ? 15 : 30;
    static constexpr auto kind = Plan::kind;

    struct State {
        T c, value, root;
    };

    JNP_HD JNP_FORCEINLINE static bool check_domain(T c, T lo, T hi) {
        if constexpr (kind == PowKind::Reciprocal) {
            return lo > T(0) || hi < T(0);
        }
        return pow_valid<C, 2>(c, lo, hi);
    }

    struct Band {
        T lo, hi;
        bool increasing;
    };

    JNP_HD JNP_FORCEINLINE static Band partition(T c, T lo, T hi, int band) {
        if constexpr (bands == 2) {
            return band == 0 ? Band{lo, math::fmin(hi, T(0)), !C::sharp_even}
                             : Band{math::fmax(lo, T(0)), hi, true};
        } else if constexpr (C::exponent_is_negative && C::sharp_even) {
            return {lo, hi, c < T(0)};
        } else {
            return {lo, hi, !C::exponent_is_negative};
        }
    }

    JNP_HD JNP_FORCEINLINE static State center(T c) {
        if constexpr (C::is_integer) {
            return {c, T(0), T(0)};
        } else if constexpr (kind == PowKind::Cbrt) {
            const T root = N::cbrt(c);
            return {c, root, root};
        } else if constexpr (C::sharp_radical) {
            return {c, N::pow(c, C::exponent), N::sqrt(c)};
        } else {
            return {c, N::pow(c, C::exponent), T(0)};
        }
    }

    JNP_HD JNP_FORCEINLINE static T linear(const State &state, T a) {
        const T c = state.c;
        if constexpr (kind == PowKind::Reciprocal) {
            return math::fast_div(math::fast_div(-a, c), c);
        } else if constexpr (C::exponent_is_zero) {
            return T(0);
        } else if constexpr (C::is_integer) {
            using Exp = decltype(pow_sharp_exponent<C, 1>());
            return (C::exponent * pow_native_integer<Exp>(c)) * a;
        } else {
            return math::fast_div(C::exponent * state.value, c) * a;
        }
    }

    struct Factors {
        T value, prime;
    };

    struct DividedDifferences {
        T fc, fp, fy, fq, fs, fb, fd;
    };

    JNP_HD JNP_FORCEINLINE static DividedDifferences multiply(DividedDifferences f,
                                                              DividedDifferences g, T delta) {
        return {
            f.fc * g.fc,
            math::fma(f.fp, g.fc, f.fc * g.fp),
            f.fy * g.fy,
            math::fma(f.fq, g.fy, f.fy * g.fq),
            math::fma(f.fy, g.fs, f.fs * g.fc),
            math::fma(f.fy, g.fb, math::fma(f.fs, g.fp, f.fb * g.fc)),
            math::fma(
                f.fq, g.fb,
                math::fma(f.fy, g.fd, math::fma(math::fma(delta, f.fd, f.fb), g.fp, f.fd * g.fc))),
        };
    }

    template <class Exp> JNP_HD JNP_FORCEINLINE static Factors integer_factors(T c, T delta, T y) {
        if constexpr (Exp::count == 0) {
            return {T(0), T(0)};
        } else if constexpr (!Exp::negative && Exp::count == 3) {
            constexpr int exponent = 4 + (Exp::bit(1) ? 2 : 0) + (Exp::bit(0) ? 1 : 0);
            T b = T(1);
            T bp = T(0);
            T cp = T(1);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int j = 0; j < exponent - 2; ++j) {
                cp *= c;
                bp = math::fma(bp, y, b);
                b = math::fma(b, y, T(j + 2) * cp);
            }
            return {b, bp};
        } else {
            DividedDifferences base;
            if constexpr (Exp::negative) {
                const T fc = math::fast_div(T(1), c);
                const T fy = math::fast_div(T(1), y);
                const T secant = -fc * fy;
                const T ratio = -secant * fc;
                base = {fc, -fc * fc, fy, -fy * fy, secant, ratio, -ratio * fy};
            } else {
                base = {c, T(1), y, T(1), T(1), T(0), T(0)};
            }
            auto result = base;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int i = Exp::count - 2; i >= 0; --i) {
                result = multiply(result, result, delta);
                if (Exp::bit(i)) {
                    result = multiply(base, result, delta);
                }
            }
            return {result.fb, result.fd};
        }
    }

    template <bool Backward>
    JNP_HD JNP_FORCEINLINE static Factors fractional_factors(T c, T delta, T y) {
        constexpr T p = Backward ? C::sharp_p_minus_one : C::exponent;
        const T x = math::fast_div(delta, c);
        if (math::fabs(x) <= C::sharp_radius) {
            if constexpr (Backward) {
                return {math::horner(x, C::sharp_reverse), math::horner(x, C::sharp_reverse_prime)};
            } else {
                return {math::horner(x, C::sharp_series), math::horner(x, C::sharp_series_prime)};
            }
        }
        const T r = math::fast_div(y, c);
        const T log_ratio = math::log(r);
        const T diff = math::expm1(p * log_ratio);
        constexpr bool subtract = Backward ? C::sharp_reverse_subtract : C::sharp_subtract;
        const T slope_diff =
            subtract && r >= T(0.5f)
                ? math::fast_div(diff - x, r)
                : math::expm1((Backward ? C::sharp_p_minus_two : C::sharp_p_minus_one) * log_ratio);
        const T b = math::fast_div(math::fast_div(diff, x) - p, x);
        const T bp = math::fast_div(math::fma(p, math::fast_div(slope_diff, x), T(-2) * b), x);
        return {b, bp};
    }

    JNP_HD JNP_FORCEINLINE static T ratio(const State &state, T delta, T y) {
        const T c = state.c;
        if constexpr (kind == PowKind::Reciprocal) {
            return math::fast_div(math::fast_div(math::fast_div(T(1), c), c), y);
        } else if constexpr (C::is_integer) {
            if constexpr (C::sharp_is_neg_two) {
                const T ic = math::fast_div(T(1), c);
                const T iy = math::fast_div(T(1), y);
                return ((ic * iy) * ic) * math::fma(T(2), ic, iy);
            } else {
                using Exp = decltype(pow_sharp_exponent<C, 0>());
                return integer_factors<Exp>(c, delta, y).value;
            }
        } else if constexpr (kind == PowKind::Sqrt || kind == PowKind::Rsqrt ||
                             kind == PowKind::Cbrt) {
            return pow_root_ratio<2, kind>(c, y);
        } else {
            const T scale = math::fast_div(math::fast_div(state.value, c), c);
            return scale * fractional_factors<false>(c, delta, y).value;
        }
    }

    JNP_HD JNP_FORCEINLINE static T evaluate(const State &state, T g, T a, T h, T, T, T y)
        requires(kind == PowKind::Sqrt)
    {
        const T u = N::sqrt(y);
        const T v = N::sqrt(state.c);
        const T left = (T(2) * a * v) * u;
        const T right = math::fma(g, h, -(T(2) * a) * state.c);
        // Rationalize away cancellation, including exact squares.
        if ((left > T(0) && right > T(0)) || (left < T(0) && right < T(0))) {
            const T factor = math::fast_div(h, u + v);
            const T disc = math::fma(T(4) * a, state.c, -g * g);
            return math::fast_div(math::fast_div(disc, left + right) * factor * factor, T(2) * v);
        }
        return math::fast_div(math::fast_div(math::fast_div(left - right, u + v), u + v), T(2) * v);
    }

    JNP_HD JNP_FORCEINLINE static T extreme(T hull, T v, bool upper) {
        return upper ? math::fmax(hull, v) : math::fmin(hull, v);
    }

    JNP_HD JNP_FORCEINLINE static T closed_branch(const State &state, T g, T a, T lo, T hi, T yl,
                                                  T yu, bool upper) {
        const T c = state.c;
        T bound = upper ? -pos_inf<T>() : pos_inf<T>();
        if (a != T(0)) {
            const T t = math::fast_div(-g, a);
            if (t != T(0) && lo <= t && t <= hi && yl <= c && c <= yu) {
                bound = linear(state, a);
            }
        }
        if constexpr (kind == PowKind::Reciprocal) {
            if (a != T(0) && g != T(0)) {
                const T ac2 = (T(2) * a) * c;
                const T g2 = g * g;
                const T t = math::fast_div(math::fast_div(ac2 - g2, g), a);
                const T y = math::fma(t, math::fma(a, t, g), c);
                if (t != T(0) && lo <= t && t <= hi && yl <= y && y <= yu) {
                    const T v = math::fast_div(math::fast_div(a, c), c) *
                                math::fast_div(g2, T(2) * ac2 - g2);
                    bound = extreme(bound, v, upper);
                }
            }
        } else if constexpr (kind == PowKind::Sqrt) {
            if (yl <= T(0) && T(0) <= yu) {
                const auto roots = math::quadratic_preimages(g, a, -c);
                for (int i = 0; i < 2; ++i) {
                    const T t = roots[i];
                    if (t != T(0) && lo <= t && t <= hi) {
                        bound = extreme(
                            bound, evaluate(state, g, a, math::fma(a, t, g), t, -c, T(0)), upper);
                    }
                }
            }
        } else if constexpr (C::sharp_is_three) {
            if (a != T(0)) {
                const auto roots = math::quadratic_preimages(T(5) * a * g, T(4) * a * a,
                                                             -math::fma(T(6) * a, c, g * g));
                for (int i = 0; i < 2; ++i) {
                    const T t = roots[i];
                    if (t != T(0) && lo <= t && t <= hi) {
                        const T h = math::fma(a, t, g);
                        const T y = math::fma(t, h, c);
                        if (yl <= y && y <= yu) {
                            bound = extreme(
                                bound, math::fma(ratio(state, t * h, y) * h, h, linear(state, a)),
                                upper);
                        }
                    }
                }
            }
        }
        return bound;
    }

    struct RadicalTerms {
        T numerator, denominator;
    };

    JNP_HD JNP_FORCEINLINE static RadicalTerms radical_weights(const State &state, T y) {
        const T u = kind == PowKind::Cbrt ? N::cbrt(y) : N::sqrt(y);
        const T inv = math::fast_div(T(1), u + state.root);
        return {u * inv, state.root * inv};
    }

    JNP_HD JNP_FORCEINLINE static RadicalTerms log_derivative(T q, T s) {
        const T k = q * s;
        if constexpr (kind == PowKind::Rsqrt) {
            return {-(T(1) + k), T(1) + s};
        } else if constexpr (kind == PowKind::Cbrt) {
            return {-q * (T(1) + k), (T(1) + s) * (T(1) - k)};
        } else if constexpr (!C::exponent_is_negative) {
            const T num = math::fma(s, T(1) + k, math::fma(T(-3), k, T(2)));
            return {q * q * (T(1) + k), num};
        } else {
            static constexpr T b[] = {
                T(35) / T(32),  T(-35) / T(32), T(70) / T(32),
                T(-14) / T(32), T(7) / T(32),   T(1) / T(32),
            };
            static constexpr T d[] = {T(105) / T(64), T(189) / T(64), T(27) / T(64), T(-1) / T(64)};
            const T w = s - q;
            return {-math::horner(w * w, d), math::horner(w, b)};
        }
    }

    JNP_HD JNP_FORCEINLINE static RadicalTerms reverse_ratio(T q, T s) {
        const T k = q * s;
        if constexpr (kind == PowKind::Rsqrt) {
            const T num = math::fma(s, T(1) + k, math::fma(T(-3), k, T(2)));
            return {-num, T(3) * s};
        } else if constexpr (kind == PowKind::Cbrt) {
            const T z = T(1) - k;
            const T num = math::fma(-s, T(1) + k, math::fma(T(-2), k, T(3)));
            return {-s * num, T(2) * z * z};
        } else if constexpr (!C::exponent_is_negative) {
            return {s * s * (T(1) + s), T(3) * q};
        } else {
            static constexpr T e[] = {
                T(63) / T(128),  T(105) / T(128), T(315) / T(128), T(189) / T(128),
                T(189) / T(128), T(27) / T(128),  T(9) / T(128),   T(-1) / T(128),
            };
            const T s2 = s * s;
            return {-math::horner(s - q, e), T(7) * s * s2 * s2};
        }
    }

    struct Branch {
        State state;
        T g, a;

        template <bool Prime> JNP_HD JNP_FORCEINLINE T sign(T t) const {
            const T c = state.c;
            const T h = math::fma(a, t, g);
            const T y = math::fma(t, h, c);
            if constexpr (C::sharp_is_neg_two) {
                const T q = math::fast_div(y, c);
                if constexpr (Prime) {
                    const T reverse = math::fma(q, q + T(2), T(3));
                    return math::fma(-g * h, math::fast_div(h, c) * reverse,
                                     T(3) * a * math::fma(T(4) * a, t, T(3) * g));
                } else {
                    return h *
                           math::fma(math::fast_div(h, c), math::fma(-g, q + T(2), h), T(3) * a);
                }
            } else if constexpr (C::is_integer) {
                if constexpr (Prime) {
                    using Backward = decltype(pow_sharp_exponent<C, 1>());
                    using Second = decltype(pow_sharp_exponent<C, 2>());
                    const T b = integer_factors<Backward>(y, -t * h, c).value;
                    const T ypp = C::sharp_second_scale * pow_native_integer<Second>(y);
                    return math::fma(a * math::fma(T(4) * a, t, T(3) * g), ypp,
                                     g * h * h * (C::exponent * b));
                } else {
                    using Exp = decltype(pow_sharp_exponent<C, 0>());
                    const auto [b, bp] = integer_factors<Exp>(c, t * h, y);
                    return h * math::fma(h * math::fma(a, t, h), bp, T(2) * a * b);
                }
            } else if constexpr (C::sharp_radical) {
                const auto [q, s] = radical_weights(state, y);
                if constexpr (Prime) {
                    const auto [num, den] = reverse_ratio(q, s);
                    return math::fma(a * math::fma(T(4) * a, t, T(3) * g), c * den,
                                     (g * h) * h * num);
                } else {
                    const auto [num, den] = log_derivative(q, s);
                    return h * math::fma(h * math::fma(a, t, h), num, T(2) * a * (y * den));
                }
            } else if constexpr (Prime) {
                const T b = fractional_factors<true>(y, -t * h, c).value;
                return math::fma(a * math::fma(T(4) * a, t, T(3) * g), C::sharp_p_minus_one * y,
                                 g * h * h * b);
            } else {
                const auto [b, bp] = fractional_factors<false>(c, t * h, y);
                return h * math::fma(h * math::fma(a, t, h), bp, T(2) * a * c * b);
            }
        }
    };

    template <bool Prime> struct Sign {
        const Branch &branch;
        JNP_HD JNP_FORCEINLINE T operator()(T t) const { return branch.template sign<Prime>(t); }
    };

    JNP_HD JNP_FORCEINLINE static T stationary_candidate(const Branch &p, T lo, T hi, bool upper,
                                                         T hull) {
        const T t = T(0.5f) * lo + T(0.5f) * hi;
        const T radius = math::fmax(t - lo, hi - t);
        const T hl = math::fma(p.a, lo, p.g);
        const T hu = math::fma(p.a, hi, p.g);
        const T h_abs = math::fmax(math::fabs(hl), math::fabs(hu));
        const T twice_a = T(2) * p.a;
        const T slope = math::fmax(math::fabs(math::fma(twice_a, lo, p.g)),
                                   math::fabs(math::fma(twice_a, hi, p.g)));
        const T c = p.state.c;
        const T ml = math::fabs(c + lo * hl);
        const T mu = math::fabs(c + hi * hu);
        const T near = math::fmin(math::fabs(c), math::fmin(ml, mu));
        const T far = math::fmax(math::fabs(c), math::fmax(ml, mu));
        const auto magnitude = [&]<int K>() {
            constexpr T e = C::sharp_deriv_exponents[K];
            return C::sharp_deriv_scales[K] * N::pow(e >= T(0) ? far : near, e);
        };
        const T m2 = magnitude.template operator()<0>();
        const T m3 = magnitude.template operator()<1>();
        const T m4 = magnitude.template operator()<2>();
        const T da = math::fabs(p.a) * radius;
        const T dh = h_abs * radius;
        const T db = slope * radius;
        // Bound half |R''| times the squared bracket radius using f'' through f''''.
        T error =
            T(0.5f) * m2 * da * da + ((T(2) * da * db + da * dh) * h_abs) * (m3 * (T(1) / T(6)));
        error += (h_abs * db) * (h_abs * db) * (m4 * (T(1) / T(24)));
        const T h = math::fma(p.a, t, p.g);
        const T r = ratio(p.state, t * h, math::fma(t, h, c));
        const T value = math::fma(r * h, h, linear(p.state, p.a));
        return extreme(hull, upper ? value + error : value - error, upper);
    }

    JNP_HD JNP_FORCEINLINE static T solve(const Branch &p, T lo, T hi, bool upper, T hull) {
        if (lo >= hi) {
            return hull;
        }
        const Sign<false> sign{p};
        const T fl = sign(lo);
        const T fu = sign(hi);
        if (math::crosses(fl, fu)) {
            const auto bracket = math::bisect<steps>(sign, lo, hi, fl >= T(0));
            return stationary_candidate(p, bracket.lo, bracket.hi, upper, hull);
        }
        if (fl == T(0) || fu == T(0)) {
            const T t = fl == T(0) ? lo : hi;
            return stationary_candidate(p, t, t, upper, hull);
        }
        return hull;
    }

    JNP_HD JNP_FORCEINLINE static T isolate(const Branch &p, T lo, T hi, bool upper, T hull) {
        if (lo >= hi) {
            return hull;
        }
        const Sign<true> prime{p};
        const T fl = prime(lo);
        const T fu = prime(hi);
        if (math::crosses(fl, fu)) {
            const auto bracket = math::bisect<steps>(prime, lo, hi, fl >= T(0));
            hull = stationary_candidate(p, bracket.lo, bracket.hi, upper, hull);
            hull = solve(p, lo, bracket.lo, upper, hull);
            return solve(p, bracket.hi, hi, upper, hull);
        }
        return solve(p, lo, hi, upper, hull);
    }

    JNP_HD JNP_FORCEINLINE static T offset(const Branch &p, T delta, T dl, T du, T left, T right,
                                           bool near) {
        if (delta == dl) {
            return left;
        }
        if (delta == du) {
            return right;
        }
        const auto roots = math::quadratic_preimages(p.g, p.a, delta);
        return roots[near ? 0 : 1];
    }

    JNP_HD JNP_FORCEINLINE static T smooth_branch(const Branch &p, T lo, T hi, T yl, T yu,
                                                  bool upper) {
        T hull = upper ? -pos_inf<T>() : pos_inf<T>();
        const T c = p.state.c;
        const T vertex =
            p.a == T(0) ? T(0) : math::clamp(math::fast_div(T(-0.5f) * p.g, p.a), lo, hi);
        const T lo_vertex = math::fmin(vertex, T(0));
        const T hi_vertex = math::fmax(vertex, T(0));
        int i = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
        while (i < 3) {
            const T left = i == 0 ? lo : i == 1 ? lo_vertex : hi_vertex;
            const T right = i == 0 ? lo_vertex : i == 1 ? hi_vertex : hi;
            ++i;
            if (!(left < right)) {
                continue;
            }
            const T dl = math::disp(p.g, p.a, left);
            const T du = math::disp(p.g, p.a, right);
            const T lower = math::fmax(math::fmin(dl, du), yl - c);
            const T end = math::fmin(math::fmax(dl, du), yu - c);
            if (!(lower < end)) {
                continue;
            }
            const bool near = p.a == T(0) || ((dl <= du) == (math::copysign(T(1), p.g) > T(0)));
            const T tl = offset(p, lower, dl, du, left, right, near);
            const T tu = offset(p, end, dl, du, left, right, near);
            T cut = end;
            if (p.a != T(0)) {
                constexpr T exp_minus_two = C::sharp_deriv_exponents[0];
                const T level = math::fast_div(
                    -math::fma(exp_minus_two * p.g, math::fast_div(p.g, p.a), T(6) * c),
                    C::sharp_curvature_scale);
                if (lower < level && level < end) {
                    cut = level;
                }
            }
            const T l = math::fmin(tl, tu);
            const T u = math::fmax(tl, tu);
            const T tcut = offset(p, cut, dl, du, left, right, near);
            int k = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            while (k < 2) {
                hull = isolate(p, k == 0 ? l : tcut, k == 0 ? tcut : u, upper, hull);
                ++k;
            }
        }
        return hull;
    }

    JNP_HD JNP_FORCEINLINE static void stationary(T c, T g, T al, T au, T lo, T hi, T yl, T yu,
                                                  bool, const Vec<T, 4> &, const Vec<T, 4> &,
                                                  T &lower, T &upper, State &state) {
        state = center(c);
        if constexpr (C::sharp_closed) {
            lower = closed_branch(state, g, al, lo, hi, yl, yu, false);
            upper = closed_branch(state, g, au, lo, hi, yl, yu, true);
        } else {
            int side = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            while (side < 2) {
                const bool high = side != 0;
                const T bound = smooth_branch({state, g, high ? au : al}, lo, hi, yl, yu, high);
                if (high) {
                    upper = bound;
                } else {
                    lower = bound;
                }
                ++side;
            }
        }
    }
};

} // namespace detail
} // namespace jnp::prim
