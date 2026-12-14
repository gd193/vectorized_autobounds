#pragma once

#include "jnp/algebra/degree_reduction.hpp"

namespace jnp::algebra {

// Arithmetic on degree-one slopes needs outward interval rounding. For higher
// orders the linear rows stay fixed until a product or composition introduces curvature.
template <int Deg, Form... Forms>
inline constexpr Form linear_result =
    Deg > 1 && ((Forms == Form::Affine) && ...) ? Form::Affine : Form::Taylor;

namespace detail {

template <Scalar T, int Dim, int Deg, Form A, Form B, class Fixed, class Top>
JNP_HD JNP_FORCEINLINE auto combine(const Enclosure<T, Dim, Deg, A> &lhs,
                                    const Enclosure<T, Dim, Deg, B> &rhs, Fixed fixed, Top top) {
    using Result = Enclosure<T, Dim, Deg, linear_result<Deg, A, B>>;
    const Result &a = lhs;
    const Result &b = rhs;
    Result result{};
    [&]<usize... I>(index_sequence<I...>) {
        ((result.fixed[I] = fixed(a.fixed[I], b.fixed[I])), ...);
    }(make_index_sequence<Result::n_fixed>{});
    if constexpr (requires { result.top; }) {
        [&]<usize... I>(index_sequence<I...>) {
            ((result.top[I] = top(a.top[I], b.top[I])), ...);
        }(make_index_sequence<Result::n_top>{});
    }
    return result;
}

} // namespace detail

template <Scalar T, int Dim, int Deg, Form A, Form B>
JNP_HD JNP_FORCEINLINE auto add(const Enclosure<T, Dim, Deg, A> &a,
                                const Enclosure<T, Dim, Deg, B> &b) {
    return detail::combine(a, b, [](T x, T y) { return x + y; }, interval::add<T>);
}

template <Scalar T, int Dim, int Deg, Form A, Form B>
JNP_HD JNP_FORCEINLINE auto sub(const Enclosure<T, Dim, Deg, A> &a,
                                const Enclosure<T, Dim, Deg, B> &b) {
    return detail::combine(a, b, [](T x, T y) { return x - y; }, interval::sub<T>);
}

template <Scalar T, int Dim, int Deg, Form F>
JNP_HD JNP_FORCEINLINE auto scale(const Enclosure<T, Dim, Deg, F> &input, T factor) {
    using Result = Enclosure<T, Dim, Deg, linear_result<Deg, F>>;
    const Result &a = input;
    Result result{};
    [&]<usize... I>(index_sequence<I...>) {
        ((result.fixed[I] = a.fixed[I] * factor), ...);
    }(make_index_sequence<Result::n_fixed>{});
    if constexpr (requires { result.top; }) {
        [&]<usize... I>(index_sequence<I...>) {
            ((result.top[I] = interval::mul_point(a.top[I], factor)), ...);
        }(make_index_sequence<Result::n_top>{});
    }
    return result;
}

namespace detail {

template <int Dim, int Deg, Form A, Form B> struct ProductPlan {
    using Basis = MonomialBasis<Dim, Deg>;
    static constexpr int left_degree = A == Form::Affine ? 1 : Deg;
    static constexpr int right_degree = B == Form::Affine ? 1 : Deg;
    static constexpr int left_size = MonomialBasis<Dim, left_degree>::n_total;
    static constexpr int right_size = MonomialBasis<Dim, right_degree>::n_total;
    static constexpr int degree = left_degree + right_degree;
    // The destination may be larger than the exact product (e.g. linear by
    // linear at order three). Empty coefficient sums then supply the zeros.
    using Reduction = ReductionPlan<Dim, (degree < Deg ? Deg : degree), Deg>;

    struct Pair {
        int left;
        int right;
    };

    struct Table {
        Pair pairs[left_size * right_size]{};
        int offsets[Reduction::src_total + 1]{};
        Vec<int, Dim> exponents[Reduction::n_rows]{};
        int factors[Reduction::n_rows]{};
        int n_factors = 0;
    };

    JNP_HD static consteval Table make_table() {
        Table result{};
        int sources[left_size * right_size]{};
        constexpr auto input = Basis::make_exponents();
        constexpr auto output = Reduction::Source::make_exponents();
        for (int left = 0; left < left_size; ++left) {
            for (int right = 0; right < right_size; ++right) {
                for (int s = 0; s < Reduction::src_total; ++s) {
                    bool matches = true;
                    for (int axis = 0; axis < Dim; ++axis) {
                        if (input.e[left][axis] + input.e[right][axis] != output.e[s][axis]) {
                            matches = false;
                            break;
                        }
                    }
                    if (matches) {
                        sources[left * right_size + right] = s;
                        ++result.offsets[s + 1];
                        break;
                    }
                }
            }
        }

        int next[Reduction::src_total]{};
        for (int s = 0; s < Reduction::src_total; ++s) {
            next[s] = result.offsets[s];
            result.offsets[s + 1] += result.offsets[s];
        }
        // Group by output monomial while preserving the original left-major summation order.
        for (int left = 0; left < left_size; ++left) {
            for (int right = 0; right < right_size; ++right) {
                const int source = sources[left * right_size + right];
                result.pairs[next[source]++] = {left, right};
            }
        }

        constexpr auto reduction = Reduction::make_plan();
        for (int row = 0; row < Reduction::n_rows; ++row) {
            const auto powers = exponent_vector(reduction.rows[row].residual);
            bool nonzero = false;
            for (int axis = 0; axis < Dim; ++axis) {
                nonzero |= powers[axis] != 0;
            }
            if (!nonzero) {
                result.factors[row] = -1;
                continue;
            }

            int factor = 0;
            for (; factor < result.n_factors; ++factor) {
                bool matches = true;
                for (int axis = 0; axis < Dim; ++axis) {
                    matches &= powers[axis] == result.exponents[factor][axis];
                }
                if (matches) {
                    break;
                }
            }
            if (factor == result.n_factors) {
                result.exponents[result.n_factors++] = powers;
            }
            result.factors[row] = factor;
        }
        return result;
    }

    static constexpr Table table = make_table();

    template <usize I, usize J, Scalar T>
    JNP_HD JNP_FORCEINLINE static Interval<T> interval_term(const Enclosure<T, Dim, Deg> &a,
                                                            const Enclosure<T, Dim, Deg> &b) {
        constexpr int fixed = Basis::n_fixed;
        if constexpr (I < fixed && J < fixed) {
            return interval::mul_points(a.fixed[I], b.fixed[J]);
        } else if constexpr (I < fixed) {
            return interval::mul_point(b.top[J - fixed], a.fixed[I]);
        } else if constexpr (J < fixed) {
            return interval::mul_point(a.top[I - fixed], b.fixed[J]);
        } else {
            return interval::mul(a.top[I - fixed], b.top[J - fixed]);
        }
    }

    template <int Source, Scalar T>
    JNP_HD JNP_FORCEINLINE static auto product_coefficient(const Enclosure<T, Dim, Deg> &a,
                                                           const Enclosure<T, Dim, Deg> &b) {
        constexpr int begin = table.offsets[Source];
        constexpr int count = table.offsets[Source + 1] - begin;
        if constexpr (Source < Basis::n_fixed) {
            T sum = T(0);
            [&]<usize... K>(index_sequence<K...>) {
                ((sum = sum + a.fixed[table.pairs[begin + K].left] *
                                  b.fixed[table.pairs[begin + K].right]),
                 ...);
            }(make_index_sequence<count>{});
            return sum;
        } else {
            Interval<T> sum{};
            [&]<usize... K>(index_sequence<K...>) {
                ((sum = interval::add(
                      sum, interval_term<table.pairs[begin + K].left, table.pairs[begin + K].right>(
                               a, b))),
                 ...);
            }(make_index_sequence<count>{});
            return sum;
        }
    }
};

} // namespace detail

template <Scalar T, int Dim, int Deg, Form A, Form B>
JNP_HD JNP_FORCEINLINE Enclosure<T, Dim, Deg> reduced_product(const Enclosure<T, Dim, Deg, A> &lhs,
                                                              const Enclosure<T, Dim, Deg, B> &rhs,
                                                              const Box<T, Dim> &X) {
    const Enclosure<T, Dim, Deg> &a = lhs;
    const Enclosure<T, Dim, Deg> &b = rhs;
    using Product = detail::ProductPlan<Dim, Deg, A, B>;
    using Reduction = typename Product::Reduction;
    Vec<Interval<T>, Product::table.n_factors> factors{};
    [&]<usize... I>(index_sequence<I...>) {
        ((factors[I] = monomial_box<T, Dim, Product::table.exponents[I]>(X)), ...);
    }(make_index_sequence<Product::table.n_factors>{});

    Enclosure<T, Dim, Deg> result{};
    const auto accumulate = [&]<usize I>() {
        constexpr auto row = Reduction::plan.rows[I];
        constexpr int factor = Product::table.factors[I];
        auto term = Product::template product_coefficient<row.source_idx>(a, b);
        if constexpr (factor >= 0) {
            term = interval::mul(term, factors[factor]);
        }
        result.top[row.target_top] = interval::add(result.top[row.target_top], term);
    };
    [&]<usize... I>(index_sequence<I...>) {
        (accumulate.template operator()<I>(), ...);
    }(make_index_sequence<Reduction::n_rows>{});
    // Finish fixed rows last to shorten their live range across degree reduction.
    [&]<usize... I>(index_sequence<I...>) {
        ((result.fixed[I] = Product::template product_coefficient<I>(a, b)), ...);
    }(make_index_sequence<Reduction::dst_fixed>{});

    return result;
}

} // namespace jnp::algebra
