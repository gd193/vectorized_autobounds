#pragma once

#include "jnp/core/config.hpp"

namespace jnp {

template <class A, class B> inline constexpr bool is_same_v = false;
template <class T> inline constexpr bool is_same_v<T, T> = true;
template <class A, class B>
concept same_as = is_same_v<A, B>;

namespace detail {

template <bool Cond, class T, class F> struct Conditional {
    using type = T;
};
template <class T, class F> struct Conditional<false, T, F> {
    using type = F;
};

} // namespace detail

template <bool Cond, class T, class F>
using conditional_t = typename detail::Conditional<Cond, T, F>::type;

template <class T>
concept Scalar = same_as<T, float> || same_as<T, double>;

template <usize... Indices> struct index_sequence {};

namespace detail {

template <class Left, class Right> struct JoinIndices;
template <usize... Left, usize... Right>
struct JoinIndices<index_sequence<Left...>, index_sequence<Right...>> {
    using type = index_sequence<Left..., (sizeof...(Left) + Right)...>;
};

template <usize N> struct MakeIndices {
    using type = typename JoinIndices<typename MakeIndices<N / 2>::type,
                                      typename MakeIndices<N - N / 2>::type>::type;
};
template <> struct MakeIndices<0> {
    using type = index_sequence<>;
};
template <> struct MakeIndices<1> {
    using type = index_sequence<0>;
};

} // namespace detail

template <usize N> using make_index_sequence = typename detail::MakeIndices<N>::type;

template <class To, class From>
JNP_HD JNP_FORCEINLINE constexpr To bit_cast(const From &src) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    return __builtin_bit_cast(To, src);
}

} // namespace jnp
