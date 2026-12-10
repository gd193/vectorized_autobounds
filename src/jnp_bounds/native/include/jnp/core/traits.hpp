#pragma once

#include "jnp/core/config.hpp"

namespace jnp {

template <class A, class B> inline constexpr bool is_same_v = false;
template <class T> inline constexpr bool is_same_v<T, T> = true;
template <class A, class B>
concept same_as = is_same_v<A, B>;

namespace detail {

template <class T> struct RemoveReference {
    using type = T;
};
template <class T> struct RemoveReference<T &> {
    using type = T;
};
template <class T> struct RemoveReference<T &&> {
    using type = T;
};

template <class T> struct RemoveCv {
    using type = T;
};
template <class T> struct RemoveCv<const T> {
    using type = T;
};
template <class T> struct RemoveCv<volatile T> {
    using type = T;
};
template <class T> struct RemoveCv<const volatile T> {
    using type = T;
};

template <bool Cond, class T, class F> struct Conditional {
    using type = T;
};
template <class T, class F> struct Conditional<false, T, F> {
    using type = F;
};

} // namespace detail

template <class T> using remove_reference_t = typename detail::RemoveReference<T>::type;
template <class T> using remove_cv_t = typename detail::RemoveCv<T>::type;
template <class T> using remove_cvref_t = remove_cv_t<remove_reference_t<T>>;
template <bool Cond, class T, class F>
using conditional_t = typename detail::Conditional<Cond, T, F>::type;

template <class T>
inline constexpr bool is_floating_point_v =
    same_as<remove_cv_t<T>, float> || same_as<remove_cv_t<T>, double>;
template <class T>
concept Scalar = same_as<T, float> || same_as<T, double>;

template <class T>
JNP_HD JNP_FORCEINLINE constexpr T &&forward(remove_reference_t<T> &value) noexcept {
    return static_cast<T &&>(value);
}

template <class T>
JNP_HD JNP_FORCEINLINE constexpr T &&forward(remove_reference_t<T> &&value) noexcept {
    static_assert(!same_as<T, remove_reference_t<T> &>);
    return static_cast<T &&>(value);
}

template <class T>
JNP_HD JNP_FORCEINLINE constexpr remove_reference_t<T> &&move(T &&value) noexcept {
    return static_cast<remove_reference_t<T> &&>(value);
}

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
