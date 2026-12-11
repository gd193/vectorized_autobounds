#pragma once

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define JNP_HD __host__ __device__
#define JNP_FORCEINLINE __forceinline__
#define JNP_NOINLINE __noinline__
#else
#define JNP_HD
#define JNP_FORCEINLINE [[gnu::always_inline]] inline
#define JNP_NOINLINE [[gnu::noinline]]
#endif
#define JNP_RESTRICT __restrict__

namespace jnp {

#if defined(__INT32_TYPE__) && defined(__UINT32_TYPE__) && defined(__INT64_TYPE__) &&              \
    defined(__UINT64_TYPE__) && defined(__SIZE_TYPE__)
using i32 = __INT32_TYPE__;
using u32 = __UINT32_TYPE__;
using i64 = __INT64_TYPE__;
using u64 = __UINT64_TYPE__;
using usize = __SIZE_TYPE__;
#elif defined(__CUDACC__) || defined(__CUDACC_RTC__)
using i32 = int;
using u32 = unsigned int;
using i64 = long long;
using u64 = unsigned long long;
using usize = unsigned long long;
#else
#error "Compiler does not provide the native integer types"
#endif

static_assert(sizeof(i32) == 4 && sizeof(u32) == 4);
static_assert(sizeof(i64) == 8 && sizeof(u64) == 8 && sizeof(usize) == sizeof(void *));

enum class Inline { Force, Auto, No };
enum class Algo { Generic, Specialized };

template <Inline Policy, auto Fn, class Sig = decltype(Fn)> struct Dispatch;

template <auto Fn, class Sig> struct Dispatch<Inline::Force, Fn, Sig> {
    template <class... Args>
    JNP_HD JNP_FORCEINLINE static constexpr decltype(auto) call(Args &&...args) {
        return Fn(static_cast<Args &&>(args)...);
    }
};

template <auto Fn, class Sig> struct Dispatch<Inline::Auto, Fn, Sig> {
    template <class... Args> JNP_HD static constexpr decltype(auto) call(Args &&...args) {
        return Fn(static_cast<Args &&>(args)...);
    }
};

// Preserve the callee's parameter types across the out-of-line ABI boundary.
template <auto Fn, class Ret, class... Params> struct Dispatch<Inline::No, Fn, Ret (*)(Params...)> {
    JNP_HD JNP_NOINLINE static constexpr Ret call(Params... args) {
        return Fn(static_cast<Params &&>(args)...);
    }
};

struct Absent {};

} // namespace jnp
