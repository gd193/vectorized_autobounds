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

} // namespace jnp
