#pragma once

#include <cstdint>

__device__ __forceinline__ uint32_t exl3_lop3_6a(uint32_t a, uint32_t b, uint32_t c)
{
    return (a & b) ^ c;
}

__device__ __forceinline__ uint32_t exl3_shf_r_wrap(uint32_t lo, uint32_t hi, uint32_t n)
{
    uint64_t v = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(v >> (n & 31));
}

__device__ __forceinline__ uint32_t exl3_bfe_u32_16(uint32_t a, uint32_t pos)
{
    return (a >> pos) & 0xffffu;
}

__device__ __forceinline__ uint32_t exl3_bfe_u64(uint64_t a, int pos, int len)
{
    if (len <= 0 || pos >= 64) return 0;
    uint64_t v = a >> pos;
    if (len < 64) v &= (1ull << len) - 1ull;
    return static_cast<uint32_t>(v);
}

__device__ __forceinline__ uint32_t exl3_mul_lo_u32(uint32_t x, uint32_t y)
{
    return x * y;
}

__device__ __forceinline__ uint32_t exl3_mul_hi_u32(uint32_t x, uint32_t y)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(y)) >> 32);
}

__device__ __forceinline__ int exl3_dp4a_us(uint32_t a, uint32_t b, int c)
{
    #if defined(USE_ROCM) && defined(__HIP_DEVICE_COMPILE__) && !defined(EXL3_FORCE_SCALAR_DOT)
        if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_sudot4))
            return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true, static_cast<int>(b), c, false);
    #endif
    int d = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        d += static_cast<int>((a >> (8 * i)) & 0xffu) * static_cast<int>(static_cast<int8_t>(b >> (8 * i)));
    return d;
}
