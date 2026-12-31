// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All built-in types and functions. To be compatible with runtime NVRTC compilation
// this header must be independently compilable (i.e.: without external SDK headers)
// to achieve this we redefine a subset of CRT functions (printf, pow, sin, cos, etc)

#include "crt.h"

#ifdef _WIN32
#define __restrict__ __restrict
#endif

#if !defined(__CUDACC__)
#define CUDA_CALLABLE
#define CUDA_CALLABLE_DEVICE
#else
#define CUDA_CALLABLE __host__ __device__
#define CUDA_CALLABLE_DEVICE __device__
#endif

// Cross-compiler inline control for generated functions and native helpers.
// CUDA compilation uses Clang-style attributes because Warp's JIT omits the
// toolkit header that normally defines __noinline__ and __forceinline__.
#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))
#define WP_NOINLINE __attribute__((noinline))
#define WP_FORCEINLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define WP_NOINLINE __declspec(noinline)
#define WP_FORCEINLINE __forceinline
#else
#define WP_NOINLINE __attribute__((noinline))
#define WP_FORCEINLINE inline __attribute__((always_inline))
#endif

// Compiles a non-template function only in modules that call it.
//
// Every module includes the native headers, so a plain inline function that
// calls large templates makes every module instantiate them, used or not. An
// unnamed, defaulted template parameter turns the function into a template,
// which defers that work until a call needs it. Call sites don't change.
//
// Apply it up to the kernel-facing entry points: a non-template caller would
// instantiate the function anyway. Removing it doesn't change behavior, but
// slows down the compilation of every module.
#define WP_COMPILE_IF_USED template <typename = void>

// Tile block dimension used while building the warp core library
#ifndef WP_TILE_BLOCK_DIM
#define WP_TILE_BLOCK_DIM 256
#endif

#ifdef WP_VERIFY_FP
#define FP_CHECK 1
#define DO_IF_FPCHECK(X) {X}
#define DO_IF_NO_FPCHECK(X)
#else
#define FP_CHECK 0
#define DO_IF_FPCHECK(X)
#define DO_IF_NO_FPCHECK(X) {X}
#endif

#define RAD_TO_DEG 57.29577951308232087679
#define DEG_TO_RAD  0.01745329251994329577

#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

#ifndef M_2_SQRT_PI_F
#define M_2_SQRT_PI_F 1.1283791670955125739f  // 2/sqrt(pi)
#endif

#ifndef M_2_SQRT_PI
#define M_2_SQRT_PI 1.1283791670955125738961589031215  // 2/sqrt(pi)
#endif

#ifndef M_SQRT_PI_F_2
#define M_SQRT_PI_F_2 0.88622692545275801364f  // sqrt(pi)/2
#endif

#ifndef M_SQRT_PI_2
#define M_SQRT_PI_2 0.88622692545275801364908374167057  // sqrt(pi)/2
#endif

#if defined(__CUDACC__) && !defined(_MSC_VER)
__device__ inline void __debugbreak() { __brkpt(); }
#endif

#if defined(__clang__) && defined(__CUDA__) && !defined(WP_NO_CRT)
// clang compiling CUDA code, host and device (NOTE: Used when building core library with Clang).
// Excluded for JIT-compiled kernels (WP_NO_CRT) where cuda_crt.h provides __half.
#include <cuda_fp16.h>
#endif

namespace wp {

// numeric types (used from generated kernels)
typedef float float32;
typedef double float64;

typedef int8_t int8;
typedef uint8_t uint8;

typedef int16_t int16;
typedef uint16_t uint16;

typedef int32_t int32;
typedef uint32_t uint32;

typedef int64_t int64;
typedef uint64_t uint64;


// matches Python string type for constant strings
typedef const char* str;


struct half;

CUDA_CALLABLE half float_to_half(float x);
CUDA_CALLABLE float half_to_float(half x);

struct half {
    // Keep the payload uninitialized so half remains trivially default
    // constructible. Value initialization, e.g. half{}, still produces zero.
    // Keep this unannotated: NVCC ignores CUDA annotations on explicitly
    // defaulted constructors and emits warning #20012.
    // cppcheck-suppress uninitMemberVar
    half() = default;

    CUDA_CALLABLE inline half(float f) { *this = float_to_half(f); }

    unsigned short u;

    CUDA_CALLABLE inline bool operator==(const half& h) const
    {
        // Use float32 to get IEEE 754 behavior in case of a NaN
        return float32(h) == float32(*this);
    }

    CUDA_CALLABLE inline bool operator!=(const half& h) const
    {
        // Use float32 to get IEEE 754 behavior in case of a NaN
        return float32(h) != float32(*this);
    }
    CUDA_CALLABLE inline bool operator>(const half& h) const { return half_to_float(*this) > half_to_float(h); }
    CUDA_CALLABLE inline bool operator>=(const half& h) const { return half_to_float(*this) >= half_to_float(h); }
    CUDA_CALLABLE inline bool operator<(const half& h) const { return half_to_float(*this) < half_to_float(h); }
    CUDA_CALLABLE inline bool operator<=(const half& h) const { return half_to_float(*this) <= half_to_float(h); }

    CUDA_CALLABLE inline bool operator!() const { return float32(*this) == 0; }

    CUDA_CALLABLE inline half operator*=(const half& h)
    {
        half prod = half(float32(*this) * float32(h));
        this->u = prod.u;
        return *this;
    }

    CUDA_CALLABLE inline half operator/=(const half& h)
    {
        half quot = half(float32(*this) / float32(h));
        this->u = quot.u;
        return *this;
    }

    CUDA_CALLABLE inline half operator+=(const half& h)
    {
        half sum = half(float32(*this) + float32(h));
        this->u = sum.u;
        return *this;
    }

    CUDA_CALLABLE inline half operator-=(const half& h)
    {
        half diff = half(float32(*this) - float32(h));
        this->u = diff.u;
        return *this;
    }

    CUDA_CALLABLE inline operator float32() const { return float32(half_to_float(*this)); }
    CUDA_CALLABLE inline operator float64() const { return float64(half_to_float(*this)); }
    CUDA_CALLABLE inline operator int8() const { return int8(half_to_float(*this)); }
    CUDA_CALLABLE inline operator uint8() const { return uint8(half_to_float(*this)); }
    CUDA_CALLABLE inline operator int16() const { return int16(half_to_float(*this)); }
    CUDA_CALLABLE inline operator uint16() const { return uint16(half_to_float(*this)); }
    CUDA_CALLABLE inline operator int32() const { return int32(half_to_float(*this)); }
    CUDA_CALLABLE inline operator uint32() const { return uint32(half_to_float(*this)); }
    CUDA_CALLABLE inline operator int64() const { return int64(half_to_float(*this)); }
    CUDA_CALLABLE inline operator uint64() const { return uint64(half_to_float(*this)); }
};

static_assert(sizeof(half) == 2, "Size of half / float16 type must be 2-bytes");

typedef half float16;

#ifndef WP_NO_BFLOAT16

struct wp_bfloat16;
CUDA_CALLABLE wp_bfloat16 float_to_bfloat16(float x);
CUDA_CALLABLE float bfloat16_to_float(wp_bfloat16 x);

struct wp_bfloat16 {
    // Keep the payload uninitialized so wp_bfloat16 remains trivially default
    // constructible. Value initialization, e.g. wp_bfloat16{}, still produces zero.
    // Keep this unannotated: NVCC ignores CUDA annotations on explicitly
    // defaulted constructors and emits warning #20012.
    // cppcheck-suppress uninitMemberVar
    wp_bfloat16() = default;

    CUDA_CALLABLE inline wp_bfloat16(float f) { *this = float_to_bfloat16(f); }

    unsigned short u;

    // Comparison operators — promote to float for IEEE 754 NaN/zero semantics (same as half)
    CUDA_CALLABLE inline bool operator==(const wp_bfloat16& other) const { return float32(*this) == float32(other); }
    CUDA_CALLABLE inline bool operator!=(const wp_bfloat16& other) const { return float32(*this) != float32(other); }
    CUDA_CALLABLE inline bool operator>(const wp_bfloat16& other) const { return float32(*this) > float32(other); }
    CUDA_CALLABLE inline bool operator>=(const wp_bfloat16& other) const { return float32(*this) >= float32(other); }
    CUDA_CALLABLE inline bool operator<(const wp_bfloat16& other) const { return float32(*this) < float32(other); }
    CUDA_CALLABLE inline bool operator<=(const wp_bfloat16& other) const { return float32(*this) <= float32(other); }
    CUDA_CALLABLE inline bool operator!() const { return float32(*this) == 0; }

    CUDA_CALLABLE inline wp_bfloat16& operator*=(wp_bfloat16 other)
    {
        wp_bfloat16 tmp = float_to_bfloat16(bfloat16_to_float(*this) * bfloat16_to_float(other));
        u = tmp.u;
        return *this;
    }
    CUDA_CALLABLE inline wp_bfloat16& operator/=(wp_bfloat16 other)
    {
        wp_bfloat16 tmp = float_to_bfloat16(bfloat16_to_float(*this) / bfloat16_to_float(other));
        u = tmp.u;
        return *this;
    }
    CUDA_CALLABLE inline wp_bfloat16& operator+=(wp_bfloat16 other)
    {
        wp_bfloat16 tmp = float_to_bfloat16(bfloat16_to_float(*this) + bfloat16_to_float(other));
        u = tmp.u;
        return *this;
    }
    CUDA_CALLABLE inline wp_bfloat16& operator-=(wp_bfloat16 other)
    {
        wp_bfloat16 tmp = float_to_bfloat16(bfloat16_to_float(*this) - bfloat16_to_float(other));
        u = tmp.u;
        return *this;
    }

    // Conversion operators — non-explicit, using Warp type aliases (same as half)
    CUDA_CALLABLE inline operator float32() const { return bfloat16_to_float(*this); }
    CUDA_CALLABLE inline operator float64() const { return static_cast<float64>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator int8() const { return static_cast<int8>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator uint8() const { return static_cast<uint8>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator int16() const { return static_cast<int16>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator uint16() const { return static_cast<uint16>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator int32() const { return static_cast<int32>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator uint32() const { return static_cast<uint32>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator int64() const { return static_cast<int64>(bfloat16_to_float(*this)); }
    CUDA_CALLABLE inline operator uint64() const { return static_cast<uint64>(bfloat16_to_float(*this)); }
};

static_assert(sizeof(wp_bfloat16) == 2, "Size of wp_bfloat16 / bfloat16 type must be 2-bytes");

typedef wp_bfloat16 bfloat16;

#endif  // WP_NO_BFLOAT16

// Approximate division/reciprocal intrinsics
#if defined(__CUDA_ARCH__)

inline __device__ float approx_rcp(float a)
{
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

inline __device__ double approx_rcp(double a)
{
    double r;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(r) : "d"(a));
    return r;
}

inline __device__ float16 approx_rcp(float16 a)
{
    return float16(approx_rcp(float(a)));  // No approx PTX for f16; use fp32 approx rcp
}

#ifndef WP_NO_BFLOAT16
inline __device__ bfloat16 approx_rcp(bfloat16 a) { return bfloat16(approx_rcp(float(a))); }
#endif

inline __device__ float approx_div(float a, float b)
{
    float r;
    asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

inline __device__ double approx_div(double a, double b)
{
    // No div.approx.f64 in PTX; use rcp then multiply
    return a * approx_rcp(b);
}

inline __device__ float16 approx_div(float16 a, float16 b)
{
    return float16(approx_div(float(a), float(b)));  // No approx PTX for f16; use fp32 approx div
}

#ifndef WP_NO_BFLOAT16
inline __device__ bfloat16 approx_div(bfloat16 a, bfloat16 b) { return bfloat16(approx_div(float(a), float(b))); }
#endif

#else

// CPU fallbacks: exact division
inline CUDA_CALLABLE float approx_rcp(float a) { return 1.0f / a; }
inline CUDA_CALLABLE double approx_rcp(double a) { return 1.0 / a; }
inline CUDA_CALLABLE float16 approx_rcp(float16 a) { return float16(1.0f / float(a)); }
inline CUDA_CALLABLE float approx_div(float a, float b) { return a / b; }
inline CUDA_CALLABLE double approx_div(double a, double b) { return a / b; }
inline CUDA_CALLABLE float16 approx_div(float16 a, float16 b) { return float16(float(a) / float(b)); }
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 approx_rcp(bfloat16 a) { return bfloat16(1.0f / float(a)); }
inline CUDA_CALLABLE bfloat16 approx_div(bfloat16 a, bfloat16 b) { return bfloat16(float(a) / float(b)); }
#endif

#endif

#ifndef WP_NO_BFLOAT16
// Software bfloat16 conversion utilities.
// float-to-bfloat16 is used by non-PTX paths (CUDA CC < 8.0, Clang, CPU/native via warp.cpp).
// bfloat16-to-float is used universally since it is a trivial bit-shift with no PTX advantage.
// Placed before the platform-specific #if so it is available in all branches.
inline CUDA_CALLABLE unsigned short wp_float_to_bfloat16_bits_sw(float x)
{
    unsigned int bits;
    memcpy(&bits, &x, sizeof(bits));
    // NaN or Inf (exponent all 1s) — truncate, no rounding needed.
    // For NaN, ensure the quiet-NaN bit (bit 6 of bfloat16 mantissa) is set so
    // that NaN values whose top 7 mantissa bits are zero don't become infinities.
    if ((bits & 0x7F800000) == 0x7F800000) {
        unsigned short h = static_cast<unsigned short>(bits >> 16);
        if ((bits & 0x007FFFFF) != 0 && (h & 0x007F) == 0)
            h |= 0x0040;  // was NaN but mantissa truncated to zero — set quiet NaN bit
        return h;
    }
    // Round-to-nearest-even
    unsigned int rounding_bias = (bits >> 16) & 1;
    bits += 0x7FFF + rounding_bias;
    return static_cast<unsigned short>(bits >> 16);
}

inline CUDA_CALLABLE float wp_bfloat16_bits_to_float_sw(unsigned short u)
{
    float val;
    unsigned int bits = static_cast<unsigned int>(u) << 16;
    memcpy(&val, &bits, sizeof(val));
    return val;
}
#endif  // WP_NO_BFLOAT16

#if defined(__CUDA_ARCH__)

CUDA_CALLABLE inline half float_to_half(float x)
{
    half h;
    asm("{  cvt.rn.f16.f32 %0, %1;}\n" : "=h"(h.u) : "f"(x));
    return h;
}

CUDA_CALLABLE inline float half_to_float(half x)
{
    float val;
    asm("{  cvt.f32.f16 %0, %1;}\n" : "=f"(val) : "h"(x.u));
    return val;
}

#ifndef WP_NO_BFLOAT16
CUDA_CALLABLE inline wp_bfloat16 float_to_bfloat16(float x)
{
    wp_bfloat16 h;
#if __CUDA_ARCH__ >= 800
    asm("{  cvt.rn.bf16.f32 %0, %1;}\n" : "=h"(h.u) : "f"(x));
#else
    h.u = wp_float_to_bfloat16_bits_sw(x);
#endif
    return h;
}

CUDA_CALLABLE inline float bfloat16_to_float(wp_bfloat16 x) { return wp_bfloat16_bits_to_float_sw(x.u); }
#endif  // WP_NO_BFLOAT16

#elif defined(__clang__)

// _Float16 is Clang's native half-precision floating-point type
CUDA_CALLABLE inline half float_to_half(float x)
{

    _Float16 f16 = static_cast<_Float16>(x);
    return *reinterpret_cast<half*>(&f16);
}

CUDA_CALLABLE inline float half_to_float(half h)
{
    _Float16 f16 = *reinterpret_cast<_Float16*>(&h);
    return static_cast<float>(f16);
}

#ifndef WP_NO_BFLOAT16
CUDA_CALLABLE inline wp_bfloat16 float_to_bfloat16(float x)
{
    wp_bfloat16 h;
    h.u = wp_float_to_bfloat16_bits_sw(x);
    return h;
}

CUDA_CALLABLE inline float bfloat16_to_float(wp_bfloat16 h) { return wp_bfloat16_bits_to_float_sw(h.u); }
#endif  // WP_NO_BFLOAT16

#else  // Native C++ for Warp builtins outside of kernels

extern "C" WP_API uint16_t wp_float_to_half_bits(float x);
extern "C" WP_API float wp_half_bits_to_float(uint16_t u);

inline half float_to_half(float x)
{
    half h;
    h.u = wp_float_to_half_bits(x);
    return h;
}

inline float half_to_float(half h) { return wp_half_bits_to_float(h.u); }

#ifndef WP_NO_BFLOAT16
extern "C" WP_API uint16_t wp_float_to_bfloat16_bits(float x);
extern "C" WP_API float wp_bfloat16_bits_to_float(uint16_t u);

inline wp_bfloat16 float_to_bfloat16(float x)
{
    wp_bfloat16 h;
    h.u = wp_float_to_bfloat16_bits(x);
    return h;
}

inline float bfloat16_to_float(wp_bfloat16 h) { return wp_bfloat16_bits_to_float(h.u); }
#endif  // WP_NO_BFLOAT16

#endif


// BAD operator implementations for fp16 arithmetic...

// negation:
inline CUDA_CALLABLE half operator-(half a) { return float_to_half(-half_to_float(a)); }

inline CUDA_CALLABLE half operator+(half a, half b) { return float_to_half(half_to_float(a) + half_to_float(b)); }

inline CUDA_CALLABLE half operator-(half a, half b) { return float_to_half(half_to_float(a) - half_to_float(b)); }

inline CUDA_CALLABLE half operator*(half a, half b) { return float_to_half(half_to_float(a) * half_to_float(b)); }

inline CUDA_CALLABLE half operator*(half a, float b) { return float_to_half(half_to_float(a) * b); }

inline CUDA_CALLABLE half operator*(float a, half b) { return float_to_half(a * half_to_float(b)); }

inline CUDA_CALLABLE half operator*(half a, double b) { return float_to_half(half_to_float(a) * b); }

inline CUDA_CALLABLE half operator*(double a, half b) { return float_to_half(a * half_to_float(b)); }

inline CUDA_CALLABLE half operator/(half a, half b) { return float_to_half(half_to_float(a) / half_to_float(b)); }


#ifndef WP_NO_BFLOAT16
// bfloat16 arithmetic operators
inline CUDA_CALLABLE wp_bfloat16 operator-(wp_bfloat16 a) { return float_to_bfloat16(-bfloat16_to_float(a)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
inline CUDA_CALLABLE wp_bfloat16 operator+(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{  add.bf16 %0, %1, %2;}\n" : "=h"(result.u) : "h"(a.u), "h"(b.u));
    return result;
}
inline CUDA_CALLABLE wp_bfloat16 operator-(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{  sub.bf16 %0, %1, %2;}\n" : "=h"(result.u) : "h"(a.u), "h"(b.u));
    return result;
}
inline CUDA_CALLABLE wp_bfloat16 operator*(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{  mul.bf16 %0, %1, %2;}\n" : "=h"(result.u) : "h"(a.u), "h"(b.u));
    return result;
}
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// sm_80-89: emulate add/sub/mul via fma.rn.bf16 (matches cuda_bf16.hpp)
inline CUDA_CALLABLE wp_bfloat16 operator+(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{.reg .b16 c;\n"
        "  mov.b16 c, 0x3f80U;\n"
        "  fma.rn.bf16 %0, %1, c, %2;}\n"
        : "=h"(result.u)
        : "h"(a.u), "h"(b.u));
    return result;
}
inline CUDA_CALLABLE wp_bfloat16 operator-(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{.reg .b16 c;\n"
        "  mov.b16 c, 0xbf80U;\n"
        "  fma.rn.bf16 %0, %2, c, %1;}\n"
        : "=h"(result.u)
        : "h"(a.u), "h"(b.u));
    return result;
}
inline CUDA_CALLABLE wp_bfloat16 operator*(wp_bfloat16 a, wp_bfloat16 b)
{
    wp_bfloat16 result;
    asm("{.reg .b16 c;\n"
        "  mov.b16 c, 0x8000U;\n"
        "  fma.rn.bf16 %0, %1, %2, c;}\n"
        : "=h"(result.u)
        : "h"(a.u), "h"(b.u));
    return result;
}
#else
inline CUDA_CALLABLE wp_bfloat16 operator+(wp_bfloat16 a, wp_bfloat16 b)
{
    return float_to_bfloat16(bfloat16_to_float(a) + bfloat16_to_float(b));
}
inline CUDA_CALLABLE wp_bfloat16 operator-(wp_bfloat16 a, wp_bfloat16 b)
{
    return float_to_bfloat16(bfloat16_to_float(a) - bfloat16_to_float(b));
}
inline CUDA_CALLABLE wp_bfloat16 operator*(wp_bfloat16 a, wp_bfloat16 b)
{
    return float_to_bfloat16(bfloat16_to_float(a) * bfloat16_to_float(b));
}
#endif

inline CUDA_CALLABLE wp_bfloat16 operator/(wp_bfloat16 a, wp_bfloat16 b)
{
    return float_to_bfloat16(bfloat16_to_float(a) / bfloat16_to_float(b));
}

// Mixed-type multiply for bfloat16 (matches half's mixed-type operators)
inline CUDA_CALLABLE wp_bfloat16 operator*(wp_bfloat16 a, float b)
{
    return float_to_bfloat16(bfloat16_to_float(a) * b);
}
inline CUDA_CALLABLE wp_bfloat16 operator*(float a, wp_bfloat16 b)
{
    return float_to_bfloat16(a * bfloat16_to_float(b));
}
inline CUDA_CALLABLE wp_bfloat16 operator*(wp_bfloat16 a, double b)
{
    return float_to_bfloat16(bfloat16_to_float(a) * static_cast<float>(b));
}
inline CUDA_CALLABLE wp_bfloat16 operator*(double a, wp_bfloat16 b)
{
    return float_to_bfloat16(static_cast<float>(a) * bfloat16_to_float(b));
}
#endif  // WP_NO_BFLOAT16


template <typename TRet, typename T> inline CUDA_CALLABLE TRet cast(T a)
{
    static_assert(sizeof(TRet) == sizeof(T), "source and destination must have the same size");
    return *reinterpret_cast<TRet*>(&a);
}

template <typename T> CUDA_CALLABLE inline float cast_float(T x) { return (float)(x); }

template <typename T> CUDA_CALLABLE inline int cast_int(T x) { return (int)(x); }

template <typename T> CUDA_CALLABLE inline void adj_cast_float(T x, T& adj_x, float adj_ret) { }

CUDA_CALLABLE inline void adj_cast_float(float16 x, float16& adj_x, float adj_ret) { adj_x += float16(adj_ret); }
#ifndef WP_NO_BFLOAT16
CUDA_CALLABLE inline void adj_cast_float(bfloat16 x, bfloat16& adj_x, float adj_ret) { adj_x += bfloat16(adj_ret); }
#endif
CUDA_CALLABLE inline void adj_cast_float(float32 x, float32& adj_x, float adj_ret) { adj_x += float32(adj_ret); }
CUDA_CALLABLE inline void adj_cast_float(float64 x, float64& adj_x, float adj_ret) { adj_x += float64(adj_ret); }

template <typename T> CUDA_CALLABLE inline void adj_cast_int(T x, T& adj_x, int adj_ret) { }


template <typename T> CUDA_CALLABLE inline void adj_float16(T x, T& adj_x, float16 adj_ret) { adj_x += T(adj_ret); }
#ifndef WP_NO_BFLOAT16
template <typename T> CUDA_CALLABLE inline void adj_bfloat16(T x, T& adj_x, bfloat16 adj_ret) { adj_x += T(adj_ret); }
#endif
template <typename T> CUDA_CALLABLE inline void adj_float32(T x, T& adj_x, float32 adj_ret) { adj_x += T(adj_ret); }
template <typename T> CUDA_CALLABLE inline void adj_float64(T x, T& adj_x, float64 adj_ret) { adj_x += T(adj_ret); }


#define kEps 0.0f

// basic ops for integer types
#define DECLARE_INT_OPS(T) \
inline CUDA_CALLABLE T mul(T a, T b) { return a*b; } \
inline CUDA_CALLABLE T div(T a, T b) { return a/b; } \
inline CUDA_CALLABLE T add(T a, T b) { return a+b; } \
inline CUDA_CALLABLE T sub(T a, T b) { return a-b; } \
inline CUDA_CALLABLE T mod(T a, T b) { return a%b; } \
inline CUDA_CALLABLE T min(T a, T b) { return a<b?a:b; } \
inline CUDA_CALLABLE T max(T a, T b) { return a>b?a:b; } \
inline CUDA_CALLABLE T clamp(T x, T a, T b) { return min(max(a, x), b); } \
inline CUDA_CALLABLE T nonzero(T x) { return x == T(0) ? T(0) : T(1); } \
inline CUDA_CALLABLE T bit_and(T a, T b) { return a&b; } \
inline CUDA_CALLABLE T bit_or(T a, T b) { return a|b; } \
inline CUDA_CALLABLE T bit_xor(T a, T b) { return a^b; } \
inline CUDA_CALLABLE T lshift(T a, T b) { return a<<b; } \
inline CUDA_CALLABLE T rshift(T a, T b) { return a>>b; } \
inline CUDA_CALLABLE T invert(T x) { return ~x; } \
inline CUDA_CALLABLE void adj_mul(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_div(T a, T b, T ret, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_add(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_sub(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_mod(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_min(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_max(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_abs(T x, T adj_x, T& adj_ret) { } \
inline CUDA_CALLABLE void adj_sign(T x, T adj_x, T& adj_ret) { } \
inline CUDA_CALLABLE void adj_clamp(T x, T a, T b, T& adj_x, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_floordiv(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_step(T x, T& adj_x, T adj_ret) { } \
inline CUDA_CALLABLE void adj_nonzero(T x, T& adj_x, T adj_ret) { } \
inline CUDA_CALLABLE void adj_atomic_minmax(T* buf, T* adj_buf, const T& value, T& adj_value) { } \
inline CUDA_CALLABLE void adj_bit_and(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_bit_or(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_bit_xor(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_lshift(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_rshift(T a, T b, T& adj_a, T& adj_b, T adj_ret) { } \
inline CUDA_CALLABLE void adj_invert(T x, T adj_x, T& adj_ret) { }

inline CUDA_CALLABLE int8 abs(int8 x) { return ::abs(x); }
inline CUDA_CALLABLE int16 abs(int16 x) { return ::abs(x); }
inline CUDA_CALLABLE int32 abs(int32 x) { return ::abs(x); }
inline CUDA_CALLABLE int64 abs(int64 x) { return ::llabs(x); }
inline CUDA_CALLABLE uint8 abs(uint8 x) { return x; }
inline CUDA_CALLABLE uint16 abs(uint16 x) { return x; }
inline CUDA_CALLABLE uint32 abs(uint32 x) { return x; }
inline CUDA_CALLABLE uint64 abs(uint64 x) { return x; }

DECLARE_INT_OPS(int8)
DECLARE_INT_OPS(int16)
DECLARE_INT_OPS(int32)
DECLARE_INT_OPS(int64)
DECLARE_INT_OPS(uint8)
DECLARE_INT_OPS(uint16)
DECLARE_INT_OPS(uint32)
DECLARE_INT_OPS(uint64)

inline CUDA_CALLABLE int32 bit_count(uint32 x)
{
#if defined(__CUDA_ARCH__)
    return __popc(static_cast<unsigned int>(x));
#elif defined(__clang__) || defined(__GNUC__)
    return __builtin_popcount(static_cast<unsigned int>(x));
#else
    int32 count = 0;
    while (x) {
        x &= x - uint32(1);
        ++count;
    }
    return count;
#endif
}

inline CUDA_CALLABLE int32 bit_count(uint64 x)
{
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(x));
#elif defined(__clang__) || defined(__GNUC__)
    return __builtin_popcountll(static_cast<unsigned long long>(x));
#else
    int32 count = 0;
    while (x) {
        x &= x - uint64(1);
        ++count;
    }
    return count;
#endif
}

inline CUDA_CALLABLE int32 bit_count(uint8 x) { return bit_count(static_cast<uint32>(x)); }
inline CUDA_CALLABLE int32 bit_count(uint16 x) { return bit_count(static_cast<uint32>(x)); }
// Convert signed inputs to their unsigned width before widening to avoid sign extension.
inline CUDA_CALLABLE int32 bit_count(int8 x) { return bit_count(static_cast<uint8>(x)); }
inline CUDA_CALLABLE int32 bit_count(int16 x) { return bit_count(static_cast<uint16>(x)); }
inline CUDA_CALLABLE int32 bit_count(int32 x) { return bit_count(static_cast<uint32>(x)); }
inline CUDA_CALLABLE int32 bit_count(int64 x) { return bit_count(static_cast<uint64>(x)); }

/* C++ integer division truncates toward zero; adjust signed, non-exact
   results with opposite signs to round toward negative infinity. */
template <typename T> inline CUDA_CALLABLE T floordiv_signed(T a, T b)
{
    T q = a / b;

#if !defined(__CUDA_ARCH__) && (defined(__clang__) || defined(__GNUC__))
    // Keep the quotient/remainder form below for constant divisors so the
    // compiler can strength-reduce both operations. For runtime divisors,
    // checking the operand signs first avoids unnecessary correction work.
    if (!__builtin_constant_p(b)) {
        if ((a < T(0)) != (b < T(0)) && a % b != T(0))
            q -= T(1);
        return q;
    }
#endif

    T r = a % b;
    if (r != T(0) && ((r < T(0)) != (b < T(0))))
        q -= T(1);
    return q;
}
inline CUDA_CALLABLE int8 floordiv(int8 a, int8 b) { return floordiv_signed(a, b); }
inline CUDA_CALLABLE int16 floordiv(int16 a, int16 b) { return floordiv_signed(a, b); }
inline CUDA_CALLABLE int32 floordiv(int32 a, int32 b) { return floordiv_signed(a, b); }
inline CUDA_CALLABLE int64 floordiv(int64 a, int64 b) { return floordiv_signed(a, b); }
inline CUDA_CALLABLE uint8 floordiv(uint8 a, uint8 b) { return a / b; }
inline CUDA_CALLABLE uint16 floordiv(uint16 a, uint16 b) { return a / b; }
inline CUDA_CALLABLE uint32 floordiv(uint32 a, uint32 b) { return a / b; }
inline CUDA_CALLABLE uint64 floordiv(uint64 a, uint64 b) { return a / b; }


inline CUDA_CALLABLE int8 step(int8 x) { return x < 0 ? 1 : 0; }
inline CUDA_CALLABLE int16 step(int16 x) { return x < 0 ? 1 : 0; }
inline CUDA_CALLABLE int32 step(int32 x) { return x < 0 ? 1 : 0; }
inline CUDA_CALLABLE int64 step(int64 x) { return x < 0 ? 1 : 0; }
inline CUDA_CALLABLE uint8 step(uint8 x) { return 0; }
inline CUDA_CALLABLE uint16 step(uint16 x) { return 0; }
inline CUDA_CALLABLE uint32 step(uint32 x) { return 0; }
inline CUDA_CALLABLE uint64 step(uint64 x) { return 0; }


inline CUDA_CALLABLE int8 sign(int8 x) { return x < 0 ? -1 : 1; }
inline CUDA_CALLABLE int8 sign(int16 x) { return x < 0 ? -1 : 1; }
inline CUDA_CALLABLE int8 sign(int32 x) { return x < 0 ? -1 : 1; }
inline CUDA_CALLABLE int8 sign(int64 x) { return x < 0 ? -1 : 1; }
inline CUDA_CALLABLE uint8 sign(uint8 x) { return 1; }
inline CUDA_CALLABLE uint16 sign(uint16 x) { return 1; }
inline CUDA_CALLABLE uint32 sign(uint32 x) { return 1; }
inline CUDA_CALLABLE uint64 sign(uint64 x) { return 1; }


// Catch-all for non-float, non-integer types
template <typename T> inline bool CUDA_CALLABLE isfinite(const T&) { return true; }

inline bool CUDA_CALLABLE isfinite(half x) { return ::isfinite(float(x)); }
#ifndef WP_NO_BFLOAT16
inline bool CUDA_CALLABLE isfinite(bfloat16 x) { return ::isfinite(float(x)); }
#endif
inline bool CUDA_CALLABLE isfinite(float x) { return ::isfinite(x); }
inline bool CUDA_CALLABLE isfinite(double x) { return ::isfinite(x); }

inline bool CUDA_CALLABLE isnan(half x) { return ::isnan(float(x)); }
#ifndef WP_NO_BFLOAT16
inline bool CUDA_CALLABLE isnan(bfloat16 x) { return ::isnan(float(x)); }
#endif
inline bool CUDA_CALLABLE isnan(float x) { return ::isnan(x); }
inline bool CUDA_CALLABLE isnan(double x) { return ::isnan(x); }

inline bool CUDA_CALLABLE isinf(half x) { return ::isinf(float(x)); }
#ifndef WP_NO_BFLOAT16
inline bool CUDA_CALLABLE isinf(bfloat16 x) { return ::isinf(float(x)); }
#endif
inline bool CUDA_CALLABLE isinf(float x) { return ::isinf(x); }
inline bool CUDA_CALLABLE isinf(double x) { return ::isinf(x); }

template <typename T> inline CUDA_CALLABLE void print(const T&) { printf("<type without print implementation>\n"); }

inline CUDA_CALLABLE void print(float16 f) { printf("%g\n", half_to_float(f)); }

#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE void print(bfloat16 f) { printf("%g\n", bfloat16_to_float(f)); }
#endif

inline CUDA_CALLABLE void print(float f) { printf("%g\n", f); }

inline CUDA_CALLABLE void print(double f) { printf("%g\n", f); }


// Native fmin/fmax helpers used by min/max/clamp on float types. C semantics:
// returns the non-NaN argument when exactly one is NaN; NaN only when both are
// NaN. Lowers to a single-instruction intrinsic on CUDA (libdevice __nv_fminf).
// On host, the ordered-compare + `b == b` form inlines on every compiler;
// ::fminf, __builtin_fminf, and ::isnan are all slower (function call or
// library dependency, depending on the toolchain). half/bfloat16 round-trip
// through float losslessly because the result is always one of the inputs.
//
// Concrete per-type overloads, intentionally NO `template <typename T>`
// fallback: with a template fallback in scope, Clang (< 21) considers it as a
// candidate for every `_wp_native_fmin(a, b)` call inside DECLARE_FLOAT_OPS,
// adding ~7ms (~10%) to JIT compile time per kernel TU. LLVM 21+ would
// resolve it via P3606R0 perfect-match candidate elision.
inline CUDA_CALLABLE float _wp_native_fmin(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return ::fminf(a, b);
#else
    return (a <= b) ? a : ((b == b) ? b : a);
#endif
}
inline CUDA_CALLABLE double _wp_native_fmin(double a, double b)
{
#if defined(__CUDA_ARCH__)
    return ::fmin(a, b);
#else
    return (a <= b) ? a : ((b == b) ? b : a);
#endif
}
inline CUDA_CALLABLE half _wp_native_fmin(half a, half b) { return half(_wp_native_fmin(float(a), float(b))); }
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 _wp_native_fmin(bfloat16 a, bfloat16 b)
{
    return bfloat16(_wp_native_fmin(float(a), float(b)));
}
#endif

inline CUDA_CALLABLE float _wp_native_fmax(float a, float b)
{
#if defined(__CUDA_ARCH__)
    return ::fmaxf(a, b);
#else
    return (a >= b) ? a : ((b == b) ? b : a);
#endif
}
inline CUDA_CALLABLE double _wp_native_fmax(double a, double b)
{
#if defined(__CUDA_ARCH__)
    return ::fmax(a, b);
#else
    return (a >= b) ? a : ((b == b) ? b : a);
#endif
}
inline CUDA_CALLABLE half _wp_native_fmax(half a, half b) { return half(_wp_native_fmax(float(a), float(b))); }
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 _wp_native_fmax(bfloat16 a, bfloat16 b)
{
    return bfloat16(_wp_native_fmax(float(a), float(b)));
}
#endif

// fmod uses the integer part of the exact quotient. If division rounded up to
// an integer, the fused residual detects the overshoot even when q*b rounds
// back to a. Work with magnitudes so the same test covers either sign.
// If the quotient overflows, its fractional part is negligible. Apply the
// seed before dividing so the accumulated gradient can still be finite.
// Compare against the finite maximum because isinf() calls an external
// function in CPU kernels and prevents LLVM from vectorizing the loop.
inline CUDA_CALLABLE float _wp_mod_divisor_adjoint(float a, float b, float adj_b, float adj_ret)
{
#if defined(__CUDA_ARCH__)
    // Even under fast math, an approximate division must not cross an integer boundary.
    float q = ::truncf(__fdiv_rn(a, b));
    // Normal operands can produce a subnormal residual. Preserve its sign
    // through both the FMA and the comparison when flush-to-zero is enabled.
    float residual = __fmaf_ieee_rn(-::fabsf(q), ::fabsf(b), ::fabsf(a));
    bool overshot = __float_as_int(residual) < 0;
#else
    float q = ::truncf(a / b);
    bool overshot = ::fmaf(-::fabsf(q), ::fabsf(b), ::fabsf(a)) < 0.0f;
#endif
    if (::fabsf(q) > FLT_MAX)
        return ::fmaf(-a, adj_ret, adj_b * b) / b;
    if (overshot)
        q += q < 0.0f ? 1.0f : -1.0f;
    // When the remainder is independent of b, avoid multiplying zero by an infinite seed.
    return q == 0.0f ? adj_b : ::fmaf(-q, adj_ret, adj_b);
}

inline CUDA_CALLABLE double _wp_mod_divisor_adjoint(double a, double b, double adj_b, double adj_ret)
{
    double q = ::trunc(a / b);
    if (::fabs(q) > DBL_MAX)
        return ::fma(-a, adj_ret, adj_b * b) / b;
    if (::fma(-::fabs(q), ::fabs(b), ::fabs(a)) < 0.0)
        q += q < 0.0 ? 1.0 : -1.0;
    return q == 0.0 ? adj_b : ::fma(-q, adj_ret, adj_b);
}

inline CUDA_CALLABLE half _wp_mod_divisor_adjoint(half a, half b, half adj_b, half adj_ret)
{
    return half(_wp_mod_divisor_adjoint(float(a), float(b), float(adj_b), float(adj_ret)));
}
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 _wp_mod_divisor_adjoint(bfloat16 a, bfloat16 b, bfloat16 adj_b, bfloat16 adj_ret)
{
    return bfloat16(_wp_mod_divisor_adjoint(float(a), float(b), float(adj_b), float(adj_ret)));
}
#endif

// basic ops for float types
//
// min/max/clamp on floats follow C fmin/fmax semantics: NaN is treated as
// "missing", so the operation returns the non-NaN operand when exactly one
// is NaN, and NaN only when both are NaN. Adjoint variants route gradient
// to whichever operand the forward picked (the non-NaN one, or the smaller
// / larger when both are finite). Integer min/max in DECLARE_INT_OPS keep
// the natural `a<b?a:b` form since integers have no NaN.
#define DECLARE_FLOAT_OPS(T) \
inline CUDA_CALLABLE T mul(T a, T b) { return a*b; } \
inline CUDA_CALLABLE T add(T a, T b) { return a+b; } \
inline CUDA_CALLABLE T sub(T a, T b) { return a-b; } \
inline CUDA_CALLABLE T min(T a, T b) { return _wp_native_fmin(a, b); } \
inline CUDA_CALLABLE T max(T a, T b) { return _wp_native_fmax(a, b); } \
inline CUDA_CALLABLE T sign(T x) { return x < T(0) ? -1 : 1; } \
inline CUDA_CALLABLE T step(T x) { return x < T(0) ? T(1) : T(0); }\
inline CUDA_CALLABLE T nonzero(T x) { return x == T(0) ? T(0) : T(1); }\
inline CUDA_CALLABLE T clamp(T x, T a, T b) { return _wp_native_fmin(_wp_native_fmax(a, x), b); }\
inline CUDA_CALLABLE T value(T x) { return x; }\
inline CUDA_CALLABLE void adj_value(T x, T& adj_x, T adj_ret) { adj_x += adj_ret; }\
inline CUDA_CALLABLE void adj_abs(T x, T& adj_x, T adj_ret) \
{\
    if (x < T(0))\
        adj_x -= adj_ret;\
    else\
        adj_x += adj_ret;\
}\
inline CUDA_CALLABLE void adj_mul(T a, T b, T& adj_a, T& adj_b, T adj_ret) { adj_a += b*adj_ret; adj_b += a*adj_ret; } \
inline CUDA_CALLABLE void adj_add(T a, T b, T& adj_a, T& adj_b, T adj_ret) { adj_a += adj_ret; adj_b += adj_ret; } \
inline CUDA_CALLABLE void adj_sub(T a, T b, T& adj_a, T& adj_b, T adj_ret) { adj_a += adj_ret; adj_b -= adj_ret; } \
inline CUDA_CALLABLE void adj_min(T a, T b, T& adj_a, T& adj_b, T adj_ret) \
{ \
    /* Forward returns: NaN if both NaN; the non-NaN if exactly one is NaN; */ \
    /* the smaller otherwise. Route gradient to the operand the forward picked. */ \
    if (::isnan(float(a))) \
        adj_b += adj_ret; \
    else if (::isnan(float(b))) \
        adj_a += adj_ret; \
    else if (a < b) \
        adj_a += adj_ret; \
    else \
        adj_b += adj_ret; \
} \
inline CUDA_CALLABLE void adj_max(T a, T b, T& adj_a, T& adj_b, T adj_ret) \
{ \
    if (::isnan(float(a))) \
        adj_b += adj_ret; \
    else if (::isnan(float(b))) \
        adj_a += adj_ret; \
    else if (a > b) \
        adj_a += adj_ret; \
    else \
        adj_b += adj_ret; \
} \
inline CUDA_CALLABLE void adj_floordiv(T a, T b, T& adj_a, T& adj_b, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at integer points) */ \
} \
inline CUDA_CALLABLE void adj_mod_masked(T a, T b, T& adj_a, T& adj_b, T adj_ret, bool needs_adj_b)\
{\
    adj_a += adj_ret;\
    if (needs_adj_b && adj_ret != T(0))\
        adj_b = _wp_mod_divisor_adjoint(a, b, adj_b, adj_ret);\
}\
inline CUDA_CALLABLE void adj_mod(T a, T b, T& adj_a, T& adj_b, T adj_ret)\
{\
    adj_mod_masked(a, b, adj_a, adj_b, adj_ret, true);\
}\
inline CUDA_CALLABLE void adj_sign(T x, T adj_x, T& adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at x = 0) */ \
}\
inline CUDA_CALLABLE void adj_copysign(T x, T y, T& adj_x, T& adj_y, T adj_ret) \
{ \
    /* copysign(x, y) = |x| * sign(y). d/dx is +1 when signs of x and y agree, */ \
    /* -1 otherwise. d/dy is 0 almost everywhere -- the result depends on y    */ \
    /* only through its sign, which is locally constant for y != 0.            */ \
    /* Use copysign(1, .) so signed-zero inputs are classified by their sign   */ \
    /* bit (x < 0 is false for both +0 and -0).                                */ \
    if (copysign(T(1), x) == copysign(T(1), y)) \
        adj_x += adj_ret; \
    else \
        adj_x -= adj_ret; \
} \
inline CUDA_CALLABLE void adj_step(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at x = 0) */ \
}\
inline CUDA_CALLABLE void adj_nonzero(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at x = 0) */ \
}\
inline CUDA_CALLABLE void adj_clamp(T x, T a, T b, T& adj_x, T& adj_a, T& adj_b, T adj_ret)\
{\
    /* Forward expands to fmin(fmax(a, x), b). Apply the chain rule via the */ \
    /* already-correct adj_min / adj_max: their routing handles every NaN   */ \
    /* combination consistently (e.g. when x is NaN the output equals       */ \
    /* fmin(a, b) and the gradient flows to whichever bound won).           */ \
    T m = max(a, x); \
    T adj_m = T(0); \
    adj_min(m, b, adj_m, adj_b, adj_ret); \
    adj_max(a, x, adj_a, adj_x, adj_m); \
}\
inline CUDA_CALLABLE T div(T a, T b)\
{\
    DO_IF_FPCHECK(\
    if (!isfinite(a) || !isfinite(b) || b == T(0))\
    {\
        printf("%s:%d div(%f, %f)\n", __FILE__, __LINE__, float(a), float(b));\
        assert(0);\
    })\
    return a/b;\
}\
inline CUDA_CALLABLE void adj_div(T a, T b, T ret, T& adj_a, T& adj_b, T adj_ret)\
{\
    adj_a += adj_ret/b;\
    adj_b -= adj_ret*(ret)/b;\
    DO_IF_FPCHECK(\
    if (!isfinite(adj_a) || !isfinite(adj_b))\
    {\
        printf("%s:%d - adj_div(%f, %f, %f, %f, %f)\n", __FILE__, __LINE__, float(a), float(b), float(adj_a), float(adj_b), float(adj_ret));\
        assert(0);\
    })\
}

// copysign(x, y) returns x with the sign bit of y. Lowers to a single
// instruction on CUDA (libdevice __nv_copysign) and on Clang/GCC (compiler
// intrinsic). MSVC (warp.dll host build only) falls through to ::copysignf,
// which is declared by <math.h> via crt.h. half / bfloat16 round-trip through
// float; the magnitude bits are exactly representable in the original type so
// the cast back is exact. Defined ahead of DECLARE_FLOAT_OPS instantiations
// because adj_copysign uses it for sign-bit-aware comparison.
inline CUDA_CALLABLE float copysign(float x, float y)
{
#if !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_copysignf(x, y);
#else
    return ::copysignf(x, y);
#endif
}
inline CUDA_CALLABLE double copysign(double x, double y)
{
#if !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_copysign(x, y);
#else
    return ::copysign(x, y);
#endif
}
inline CUDA_CALLABLE half copysign(half x, half y) { return half(copysign(float(x), float(y))); }
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 copysign(bfloat16 x, bfloat16 y) { return bfloat16(copysign(float(x), float(y))); }
#endif

DECLARE_FLOAT_OPS(float16)
#ifndef WP_NO_BFLOAT16
DECLARE_FLOAT_OPS(bfloat16)
#endif
DECLARE_FLOAT_OPS(float32)
DECLARE_FLOAT_OPS(float64)

// Adjoint for approximate scalar division
#define DECLARE_ADJ_APPROX_DIV(T) \
inline CUDA_CALLABLE void adj_approx_div(T a, T b, T ret, T& adj_a, T& adj_b, T adj_ret) \
{ \
    adj_a += approx_div(adj_ret, b); \
    adj_b -= approx_div(T(adj_ret * ret), b); \
}

DECLARE_ADJ_APPROX_DIV(float16)
#ifndef WP_NO_BFLOAT16
DECLARE_ADJ_APPROX_DIV(bfloat16)
#endif
DECLARE_ADJ_APPROX_DIV(float32)
DECLARE_ADJ_APPROX_DIV(float64)

#undef DECLARE_ADJ_APPROX_DIV


// basic ops for float types
inline CUDA_CALLABLE float16 mod(float16 a, float16 b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || float(b) == 0.0f) {
        printf("%s:%d mod(%f, %f)\n", __FILE__, __LINE__, float(a), float(b));
        assert(0);
    }
#endif
    return fmodf(float(a), float(b));
}

#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE bfloat16 mod(bfloat16 a, bfloat16 b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || float(b) == 0.0f) {
        printf("%s:%d mod(%f, %f)\n", __FILE__, __LINE__, float(a), float(b));
        assert(0);
    }
#endif
    return fmodf(float(a), float(b));
}
#endif  // WP_NO_BFLOAT16

inline CUDA_CALLABLE float32 mod(float32 a, float32 b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || b == 0.0f) {
        printf("%s:%d mod(%f, %f)\n", __FILE__, __LINE__, a, b);
        assert(0);
    }
#endif
    return fmodf(a, b);
}

inline CUDA_CALLABLE double mod(double a, double b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || b == 0.0f) {
        printf("%s:%d mod(%f, %f)\n", __FILE__, __LINE__, a, b);
        assert(0);
    }
#endif
    return fmod(a, b);
}

inline CUDA_CALLABLE half log(half a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::logf(a);
}

inline CUDA_CALLABLE float log(float a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0f) {
        printf("%s:%d log(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::logf(a);
}

inline CUDA_CALLABLE double log(double a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0) {
        printf("%s:%d log(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::log(a);
}

inline CUDA_CALLABLE half log2(half a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log2(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif

    return ::log2f(float(a));
}

inline CUDA_CALLABLE float log2(float a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0f) {
        printf("%s:%d log2(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif

    return ::log2f(a);
}

inline CUDA_CALLABLE double log2(double a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0) {
        printf("%s:%d log2(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif

    return ::log2(a);
}

inline CUDA_CALLABLE half log10(half a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log10(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif

    return ::log10f(float(a));
}

inline CUDA_CALLABLE float log10(float a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0f) {
        printf("%s:%d log10(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif

    return ::log10f(a);
}

inline CUDA_CALLABLE double log10(double a)
{
#if FP_CHECK
    if (!isfinite(a) || a < 0.0) {
        printf("%s:%d log10(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif

    return ::log10(a);
}

inline CUDA_CALLABLE half exp(half a)
{
    half result = ::expf(float(a));
#if FP_CHECK
    if (!isfinite(a) || !isfinite(result)) {
        printf("%s:%d exp(%f) = %f\n", __FILE__, __LINE__, float(a), float(result));
        assert(0);
    }
#endif
    return result;
}
inline CUDA_CALLABLE float exp(float a)
{
    float result = ::expf(a);
#if FP_CHECK
    if (!isfinite(a) || !isfinite(result)) {
        printf("%s:%d exp(%f) = %f\n", __FILE__, __LINE__, a, result);
        assert(0);
    }
#endif
    return result;
}
inline CUDA_CALLABLE double exp(double a)
{
    double result = ::exp(a);
#if FP_CHECK
    if (!isfinite(a) || !isfinite(result)) {
        printf("%s:%d exp(%f) = %f\n", __FILE__, __LINE__, a, result);
        assert(0);
    }
#endif
    return result;
}

template <typename T> inline CUDA_CALLABLE T check_expm1_result(T a, T result)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(result)) {
        printf("%s:%d expm1(%f) = %f\n", __FILE__, __LINE__, double(a), double(result));
        assert(0);
    }
#endif
    return result;
}

inline CUDA_CALLABLE half expm1(half a) { return check_expm1_result(a, half(::expm1f(float(a)))); }
inline CUDA_CALLABLE float expm1(float a) { return check_expm1_result(a, ::expm1f(a)); }
inline CUDA_CALLABLE double expm1(double a) { return check_expm1_result(a, ::expm1(a)); }

inline CUDA_CALLABLE half pow(half a, half b)
{
    float result = ::powf(float(a), float(b));
#if FP_CHECK
    if (!isfinite(float(a)) || !isfinite(float(b)) || !isfinite(result)) {
        printf("%s:%d pow(%f, %f) = %f\n", __FILE__, __LINE__, float(a), float(b), result);
        assert(0);
    }
#endif
    return result;
}

inline CUDA_CALLABLE float pow(float a, float b)
{
    float result = ::powf(a, b);
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || !isfinite(result)) {
        printf("%s:%d pow(%f, %f) = %f\n", __FILE__, __LINE__, a, b, result);
        assert(0);
    }
#endif
    return result;
}

inline CUDA_CALLABLE double pow(double a, double b)
{
    double result = ::pow(a, b);
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || !isfinite(result)) {
        printf("%s:%d pow(%f, %f) = %f\n", __FILE__, __LINE__, a, b, result);
        assert(0);
    }
#endif
    return result;
}

inline CUDA_CALLABLE half floordiv(half a, half b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || float(b) == 0.0f) {
        printf("%s:%d floordiv(%f, %f)\n", __FILE__, __LINE__, float(a), float(b));
        assert(0);
    }
#endif
    return floorf(float(a / b));
}

inline CUDA_CALLABLE float floordiv(float a, float b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || b == 0.0f) {
        printf("%s:%d floordiv(%f, %f)\n", __FILE__, __LINE__, a, b);
        assert(0);
    }
#endif
    return floorf(a / b);
}

inline CUDA_CALLABLE double floordiv(double a, double b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || b == 0.0) {
        printf("%s:%d floordiv(%f, %f)\n", __FILE__, __LINE__, a, b);
        assert(0);
    }
#endif
    return ::floor(a / b);
}

inline CUDA_CALLABLE half erf(half a) { return erff(float(a)); }

inline CUDA_CALLABLE float erf(float a) { return erff(a); }

inline CUDA_CALLABLE double erf(double a) { return ::erf(a); }

inline CUDA_CALLABLE half erfc(half a) { return erfcf(float(a)); }

inline CUDA_CALLABLE float erfc(float a) { return erfcf(a); }

inline CUDA_CALLABLE double erfc(double a) { return ::erfc(a); }

inline CUDA_CALLABLE half erfinv(half a)
{
#if FP_CHECK
    if (float(a) < -1.0f || float(a) > 1.0f) {
        printf("%s:%d erfinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::erfinvf(float(a));
}

inline CUDA_CALLABLE float erfinv(float a)
{
#if FP_CHECK
    if (a < -1.0f || a > 1.0f) {
        printf("%s:%d erfinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::erfinvf(a);
}

inline CUDA_CALLABLE double erfinv(double a)
{
#if FP_CHECK
    if (a < -1.0 || a > 1.0) {
        printf("%s:%d erfinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::erfinv(a);
}

inline CUDA_CALLABLE half erfcinv(half a)
{
#if FP_CHECK
    if (float(a) < 0.0f || float(a) > 2.0f) {
        printf("%s:%d erfcinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::erfcinvf(float(a));
}

inline CUDA_CALLABLE float erfcinv(float a)
{
#if FP_CHECK
    if (a < 0.0f || a > 2.0f) {
        printf("%s:%d erfcinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::erfcinvf(a);
}

inline CUDA_CALLABLE double erfcinv(double a)
{
#if FP_CHECK
    if (a < 0.0 || a > 2.0) {
        printf("%s:%d erfcinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    return ::erfcinv(a);
}

inline CUDA_CALLABLE void adj_erf(half a, half& adj_a, half adj_ret)
{
    adj_a += half(M_2_SQRT_PI_F * ::expf(-float(a) * float(a))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erf(float a, float& adj_a, float adj_ret)
{
    adj_a += M_2_SQRT_PI_F * ::expf(-a * a) * adj_ret;
}

inline CUDA_CALLABLE void adj_erf(double a, double& adj_a, double adj_ret)
{
    adj_a += M_2_SQRT_PI * ::exp(-a * a) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfc(half a, half& adj_a, half adj_ret)
{
    adj_a -= half(M_2_SQRT_PI_F * ::expf(-float(a) * float(a))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfc(float a, float& adj_a, float adj_ret)
{
    adj_a -= M_2_SQRT_PI_F * ::expf(-a * a) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfc(double a, double& adj_a, double adj_ret)
{
    adj_a -= M_2_SQRT_PI * ::exp(-a * a) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfinv(half a, half ret, half& adj_a, half adj_ret)
{
#if FP_CHECK
    if (float(a) < -1.0f || float(a) > 1.0f) {
        printf("%s:%d adj_erfinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    adj_a += half(M_SQRT_PI_F_2 * ::expf(float(ret) * float(ret))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfinv(float a, float ret, float& adj_a, float adj_ret)
{
#if FP_CHECK
    if (a < -1.0f || a > 1.0f) {
        printf("%s:%d adj_erfinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    adj_a += M_SQRT_PI_F_2 * ::expf(ret * ret) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfinv(double a, double ret, double& adj_a, double adj_ret)
{
#if FP_CHECK
    if (a < -1.0 || a > 1.0) {
        printf("%s:%d adj_erfinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    adj_a += M_SQRT_PI_2 * ::exp(ret * ret) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfcinv(half a, half ret, half& adj_a, half adj_ret)
{
#if FP_CHECK
    if (float(a) < 0.0f || float(a) > 2.0f) {
        printf("%s:%d adj_erfcinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    adj_a -= half(M_SQRT_PI_F_2 * ::expf(float(ret) * float(ret))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfcinv(float a, float ret, float& adj_a, float adj_ret)
{
#if FP_CHECK
    if (a < 0.0f || a > 2.0f) {
        printf("%s:%d adj_erfcinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    adj_a -= M_SQRT_PI_F_2 * ::expf(ret * ret) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfcinv(double a, double ret, double& adj_a, double adj_ret)
{
#if FP_CHECK
    if (a < 0.0 || a > 2.0) {
        printf("%s:%d adj_erfcinv(%f)\n", __FILE__, __LINE__, a);
        assert(0);
    }
#endif
    adj_a -= M_SQRT_PI_2 * ::exp(ret * ret) * adj_ret;
}

#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE void adj_erf(bfloat16 a, bfloat16& adj_a, bfloat16 adj_ret)
{
    adj_a += bfloat16(M_2_SQRT_PI_F * ::expf(-float(a) * float(a))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfc(bfloat16 a, bfloat16& adj_a, bfloat16 adj_ret)
{
    adj_a -= bfloat16(M_2_SQRT_PI_F * ::expf(-float(a) * float(a))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfinv(bfloat16 a, bfloat16 ret, bfloat16& adj_a, bfloat16 adj_ret)
{
#if FP_CHECK
    if (float(a) < -1.0f || float(a) > 1.0f) {
        printf("%s:%d adj_erfinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    adj_a += bfloat16(M_SQRT_PI_F_2 * ::expf(float(ret) * float(ret))) * adj_ret;
}

inline CUDA_CALLABLE void adj_erfcinv(bfloat16 a, bfloat16 ret, bfloat16& adj_a, bfloat16 adj_ret)
{
#if FP_CHECK
    if (float(a) < 0.0f || float(a) > 2.0f) {
        printf("%s:%d adj_erfcinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    adj_a -= bfloat16(M_SQRT_PI_F_2 * ::expf(float(ret) * float(ret))) * adj_ret;
}
#endif  // WP_NO_BFLOAT16

inline CUDA_CALLABLE float leaky_min(float a, float b, float r) { return min(a, b); }
inline CUDA_CALLABLE float leaky_max(float a, float b, float r) { return max(a, b); }

inline CUDA_CALLABLE half abs(half x) { return ::fabsf(float(x)); }
inline CUDA_CALLABLE float abs(float x) { return ::fabsf(x); }
inline CUDA_CALLABLE double abs(double x) { return ::fabs(x); }

inline CUDA_CALLABLE float acos(float x) { return ::acosf(min(max(x, -1.0f), 1.0f)); }
inline CUDA_CALLABLE float asin(float x) { return ::asinf(min(max(x, -1.0f), 1.0f)); }
inline CUDA_CALLABLE float atan(float x) { return ::atanf(x); }
inline CUDA_CALLABLE float atan2(float y, float x) { return ::atan2f(y, x); }
inline CUDA_CALLABLE float sin(float x) { return ::sinf(x); }
inline CUDA_CALLABLE float cos(float x) { return ::cosf(x); }

inline CUDA_CALLABLE double acos(double x) { return ::acos(min(max(x, -1.0), 1.0)); }
inline CUDA_CALLABLE double asin(double x) { return ::asin(min(max(x, -1.0), 1.0)); }
inline CUDA_CALLABLE double atan(double x) { return ::atan(x); }
inline CUDA_CALLABLE double atan2(double y, double x) { return ::atan2(y, x); }
inline CUDA_CALLABLE double sin(double x) { return ::sin(x); }
inline CUDA_CALLABLE double cos(double x) { return ::cos(x); }

inline CUDA_CALLABLE half acos(half x) { return ::acosf(min(max(float(x), -1.0f), 1.0f)); }
inline CUDA_CALLABLE half asin(half x) { return ::asinf(min(max(float(x), -1.0f), 1.0f)); }
inline CUDA_CALLABLE half atan(half x) { return ::atanf(float(x)); }
inline CUDA_CALLABLE half atan2(half y, half x) { return ::atan2f(float(y), float(x)); }
inline CUDA_CALLABLE half sin(half x) { return ::sinf(float(x)); }
inline CUDA_CALLABLE half cos(half x) { return ::cosf(float(x)); }


inline CUDA_CALLABLE float sqrt(float x)
{
#if FP_CHECK
    if (x < 0.0f) {
        printf("%s:%d sqrt(%f)\n", __FILE__, __LINE__, x);
        assert(0);
    }
#endif
    return ::sqrtf(x);
}
inline CUDA_CALLABLE double sqrt(double x)
{
#if FP_CHECK
    if (x < 0.0) {
        printf("%s:%d sqrt(%f)\n", __FILE__, __LINE__, x);
        assert(0);
    }
#endif
    return ::sqrt(x);
}
#if FP_CHECK
template <typename T> inline CUDA_CALLABLE void check_rsqrt_input(T x)
{
    if (!(x > T(0))) {
        printf("%s:%d rsqrt(%f)\n", __FILE__, __LINE__, double(x));
        assert(0);
    }
}
#endif

inline CUDA_CALLABLE float rsqrt(float x)
{
    DO_IF_FPCHECK(check_rsqrt_input(x);)
#if defined(__CUDA_ARCH__)
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / ::sqrtf(x);
#endif
}
inline CUDA_CALLABLE double rsqrt(double x)
{
    DO_IF_FPCHECK(check_rsqrt_input(x);)
    return 1.0 / ::sqrt(x);
}
inline CUDA_CALLABLE half sqrt(half x)
{
#if FP_CHECK
    if (float(x) < 0.0f) {
        printf("%s:%d sqrt(%f)\n", __FILE__, __LINE__, float(x));
        assert(0);
    }
#endif
    return ::sqrtf(float(x));
}
inline CUDA_CALLABLE half rsqrt(half x) { return wp::rsqrt(float(x)); }

inline CUDA_CALLABLE float cbrt(float x) { return ::cbrtf(x); }
inline CUDA_CALLABLE double cbrt(double x) { return ::cbrt(x); }
inline CUDA_CALLABLE half cbrt(half x) { return ::cbrtf(float(x)); }

inline CUDA_CALLABLE float tan(float x) { return ::tanf(x); }
inline CUDA_CALLABLE float sinh(float x) { return ::sinhf(x); }
inline CUDA_CALLABLE float cosh(float x) { return ::coshf(x); }
inline CUDA_CALLABLE float tanh(float x) { return ::tanhf(x); }
inline CUDA_CALLABLE float degrees(float x) { return x * RAD_TO_DEG; }
inline CUDA_CALLABLE float radians(float x) { return x * DEG_TO_RAD; }

inline CUDA_CALLABLE double tan(double x) { return ::tan(x); }
inline CUDA_CALLABLE double sinh(double x) { return ::sinh(x); }
inline CUDA_CALLABLE double cosh(double x) { return ::cosh(x); }
inline CUDA_CALLABLE double tanh(double x) { return ::tanh(x); }
inline CUDA_CALLABLE double degrees(double x) { return x * RAD_TO_DEG; }
inline CUDA_CALLABLE double radians(double x) { return x * DEG_TO_RAD; }

inline CUDA_CALLABLE half tan(half x) { return ::tanf(float(x)); }
inline CUDA_CALLABLE half sinh(half x) { return ::sinhf(float(x)); }
inline CUDA_CALLABLE half cosh(half x) { return ::coshf(float(x)); }
inline CUDA_CALLABLE half tanh(half x) { return ::tanhf(float(x)); }
inline CUDA_CALLABLE half degrees(half x) { return x * RAD_TO_DEG; }
inline CUDA_CALLABLE half radians(half x) { return x * DEG_TO_RAD; }

inline CUDA_CALLABLE float round(float x) { return ::roundf(x); }
inline CUDA_CALLABLE float rint(float x) { return ::rintf(x); }
inline CUDA_CALLABLE float trunc(float x) { return ::truncf(x); }
inline CUDA_CALLABLE float floor(float x) { return ::floorf(x); }
inline CUDA_CALLABLE float ceil(float x) { return ::ceilf(x); }
inline CUDA_CALLABLE float frac(float x) { return x - trunc(x); }

inline CUDA_CALLABLE double round(double x) { return ::round(x); }
inline CUDA_CALLABLE double rint(double x) { return ::rint(x); }
inline CUDA_CALLABLE double trunc(double x) { return ::trunc(x); }
inline CUDA_CALLABLE double floor(double x) { return ::floor(x); }
inline CUDA_CALLABLE double ceil(double x) { return ::ceil(x); }
inline CUDA_CALLABLE double frac(double x) { return x - trunc(x); }

inline CUDA_CALLABLE half round(half x) { return ::roundf(float(x)); }
inline CUDA_CALLABLE half rint(half x) { return ::rintf(float(x)); }
inline CUDA_CALLABLE half trunc(half x) { return ::truncf(float(x)); }
inline CUDA_CALLABLE half floor(half x) { return ::floorf(float(x)); }
inline CUDA_CALLABLE half ceil(half x) { return ::ceilf(float(x)); }
inline CUDA_CALLABLE half frac(half x) { return float(x) - trunc(float(x)); }

#ifndef WP_NO_BFLOAT16
// bfloat16 math function overloads (forward to float, convert back)
inline CUDA_CALLABLE bfloat16 abs(bfloat16 x) { return ::fabsf(float(x)); }
inline CUDA_CALLABLE bfloat16 acos(bfloat16 x) { return ::acosf(min(max(float(x), -1.0f), 1.0f)); }
inline CUDA_CALLABLE bfloat16 asin(bfloat16 x) { return ::asinf(min(max(float(x), -1.0f), 1.0f)); }
inline CUDA_CALLABLE bfloat16 atan(bfloat16 x) { return ::atanf(float(x)); }
inline CUDA_CALLABLE bfloat16 atan2(bfloat16 y, bfloat16 x) { return ::atan2f(float(y), float(x)); }
inline CUDA_CALLABLE bfloat16 sin(bfloat16 x) { return ::sinf(float(x)); }
inline CUDA_CALLABLE bfloat16 cos(bfloat16 x) { return ::cosf(float(x)); }
inline CUDA_CALLABLE bfloat16 tan(bfloat16 x) { return ::tanf(float(x)); }
inline CUDA_CALLABLE bfloat16 sinh(bfloat16 x) { return ::sinhf(float(x)); }
inline CUDA_CALLABLE bfloat16 cosh(bfloat16 x) { return ::coshf(float(x)); }
inline CUDA_CALLABLE bfloat16 tanh(bfloat16 x) { return ::tanhf(float(x)); }
inline CUDA_CALLABLE bfloat16 degrees(bfloat16 x) { return x * RAD_TO_DEG; }
inline CUDA_CALLABLE bfloat16 radians(bfloat16 x) { return x * DEG_TO_RAD; }
inline CUDA_CALLABLE bfloat16 round(bfloat16 x) { return ::roundf(float(x)); }
inline CUDA_CALLABLE bfloat16 rint(bfloat16 x) { return ::rintf(float(x)); }
inline CUDA_CALLABLE bfloat16 trunc(bfloat16 x) { return ::truncf(float(x)); }
inline CUDA_CALLABLE bfloat16 floor(bfloat16 x) { return ::floorf(float(x)); }
inline CUDA_CALLABLE bfloat16 ceil(bfloat16 x) { return ::ceilf(float(x)); }
inline CUDA_CALLABLE bfloat16 frac(bfloat16 x) { return float(x) - trunc(float(x)); }
inline CUDA_CALLABLE bfloat16 sqrt(bfloat16 x)
{
#if FP_CHECK
    if (float(x) < 0.0f) {
        printf("%s:%d sqrt(%f)\n", __FILE__, __LINE__, float(x));
        assert(0);
    }
#endif
    return ::sqrtf(float(x));
}
inline CUDA_CALLABLE bfloat16 rsqrt(bfloat16 x) { return wp::rsqrt(float(x)); }
inline CUDA_CALLABLE bfloat16 cbrt(bfloat16 x) { return ::cbrtf(float(x)); }
inline CUDA_CALLABLE bfloat16 log(bfloat16 a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::logf(float(a));
}
inline CUDA_CALLABLE bfloat16 log2(bfloat16 a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log2(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::log2f(float(a));
}
inline CUDA_CALLABLE bfloat16 log10(bfloat16 a)
{
#if FP_CHECK
    if (!isfinite(a) || float(a) < 0.0f) {
        printf("%s:%d log10(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::log10f(float(a));
}
inline CUDA_CALLABLE bfloat16 exp(bfloat16 a)
{
    bfloat16 result = ::expf(float(a));
#if FP_CHECK
    if (!isfinite(a) || !isfinite(result)) {
        printf("%s:%d exp(%f) = %f\n", __FILE__, __LINE__, float(a), float(result));
        assert(0);
    }
#endif
    return result;
}
inline CUDA_CALLABLE bfloat16 expm1(bfloat16 a) { return check_expm1_result(a, bfloat16(::expm1f(float(a)))); }
inline CUDA_CALLABLE bfloat16 pow(bfloat16 a, bfloat16 b)
{
    float result = ::powf(float(a), float(b));
#if FP_CHECK
    if (!isfinite(float(a)) || !isfinite(float(b)) || !isfinite(result)) {
        printf("%s:%d pow(%f, %f) = %f\n", __FILE__, __LINE__, float(a), float(b), result);
        assert(0);
    }
#endif
    return result;
}
inline CUDA_CALLABLE bfloat16 floordiv(bfloat16 a, bfloat16 b)
{
#if FP_CHECK
    if (!isfinite(a) || !isfinite(b) || float(b) == 0.0f) {
        printf("%s:%d floordiv(%f, %f)\n", __FILE__, __LINE__, float(a), float(b));
        assert(0);
    }
#endif
    return floorf(float(a / b));
}
inline CUDA_CALLABLE bfloat16 erf(bfloat16 a) { return erff(float(a)); }
inline CUDA_CALLABLE bfloat16 erfc(bfloat16 a) { return erfcf(float(a)); }
inline CUDA_CALLABLE bfloat16 erfinv(bfloat16 a)
{
#if FP_CHECK
    if (float(a) < -1.0f || float(a) > 1.0f) {
        printf("%s:%d erfinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::erfinvf(float(a));
}
inline CUDA_CALLABLE bfloat16 erfcinv(bfloat16 a)
{
#if FP_CHECK
    if (float(a) < 0.0f || float(a) > 2.0f) {
        printf("%s:%d erfcinv(%f)\n", __FILE__, __LINE__, float(a));
        assert(0);
    }
#endif
    return ::erfcinvf(float(a));
}
#endif  // WP_NO_BFLOAT16

// Type for intermediates such as squares and sums of squares. Squaring float16 values overflows above
// about 256 and underflows below about 2^-12 even when the final result is representable, so float16
// computes these in float32 and rounds the result back. Other types, including bfloat16, whose range
// matches float32, compute in their own type.
template <typename T> struct range_safe_compute_type {
    using type = T;
};

template <> struct range_safe_compute_type<float16> {
    using type = float32;
};

template <typename T> struct rsqrt_compute_type : range_safe_compute_type<T> { };

template <> struct rsqrt_compute_type<float32> {
    using type = float64;
};

#ifndef WP_NO_BFLOAT16
template <> struct rsqrt_compute_type<bfloat16> {
    using type = float32;
};
#endif

inline CUDA_CALLABLE int rsqrt_binary_exponent(double x)
{
    if (x == 0.0)
        return 0;
    // Leave subnormals partially normalized at the minimum normal exponent.
    int biased = static_cast<int>((wp::cast<uint64>(x) >> 52) & 0x7ff);
    return (biased == 0 ? 1 : biased) - 1023;
}

inline CUDA_CALLABLE double rsqrt_scaled_product(double r, int power, double a, double b, double factor)
{
    int er = rsqrt_binary_exponent(r);
    int ea = rsqrt_binary_exponent(a);
    int eb = rsqrt_binary_exponent(b);
    double mr = ::ldexp(r, -er);
    double product = factor * ::ldexp(a, -ea) * ::ldexp(b, -eb);
    for (int i = 0; i < power; ++i)
        product *= mr;
    int exponent = power * er + ea + eb;
#if defined(_WIN32) && !defined(__CUDA_ARCH__)
    // Windows ldexp can flush subnormal results to zero. For large negative shifts,
    // keep the intermediate normal and let the final multiply round into the subnormal range.
    if (exponent < -512)
        return ::ldexp(product, exponent + 1022) * DBL_MIN;
#endif
    return ::ldexp(product, exponent);
}

template <typename T> inline CUDA_CALLABLE T rsqrt_seeded_gradient(T ret, T seed)
{
    using Compute = typename rsqrt_compute_type<T>::type;
    Compute r = Compute(ret);
    return T(Compute(seed) * (Compute(-0.5) * r) * r * r);
}

inline CUDA_CALLABLE double rsqrt_seeded_gradient(double ret, double seed)
{
    return rsqrt_scaled_product(ret, 3, seed, 1.0, -0.5);
}

#define DECLARE_ADJOINTS(T, Wide)\
inline CUDA_CALLABLE void adj_log(T a, T& adj_a, T adj_ret)\
{\
    adj_a += (T(1)/a)*adj_ret;\
    DO_IF_FPCHECK(if (!isfinite(adj_a))\
    {\
        printf("%s:%d - adj_log(%f, %f, %f)\n", __FILE__, __LINE__, float(a), float(adj_a), float(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_log2(T a, T& adj_a, T adj_ret)\
{ \
    adj_a += (T(1)/a)*(T(1)/log(T(2)))*adj_ret; \
    DO_IF_FPCHECK(if (!isfinite(adj_a))\
    {\
        printf("%s:%d - adj_log2(%f, %f, %f)\n", __FILE__, __LINE__, float(a), float(adj_a), float(adj_ret));\
        assert(0);\
    })   \
}\
inline CUDA_CALLABLE void adj_log10(T a, T& adj_a, T adj_ret)\
{\
    adj_a += (T(1)/a)*(T(1)/log(T(10)))*adj_ret; \
    DO_IF_FPCHECK(if (!isfinite(adj_a))\
    {\
        printf("%s:%d - adj_log10(%f, %f, %f)\n", __FILE__, __LINE__, float(a), float(adj_a), float(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_exp(T a, T ret, T& adj_a, T adj_ret) { adj_a += ret*adj_ret; }\
inline CUDA_CALLABLE void adj_expm1(T a, T& adj_a, T adj_ret)\
{\
    /* expm1(a) can round to -1. Scale exp(a) before it underflows in float16 or bfloat16. */\
    adj_a += T(wp::exp(Wide(a)) * Wide(adj_ret));\
    DO_IF_FPCHECK(if (!isfinite(adj_a))\
    {\
        printf("%s:%d - adj_expm1(%f, %f, %f)\n", __FILE__, __LINE__, double(a), double(adj_a), double(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_pow(T a, T b, T ret, T& adj_a, T& adj_b, T adj_ret)\
{ \
    adj_a += b*pow(a, b-T(1))*adj_ret;\
    adj_b += log(a)*ret*adj_ret;\
    DO_IF_FPCHECK(if (!isfinite(adj_a) || !isfinite(adj_b))\
    {\
        printf("%s:%d - adj_pow(%f, %f, %f, %f, %f)\n", __FILE__, __LINE__, float(a), float(b), float(adj_a), float(adj_b), float(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_leaky_min(T a, T b, T r, T& adj_a, T& adj_b, T& adj_r, T adj_ret)\
{\
    if (a < b)\
        adj_a += adj_ret;\
    else\
    {\
        adj_a += r*adj_ret;\
        adj_b += adj_ret;\
    }\
}\
inline CUDA_CALLABLE void adj_leaky_max(T a, T b, T r, T& adj_a, T& adj_b, T& adj_r, T adj_ret)\
{\
    if (a > b)\
        adj_a += adj_ret;\
    else\
    {\
        adj_a += r*adj_ret;\
        adj_b += adj_ret;\
    }\
}\
inline CUDA_CALLABLE void adj_acos(T x, T& adj_x, T adj_ret)\
{\
    T d = sqrt(T(1)-x*x);\
    DO_IF_FPCHECK(adj_x -= (T(1)/d)*adj_ret;\
    if (!isfinite(d) || !isfinite(adj_x))\
    {\
        printf("%s:%d - adj_acos(%f, %f, %f)\n", __FILE__, __LINE__, float(x), float(adj_x), float(adj_ret));        \
        assert(0);\
    })\
    DO_IF_NO_FPCHECK(if (d > T(0))\
        adj_x -= (T(1)/d)*adj_ret;)\
}\
inline CUDA_CALLABLE void adj_asin(T x, T& adj_x, T adj_ret)\
{\
    T d = sqrt(T(1)-x*x);\
    DO_IF_FPCHECK(adj_x += (T(1)/d)*adj_ret;\
    if (!isfinite(d) || !isfinite(adj_x))\
    {\
        printf("%s:%d - adj_asin(%f, %f, %f)\n", __FILE__, __LINE__, float(x), float(adj_x), float(adj_ret));   \
        assert(0);\
    })\
    DO_IF_NO_FPCHECK(if (d > T(0))\
        adj_x += (T(1)/d)*adj_ret;)\
}\
inline CUDA_CALLABLE void adj_tan(T x, T& adj_x, T adj_ret)\
{\
    T cos_x = cos(x);\
    DO_IF_FPCHECK(adj_x += (T(1)/(cos_x*cos_x))*adj_ret;\
    if (!isfinite(adj_x) || cos_x == T(0))\
    {\
        printf("%s:%d - adj_tan(%f, %f, %f)\n", __FILE__, __LINE__, float(x), float(adj_x), float(adj_ret));\
        assert(0);\
    })\
    DO_IF_NO_FPCHECK(if (cos_x != T(0))\
        adj_x += (T(1)/(cos_x*cos_x))*adj_ret;)\
}\
inline CUDA_CALLABLE void adj_atan(T x, T& adj_x, T adj_ret)\
{\
    using Compute = range_safe_compute_type<T>::type;\
    Compute wx = Compute(x);\
    adj_x += T(Compute(adj_ret) / (wx*wx + Compute(1)));\
}\
inline CUDA_CALLABLE void adj_atan2(T y, T x, T& adj_y, T& adj_x, T adj_ret)\
{\
    /* Half squared magnitudes can overflow or underflow even when the partials are representable. */ \
    using Compute = range_safe_compute_type<T>::type;\
    Compute wx = Compute(x), wy = Compute(y);\
    Compute d = wx*wx + wy*wy;\
    DO_IF_FPCHECK(adj_x -= T(wy/d*Compute(adj_ret));\
    adj_y += T(wx/d*Compute(adj_ret));\
    if (!isfinite(adj_x) || !isfinite(adj_y) || d == Compute(0))\
    {\
        printf("%s:%d - adj_atan2(%f, %f, %f, %f, %f)\n", __FILE__, __LINE__, float(y), float(x), float(adj_y), float(adj_x), float(adj_ret));\
        assert(0);\
    })\
    DO_IF_NO_FPCHECK(if (d > Compute(0))\
    {\
        adj_x -= T((wy/d)*Compute(adj_ret));\
        adj_y += T((wx/d)*Compute(adj_ret));\
    })\
}\
inline CUDA_CALLABLE void adj_sin(T x, T& adj_x, T adj_ret)\
{\
    adj_x += cos(x)*adj_ret;\
}\
inline CUDA_CALLABLE void adj_cos(T x, T& adj_x, T adj_ret)\
{\
    adj_x -= sin(x)*adj_ret;\
}\
inline CUDA_CALLABLE void adj_sinh(T x, T& adj_x, T adj_ret)\
{\
    adj_x += cosh(x)*adj_ret;\
}\
inline CUDA_CALLABLE void adj_cosh(T x, T& adj_x, T adj_ret)\
{\
    adj_x += sinh(x)*adj_ret;\
}\
inline CUDA_CALLABLE void adj_tanh(T x, T ret, T& adj_x, T adj_ret)\
{\
    adj_x += (T(1) - ret*ret)*adj_ret;\
}\
inline CUDA_CALLABLE void adj_sqrt(T x, T ret, T& adj_x, T adj_ret)\
{\
    /* Skip the singular gradient at x == 0, as adj_length() does below kEps. */\
    /* Written as !(ret <= kEps) so NaN results from x < 0 still propagate. */\
    if (!(ret <= T(kEps)))\
        adj_x += T(0.5)*(T(1)/ret)*adj_ret;\
    DO_IF_FPCHECK(if (!isfinite(adj_x))\
    {\
        printf("%s:%d - adj_sqrt(%f, %f, %f)\n", __FILE__, __LINE__, float(x), float(adj_x), float(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_rsqrt(T x, T ret, T& adj_x, T adj_ret)\
{\
    adj_x += rsqrt_seeded_gradient(ret, adj_ret);\
    DO_IF_FPCHECK(if (!isfinite(adj_x))\
    {\
        printf("%s:%d - adj_rsqrt(%f, %f, %f)\n", __FILE__, __LINE__, double(x), double(adj_x), double(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_cbrt(T x, T ret, T& adj_x, T adj_ret)\
{\
    adj_x += (T(1)/T(3))*(T(1)/(ret*ret))*adj_ret;\
    DO_IF_FPCHECK(if (!isfinite(adj_x))\
    {\
        printf("%s:%d - adj_cbrt(%f, %f, %f)\n", __FILE__, __LINE__, float(x), float(adj_x), float(adj_ret));\
        assert(0);\
    })\
}\
inline CUDA_CALLABLE void adj_degrees(T x, T& adj_x, T adj_ret)\
{\
    adj_x += T(RAD_TO_DEG) * adj_ret;\
}\
inline CUDA_CALLABLE void adj_radians(T x, T& adj_x, T adj_ret)\
{\
    adj_x += T(DEG_TO_RAD) * adj_ret;\
}\
inline CUDA_CALLABLE void adj_round(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at half-integer points) */ \
}\
inline CUDA_CALLABLE void adj_rint(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at half-integer points) */ \
}\
inline CUDA_CALLABLE void adj_trunc(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at integer points) */ \
}\
inline CUDA_CALLABLE void adj_floor(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at integer points) */ \
}\
inline CUDA_CALLABLE void adj_ceil(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is zero almost everywhere (subgradient at integer points) */ \
}\
inline CUDA_CALLABLE void adj_frac(T x, T& adj_x, T adj_ret) \
{ \
    /* MISSINGADJOINT: gradient is 1 between integers (subgradient at integer points) */ \
}

DECLARE_ADJOINTS(float16, float32)
#ifndef WP_NO_BFLOAT16
DECLARE_ADJOINTS(bfloat16, float32)
#endif
DECLARE_ADJOINTS(float32, float32)
DECLARE_ADJOINTS(float64, float64)

template <typename C, typename T> CUDA_CALLABLE inline T where(const C& cond, const T& a, const T& b)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    return (!!cond) ? a : b;
}

template <typename C, typename TA, typename TB, typename TRet>
CUDA_CALLABLE inline void
adj_where(const C& cond, const TA& a, const TB& b, C& adj_cond, TA& adj_a, TB& adj_b, const TRet& adj_ret)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    if (!!cond)
        adj_a += adj_ret;
    else
        adj_b += adj_ret;
}

template <typename T> CUDA_CALLABLE inline T copy(const T& src) { return src; }

template <typename T> CUDA_CALLABLE inline void adj_copy(const T& src, T& adj_src, T& adj_dest)
{
    adj_src += adj_dest;
    adj_dest = T {};
}

template <typename T> CUDA_CALLABLE inline void assign(T& dest, const T& src) { dest = src; }

template <typename T> CUDA_CALLABLE inline void adj_assign(T& dest, const T& src, T& adj_dest, T& adj_src)
{
    // this is generally a non-differentiable operation since it violates SSA,
    // except in read-modify-write statements which are reversible through backpropagation
    adj_src = adj_dest;
    adj_dest = T {};
}


// some helpful operator overloads (just for C++ use, these are not adjointed)

template <typename T> CUDA_CALLABLE inline T& operator+=(T& a, const T& b)
{
    a = add(a, b);
    return a;
}

template <typename T> CUDA_CALLABLE inline T& operator-=(T& a, const T& b)
{
    a = sub(a, b);
    return a;
}

template <typename T> CUDA_CALLABLE inline T& operator&=(T& a, const T& b)
{
    a = bit_and(a, b);
    return a;
}

template <typename T> CUDA_CALLABLE inline T& operator|=(T& a, const T& b)
{
    a = bit_or(a, b);
    return a;
}

template <typename T> CUDA_CALLABLE inline T& operator^=(T& a, const T& b)
{
    a = bit_xor(a, b);
    return a;
}

template <typename T> CUDA_CALLABLE inline T operator+(const T& a, const T& b) { return add(a, b); }

template <typename T> CUDA_CALLABLE inline T operator-(const T& a, const T& b) { return sub(a, b); }

template <typename T> CUDA_CALLABLE inline T operator&(const T& a, const T& b) { return bit_and(a, b); }

template <typename T> CUDA_CALLABLE inline T operator|(const T& a, const T& b) { return bit_or(a, b); }

template <typename T> CUDA_CALLABLE inline T operator^(const T& a, const T& b) { return bit_xor(a, b); }

template <typename T> CUDA_CALLABLE inline T pos(const T& x) { return x; }
template <typename T> CUDA_CALLABLE inline void adj_pos(const T& x, T& adj_x, const T& adj_ret) { adj_x += T(adj_ret); }

// unary negation implemented as negative multiply, not sure the fp implications of this
// may be better as 0.0 - x?
template <typename T> CUDA_CALLABLE inline T neg(const T& x) { return T(0.0) - x; }
template <typename T> CUDA_CALLABLE inline void adj_neg(const T& x, T& adj_x, const T& adj_ret)
{
    adj_x += T(-adj_ret);
}

// unary boolean negation
template <typename T> CUDA_CALLABLE inline bool unot(const T& b) { return !b; }

static constexpr int LAUNCH_MAX_DIMS = 4;  // should match types.py

template <int N> struct launch_bounds_t {
    static_assert(N > 0 && N <= LAUNCH_MAX_DIMS, "launch_bounds_t<N> only supports 1-4 dimensions");

    uint32_t shape[N];
    size_t size;
    size_t coord_mult;  // threads sharing each coord tuple; launch_coord divides linear by this before unraveling
};

// represents coordinate in the launch grid
struct launch_coord_t {
    int i;
    int j;
    int k;
    int l;
};

// unravels a linear thread index to the corresponding launch grid coord (up to 4d)
template <int N> inline CUDA_CALLABLE launch_coord_t launch_coord(size_t linear, const launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = { 0, 0, 0, 0 };

    if (bounds.coord_mult > 1)
        linear /= bounds.coord_mult;

    if constexpr (N > 3) {
        coord.l = linear % bounds.shape[3];
        linear /= bounds.shape[3];
    }

    if constexpr (N > 2) {
        coord.k = linear % bounds.shape[2];
        linear /= bounds.shape[2];
    }

    if constexpr (N > 1) {
        coord.j = linear % bounds.shape[1];
        linear /= bounds.shape[1];
    }

    if constexpr (N > 0) {
        coord.i = linear;
    }

    return coord;
}

inline CUDA_CALLABLE int block_dim()
{
#if defined(__CUDA_ARCH__)
    return blockDim.x;
#else
    return WP_TILE_BLOCK_DIM;
#endif
}

template <int N> inline CUDA_CALLABLE int tid(size_t index, const launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    return static_cast<int>(coord.i);
}

// CPU code generation selects the common linear-coordinate specialization once
// outside the task loop. CUDA and generic CPU paths continue to use tid().
template <bool Linear, int N> inline int linear_tid(size_t index, const launch_bounds_t<N>& bounds)
{
    if constexpr (Linear) {
        static_assert(N == 1, "The linear wp.tid() specialization requires one-dimensional kernel coordinates");
        return static_cast<int>(index);
    } else {
        return tid(index, bounds);
    }
}

template <int N> inline CUDA_CALLABLE_DEVICE void tid(int& i, int& j, size_t index, const launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
}

template <int N>
inline CUDA_CALLABLE_DEVICE void tid(int& i, int& j, int& k, size_t index, const launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
    k = coord.k;
}

template <int N>
inline CUDA_CALLABLE_DEVICE void tid(int& i, int& j, int& k, int& l, size_t index, const launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
    k = coord.k;
    l = coord.l;
}

// should match types.py
static const int SLICE_BEGIN = (1LL << (sizeof(int) * 8 - 1)) - 1;  // std::numeric_limits<int>::max()
static const int SLICE_END = -(1LL << (sizeof(int) * 8 - 1));  // std::numeric_limits<int>::min()

struct slice_t {
    int start;
    int stop;
    int step;

    CUDA_CALLABLE inline slice_t()
        : start(SLICE_BEGIN)
        , stop(SLICE_END)
        , step(1)
    {
    }

    CUDA_CALLABLE inline slice_t(int start, int stop, int step)
        : start(start)
        , stop(stop)
        , step(step)
    {
    }
};

CUDA_CALLABLE inline void slice_assert_step_nonzero(const slice_t& slice)
{
    if (slice.step != 0) {
        return;
    }

#if defined(__CUDA_ARCH__)
    printf("slice step cannot be zero\n");
    __trap();
#else
    _wp_assert("slice step cannot be zero", __FILE__, unsigned(__LINE__));
#endif
}

CUDA_CALLABLE inline slice_t slice_adjust_indices(const slice_t& slice, int length)
{
    slice_assert_step_nonzero(slice);

    int start, stop;

    if (slice.start == SLICE_BEGIN) {
        start = slice.step < 0 ? length - 1 : 0;
    } else {
        start = min(max(slice.start, -length), length);
        start = start < 0 ? start + length : start;
    }

    if (slice.stop == SLICE_END) {
        stop = slice.step < 0 ? -1 : length;
    } else {
        stop = min(max(slice.stop, -length), length);
        stop = stop < 0 ? stop + length : stop;
    }

    return { start, stop, slice.step };
}

CUDA_CALLABLE inline int slice_get_length_unchecked(const slice_t& slice)
{
    if (slice.step > 0 && slice.start < slice.stop) {
        return 1 + (slice.stop - slice.start - 1) / slice.step;
    }

    if (slice.step < 0 && slice.start > slice.stop) {
        return 1 + (slice.start - slice.stop - 1) / (-slice.step);
    }

    return 0;
}

CUDA_CALLABLE inline int slice_get_length(const slice_t& slice)
{
    slice_assert_step_nonzero(slice);
    return slice_get_length_unchecked(slice);
}

template <typename T> inline CUDA_CALLABLE T atomic_add(T* buf, T value)
{
#if !defined(__CUDA_ARCH__)
    T old = buf[0];
    buf[0] += value;
    return old;
#else
    return atomicAdd(buf, value);
#endif
}

template <> inline CUDA_CALLABLE int64 atomic_add(int64* buf, int64 value)
{
#if !defined(__CUDA_ARCH__)
    int64 old = buf[0];
    buf[0] += value;
    return old;
#else  // CUDA compiled by NVRTC
    unsigned long long int* buf_as_ull = reinterpret_cast<unsigned long long int*>(buf);
    unsigned long long int unsigned_value = static_cast<unsigned long long int>(value);
    unsigned long long int result = atomicAdd(buf_as_ull, unsigned_value);
    return static_cast<int64>(result);
#endif
}

template <> inline CUDA_CALLABLE float16 atomic_add(float16* buf, float16 value)
{
#if !defined(__CUDA_ARCH__)
    float16 old = buf[0];
    buf[0] += value;
    return old;
#else  // CUDA compiled by NVRTC
#if __CUDA_ARCH__ >= 700
#if defined(__clang__)  // CUDA compiled by Clang
    __half r = atomicAdd(reinterpret_cast<__half*>(buf), *reinterpret_cast<__half*>(&value));
    return *reinterpret_cast<float16*>(&r);
#else  // CUDA compiled by NVRTC
/* Define __PTR for atomicAdd prototypes below, undef after done */
#if (defined(_MSC_VER) && defined(_WIN64)) || defined(__LP64__) || defined(__CUDACC_RTC__)
#define __PTR   "l"
#else
#define __PTR   "r"
#endif /*(defined(_MSC_VER) && defined(_WIN64)) || defined(__LP64__) || defined(__CUDACC_RTC__)*/

    half r = 0.0;

    asm volatile("{ atom.add.noftz.f16 %0,[%1],%2; }\n" : "=h"(r.u) : __PTR(buf), "h"(value.u) : "memory");

    return r;

#undef __PTR
#endif
#else
    // No native __half atomic support on compute capability < 7.0
    return float16(0.0f);
#endif
#endif
}

#ifndef WP_NO_BFLOAT16
template <> inline CUDA_CALLABLE bfloat16 atomic_add(bfloat16* buf, bfloat16 value)
{
#if !defined(__CUDA_ARCH__)
    bfloat16 old = buf[0];
    buf[0] += value;
    return old;
#elif __CUDA_ARCH__ >= 900
    bfloat16 old;
    asm volatile("atom.add.noftz.bf16 %0, [%1], %2;" : "=h"(old.u) : "l"(buf), "h"(value.u) : "memory");
    return old;
#elif __CUDA_ARCH__ >= 700
    // Fall back to CAS loop using 16-bit atomicCAS (available on compute capability >= 7.0)
    unsigned short int* address_as_ushort = reinterpret_cast<unsigned short int*>(buf);
    unsigned short int old_val = *address_as_ushort;
    unsigned short int assumed;
    do {
        assumed = old_val;
        bfloat16 old_bf16;
        old_bf16.u = assumed;
        bfloat16 new_bf16 = float_to_bfloat16(bfloat16_to_float(old_bf16) + bfloat16_to_float(value));
        old_val = atomicCAS(address_as_ushort, assumed, new_bf16.u);
    } while (assumed != old_val);
    bfloat16 result;
    result.u = old_val;
    return result;
#else
    // No bfloat16 atomic support on compute capability < 7.0
    return bfloat16(0);
#endif
}
#endif  // WP_NO_BFLOAT16

template <> inline CUDA_CALLABLE float64 atomic_add(float64* buf, float64 value)
{
#if !defined(__CUDA_ARCH__)
    float64 old = buf[0];
    buf[0] += value;
    return old;
#elif defined(__clang__)  // CUDA compiled by Clang
    return atomicAdd(buf, value);
#else  // CUDA compiled by NVRTC

/* Define __PTR for atomicAdd prototypes below, undef after done */
#if (defined(_MSC_VER) && defined(_WIN64)) || defined(__LP64__) || defined(__CUDACC_RTC__)
#define __PTR   "l"
#else
#define __PTR   "r"
#endif /*(defined(_MSC_VER) && defined(_WIN64)) || defined(__LP64__) || defined(__CUDACC_RTC__)*/

    double r = 0.0;

#if __CUDA_ARCH__ >= 600

    asm volatile("{ atom.add.f64 %0,[%1],%2; }\n" : "=d"(r) : __PTR(buf), "d"(value) : "memory");
#endif

    return r;

#undef __PTR

#endif  // CUDA compiled by NVRTC
}

template <typename T> inline CUDA_CALLABLE T atomic_min(T* address, T val)
{
#if defined(__CUDA_ARCH__)
    return atomicMin(address, val);
#else
    T old = *address;
    *address = min(old, val);
    return old;
#endif
}

// emulate atomic float min with atomicCAS()
//
// The in-loop `if (min_as_i == assumed)` short-circuit is the only early-out:
// it skips the CAS when `min(assumed, val)` would not change the stored bits.
// This is a perf-only optimization; correctness comes from the CAS loop
// itself. Note this is bit-equal, not semantic: when both `assumed` and
// `val` are NaN with different payloads, fmin returns one of them and the
// CAS proceeds -- the stored payload changes, but the value stays NaN.
// Loop termination is unaffected because the next iteration's `assumed`
// matches the just-written bits.
template <> inline CUDA_CALLABLE float atomic_min(float* address, float val)
{
#if defined(__CUDA_ARCH__)

    int* address_as_i = reinterpret_cast<int*>(address);
    int old = *address_as_i;
    int assumed;

    do {
        assumed = old;
        int min_as_i = __float_as_int(min(__int_as_float(assumed), val));
        if (min_as_i == assumed)
            return __int_as_float(old);
        old = atomicCAS(address_as_i, assumed, min_as_i);
    } while (assumed != old);

    return __int_as_float(old);

#else
    float old = *address;
    *address = min(old, val);
    return old;
#endif
}

// emulate atomic double min with atomicCAS()
template <> inline CUDA_CALLABLE double atomic_min(double* address, double val)
{
#if defined(__CUDA_ARCH__)

    unsigned long long* address_as_ull = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *address_as_ull;
    unsigned long long assumed;

    do {
        assumed = old;
        unsigned long long min_as_ull = __double_as_longlong(min(__longlong_as_double(assumed), val));
        if (min_as_ull == assumed)
            return __longlong_as_double(old);
        old = atomicCAS(address_as_ull, assumed, min_as_ull);
    } while (assumed != old);

    return __longlong_as_double(old);

#else
    double old = *address;
    *address = min(old, val);
    return old;
#endif
}

#ifndef WP_NO_BFLOAT16
// emulate atomic bfloat16 min with atomicCAS()
template <> inline CUDA_CALLABLE bfloat16 atomic_min(bfloat16* buf, bfloat16 val)
{
#if !defined(__CUDA_ARCH__)
    bfloat16 old = buf[0];
    buf[0] = min(old, val);
    return old;
#elif __CUDA_ARCH__ >= 700
    // 16-bit atomicCAS is available on compute capability >= 7.0
    unsigned short int* address_as_ushort = reinterpret_cast<unsigned short int*>(buf);
    unsigned short int old_val = *address_as_ushort;
    unsigned short int assumed;

    float val_f = bfloat16_to_float(val);
    bfloat16 old_bf16;
    do {
        assumed = old_val;
        old_bf16.u = assumed;
        bfloat16 new_bf16 = float_to_bfloat16(min(bfloat16_to_float(old_bf16), val_f));
        if (new_bf16.u == assumed) {
            bfloat16 result;
            result.u = old_val;
            return result;
        }
        old_val = atomicCAS(address_as_ushort, assumed, new_bf16.u);
    } while (assumed != old_val);
    bfloat16 result;
    result.u = old_val;
    return result;
#else
    // No bfloat16 atomic support on compute capability < 7.0
    return bfloat16(0);
#endif
}
#endif  // WP_NO_BFLOAT16

template <typename T> inline CUDA_CALLABLE T atomic_max(T* address, T val)
{
#if defined(__CUDA_ARCH__)
    return atomicMax(address, val);
#else
    T old = *address;
    *address = max(old, val);
    return old;
#endif
}

// emulate atomic float max with atomicCAS()
template <> inline CUDA_CALLABLE float atomic_max(float* address, float val)
{
#if defined(__CUDA_ARCH__)

    int* address_as_i = reinterpret_cast<int*>(address);
    int old = *address_as_i;
    int assumed;

    do {
        assumed = old;
        int max_as_i = __float_as_int(max(__int_as_float(assumed), val));
        if (max_as_i == assumed)
            return __int_as_float(old);
        old = atomicCAS(address_as_i, assumed, max_as_i);
    } while (assumed != old);

    return __int_as_float(old);

#else
    float old = *address;
    *address = max(old, val);
    return old;
#endif
}

// emulate atomic double max with atomicCAS()
template <> inline CUDA_CALLABLE double atomic_max(double* address, double val)
{
#if defined(__CUDA_ARCH__)

    unsigned long long* address_as_ull = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *address_as_ull;
    unsigned long long assumed;

    do {
        assumed = old;
        unsigned long long max_as_ull = __double_as_longlong(max(__longlong_as_double(assumed), val));
        if (max_as_ull == assumed)
            return __longlong_as_double(old);
        old = atomicCAS(address_as_ull, assumed, max_as_ull);
    } while (assumed != old);

    return __longlong_as_double(old);

#else
    double old = *address;
    *address = max(old, val);
    return old;
#endif
}

#ifndef WP_NO_BFLOAT16
// emulate atomic bfloat16 max with atomicCAS()
template <> inline CUDA_CALLABLE bfloat16 atomic_max(bfloat16* buf, bfloat16 val)
{
#if !defined(__CUDA_ARCH__)
    bfloat16 old = buf[0];
    buf[0] = max(old, val);
    return old;
#elif __CUDA_ARCH__ >= 700
    // 16-bit atomicCAS is available on compute capability >= 7.0
    unsigned short int* address_as_ushort = reinterpret_cast<unsigned short int*>(buf);
    unsigned short int old_val = *address_as_ushort;
    unsigned short int assumed;

    float val_f = bfloat16_to_float(val);
    bfloat16 old_bf16;
    do {
        assumed = old_val;
        old_bf16.u = assumed;
        bfloat16 new_bf16 = float_to_bfloat16(max(bfloat16_to_float(old_bf16), val_f));
        if (new_bf16.u == assumed) {
            bfloat16 result;
            result.u = old_val;
            return result;
        }
        old_val = atomicCAS(address_as_ushort, assumed, new_bf16.u);
    } while (assumed != old_val);
    bfloat16 result;
    result.u = old_val;
    return result;
#else
    // No bfloat16 atomic support on compute capability < 7.0
    return bfloat16(0);
#endif
}
#endif  // WP_NO_BFLOAT16

// Adjoint of atomic min/max: accumulate gradient for each thread whose `value`
// matched the slot the forward operator wrote. The standard equality test
// catches the finite cases; the explicit both-NaN branch covers the case
// where the forward CAS replaced an old NaN with `value`'s NaN payload,
// which `value == *addr` cannot detect (NaN != NaN).
//
// Integer overloads are no-ops, generated by DECLARE_INT_OPS. The bool
// overload is also a no-op.
template <typename T> CUDA_CALLABLE inline void adj_atomic_minmax(T* addr, T* adj_addr, const T& value, T& adj_value)
{
    if (value == *addr || (::isnan(float(value)) && ::isnan(float(*addr))))
        adj_value += *adj_addr;
}

CUDA_CALLABLE inline void adj_atomic_minmax(bool* buf, bool* adj_buf, const bool& value, bool& adj_value) { }


template <typename T> inline CUDA_CALLABLE T atomic_cas(T* address, T compare, T val)
{
#if defined(__CUDA_ARCH__)
    return atomicCAS(address, compare, val);
#else
    T old = *address;
    if (old == compare) {
        *address = val;
    }
    return old;
#endif
}

template <> inline CUDA_CALLABLE float atomic_cas(float* address, float compare, float val)
{
#if defined(__CUDA_ARCH__)
    unsigned int compare_bits = __float_as_uint(compare);
    unsigned int val_bits = __float_as_uint(val);
    auto result = atomicCAS(reinterpret_cast<unsigned int*>(address), compare_bits, val_bits);
    return __uint_as_float(result);
#else
    // Compare bit patterns like CUDA does, so that -0.0 doesn't match 0.0
    // and a NaN matches a NaN with the same bits.
    float old = *address;
    unsigned int old_bits;
    unsigned int compare_bits;
    memcpy(&old_bits, &old, sizeof(old_bits));
    memcpy(&compare_bits, &compare, sizeof(compare_bits));
    if (old_bits == compare_bits) {
        *address = val;
    }
    return old;
#endif
}

template <> inline CUDA_CALLABLE double atomic_cas(double* address, double compare, double val)
{
#if defined(__CUDA_ARCH__)
    unsigned long long int compare_bits = static_cast<unsigned long long int>(__double_as_longlong(compare));
    unsigned long long int val_bits = static_cast<unsigned long long int>(__double_as_longlong(val));
    auto result = atomicCAS(reinterpret_cast<unsigned long long int*>(address), compare_bits, val_bits);
    return __longlong_as_double(static_cast<long long int>(result));
#else
    // Compare bit patterns like CUDA does, so that -0.0 doesn't match 0.0
    // and a NaN matches a NaN with the same bits.
    double old = *address;
    unsigned long long int old_bits;
    unsigned long long int compare_bits;
    memcpy(&old_bits, &old, sizeof(old_bits));
    memcpy(&compare_bits, &compare, sizeof(compare_bits));
    if (old_bits == compare_bits) {
        *address = val;
    }
    return old;
#endif
}

template <> inline CUDA_CALLABLE int64 atomic_cas(int64* address, int64 compare, int64 val)
{
#if defined(__CUDA_ARCH__)
    auto result = atomicCAS(
        reinterpret_cast<unsigned long long int*>(address), static_cast<unsigned long long int>(compare),
        static_cast<unsigned long long int>(val)
    );
    return static_cast<int64>(result);
#else
    int64 old = *address;
    if (old == compare) {
        *address = val;
    }
    return old;
#endif
}

template <typename T> inline CUDA_CALLABLE T atomic_exch(T* address, T val)
{
#if defined(__CUDA_ARCH__)
    return atomicExch(address, val);
#else
    T old = *address;
    *address = val;
    return old;
#endif
}

template <> inline CUDA_CALLABLE double atomic_exch(double* address, double val)
{
#if defined(__CUDA_ARCH__)
    unsigned long long int val_bits = static_cast<unsigned long long int>(__double_as_longlong(val));
    auto result = atomicExch(reinterpret_cast<unsigned long long int*>(address), val_bits);
    return __longlong_as_double(static_cast<long long int>(result));
#else
    double old = *address;
    *address = val;
    return old;
#endif
}

template <> inline CUDA_CALLABLE int64 atomic_exch(int64* address, int64 val)
{
#if defined(__CUDA_ARCH__)
    auto result
        = atomicExch(reinterpret_cast<unsigned long long int*>(address), static_cast<unsigned long long int>(val));
    return static_cast<int64>(result);
#else
    int64 old = *address;
    *address = val;
    return old;
#endif
}


template <typename T>
CUDA_CALLABLE inline void
adj_atomic_cas(T* address, T compare, T val, T* adj_address, T& adj_compare, T& adj_val, T adj_ret)
{
    // Not implemented
}

template <typename T>
CUDA_CALLABLE inline void adj_atomic_exch(T* address, T val, T* adj_address, T& adj_val, T adj_ret)
{
    // Not implemented
}


template <typename T> inline CUDA_CALLABLE T atomic_and(T* buf, T value)
{
#if defined(__CUDA_ARCH__)
    return atomicAnd(buf, value);
#else
    T old = buf[0];
    buf[0] &= value;
    return old;
#endif
}

template <typename T> inline CUDA_CALLABLE T atomic_or(T* buf, T value)
{
#if defined(__CUDA_ARCH__)
    return atomicOr(buf, value);
#else
    T old = buf[0];
    buf[0] |= value;
    return old;
#endif
}

template <typename T> inline CUDA_CALLABLE T atomic_xor(T* buf, T value)
{
#if defined(__CUDA_ARCH__)
    return atomicXor(buf, value);
#else
    T old = buf[0];
    buf[0] ^= value;
    return old;
#endif
}


}  // namespace wp


// clang-format off
// These includes must remain in this order due to dependencies
#include "vec.h"
#include "mat.h"
#include "quat.h"
#include "spatial.h"
#include "intersect.h"
// clang-format on

//--------------
namespace wp {


// dot for scalar types just to make some templates compile for scalar/vector
inline CUDA_CALLABLE float dot(float a, float b) { return mul(a, b); }
inline CUDA_CALLABLE void adj_dot(float a, float b, float& adj_a, float& adj_b, float adj_ret)
{
    adj_mul(a, b, adj_a, adj_b, adj_ret);
}
inline CUDA_CALLABLE float tensordot(float a, float b) { return mul(a, b); }
template <typename T> inline CUDA_CALLABLE T tensordot(T a, T b) { return mul(a, b); }


#define DECLARE_INTERP_FUNCS(T) \
CUDA_CALLABLE inline T smoothstep(T edge0, T edge1, T x)\
{\
    x = clamp((x - edge0) / (edge1 - edge0), T(0), T(1));\
    return x * x * (T(3) - T(2) * x);\
}\
CUDA_CALLABLE inline void adj_smoothstep(T edge0, T edge1, T x, T& adj_edge0, T& adj_edge1, T& adj_x, T adj_ret)\
{\
    T ab = edge0 - edge1;\
    T ax = edge0 - x;\
    T bx = edge1 - x;\
    T xb = x - edge1;\
\
    if (bx / ab >= T(0) || ax / ab <= T(0))\
    {\
        return;\
    }\
\
    T ab3 = ab * ab * ab;\
    T ab4 = ab3 * ab;\
    adj_edge0 += adj_ret * ((T(6) * ax * bx * bx) / ab4);\
    adj_edge1 += adj_ret * ((T(6) * ax * ax * xb) / ab4);\
    adj_x     += adj_ret * ((T(6) * ax * bx     ) / ab3);\
}\
CUDA_CALLABLE inline T lerp(const T& a, const T& b, T t)\
{\
    return a*(T(1)-t) + b*t;\
}\
CUDA_CALLABLE inline void adj_lerp(const T& a, const T& b, T t, T& adj_a, T& adj_b, T& adj_t, const T& adj_ret)\
{\
    adj_a += adj_ret*(T(1)-t);\
    adj_b += adj_ret*t;\
    adj_t += b*adj_ret - a*adj_ret;\
}

DECLARE_INTERP_FUNCS(float16)
#ifndef WP_NO_BFLOAT16
DECLARE_INTERP_FUNCS(bfloat16)
#endif
DECLARE_INTERP_FUNCS(float32)
DECLARE_INTERP_FUNCS(float64)

inline CUDA_CALLABLE void print(const str s) { printf("%s\n", s); }

inline CUDA_CALLABLE void print(signed char i) { printf("%d\n", i); }

inline CUDA_CALLABLE void print(short i) { printf("%d\n", i); }

inline CUDA_CALLABLE void print(int i) { printf("%d\n", i); }

inline CUDA_CALLABLE void print(long i) { printf("%ld\n", i); }

inline CUDA_CALLABLE void print(long long i) { printf("%lld\n", i); }

inline CUDA_CALLABLE void print(unsigned char i) { printf("%u\n", i); }

inline CUDA_CALLABLE void print(unsigned short i) { printf("%u\n", i); }

inline CUDA_CALLABLE void print(unsigned int i) { printf("%u\n", i); }

inline CUDA_CALLABLE void print(unsigned long i) { printf("%lu\n", i); }

inline CUDA_CALLABLE void print(unsigned long long i) { printf("%llu\n", i); }

inline CUDA_CALLABLE void print(bool b) { printf(b ? "True\n" : "False\n"); }

template <unsigned Length, typename Type> inline CUDA_CALLABLE void print(vec_t<Length, Type> v)
{
    for (unsigned i = 0; i < Length; ++i) {
        printf("%g ", float(v[i]));
    }
    printf("\n");
}

template <typename Type> inline CUDA_CALLABLE void print(quat_t<Type> i)
{
    printf("%g %g %g %g\n", float(i.x), float(i.y), float(i.z), float(i.w));
}

template <unsigned Rows, unsigned Cols, typename Type> inline CUDA_CALLABLE void print(const mat_t<Rows, Cols, Type>& m)
{
    for (unsigned i = 0; i < Rows; ++i) {
        for (unsigned j = 0; j < Cols; ++j) {
            printf("%g ", float(m.data[i][j]));
        }
        printf("\n");
    }
}

template <typename Type> inline CUDA_CALLABLE void print(transform_t<Type> t)
{
    printf(
        "(%g %g %g) (%g %g %g %g)\n", float(t.p[0]), float(t.p[1]), float(t.p[2]), float(t.q.x), float(t.q.y),
        float(t.q.z), float(t.q.w)
    );
}

template <typename T> inline CUDA_CALLABLE void adj_print(const T& x, const T& adj_x)
{
    printf("adj: <type without print implementation>\n");
}

// note: adj_print() only prints the adjoint value, since the value itself gets printed in replay print()
inline CUDA_CALLABLE void adj_print(half x, half adj_x) { printf("adj: %g\n", half_to_float(adj_x)); }
#ifndef WP_NO_BFLOAT16
inline CUDA_CALLABLE void adj_print(bfloat16 x, bfloat16 adj_x) { printf("adj: %g\n", bfloat16_to_float(adj_x)); }
#endif
inline CUDA_CALLABLE void adj_print(float x, float adj_x) { printf("adj: %g\n", adj_x); }
inline CUDA_CALLABLE void adj_print(double x, double adj_x) { printf("adj: %g\n", adj_x); }

inline CUDA_CALLABLE void adj_print(signed char x, signed char adj_x) { printf("adj: %d\n", adj_x); }
inline CUDA_CALLABLE void adj_print(short x, short adj_x) { printf("adj: %d\n", adj_x); }
inline CUDA_CALLABLE void adj_print(int x, int adj_x) { printf("adj: %d\n", adj_x); }
inline CUDA_CALLABLE void adj_print(long x, long adj_x) { printf("adj: %ld\n", adj_x); }
inline CUDA_CALLABLE void adj_print(long long x, long long adj_x) { printf("adj: %lld\n", adj_x); }

inline CUDA_CALLABLE void adj_print(unsigned char x, unsigned char adj_x) { printf("adj: %u\n", adj_x); }
inline CUDA_CALLABLE void adj_print(unsigned short x, unsigned short adj_x) { printf("adj: %u\n", adj_x); }
inline CUDA_CALLABLE void adj_print(unsigned x, unsigned adj_x) { printf("adj: %u\n", adj_x); }
inline CUDA_CALLABLE void adj_print(unsigned long x, unsigned long adj_x) { printf("adj: %lu\n", adj_x); }
inline CUDA_CALLABLE void adj_print(unsigned long long x, unsigned long long adj_x) { printf("adj: %llu\n", adj_x); }

inline CUDA_CALLABLE void adj_print(bool x, bool adj_x) { printf("adj: %s\n", (adj_x ? "True" : "False")); }

template <unsigned Length, typename Type>
inline CUDA_CALLABLE void adj_print(const vec_t<Length, Type>& v, const vec_t<Length, Type>& adj_v)
{
    printf("adj:");
    for (unsigned i = 0; i < Length; i++)
        printf(" %g", float(adj_v[i]));
    printf("\n");
}

template <unsigned Rows, unsigned Cols, typename Type>
inline CUDA_CALLABLE void adj_print(const mat_t<Rows, Cols, Type>& m, const mat_t<Rows, Cols, Type>& adj_m)
{
    for (unsigned i = 0; i < Rows; i++) {
        if (i == 0)
            printf("adj:");
        else
            printf("    ");
        for (unsigned j = 0; j < Cols; j++)
            printf(" %g", float(adj_m.data[i][j]));
        printf("\n");
    }
}

template <typename Type> inline CUDA_CALLABLE void adj_print(const quat_t<Type>& q, const quat_t<Type>& adj_q)
{
    printf("adj: %g %g %g %g\n", float(adj_q.x), float(adj_q.y), float(adj_q.z), float(adj_q.w));
}

template <typename Type> inline CUDA_CALLABLE void adj_print(const transform_t<Type>& t, const transform_t<Type>& adj_t)
{
    printf(
        "adj: (%g %g %g) (%g %g %g %g)\n", float(adj_t.p[0]), float(adj_t.p[1]), float(adj_t.p[2]), float(adj_t.q.x),
        float(adj_t.q.y), float(adj_t.q.z), float(adj_t.q.w)
    );
}

inline CUDA_CALLABLE void adj_print(str t, str& adj_t) { printf("adj: %s\n", t); }

template <typename T> inline CUDA_CALLABLE void expect_eq(const T& actual, const T& expected)
{
    if (!(actual == expected)) {
        printf("Error, expect_eq() failed:\n");
        printf("\t Expected: ");
        print(expected);
        printf("\t Actual: ");
        print(actual);
    }
}

template <typename T> inline CUDA_CALLABLE void expect_neq(const T& actual, const T& expected)
{
    if (actual == expected) {
        printf("Error, expect_neq() failed:\n");
        printf("\t Expected: ");
        print(expected);
        printf("\t Actual: ");
        print(actual);
    }
}

template <typename T> inline CUDA_CALLABLE void expect_near(const T& actual, const T& expected, const T& tolerance)
{
    if (abs(actual - expected) > tolerance) {
        printf("Error, expect_near() failed with tolerance ");
        print(tolerance);
        printf("    Expected: ");
        print(expected);
        printf("    Actual: ");
        print(actual);
        printf("    Absolute difference: ");
        print(abs(actual - expected));
    }
}

inline CUDA_CALLABLE void expect_near(const vec3& actual, const vec3& expected, const float& tolerance)
{
    const float diff
        = max(max(abs(actual[0] - expected[0]), abs(actual[1] - expected[1])), abs(actual[2] - expected[2]));
    if (diff > tolerance) {
        printf("Error, expect_near() failed with tolerance ");
        print(tolerance);
        printf("    Expected: ");
        print(expected);
        printf("    Actual: ");
        print(actual);
        printf("    Max absolute difference: ");
        print(diff);
    }
}

}  // namespace wp

// clang-format off
// include array.h so we have the print, isfinite functions for the inner array types defined
#include "array.h"
#include "tuple.h"
#include "mesh.h"
#include "bvh.h" 
#include "svd.h"
#include "hashgrid.h"
#include "volume.h"
#include "texture.h"
#include "range.h"
#include "rand.h"
#include "noise.h"
#include "matnn.h"
#include "tile.h"
#include "tile_matmul.h"
#include "tile_solve.h"
#include "tile_cholesky.h"
#include "tile_lu.h"
#include "tile_ldlt.h"
#include "tile_reduce.h"
#include "tile_scan.h"
#include "tile_radix_sort.h"
// clang-format on
