// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "apic.h"
#include "apic_internal.h"
#include "cuda_util.h"

#define THRUST_IGNORE_CUB_VERSION_CHECK
#include <cub/device/device_reduce.cuh>
#include <cuda/std/functional>

namespace {

template <typename T>
__global__ void cwise_mult_kernel(int len, int stride_a, int stride_b, const T* a, const T* b, T* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len)
        return;
    out[i] = a[i * stride_a] * b[i * stride_b];
}

/// Custom iterator for allowing strided access with CUB
template <typename T> struct cub_strided_iterator {
    typedef cub_strided_iterator<T> self_type;
    typedef std::ptrdiff_t difference_type;
    typedef T value_type;
    typedef T* pointer;
    typedef T& reference;

    typedef std::random_access_iterator_tag iterator_category;  ///< The iterator category

    T* ptr = nullptr;
    int stride = 1;

    CUDA_CALLABLE self_type operator++(int)
    {
        self_type old(*this);
        ++(*this);
        return old;
    }

    CUDA_CALLABLE self_type& operator++()
    {
        ptr += stride;
        return *this;
    }

    __host__ __device__ __forceinline__ reference operator*() const { return *ptr; }

    CUDA_CALLABLE self_type operator+(difference_type n) const { return self_type(*this) += n; }

    CUDA_CALLABLE self_type& operator+=(difference_type n)
    {
        ptr += n * stride;
        return *this;
    }

    CUDA_CALLABLE self_type operator-(difference_type n) const { return self_type(*this) -= n; }

    CUDA_CALLABLE self_type& operator-=(difference_type n)
    {
        ptr -= n * stride;
        return *this;
    }

    CUDA_CALLABLE difference_type operator-(const self_type& other) const { return (ptr - other.ptr) / stride; }

    CUDA_CALLABLE reference operator[](difference_type n) const { return *(ptr + n * stride); }

    CUDA_CALLABLE pointer operator->() const { return ptr; }

    CUDA_CALLABLE bool operator==(const self_type& rhs) const { return (ptr == rhs.ptr); }

    CUDA_CALLABLE bool operator!=(const self_type& rhs) const { return (ptr != rhs.ptr); }
};

template <typename T> bool array_sum_device(const T* ptr_a, T* ptr_out, int count, int byte_stride, int type_length)
{
    assert((byte_stride % sizeof(T)) == 0);
    const int stride = byte_stride / sizeof(T);

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    cub_strided_iterator<const T> ptr_strided { ptr_a, stride };

    size_t buff_size = 0;
    if (!check_cuda(cub::DeviceReduce::Sum(nullptr, buff_size, ptr_strided, ptr_out, count, stream)))
        return false;

    void* temp_buffer = wp_alloc_device(WP_CURRENT_CONTEXT, buff_size, "(native:reduce)");
    if (buff_size > 0 && !temp_buffer)
        return false;

    bool success = true;
    for (int k = 0; k < type_length && success; ++k) {
        cub_strided_iterator<const T> ptr_strided { ptr_a + k, stride };
        success = check_cuda(cub::DeviceReduce::Sum(temp_buffer, buff_size, ptr_strided, ptr_out + k, count, stream));
    }

    free_device_on_stream(WP_CURRENT_CONTEXT, temp_buffer, stream);
    return success;
}

template <typename T>
bool array_sum_device_dispatch(const T* ptr_a, T* ptr_out, int count, int byte_stride, int type_length)
{
    using vec2 = wp::vec_t<2, T>;
    using vec3 = wp::vec_t<3, T>;
    using vec4 = wp::vec_t<4, T>;

    // specialized calls for common vector types

    if ((type_length % 4) == 0 && (byte_stride % sizeof(vec4)) == 0) {
        return array_sum_device(
            reinterpret_cast<const vec4*>(ptr_a), reinterpret_cast<vec4*>(ptr_out), count, byte_stride, type_length / 4
        );
    }

    if ((type_length % 3) == 0 && (byte_stride % sizeof(vec3)) == 0) {
        return array_sum_device(
            reinterpret_cast<const vec3*>(ptr_a), reinterpret_cast<vec3*>(ptr_out), count, byte_stride, type_length / 3
        );
    }

    if ((type_length % 2) == 0 && (byte_stride % sizeof(vec2)) == 0) {
        return array_sum_device(
            reinterpret_cast<const vec2*>(ptr_a), reinterpret_cast<vec2*>(ptr_out), count, byte_stride, type_length / 2
        );
    }

    return array_sum_device(ptr_a, ptr_out, count, byte_stride, type_length);
}

template <typename AccT, typename T> CUDA_CALLABLE AccT element_inner_product(const T& a, const T& b)
{
    return static_cast<AccT>(a) * static_cast<AccT>(b);
}

template <typename AccT, unsigned Length, typename T>
CUDA_CALLABLE AccT element_inner_product(const wp::vec_t<Length, T>& a, const wp::vec_t<Length, T>& b)
{
    using Vec = wp::vec_t<Length, AccT>;
    return wp::dot(Vec(a), Vec(b));
}

/// Custom iterator for allowing strided access with CUB
template <typename ElemT, typename ScalarT> struct cub_inner_product_iterator {
    typedef cub_inner_product_iterator<ElemT, ScalarT> self_type;
    typedef std::ptrdiff_t difference_type;
    typedef ScalarT value_type;
    typedef ScalarT* pointer;
    typedef ScalarT reference;

    typedef std::random_access_iterator_tag iterator_category;  ///< The iterator category

    const ElemT* ptr_a = nullptr;
    const ElemT* ptr_b = nullptr;

    int stride_a = 1;
    int stride_b = 1;
    int type_length = 1;

    CUDA_CALLABLE self_type operator++(int)
    {
        self_type old(*this);
        ++(*this);
        return old;
    }

    CUDA_CALLABLE self_type& operator++()
    {
        ptr_a += stride_a;
        ptr_b += stride_b;
        return *this;
    }

    __host__ __device__ __forceinline__ reference operator*() const { return compute_value(0); }

    CUDA_CALLABLE self_type operator+(difference_type n) const { return self_type(*this) += n; }

    CUDA_CALLABLE self_type& operator+=(difference_type n)
    {
        ptr_a += n * stride_a;
        ptr_b += n * stride_b;
        return *this;
    }

    CUDA_CALLABLE self_type operator-(difference_type n) const { return self_type(*this) -= n; }

    CUDA_CALLABLE self_type& operator-=(difference_type n)
    {
        ptr_a -= n * stride_a;
        ptr_b -= n * stride_b;
        return *this;
    }

    CUDA_CALLABLE difference_type operator-(const self_type& other) const { return (ptr_a - other.ptr_a) / stride_a; }

    CUDA_CALLABLE reference operator[](difference_type n) const { return compute_value(n); }

    CUDA_CALLABLE bool operator==(const self_type& rhs) const { return (ptr_a == rhs.ptr_a); }

    CUDA_CALLABLE bool operator!=(const self_type& rhs) const { return (ptr_a != rhs.ptr_a); }

private:
    CUDA_CALLABLE ScalarT compute_value(difference_type n) const
    {
        ScalarT val(0);
        const ElemT* a = ptr_a + n * stride_a;
        const ElemT* b = ptr_b + n * stride_b;
        for (int k = 0; k < type_length; ++k) {
            val += element_inner_product<ScalarT>(a[k], b[k]);
        }
        return val;
    }
};

template <typename AccT, typename ElemT, typename ScalarT>
bool array_inner_device(
    const ElemT* ptr_a,
    const ElemT* ptr_b,
    ScalarT* ptr_out,
    int count,
    int byte_stride_a,
    int byte_stride_b,
    int type_length
)
{
    assert((byte_stride_a % sizeof(ElemT)) == 0);
    assert((byte_stride_b % sizeof(ElemT)) == 0);
    const int stride_a = byte_stride_a / sizeof(ElemT);
    const int stride_b = byte_stride_b / sizeof(ElemT);

    ContextGuard guard(wp_cuda_context_get_current());
    cudaStream_t stream = static_cast<cudaStream_t>(wp_cuda_stream_get_current());

    cub_inner_product_iterator<ElemT, AccT> inner_iterator { ptr_a, ptr_b, stride_a, stride_b, type_length };

    // Use an explicit initial value so the reduction accumulates in AccT even with a narrower output.
    size_t buff_size = 0;
    if (!check_cuda(
            cub::DeviceReduce::Reduce(
                nullptr, buff_size, inner_iterator, ptr_out, count, cuda::std::plus<> {}, AccT {}, stream
            )
        ))
        return false;

    void* temp_buffer = wp_alloc_device(WP_CURRENT_CONTEXT, buff_size, "(native:reduce)");
    if (buff_size > 0 && !temp_buffer)
        return false;

    bool success = check_cuda(
        cub::DeviceReduce::Reduce(
            temp_buffer, buff_size, inner_iterator, ptr_out, count, cuda::std::plus<> {}, AccT {}, stream
        )
    );
    free_device_on_stream(WP_CURRENT_CONTEXT, temp_buffer, stream);
    return success;
}

template <typename T, typename AccT = T>
bool array_inner_device_dispatch(
    const T* ptr_a, const T* ptr_b, T* ptr_out, int count, int byte_stride_a, int byte_stride_b, int type_length
)
{
    using vec2 = wp::vec_t<2, T>;
    using vec3 = wp::vec_t<3, T>;
    using vec4 = wp::vec_t<4, T>;

    // specialized calls for common vector types

    if ((type_length % 4) == 0 && (byte_stride_a % sizeof(vec4)) == 0 && (byte_stride_b % sizeof(vec4)) == 0) {
        return array_inner_device<AccT>(
            reinterpret_cast<const vec4*>(ptr_a), reinterpret_cast<const vec4*>(ptr_b), ptr_out, count, byte_stride_a,
            byte_stride_b, type_length / 4
        );
    }

    if ((type_length % 3) == 0 && (byte_stride_a % sizeof(vec3)) == 0 && (byte_stride_b % sizeof(vec3)) == 0) {
        return array_inner_device<AccT>(
            reinterpret_cast<const vec3*>(ptr_a), reinterpret_cast<const vec3*>(ptr_b), ptr_out, count, byte_stride_a,
            byte_stride_b, type_length / 3
        );
    }

    if ((type_length % 2) == 0 && (byte_stride_a % sizeof(vec2)) == 0 && (byte_stride_b % sizeof(vec2)) == 0) {
        return array_inner_device<AccT>(
            reinterpret_cast<const vec2*>(ptr_a), reinterpret_cast<const vec2*>(ptr_b), ptr_out, count, byte_stride_a,
            byte_stride_b, type_length / 2
        );
    }

    return array_inner_device<AccT>(ptr_a, ptr_b, ptr_out, count, byte_stride_a, byte_stride_b, type_length);
}

}  // anonymous namespace

// Record metadata, then continue through CUB so its CUDA operations become
// native graph nodes. Stream capture defers device execution until graph launch.
static void apic_capture_reduction_device(
    uint64_t input_a,
    uint64_t input_b,
    uint64_t output,
    int count,
    int input_a_stride,
    int input_b_stride,
    int type_len,
    uint8_t kind,
    uint8_t dtype
)
{
    APICState* state = wp_apic_get_cuda_recording_state(WP_CURRENT_STREAM);
    if (!state)
        return;

    if (!apic_reduction_metadata_valid(
            input_a, input_b, output, count, input_a_stride, input_b_stride, type_len, kind, dtype
        )) {
        // Keep the native CUDA capture path running, but poison the APIC byte
        // stream so malformed metadata cannot produce a loadable graph.
        apic_record_reduction(
            state, -1, 0, -1, 0, -1, 0, static_cast<uint32_t>(count), input_a_stride, input_b_stride, type_len, kind,
            dtype
        );
        return;
    }

    bool is_inner = apic_is_inner_reduction(kind, dtype);
    size_t scalar_size = apic_type_size(dtype);
    size_t input_a_bytes = apic_reduction_input_bytes(count, input_a_stride, type_len, scalar_size);
    size_t input_b_bytes = is_inner ? apic_reduction_input_bytes(count, input_b_stride, type_len, scalar_size) : 0;
    size_t output_bytes = kind == APIC_REDUCTION_SUM ? static_cast<size_t>(type_len) * scalar_size : scalar_size;
    if (input_a_bytes == 0 || output_bytes == 0 || (is_inner && input_b_bytes == 0)) {
        apic_record_reduction(
            state, -1, 0, -1, 0, -1, 0, static_cast<uint32_t>(count), input_a_stride, input_b_stride, type_len, kind,
            dtype
        );
        return;
    }

    APICAddress input_a_addr = apic_resolve_live_ptr(state, input_a, input_a_bytes);
    APICAddress input_b_addr = is_inner ? apic_resolve_live_ptr(state, input_b, input_b_bytes) : APICAddress { -1, 0 };
    APICAddress output_addr = apic_resolve_live_ptr(state, output, output_bytes);
    apic_record_reduction(
        state, input_a_addr.region_id, input_a_addr.offset, input_b_addr.region_id, input_b_addr.offset,
        output_addr.region_id, output_addr.offset, static_cast<uint32_t>(count), input_a_stride, input_b_stride,
        type_len, kind, dtype
    );
}

bool wp_array_inner_float_device(
    uint64_t a, uint64_t b, uint64_t out, int count, int byte_stride_a, int byte_stride_b, int type_len
)
{
    apic_capture_reduction_device(
        a, b, out, count, byte_stride_a, byte_stride_b, type_len, APIC_REDUCTION_INNER, APIC_TYPE_FLOAT32
    );

    const float* ptr_a = (const float*)(a);
    const float* ptr_b = (const float*)(b);
    float* ptr_out = (float*)(out);

    return array_inner_device_dispatch(ptr_a, ptr_b, ptr_out, count, byte_stride_a, byte_stride_b, type_len);
}

bool wp_array_inner_float_accum_double_device(
    uint64_t a, uint64_t b, uint64_t out, int count, int byte_stride_a, int byte_stride_b, int type_len
)
{
    apic_capture_reduction_device(
        a, b, out, count, byte_stride_a, byte_stride_b, type_len, APIC_REDUCTION_INNER_ACCUM_DOUBLE, APIC_TYPE_FLOAT32
    );

    const float* ptr_a = (const float*)(a);
    const float* ptr_b = (const float*)(b);
    float* ptr_out = (float*)(out);

    return array_inner_device_dispatch<float, double>(
        ptr_a, ptr_b, ptr_out, count, byte_stride_a, byte_stride_b, type_len
    );
}

bool wp_array_inner_double_device(
    uint64_t a, uint64_t b, uint64_t out, int count, int byte_stride_a, int byte_stride_b, int type_len
)
{
    apic_capture_reduction_device(
        a, b, out, count, byte_stride_a, byte_stride_b, type_len, APIC_REDUCTION_INNER, APIC_TYPE_FLOAT64
    );

    const double* ptr_a = (const double*)(a);
    const double* ptr_b = (const double*)(b);
    double* ptr_out = (double*)(out);

    return array_inner_device_dispatch(ptr_a, ptr_b, ptr_out, count, byte_stride_a, byte_stride_b, type_len);
}

bool wp_array_sum_float_device(uint64_t a, uint64_t out, int count, int byte_stride, int type_length)
{
    apic_capture_reduction_device(a, 0, out, count, byte_stride, 0, type_length, APIC_REDUCTION_SUM, APIC_TYPE_FLOAT32);

    const float* ptr_a = (const float*)(a);
    float* ptr_out = (float*)(out);
    return array_sum_device_dispatch(ptr_a, ptr_out, count, byte_stride, type_length);
}

bool wp_array_sum_double_device(uint64_t a, uint64_t out, int count, int byte_stride, int type_length)
{
    apic_capture_reduction_device(a, 0, out, count, byte_stride, 0, type_length, APIC_REDUCTION_SUM, APIC_TYPE_FLOAT64);

    const double* ptr_a = (const double*)(a);
    double* ptr_out = (double*)(out);
    return array_sum_device_dispatch(ptr_a, ptr_out, count, byte_stride, type_length);
}
