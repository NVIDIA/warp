// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal lane-participation masks for tile warp collectives, not logical
// tile masks. Keep this block before builtin.h because its tile headers use it.
//
// Each macro is guarded so a build targeting a different lane width can
// pre-define the whole set consistently, without patching this file. Nothing in
// this tree pre-defines them, so the definitions below are what every build here
// gets.
#ifndef WP_TILE_WARP_SIZE
#define WP_TILE_WARP_SIZE 32
#endif

#ifndef WP_TILE_LANE_MASK_ALL
#define WP_TILE_LANE_MASK_ALL 0xffffffffu
#endif
#ifndef WP_TILE_LANE_MASK_POPC
#define WP_TILE_LANE_MASK_POPC(mask) __popc(mask)
#endif
#ifndef WP_TILE_LANE_MASK_FFS
#define WP_TILE_LANE_MASK_FFS(mask) __ffs(mask)
#endif

using wp_tile_lane_mask_bits_t = decltype(WP_TILE_LANE_MASK_ALL);

// Excludes `lane` itself.
#define WP_TILE_LANE_MASK_BELOW(lane)                                                                                  \
    ((((wp_tile_lane_mask_bits_t)1) << (lane)) - ((wp_tile_lane_mask_bits_t)1))

#include "builtin.h"

#include "rand.h"

#if !defined(__CUDA_ARCH__)
#include "cpu_block_runtime.h"
#endif

#ifdef __clang__
// disable warnings related to C++17 extensions on CPU JIT builds
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++17-extensions"
#endif  // __clang__

// Check if the CUDA toolkit is available
#if WP_ENABLE_CUDA || defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))

// NVRTC has built-in float4; Clang CUDA JIT defines it in cuda_crt.h
#if defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))
// float4 already available
#else
// NVCC: Include vector_types.h to get float4
#include <cuda_runtime.h>
#endif

#else
// If CUDA is not available (e.g., macOS build), manually define float4
struct alignas(16) float4 {
    float x, y, z, w;
};
#endif

#if defined(__CUDA_ARCH__)
#define WP_TILE_SYNC __syncthreads
#else
namespace wp {

class tile_shared_storage_t;
template <typename T> struct wp_block_shared;
template <int BlockDim> inline void tile_sync()
{
    if constexpr (BlockDim > 1)
        ::wp_cpu_tile_sync();
}
}  // namespace wp
#define WP_TILE_SYNC ::wp::tile_sync<WP_TILE_BLOCK_DIM>
#endif

#if defined(__CUDA_ARCH__) && !defined(__INTELLISENSE__)
#if defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))
#define WP_PRAGMA_UNROLL _Pragma("unroll")
#define WP_PRAGMA_NO_UNROLL _Pragma("unroll 1")
#else
#define WP_PRAGMA_UNROLL #pragma unroll
#define WP_PRAGMA_NO_UNROLL #pragma unroll 1
#endif

#else

#define WP_PRAGMA_UNROLL
#define WP_PRAGMA_NO_UNROLL

#endif

#define WP_USE_REGISTER_GEMM 0

// Type trait to detect null function placeholder (int literal 0).
// Used to switch between scalar and LTO code paths at template instantiation time.
template <typename T> struct wp_is_null_func {
    static constexpr bool value = false;
};
template <> struct wp_is_null_func<int> {
    static constexpr bool value = true;
};

#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))
#define WP_TILE_THREAD_IDX threadIdx.x
#else
// Preserve the literal-zero specialization in unoptimized CPU debug builds.
namespace wp {
template <int BlockDim> WP_FORCEINLINE int tile_thread_idx()
{
    if constexpr (BlockDim == 1)
        return 0;
    else
        return ::wp_cpu_get_thread_idx();
}
}  // namespace wp
#define WP_TILE_THREAD_IDX (::wp::tile_thread_idx<WP_TILE_BLOCK_DIM>())
#endif


/* Tile Expressions

[x] Core
    [x] Register, Shared, Global
    [x] Layouts (missing cuTe)
    [x] wp.launch_tiled() helper
[ ] Creation
    [x] zeros
    [x] ones
    [x] full
    [x] arange
    [x] tile()
    [x] untile()
    [x] tile_from_thread()
    [x] tile_randi() / tile_randf()
    [ ] empty
    [ ] fromfunction()
[ ] Load/Store
    [x] tile_load / tile_store (1D-4D)
    [x] tile_load_indexed / tile_store_indexed
    [x] wp.tile_atomic_add()
    [x] wp.tile_atomic_add_indexed()
    [x] tile_scatter_add / tile_scatter_masked
    [x] Vectorized loads
    [x] Coalesced loads
    [ ] tile_atomic_min / tile_atomic_max
    [ ] tile_atomic_cas (compare-and-swap)
    [ ] Multi-dimensional gather/scatter (index tiles per dimension)
    [ ] Mask support for load/store ops
    [ ] Async copy / software pipelining (cp.async, multi-stage buffering)
    [ ] TMA (Tensor Memory Accelerator, Hopper+)
[ ] Maps
    [x] Support user functions
    [x] Support built-in functions
    [x] Unary, binary, and variadic tile_map()
    [x] Infer tile_map() output from operator type (e.g.: dot for each element)
    [ ] tile_where(cond, a, b) for conditional element selection (ReLU)
[ ] Reductions
    [x] Sum (forward + reverse)
    [x] Sum along axis (tile_reduce_axis)
    [x] Min / Max
    [x] Argmin / Argmax
    [x] Custom (tile_reduce)
    [ ] Histogram (block-level binning)
[x] Scans
    [x] tile_scan_inclusive / tile_scan_exclusive
    [x] tile_scan_max_inclusive / tile_scan_min_inclusive
[x] Operators
    [x] +, -, *, / (element-wise)
    [x] +=, -= (in-place)
    [x] &, |, ^ and &=, |=, ^= (bitwise)
    [x] Scalar-tile and tile-scalar multiplication/division
[ ] Reshape
    [x] Broadcasting (tile_broadcast)
    [x] Reshape (tile_reshape, tile_squeeze)
    [x] View / subscript (tile_view)
    [x] Type conversion (tile_astype)
    [x] Transpose (via shared memory)
    [ ] Slice assignment
[x] Linear Algebra
    [x] tile_matmul (+ in-place variants)
    [x] tile_cholesky / tile_cholesky_solve (+ in-place variants)
    [x] tile_lower_solve / tile_upper_solve (+ in-place variants)
    [x] tile_diag_add
    [x] tile_axpy
    [x] tile_dot
    [x] tile_fft / tile_ifft
[x] Sort
    [x] tile_sort (radix sort, key-value)
[x] Spatial Queries
    [x] tile_bvh_query_aabb / tile_bvh_query_ray
    [x] tile_mesh_query_aabb
[x] Stack
    [x] tile_stack / push / pop / clear / count
[ ] Examples
    [x] GEMM (example_tile_matmul.py)
    [x] MLP (example_tile_mlp.py)
    [x] Convolution (example_tile_convolution.py)
    [x] FFT (example_tile_fft.py)
    [x] Filtering (example_tile_filtering.py)
    [x] Cholesky (example_tile_cholesky.py, example_tile_block_cholesky.py)
    [x] N-Body (example_tile_nbody.py)
    [x] Stream Compaction (example_tile_stream_compaction.py)
    [x] Monte Carlo Geometry Processing (example_tile_mcgp.py)
    [ ] Point registration
    [ ] LayerNorm
    [ ] SoftMax
    [ ] Batched MLP
[x] Element Access
    [x] tile_extract (1D-5D)
    [x] tile_assign (at coordinate offsets, 1D-4D)
[ ] Differentiation
    [x] tile_load / tile_store / tile_atomic_add
    [x] tile_matmul (forward + reverse)
    [x] tile_sum (forward + reverse)
    [x] tile_transpose
    [x] tile_broadcast
    [x] tile_map (unary + binary, custom adjoint via operator)
    [x] tile_reshape / tile_squeeze / tile_astype
    [x] tile_dot / tile_axpy
    [x] tile_cholesky (in-place)
    [x] tile_fft / tile_ifft (GPU only, no-op on CPU)
    [ ] tile_min / tile_max (subgradient not implemented)
    [ ] tile_reduce (general, for differentiable ops)
    [ ] tile_scan_inclusive / tile_scan_exclusive
    [ ] tile_scan_max_inclusive / tile_scan_min_inclusive
    [ ] tile_cholesky_solve / tile_lower_solve / tile_upper_solve
    [ ] tile_diag_add (trivial: gradient passes through)
    [ ] tile_sort (requires tracking permutation indices)
[x] Error checking
    [x] Ensure tile load/store operations don't go out of bounds of arrays in debug mode
    [x] Shared memory overflow detection (warn when total shared tile allocation exceeds SM limit)

*/

namespace wp {

// Primary template
template <typename T, typename U> struct is_same {
    static constexpr bool value = false;
};

// Specialization for the case when T and U are the same type
template <typename T> struct is_same<T, T> {
    static constexpr bool value = true;
};

// Helper to detect tile types (tile_register_t or tile_shared_t)
// Tiles have nested Type and Layout types
template <typename T, typename = void> struct is_tile_type {
    static constexpr bool value = false;
};

template <typename T>
struct is_tile_type<T, decltype(void(sizeof(typename T::Type)), void(sizeof(typename T::Layout)))> {
    static constexpr bool value = true;
};

// Helper for dependent static_assert failures
template <typename T> struct always_false {
    static constexpr bool value = false;
};

template <typename T> struct remove_reference {
    using type = T;
};
template <typename T> struct remove_reference<T&> {
    using type = T;
};
template <typename T> struct remove_reference<T&&> {
    using type = T;
};

template <int N> struct tile_coord_t {
    int indices[N];

    CUDA_CALLABLE inline int operator[](int i) const
    {
        assert(0 <= i && i < N);
        return indices[i];
    }
    CUDA_CALLABLE inline int& operator[](int i)
    {
        assert(0 <= i && i < N);
        return indices[i];
    }

    CUDA_CALLABLE inline tile_coord_t<N> operator+(const tile_coord_t<N>& c) const
    {
        tile_coord_t<N> out;
        for (int i = 0; i < N; ++i) {
            out.indices[i] = indices[i] + c.indices[i];
        }
        return out;
    }

    static constexpr int size() { return N; }
};

// This function deduces N = sizeof...(Ints)
template <typename... Ints> constexpr CUDA_CALLABLE tile_coord_t<sizeof...(Ints)> tile_coord(Ints... idxs)
{
    constexpr int N = sizeof...(Ints);

    // Create the result
    tile_coord_t<N> result {};

    // Capture all arguments in a local array
    int arr[] = { static_cast<int>(idxs)... };

    // C++14 or later: 'for' is allowed in a constexpr context
    for (int i = 0; i < N; ++i) {
        result.indices[i] = arr[i];
    }

    return result;
}

// helpers to construct a coord from a set of indices
inline CUDA_CALLABLE auto tile_coord(int i)
{
    auto c = tile_coord_t<1>();
    c.indices[0] = i;
    return c;
}

inline CUDA_CALLABLE auto tile_coord(int i, int j)
{
    auto c = tile_coord_t<2>();
    c.indices[0] = i;
    c.indices[1] = j;
    return c;
}

inline CUDA_CALLABLE auto tile_coord(int i, int j, int k)
{
    auto c = tile_coord_t<3>();
    c.indices[0] = i;
    c.indices[1] = j;
    c.indices[2] = k;
    return c;
}

inline CUDA_CALLABLE auto tile_coord(int i, int j, int k, int l)
{
    auto c = tile_coord_t<4>();
    c.indices[0] = i;
    c.indices[1] = j;
    c.indices[2] = k;
    c.indices[3] = l;
    return c;
}

// represents a compile time int tuple for strides/shapes/coords
template <int... V> struct tile_tuple_t {
    static constexpr int N = sizeof...(V);
    static_assert(N > 0, "Expected N > 0");

    static constexpr int data[N] = { V... };

    static constexpr int dim(int i)
    {
        assert(i < N);
        return data[i];
    }
    static constexpr int size()
    {
        int res = data[0];
        for (int i = 1; i < N; ++i)
            res *= data[i];

        return res;
    }
};

// simple helper to compute strides from a shape up to 4d
template <typename Shape> struct compute_strides;

// 1D
template <int D0> struct compute_strides<tile_tuple_t<D0>> {
    using Stride = tile_tuple_t<1>;
};
// 2D
template <int D0, int D1> struct compute_strides<tile_tuple_t<D0, D1>> {
    using Stride = tile_tuple_t<D1, 1>;
};
// 3D
template <int D0, int D1, int D2> struct compute_strides<tile_tuple_t<D0, D1, D2>> {
    using Stride = tile_tuple_t<(D1 * D2), D2, 1>;
};
// 4D
template <int D0, int D1, int D2, int D3> struct compute_strides<tile_tuple_t<D0, D1, D2, D3>> {
    using Stride = tile_tuple_t<(D1 * D2 * D3), (D2 * D3), D3, 1>;
};


// alias of tuple to represent shapes
template <int... V> using tile_shape_t = tile_tuple_t<V...>;

// alias of tuple to represent stride
template <int... V> using tile_stride_t = tile_tuple_t<V...>;

#ifndef NDEBUG
template <typename Shape, typename Coord>
inline CUDA_CALLABLE bool tile_check_coord_bounds(const Coord& c, const char* storage)
{
    WP_PRAGMA_UNROLL
    for (int d = 0; d < Shape::N; ++d) {
        const int index = c[d];
        const int dim = Shape::dim(d);

        if (index < 0 || index >= dim) {
            printf(
                "Warp tile index out of bounds in %s tile: coordinate dimension %d has index %d, outside valid range "
                "[0, %d) (tile rank=%d)\n",
                storage, d, index, dim, Shape::N
            );
            assert(0 && "Warp tile index out of bounds");
            return false;
        }
    }

    return true;
}

template <int Size> inline CUDA_CALLABLE bool tile_check_linear_bounds(int linear, const char* storage)
{
    if (linear < 0 || linear >= Size) {
        printf("Warp tile index out of bounds in %s tile: linear index %d is outside [0, %d)\n", storage, linear, Size);
        assert(0 && "Warp tile index out of bounds");
        return false;
    }

    return true;
}
#endif  // NDEBUG


// helper to remove a dimension from a shape (used for axis reductions)
template <int Axis, typename Shape> struct tile_shape_remove_dim {
    static_assert(Axis >= 0 && Axis < Shape::N, "Axis out of bounds for tile_shape_remove_dim");
};

// 1D -> scalar
template <int D0> struct tile_shape_remove_dim<0, tile_shape_t<D0>> {
    using type = tile_shape_t<1>;
};

// 2D -> 1D
template <int D0, int D1> struct tile_shape_remove_dim<0, tile_shape_t<D0, D1>> {
    using type = tile_shape_t<D1>;
};

template <int D0, int D1> struct tile_shape_remove_dim<1, tile_shape_t<D0, D1>> {
    using type = tile_shape_t<D0>;
};

// 3D -> 2D
template <int D0, int D1, int D2> struct tile_shape_remove_dim<0, tile_shape_t<D0, D1, D2>> {
    using type = tile_shape_t<D1, D2>;
};

template <int D0, int D1, int D2> struct tile_shape_remove_dim<1, tile_shape_t<D0, D1, D2>> {
    using type = tile_shape_t<D0, D2>;
};

template <int D0, int D1, int D2> struct tile_shape_remove_dim<2, tile_shape_t<D0, D1, D2>> {
    using type = tile_shape_t<D0, D1>;
};

// 4D -> 3D
template <int D0, int D1, int D2, int D3> struct tile_shape_remove_dim<0, tile_shape_t<D0, D1, D2, D3>> {
    using type = tile_shape_t<D1, D2, D3>;
};

template <int D0, int D1, int D2, int D3> struct tile_shape_remove_dim<1, tile_shape_t<D0, D1, D2, D3>> {
    using type = tile_shape_t<D0, D2, D3>;
};

template <int D0, int D1, int D2, int D3> struct tile_shape_remove_dim<2, tile_shape_t<D0, D1, D2, D3>> {
    using type = tile_shape_t<D0, D1, D3>;
};

template <int D0, int D1, int D2, int D3> struct tile_shape_remove_dim<3, tile_shape_t<D0, D1, D2, D3>> {
    using type = tile_shape_t<D0, D1, D2>;
};


// helper to convert a tile shape to float4 units (replaces last dimension D with D * ElemSize / sizeof(float4))
// used by vectorized copy_from_global / copy_to_global
template <typename Shape, int ElemSize> struct tile_shape_f4;

template <int D0, int D1, int S> struct tile_shape_f4<tile_shape_t<D0, D1>, S> {
    using type = tile_shape_t<D0, (D1 * S) / (int)sizeof(float4)>;
};

template <int D0, int D1, int D2, int S> struct tile_shape_f4<tile_shape_t<D0, D1, D2>, S> {
    using type = tile_shape_t<D0, D1, (D2 * S) / (int)sizeof(float4)>;
};

template <int D0, int D1, int D2, int D3, int S> struct tile_shape_f4<tile_shape_t<D0, D1, D2, D3>, S> {
    using type = tile_shape_t<D0, D1, D2, (D3 * S) / (int)sizeof(float4)>;
};


// Runs body(i) for each element i of [0, Size) that falls to the calling thread.
// Loops of up to four elements per thread are fully unrolled. Longer ones are left to NVRTC
// unless AlwaysUnroll: for Blackwell and later it otherwise emits one guarded copy per element.
#if defined(__CUDACC_RTC__)
template <int Size, bool AlwaysUnroll, typename Body>
WP_FORCEINLINE CUDA_CALLABLE void tile_cooperative_for(Body&& body)
{
    if constexpr (AlwaysUnroll || Size <= 4 * WP_TILE_BLOCK_DIM) {
        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < Size; i += WP_TILE_BLOCK_DIM)
            body(i);
    } else {
        for (int i = WP_TILE_THREAD_IDX; i < Size; i += WP_TILE_BLOCK_DIM)
            body(i);
    }
}
#define WP_TILE_COPY_FOR(Size, AlwaysUnroll) tile_cooperative_for<Size, AlwaysUnroll>([&](int i)
#define WP_TILE_COPY_END );
#else
#define WP_TILE_COPY_FOR(Size, AlwaysUnroll)                                                                           \
    WP_PRAGMA_UNROLL for (int i = WP_TILE_THREAD_IDX; i < Size; i += WP_TILE_BLOCK_DIM)
#define WP_TILE_COPY_END
#endif

// Helper struct for checking vectorized load/store eligibility
// Used by tile_shared_t::copy_from_global() and copy_to_global()
template <typename T, typename Shape> struct tile_vectorized_check_t {
    static constexpr int total_elements = Shape::size();
    // Last dimension bytes must be a multiple of sizeof(float4) so that float4
    // reads cover the dimension exactly with no partial elements at the boundary.
    // E.g. vec3 (12B) with last_dim=4: 4*12=48, 48%16=0 → 3 float4s cover 4 vec3s exactly.
    // But vec3 with last_dim=3: 3*12=36, 36%16≠0 → rejected (last float4 would overread).
    static constexpr int last_dim_bytes = Shape::dim(Shape::N - 1) * (int)sizeof(T);
    static constexpr bool size_aligned = last_dim_bytes % (int)sizeof(float4) == 0;
    static constexpr int float4_count = (total_elements * sizeof(T)) / sizeof(float4);

    // Runtime checks for vectorized path eligibility.
    // Returns true only if ALL conditions are met for safe vectorized loads/stores.
    // Uses a single accumulated predicate (no early returns) for simpler control
    // flow and more predictable codegen.
    template <typename Global> static CUDA_CALLABLE bool tile_can_vectorize(const Global& global, int64_t& base_bytes)
    {
        constexpr int lastdim = Shape::N - 1;

        // 1. Last dimension contiguous in global array
        bool ok = global.data.strides[lastdim] == sizeof(T);

        // 2. Global address aligned
        tile_coord_t<Shape::N> zero_coord {};
        base_bytes = global.byte_offset_from_coord(zero_coord);
        const char* global_bytes = reinterpret_cast<const char*>(global.data.data) + base_bytes;
        const float4* global128 = reinterpret_cast<const float4*>(global_bytes);
        ok = ok && (reinterpret_cast<uint64_t>(global128) % sizeof(float4) == 0);

        // 3. All dimensions fit within bounds
        WP_PRAGMA_UNROLL
        for (int d = 0; d < Shape::N; ++d) {
            ok = ok && (global.offset[d] + Shape::dim(d) <= global.data.shape[d]);
        }

        // 4. Remaining dimensions contiguous (dense row-major strides).
        //    Last dimension already verified by check 1.
        int expected = sizeof(T) * global.data.shape[lastdim];
        WP_PRAGMA_UNROLL
        for (int d = lastdim - 1; d >= 0; --d) {
            ok = ok && (global.data.strides[d] == expected);
            expected *= global.data.shape[d];
        }

        // 5. Outer dimension strides are float4-aligned so that
        //    strides[d] / sizeof(float4) is exact (no integer truncation).
        //    Without this, row offsets in float4 space are wrong when the
        //    array's last dim is not a multiple of sizeof(float4)/sizeof(T).
        WP_PRAGMA_UNROLL
        for (int d = lastdim - 1; d >= 0; --d) {
            ok = ok && (global.data.strides[d] % sizeof(float4) == 0);
        }

        return ok;
    }

    // Compile-time validation for aligned=True
    static constexpr void validate_aligned_compile_time()
    {
        static_assert(size_aligned, "aligned=True requires (last_dim * sizeof(T)) % 16 == 0");
        static_assert(float4_count > 0, "aligned=True requires at least one float4 worth of data");
    }

    // Runtime validation for aligned=True.
    // Address alignment is always checked (negligible cost, prevents silent UB).
    // Bounds and contiguity checks are debug-only.
    template <typename Global>
    static CUDA_CALLABLE void validate_aligned_runtime(const Global& global, int64_t base_bytes)
    {
        const char* global_bytes = reinterpret_cast<const char*>(global.data.data) + base_bytes;
        const float4* global128 = reinterpret_cast<const float4*>(global_bytes);

        // Always check address alignment — misaligned 128-bit loads are undefined behavior.
        // Debug: assert fires with a diagnostic message.
        // Release: assert is compiled out but __trap() is unconditional (not gated by NDEBUG).
        // CPU: only assert (the vectorized call sites are GPU-only).
        assert(
            reinterpret_cast<uint64_t>(global128) % sizeof(float4) == 0
            && "aligned=True but global address not 16-byte aligned"
        );
#if defined(__CUDA_ARCH__)
        if (reinterpret_cast<uint64_t>(global128) % sizeof(float4) != 0)
            __trap();
#endif

#ifndef NDEBUG
        constexpr int lastdim = Shape::N - 1;

        for (int d = 0; d < Shape::N; ++d) {
            assert(
                global.offset[d] + Shape::dim(d) <= global.data.shape[d]
                && "aligned=True but tile extends past array bounds"
            );
        }

        int expected = sizeof(T);
        for (int d = lastdim; d >= 0; --d) {
            assert(global.data.strides[d] == expected && "aligned=True but global array not contiguous");
            expected *= global.data.shape[d];
        }

        for (int d = lastdim - 1; d >= 0; --d) {
            assert(
                global.data.strides[d] % sizeof(float4) == 0
                && "aligned=True but outer dimension stride not float4-aligned"
            );
        }
#endif  // NDEBUG
    }
};


// Runtime check for coalesced byte-copy eligibility.
// The coalesced path copies raw bytes (as float*) with thread-striped access,
// which requires the tile's bytes to be contiguous in global memory.
template <typename T, typename Shape, typename Global> inline CUDA_CALLABLE bool tile_can_coalesce(const Global& global)
{
    constexpr int lastdim = Shape::N - 1;
    bool ok = true;

    // 1. Array densely packed — strides match dense row-major layout.
    //    Without this, there are padding bytes between rows that the
    //    flat byte-copy would misinterpret as element data.
    int expected = sizeof(T);
    WP_PRAGMA_UNROLL
    for (int d = lastdim; d >= 0; --d) {
        ok = ok && (global.data.strides[d] == expected);
        expected *= global.data.shape[d];
    }

    // 2. Tile fits within array bounds — no out-of-bounds reads/writes.
    //    Partial tiles need the scalar path for zero-padding (loads)
    //    or skipping (stores).
    WP_PRAGMA_UNROLL
    for (int d = 0; d < Shape::N; ++d) {
        ok = ok && (global.offset[d] + Shape::dim(d) <= global.data.shape[d]);
    }

    // 3. Tile spans full inner dimensions — no stride gaps between rows.
    //    E.g. a (3,4) tile from a (10,8) array has 4 elements per row but
    //    8-element strides — bytes are NOT contiguous across row boundaries.
    //    Only the outermost dimension may differ from the array shape.
    WP_PRAGMA_UNROLL
    for (int d = lastdim; d > 0; --d) {
        ok = ok && (Shape::dim(d) == global.data.shape[d]);
    }

    return ok;
}


// helper to insert an axis value into a coordinate (inverse of removing dimension)
// used for mapping output coordinates back to input coordinates during axis reduction
template <int Axis, int N>
CUDA_CALLABLE constexpr auto tile_coord_insert_axis(const tile_coord_t<N>& coord, int axis_val)
{
    static_assert(Axis >= 0 && Axis <= N, "Axis out of bounds for tile_coord_insert_axis");

    if constexpr (N == 0) {
        // Scalar -> 1D
        static_assert(Axis == 0, "Invalid axis for scalar coordinate");
        return tile_coord(axis_val);
    } else if constexpr (N == 1) {
        // 1D -> 2D
        if constexpr (Axis == 0)
            return tile_coord(axis_val, coord[0]);
        else
            return tile_coord(coord[0], axis_val);
    } else if constexpr (N == 2) {
        // 2D -> 3D
        if constexpr (Axis == 0)
            return tile_coord(axis_val, coord[0], coord[1]);
        else if constexpr (Axis == 1)
            return tile_coord(coord[0], axis_val, coord[1]);
        else
            return tile_coord(coord[0], coord[1], axis_val);
    } else  // N == 3
    {
        // 3D -> 4D
        if constexpr (Axis == 0)
            return tile_coord(axis_val, coord[0], coord[1], coord[2]);
        else if constexpr (Axis == 1)
            return tile_coord(coord[0], axis_val, coord[1], coord[2]);
        else if constexpr (Axis == 2)
            return tile_coord(coord[0], coord[1], axis_val, coord[2]);
        else
            return tile_coord(coord[0], coord[1], coord[2], axis_val);
    }
}


// incremental coordinate iterator for N-D (N >= 2) tile traversal in scalar paths
// avoids per-element div/mod (as in coord_from_linear) by maintaining running
// coordinates with carry propagation
//
// works in byte offsets throughout so strides need not be multiples of sizeof(T)
// (e.g. arrays of structs where stride reflects the full struct size)
template <typename Shape> struct tile_coord_iter_t {
    static constexpr int N = Shape::N;
    static constexpr int lastdim = N - 1;

    tile_coord_t<N> coord;
    int strides[N] = {};  // byte strides; bounded by array_t::strides[] int32 ABI
    int64_t byte_offset = 0;  // cumulative bytes; can exceed 2 GiB for large arrays

    // initialize from a starting coordinate and the global array byte strides/offsets
    inline CUDA_CALLABLE void init(const tile_coord_t<N>& c, const int* byte_strides, const int* tile_offset)
    {
        coord = c;
        byte_offset = 0;

        WP_PRAGMA_UNROLL
        for (int d = 0; d < N; ++d) {
            strides[d] = byte_strides[d];
            byte_offset += int64_t(strides[d]) * (tile_offset[d] + c[d]);
        }
    }

    inline CUDA_CALLABLE void advance(int step)
    {
        coord[lastdim] += step;
        byte_offset += step * int64_t(strides[lastdim]);

        WP_PRAGMA_UNROLL
        for (int d = lastdim; d > 0; --d) {
            int dim_size = Shape::dim(d);
            int carry = coord[d] / dim_size;
            int new_cd = coord[d] - carry * dim_size;
            const int64_t gap = int64_t(strides[d - 1]) - int64_t(dim_size) * strides[d];
            byte_offset += carry * gap;
            coord[d] = new_cd;
            coord[d - 1] += carry;
        }
    }
};

template <typename T> inline CUDA_CALLABLE T tile_atomic_add_value(T* ptr, T value)
{
    return wp::atomic_add(ptr, value);
}
template <typename T> inline CUDA_CALLABLE T tile_adj_atomic_add_value(T* ptr, T value)
{
    // adj_atomic_add accumulates for floats but is a no-op for integral/bool types,
    // which lack a CUDA atomicAdd overload. The returned old value is unused.
    T old = {};
    wp::adj_atomic_add(ptr, value);
    return old;
}

// represents a tile stored in global memory with dynamic strides
// used to represent the source and offset for tile loads to register/shared
// BoundsCheck: when true (default), validates array access bounds; when false, skips validation for performance
// Aligned: when true, the caller guarantees: (1) base address at tile offset is 16-byte aligned,
//   (2) array is contiguous (dense row-major strides), (3) outer-dimension strides are multiples of
//   16 bytes, and (4) tile fits entirely within array bounds. Skips runtime checks in tile_can_vectorize().
template <typename T, typename Shape_, bool BoundsCheck = true, bool Aligned = false> struct tile_global_t {
    using Type = T;
    using Shape = Shape_;
    using Coord = tile_coord_t<Shape::N>;
    static constexpr bool bounds_check = BoundsCheck;
    static constexpr bool is_aligned = Aligned;

    array_t<T> data;
    Coord offset;

    inline CUDA_CALLABLE tile_global_t(array_t<T>& a, const Coord& c)
        : data(a)
        , offset(c)
    {
    }

    inline CUDA_CALLABLE int64_t byte_offset_from_coord(const Coord& coord) const
    {
        int64_t byte_index = 0;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < Shape::N; ++i) {
            byte_index += int64_t(data.strides[i]) * (offset[i] + coord[i]);
        }
        return byte_index;
    }

    inline CUDA_CALLABLE int64_t index_from_coord(const Coord& coord) const
    {
        return byte_offset_from_coord(coord) / sizeof(T);
    }

    inline CUDA_CALLABLE bool index(const Coord& coord, int64_t& out) const
    {
        if constexpr (BoundsCheck) {
            // Byte total can exceed 2 GiB; accumulate in 64-bit.
            int64_t byte_index = 0;

            WP_PRAGMA_UNROLL
            for (int i = 0; i < Shape::N; ++i) {
                // global = offset + coord
                int c = offset[i] + coord[i];

                // handle out of bounds case
                if (c >= data.shape[i])
                    return false;
                else
                    byte_index += int64_t(data.strides[i]) * c;
            }

            // array strides are in bytes so we convert to elements
            out = byte_index / sizeof(T);
            return true;
        } else {
            out = index_from_coord(coord);
            return true;
        }
    }

    inline CUDA_CALLABLE T load(const Coord& coord) const
    {
        int64_t i;
        if (index(coord, i))
            return data.data[i];
        else
            return T {};
    }

    inline CUDA_CALLABLE T load_grad(const Coord& coord) const
    {
        int64_t i;
        if (index(coord, i))
            return data.grad[i];
        else
            return T {};
    }

    inline CUDA_CALLABLE void store(const Coord& coord, const T& x) const
    {
        int64_t i;
        if (index(coord, i))
            data.data[i] = x;
    }

    inline CUDA_CALLABLE T atomic_add(const Coord& coord, const T& value) const
    {
        int64_t i;
        if (index(coord, i))
            return tile_atomic_add_value(&data.data[i], value);
        else
            return T {};
    }

    inline CUDA_CALLABLE T atomic_add_grad(const Coord& coord, const T& grad) const
    {
        int64_t i;
        if (index(coord, i))
            return tile_adj_atomic_add_value(&data.grad[i], grad);
        else
            return T {};
    }
};


template <typename Shape_> struct tile_layout_register_t {
    using Shape = Shape_;
    using Coord = tile_coord_t<Shape::N>;

    static constexpr int Size = Shape::size();
    static constexpr int NumRegs = (Size + WP_TILE_BLOCK_DIM - 1) / WP_TILE_BLOCK_DIM;
    static constexpr bool Aligned = Size % WP_TILE_BLOCK_DIM == 0;

    static inline CUDA_CALLABLE int linear_from_register(int reg)
    {
        return WP_TILE_THREAD_IDX + reg * WP_TILE_BLOCK_DIM;
    }

    static inline CUDA_CALLABLE int linear_from_coord(Coord c)
    {
#ifndef NDEBUG
        if (!tile_check_coord_bounds<Shape>(c, "register"))
            return 0;
#endif

        int linear = 0;
        int stride = 1;

        WP_PRAGMA_UNROLL
        for (int i = Shape::N - 1; i >= 0; --i) {
            linear += c[i] * stride;
            stride *= Shape::dim(i);
        }
        return linear;
    }

    static inline CUDA_CALLABLE auto coord_from_linear(int linear)
    {
        Coord c;

        WP_PRAGMA_UNROLL
        for (int i = Shape::N - 1; i >= 0; --i) {
            c[i] = linear % Shape::dim(i);
            linear /= Shape::dim(i);
        }

        return c;
    }

    static inline CUDA_CALLABLE int thread_from_linear(int linear)
    {
        const int thread = linear % WP_TILE_BLOCK_DIM;
        return thread;
    }

    static inline CUDA_CALLABLE int register_from_linear(int linear)
    {
        const int reg = linear / WP_TILE_BLOCK_DIM;
        return reg;
    }

    static inline CUDA_CALLABLE bool valid(int linear)
    {
        if (Aligned || linear < Size)
            return true;
        else
            return false;
    }
};

// Tag type used by tile_empty to skip initialization in operator=
struct tile_empty_t { };

// forward declaration (needed for converting constructor in tile_register_t)
template <typename T, typename L, bool Owner> struct tile_shared_t;

#if defined(__CUDA_ARCH__)
// defined in tile_reduce.h
template <typename T, typename Op> inline CUDA_CALLABLE T warp_reduce(T val, Op f, wp_tile_lane_mask_bits_t mask);

// Replaces value with its sum over the warp lanes in mask. The sum is valid in
// the lowest lane.
template <typename T> inline CUDA_CALLABLE void tile_adj_warp_sum(T& value, wp_tile_lane_mask_bits_t mask)
{
    value = warp_reduce(
        value,
        [](T a, const T& b) {
            a += b;
            return a;
        },
        mask
    );
}

// Vectors and matrices are summed one element at a time, so that a single
// scalar is shuffled and added at once instead of a second copy of the value.
template <unsigned Length, typename T>
inline CUDA_CALLABLE void tile_adj_warp_sum(vec_t<Length, T>& value, wp_tile_lane_mask_bits_t mask)
{
    WP_PRAGMA_UNROLL
    for (unsigned i = 0; i < Length; ++i)
        tile_adj_warp_sum(value.c[i], mask);
}

template <unsigned Rows, unsigned Cols, typename T>
inline CUDA_CALLABLE void tile_adj_warp_sum(mat_t<Rows, Cols, T>& value, wp_tile_lane_mask_bits_t mask)
{
    WP_PRAGMA_UNROLL
    for (unsigned i = 0; i < Rows; ++i) {
        WP_PRAGMA_UNROLL
        for (unsigned j = 0; j < Cols; ++j)
            tile_adj_warp_sum(value.data[i][j], mask);
    }
}
#endif

// represents a tile stored in registers across a block
template <typename T, typename L> struct tile_register_t {
    using Type = T;
    using Layout = L;

    T data[Layout::NumRegs];

    // Default-constructs to zero deliberately: required for adjoint tiles
    // (accumulated from zero) and ensures any read before a full write is
    // safe. Has no measurable runtime cost - codegen emits
    // `tile_register_t<...> var{}; var = rhs;`, and NVCC under -O2 elides
    // the zero-fill once the immediately-following overwrite makes it dead.
    // tile_empty<>() short-circuits via operator=(tile_empty_t) on the
    // assignment side; it does not depend on this default ctor being a no-op.
    inline CUDA_CALLABLE tile_register_t(T value = T {})
    {
        for (int i = 0; i < Layout::NumRegs; ++i)
            data[i] = value;
    }

    // converting constructor from shared tile (enables implicit conversion
    // in return statements when a templated function returns a shared tile
    // but the declared return type is tile_register_t)
    template <typename SharedLayout, bool Owner>
    inline CUDA_CALLABLE tile_register_t(const tile_shared_t<T, SharedLayout, Owner>& t)
    {
        static_assert(
            Layout::Size == tile_layout_register_t<typename SharedLayout::Shape>::Size,
            "Tile sizes must match for shared-to-register conversion"
        );
        *this = t.copy_to_register();
    }

    template <bool BoundsCheck, bool Aligned>
    inline CUDA_CALLABLE auto& operator=(const tile_global_t<T, typename Layout::Shape, BoundsCheck, Aligned>& t)
    {
        copy_from_global(t);
        return *this;
    }

    // broadcast a scalar to all elements - mirrors tile_shared_t scalar assignment
    inline CUDA_CALLABLE auto& operator=(const T& value)
    {
        for (int i = 0; i < Layout::NumRegs; ++i)
            data[i] = value;
        return *this;
    }

    // no-init assignment: leave data unchanged - the rvalue side of tile_empty
    inline CUDA_CALLABLE auto& operator=(tile_empty_t) { return *this; }

    // define the += operator which is used during backward pass codegen
    // when returning a register tile from a user defined function
    inline CUDA_CALLABLE auto& operator+=(const tile_register_t<T, Layout>& rhs)
    {
        grad_add(rhs);
        return *this;
    }

    inline CUDA_CALLABLE T& operator()(int reg)
    {
        assert(reg < Layout::NumRegs);
        return data[reg];
    }

    inline CUDA_CALLABLE const T& operator()(int reg) const
    {
        assert(reg < Layout::NumRegs);
        return data[reg];
    }

    inline CUDA_CALLABLE void assign(const tile_register_t<T, Layout>& tile)
    {
        for (int i = 0; i < Layout::NumRegs; ++i)
            data[i] = tile.data[i];
    }

    inline CUDA_CALLABLE void zero()
    {
        for (int i = 0; i < Layout::NumRegs; ++i)
            data[i] = T {};
    }

    // extract a single tile element to a native type
    template <typename Coord> inline CUDA_CALLABLE Type extract(const Coord& c)
    {
        // map from logical coords (i, j) -> (thread, reg)
        const int linear = Layout::linear_from_coord(c);
        const int thread = Layout::thread_from_linear(linear);
        const int reg = Layout::register_from_linear(linear);

#if defined(__CUDA_ARCH__)
        // raw storage: CUDA cannot run the constructor of a __shared__ variable
        __shared__ alignas(Type) char scratch_storage[sizeof(Type)];
        Type& scratch = *reinterpret_cast<Type*>(scratch_storage);

        // ensure any previously scheduled threads have finished reading from scratch
        WP_TILE_SYNC();

        if (WP_TILE_THREAD_IDX == thread) {
            scratch = data[reg];
        }

        // ensure extraction thread has updated smem
        WP_TILE_SYNC();

        return scratch;
#else
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            return data[linear];
        } else {
            wp_block_shared<Type> scratch_holder;
            Type& scratch = *scratch_holder;

            WP_TILE_SYNC();

            if (WP_TILE_THREAD_IDX == thread) {
                scratch = data[reg];
            }

            WP_TILE_SYNC();

            // Copy the result before any fiber releases and reuses the
            // block-shared scratch allocation.
            Type result = scratch;
            WP_TILE_SYNC();
            return result;
        }
#endif
    }


    // The owning thread accumulates the contributions of every thread in the
    // block. As in extract(), all threads must pass the same coordinate.
    template <typename Coord> inline CUDA_CALLABLE void adj_extract(const Coord& c, Type adj_ret)
    {
        // map from logical coords (i, j) -> (thread, reg)
        const int linear = Layout::linear_from_coord(c);
        const int thread = Layout::thread_from_linear(linear);
        const int reg = Layout::register_from_linear(linear);

#if defined(__CUDA_ARCH__)
        constexpr int warp_count = (WP_TILE_BLOCK_DIM + WP_TILE_WARP_SIZE - 1) / WP_TILE_WARP_SIZE;

        // one partial sum per warp, in raw storage as in extract()
        __shared__ alignas(Type) char partials_storage[warp_count * sizeof(Type)];
        Type* partials = reinterpret_cast<Type*>(partials_storage);

        const int warp = WP_TILE_THREAD_IDX / WP_TILE_WARP_SIZE;

        // Only the last warp can be partial, and only if the block is not a
        // whole number of warps. The mask is a compile-time constant otherwise,
        // and for single-warp blocks.
        wp_tile_lane_mask_bits_t mask = WP_TILE_LANE_MASK_ALL;
        if constexpr (WP_TILE_BLOCK_DIM % WP_TILE_WARP_SIZE != 0) {
            if (warp_count == 1 || warp == warp_count - 1)
                mask = WP_TILE_LANE_MASK_BELOW(WP_TILE_BLOCK_DIM % WP_TILE_WARP_SIZE);
        }

        // Shuffles sum within a warp without shared memory or barriers. The
        // sum is valid in the first lane of the warp.
        tile_adj_warp_sum(adj_ret, mask);

        if (WP_TILE_THREAD_IDX % WP_TILE_WARP_SIZE == 0)
            partials[warp] = adj_ret;

        WP_TILE_SYNC();

        if (WP_TILE_THREAD_IDX == thread) {
            // kept as a loop so that one partial at a time passes through registers
            WP_PRAGMA_NO_UNROLL
            for (int i = 0; i < warp_count; ++i)
                data[reg] += partials[i];
        }

        // ensure the owner has finished reading before the partials are reused
        WP_TILE_SYNC();
#else
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            data[linear] += adj_ret;
        } else {
            wp_block_shared<Type> sum_holder;
            Type& sum = *sum_holder;

            if (WP_TILE_THREAD_IDX == 0)
                sum = Type {};

            WP_TILE_SYNC();

            // fibers run one at a time between barriers, so a plain add suffices
            sum += adj_ret;

            WP_TILE_SYNC();

            if (WP_TILE_THREAD_IDX == thread)
                data[reg] += sum;

            // ensure the owner has finished reading before any fiber releases
            // and reuses the block-shared allocation
            WP_TILE_SYNC();
        }
#endif
    }

    inline CUDA_CALLABLE void print_from_shared(T* smem) const;
    inline CUDA_CALLABLE void print() const;


    // return the in-register version of this tile (nop)
    inline CUDA_CALLABLE auto& copy_to_register() { return *this; }

    inline CUDA_CALLABLE const auto& copy_to_register() const { return *this; }

    // apply a lambda to all valid entries in the tile
    // Op should be a functor that takes a register index and tile_coord_t as input
    template <typename Op> inline CUDA_CALLABLE void apply(Op op)
    {
        WP_PRAGMA_UNROLL
        for (int i = 0; i < Layout::NumRegs; ++i) {
            int linear = Layout::linear_from_register(i);
            if (!Layout::valid(linear))
                break;

            auto c = Layout::coord_from_linear(linear);
            op(i, c);
        }
    }


    // in-place gradient zero
    inline CUDA_CALLABLE void grad_zero() { zero(); }

    // accumulate gradients onto this tile
    inline CUDA_CALLABLE void grad_add(const tile_register_t<T, Layout>& tile)
    {
        for (int i = 0; i < Layout::NumRegs; ++i)
            data[i] += tile.data[i];
    }

    inline CUDA_CALLABLE void grad_add(const tile_global_t<T, typename Layout::Shape>& global)
    {
        apply([&](int reg, auto c) { data[reg] += global.load_grad(c); });
    }

    // zero the gradient in a global array for the elements covered by this tile
    template <typename Global> inline CUDA_CALLABLE void grad_zero_global(const Global& global)
    {
        apply([&](int reg, auto c) {
            int64_t i;
            if (global.index(c, i))
                global.data.grad[i] = T();
        });
    }

    inline CUDA_CALLABLE auto& grad_to_register()
    {
        // nop for register tiles
        return *this;
    }

    template <typename Global> inline CUDA_CALLABLE void copy_to_global(const Global& dest)
    {
        apply([&](int reg, auto c) { dest.store(c, data[reg]); });
    }

    template <typename Global> inline CUDA_CALLABLE void copy_from_global(const Global& src)
    {
        apply([&](int reg, auto c) { data[reg] = src.load(c); });
    }

    // add a register tile to a global array
    template <typename Global> inline CUDA_CALLABLE auto atomic_add(const Global& dest)
    {
        // allocate a tile to hold previous dest value
        auto previous = *this;

        apply([&](int reg, auto c) { previous.data[reg] = dest.atomic_add(c, data[reg]); });
        return previous;
    }

    // add a register tile to the gradient of a global array
    template <typename Global> inline CUDA_CALLABLE auto atomic_add_grad(const Global& dest)
    {
        // allocate a tile to hold previous dest value
        auto previous = *this;

        apply([&](int reg, auto c) { previous.data[reg] = dest.atomic_add_grad(c, data[reg]); });
        return previous;
    }
};


// helper to allocate a register tile like another tile
// users can either specify a template explicitly or
// pass in another concrete instance
template <typename Tile> CUDA_CALLABLE auto tile_register_like(Tile* t = nullptr)
{
    using T = typename Tile::Type;
    using L = typename Tile::Layout;

    return tile_register_t<T, tile_layout_register_t<typename L::Shape>>(T {});
}

// Overload that takes explicit shape; T can be a tile type or a non-tile type (scalar/vec/mat)
template <typename Shape, typename T> inline CUDA_CALLABLE auto tile_register_like()
{
    if constexpr (is_tile_type<T>::value) {
        return tile_register_t<typename T::Type, tile_layout_register_t<Shape>>();
    } else {
        return tile_register_t<T, tile_layout_register_t<Shape>>();
    }
}

// helper to construct a register tile from a type and a list of dims
template <typename T, int... Dims> CUDA_CALLABLE auto tile_register()
{
    return tile_register_t<T, tile_layout_register_t<tile_shape_t<Dims...>>>();
}

// must match tile.alignment in Python types.py
constexpr int tile_alignment = 16;

inline CUDA_CALLABLE int tile_align(int num_bytes)
{
    const int alignment = tile_alignment;

    const int num_bytes_abs = num_bytes < 0 ? -num_bytes : num_bytes;
    const int sign = num_bytes < 0 ? -1 : 1;

    return sign * ((num_bytes_abs + alignment - 1) / alignment) * alignment;
}

#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
// On the CPU we use a fixed size block of stack memory for shared tile allocations.
// We store a pointer to the current allocation storage either in a reserved register
// (AArch64) or a static variable (x86-64).
#if !defined(__CUDA_ARCH__)
class tile_shared_storage_t;
#if defined(__aarch64__)
// x28 is is the last callee-saved register on AArch64. This allows us to call externally
// compiled functions without worrying about clobbering the pointer.
// We pass -target-feature +reserve-x28 to Clang to exclude it from register allocation.
register tile_shared_storage_t* shared_tile_storage asm("x28");
#else
// Ideally this would be thread_local, but LLVM's JIT doesn't support TLS yet
// There is also no support for something like -ffixed-r15 either
static tile_shared_storage_t* shared_tile_storage;
#endif
#endif
#endif

// This class manages a block of "shared" memory for use by tiles.
// On the GPU this maps to dynamic shared memory, while on the CPU we allocate
// a fixed size block of memory on the stack and manage allocations from it.
// An instance of this class gets created at the start of a kernel.
class tile_shared_storage_t {
private:
#if !defined(__CUDA_ARCH__)
#define WP_MAX_CPU_SHARED 256*1024
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    tile_shared_storage_t* old_value;
    unsigned int smem_base[WP_TILE_BLOCK_DIM];
    char dynamic_smem_base[WP_MAX_CPU_SHARED];  // on CPU allocate a fixed 256k block to use for shared allocs
#endif
#endif

#if defined(__CUDA_ARCH__) && defined(WP_TILE_EXTERNAL_SHARED_STORAGE)
    // External shared-storage mode: the per-thread offset slots and the
    // dynamic area live in a caller-provided buffer bound by
    // bind_external_smem(); only this pointer slot is static shared memory.
    static inline CUDA_CALLABLE char*& get_external_smem_base()
    {
        __shared__ char* external_smem_base;
        return external_smem_base;
    }
#endif

    // we maintain a per-thread offset into dynamic
    // shared memory that allows us to keep track of
    // current use across dynamic function calls
    static inline CUDA_CALLABLE unsigned int* get_smem_base()
    {
#if defined(__CUDA_ARCH__)
#if defined(WP_TILE_EXTERNAL_SHARED_STORAGE)
        return reinterpret_cast<unsigned int*>(get_external_smem_base());
#else
        __shared__ unsigned int smem_base[WP_TILE_BLOCK_DIM];
        return smem_base;
#endif
#elif defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
        return shared_tile_storage->smem_base;
#else
        static unsigned int smem_base[WP_TILE_BLOCK_DIM];
        return smem_base;
#endif
    }

    static inline CUDA_CALLABLE char* get_dynamic_smem_base()
    {
#if defined(__CUDA_ARCH__)
#if defined(WP_TILE_EXTERNAL_SHARED_STORAGE)
        return get_external_smem_base() + WP_TILE_BLOCK_DIM * sizeof(unsigned int);
#else
        extern __shared__ char dynamic_smem_base[];
        return dynamic_smem_base;
#endif
#elif defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
        return shared_tile_storage->dynamic_smem_base;
#else
        static char dynamic_smem_base[WP_MAX_CPU_SHARED];
        return dynamic_smem_base;
#endif
    }

public:
    static inline void bind(tile_shared_storage_t* storage)
    {
#if !defined(__CUDA_ARCH__) && defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
        shared_tile_storage = storage;
#else
        (void)storage;
#endif
    }

    // cppcheck-suppress uninitMemberVar
    inline CUDA_CALLABLE tile_shared_storage_t()
    {
#if !defined(__CUDA_ARCH__) && defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
        // On the CPU save a pointer to this instance in a reserved register
        // or static variable so it can be accessed from anywhere within a kernel.
        old_value = shared_tile_storage;
        shared_tile_storage = this;
        if constexpr (WP_TILE_BLOCK_DIM > 1) {
            // A stack-backed arena can reuse the same address for consecutive
            // blocks. Clear it so initialized shared values never inherit data
            // from a preceding block; the one-lane specialization emits none
            // of this cooperative-block work.
            __builtin_memset(dynamic_smem_base, 0, sizeof(dynamic_smem_base));
        }
#endif

        init();
    }

    inline CUDA_CALLABLE ~tile_shared_storage_t()
    {
        check();

#if !defined(__CUDA_ARCH__) && defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
        shared_tile_storage = old_value;
#endif
    }

    static inline CUDA_CALLABLE void init()
    {
        unsigned int* smem_base = get_smem_base();

#if defined(__CUDA_ARCH__)
        smem_base[WP_TILE_THREAD_IDX] = 0;
#else
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            smem_base[0] = 0;
        } else {
            for (int lane = 0; lane < WP_TILE_BLOCK_DIM; ++lane)
                smem_base[lane] = 0;
        }
#endif
    }

#if defined(__CUDA_ARCH__) && defined(WP_TILE_EXTERNAL_SHARED_STORAGE)
    // Bind tile shared storage to an external shared-memory buffer and reset
    // the per-thread allocation offsets. The buffer layout is
    // [WP_TILE_BLOCK_DIM * sizeof(unsigned int) offset slots | dynamic area],
    // at least 16-byte aligned, with WP_TILE_BLOCK_DIM a multiple of 4. All
    // WP_TILE_BLOCK_DIM threads of a WP_TILE_BLOCK_DIM x 1 x 1 block must call
    // this together before any shared tile allocation.
    static inline CUDA_CALLABLE void bind_external_smem(void* base)
    {
        // Wait for all threads to finish using the previous buffer before rebinding.
        WP_TILE_SYNC();

        if (WP_TILE_THREAD_IDX == 0)
            get_external_smem_base() = (char*)base;

        WP_TILE_SYNC();

        init();
    }
#endif

    static inline CUDA_CALLABLE void check()
    {
        unsigned int* smem_base = get_smem_base();

#if defined(__CUDA_ARCH__)
        assert(smem_base[WP_TILE_THREAD_IDX] == 0);
#else
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            assert(smem_base[0] == 0);
        } else {
            for (int lane = 0; lane < WP_TILE_BLOCK_DIM; ++lane)
                assert(smem_base[lane] == 0);
        }
#endif
    }

    static inline CUDA_CALLABLE void* alloc(int num_bytes)
    {
        unsigned int* smem_base = get_smem_base();
        char* dynamic_smem_base = get_dynamic_smem_base();

#if defined(__CUDA_ARCH__)
        // Keep this path separate from the checked CPU arithmetic below. NVRTC
        // targeting sm_89 otherwise fails to hoist repeated shared-memory
        // address calculations in tiled kernels.
        // The counter is kept in alignment units so the compiler can prove each
        // offset is aligned and vectorize shared-memory accesses to the tile.
        const unsigned int offset = smem_base[WP_TILE_THREAD_IDX] * tile_alignment;

        // one entry per-thread so no need for synchronization
        smem_base[WP_TILE_THREAD_IDX] += tile_align(num_bytes) / tile_alignment;
#else
        const int thread_idx = WP_TILE_THREAD_IDX;
        const unsigned int offset = smem_base[thread_idx];
        const int aligned_num_bytes = tile_align(num_bytes);

        // Check the signed next offset before updating the allocator or
        // forming a pointer beyond the fixed CPU arena.
        const long long next_offset = static_cast<long long>(offset) + aligned_num_bytes;
        if (next_offset < 0 || next_offset > WP_MAX_CPU_SHARED) {
            _wp_assert(
                "Warp CPU tile shared-memory allocation exceeds the 256 KiB arena", __FILE__, (unsigned int)__LINE__
            );
            return nullptr;
        }
        smem_base[thread_idx] = static_cast<unsigned int>(next_offset);
#endif

        return &(dynamic_smem_base[offset]);
    }
};


// Give every CPU fiber in a block the same scratch address while retaining a
// lane-local bump offset. The barriers at call sites bracket its LIFO lifetime.
template <typename T> struct wp_block_shared {
    T* ptr;

    inline CUDA_CALLABLE wp_block_shared()
        : ptr((T*)tile_shared_storage_t::alloc(int(sizeof(T))))
    {
    }

    inline CUDA_CALLABLE ~wp_block_shared() { tile_shared_storage_t::alloc(-int(sizeof(T))); }

    inline CUDA_CALLABLE T& operator*() { return *ptr; }
    inline CUDA_CALLABLE T* operator->() { return ptr; }

    wp_block_shared(const wp_block_shared&) = delete;
    wp_block_shared& operator=(const wp_block_shared&) = delete;
};


template <typename Shape_, typename Stride_ = typename compute_strides<Shape_>::Stride> struct tile_layout_strided_t {
    using Shape = Shape_;
    using Stride = Stride_;
    using Coord = tile_coord_t<Shape::N>;

    static constexpr int Size = Shape::size();
    static constexpr bool Aligned = Size % WP_TILE_BLOCK_DIM == 0;

    static inline CUDA_CALLABLE auto coord_from_linear(int linear)
    {
#ifndef NDEBUG
        if (!tile_check_linear_bounds<Size>(linear, "shared"))
            return Coord {};
#endif

        Coord c;

        WP_PRAGMA_UNROLL
        for (int d = Shape::N - 1; d >= 0; --d) {
            c[d] = linear % Shape::dim(d);
            linear /= Shape::dim(d);
        }

        return c;
    }

    static inline CUDA_CALLABLE int index_from_coord(Coord c)
    {
#ifndef NDEBUG
        if (!tile_check_coord_bounds<Shape>(c, "shared"))
            return 0;
#endif

        int index = 0;

        WP_PRAGMA_UNROLL
        for (int d = 0; d < Shape::N; ++d) {
            index += c[d] * Stride::dim(d);
        }

        return index;
    }

    // checks whether a strided layout is unique, i.e.: if memory locations are only
    // ever referred to by one element in the tile, this is a basic test that only
    // checks for broadcast dimensions, it would be possible to do the full check
    // using sorted shape/strides in Python and add it as a template parameter to the type
    static constexpr bool is_unique()
    {
        constexpr int N = Shape::N;

        // check for any broadcast dimensions
        for (int i = 0; i < N; ++i)
            if (Stride::dim(i) == 0)
                return false;

        return true;
    }

    static constexpr bool Unique = is_unique();

    // True when strides match dense row-major packing: stride[N-1]==1,
    // stride[d]==shape[d+1]*stride[d+1].  Implies Unique (zero strides fail)
    // and contiguous-last-dim.  False for tile_view of a larger parent whose
    // outer strides exceed the view's shape.
    static constexpr bool is_dense()
    {
        int expected = 1;
        for (int d = Shape::N - 1; d >= 0; --d) {
            if (Stride::dim(d) != expected)
                return false;
            expected *= Shape::dim(d);
        }
        return true;
    }

    static constexpr bool Dense = is_dense();

    static inline CUDA_CALLABLE bool valid(int linear) { return linear < Size; }
};

/*
Notes on shared memory synchronization
======================================

Synchronous loads call WP_TILE_SYNC() before returning, ensuring
subsequent reads do not race with the write.

For tile_shared_t adjoints, the gradient accumulation is done through shared
memory atomics, i.e.: atomic_add(), since for broadcast tiles multiple threads
may map to the same location. Synchronization is still required after these
updates, since subsequent operations e.g.: adj_tile_load() will store the
gradients to memory, and all updates must be visible at that point, e.g.:

    a = wp.tile_load(...)
    b = wp.tile_load(...)
    c = wp.tile_matmul(a, b)
    wp.tile_store(c)

    // loads incoming adjoints from global -> shared
    wp.adj_tile_store(c, adj_c)
    // consumes adj_c, requires synchronization
    wp.adj_tile_matmul(a, b, adj_a, adj_b, adj_c)
    // consumes adj_b, requires synchronization
    wp.adj_tile_load(..., adj_b)
    // consumes adj_b, requires synchronization
    wp.adj_tile_load(..., adj_a)

Generally synchronization to adjoint tiles will happen through the
tile_shared_t::add() and tile_shared_t::assign() function automatically,
but in some cases e.g.: tile_matmul() it is done manually.
*/

template <typename T, typename L, bool Owner_ = true> struct tile_shared_t {
    using Type = T;
    using Layout = L;
    static constexpr bool Owner = Owner_;

    struct Storage {
        T* ptr;

        inline CUDA_CALLABLE Storage(T* p)
            : ptr(p)
        {
        }

        inline CUDA_CALLABLE T& operator()(typename Layout::Coord c)
        {
            assert(ptr);

            int index = Layout::index_from_coord(c);
            return ptr[index];
        }

        inline CUDA_CALLABLE const T& operator()(typename Layout::Coord c) const
        {
            assert(ptr);

            int index = Layout::index_from_coord(c);
            return ptr[index];
        }

        inline CUDA_CALLABLE T& operator()(int linear)
        {
            assert(ptr);

            auto c = Layout::coord_from_linear(linear);
            return (*this)(c);
        }

        inline CUDA_CALLABLE const T& operator()(int linear) const
        {
            assert(ptr);

            auto c = Layout::coord_from_linear(linear);
            return (*this)(c);
        }
    };

    Storage data;
    Storage grad;

    // we need to track whether or not this tile's data has been initialized.
    // once true, any re-initialization of data that follows needs a WP_TILE_SYNC()
    // call to precede it, to allow threads that are still reading from this tile
    // to complete their work. e.g, in a dynamic loop:
    // for i in range(x):
    //     tile = wp.tile_load(arr, i, TILE_SIZE, storage="shared")
    //     # read from tile...
    bool initialized;

    // default initialization (non-initialized)
    inline CUDA_CALLABLE tile_shared_t()
        : data(nullptr)
        , grad(nullptr)
        , initialized(false)
    {
    }

    // we delete the copy constructor because in the case the shared tile is owning,
    // this leads to a double deallocation.
    // this also forces one to handle copies explicitly
    inline CUDA_CALLABLE tile_shared_t(const tile_shared_t& other)
        : data(other.data)
        , grad(other.grad)
        , initialized(other.initialized)
    {
        static_assert(!Owner, "Copy constructor is only supported for non-owning tiles.");
    }

    // move constructor
    inline CUDA_CALLABLE tile_shared_t(tile_shared_t&& other)
        : data(other.data)
        , grad(other.grad)
        , initialized(other.initialized)
    {
        other.data.ptr = nullptr;
        other.grad.ptr = nullptr;
    }

    template <typename OtherT, typename OtherLayout, bool OtherOwner>
    inline CUDA_CALLABLE tile_shared_t(const tile_shared_t<OtherT, OtherLayout, OtherOwner>& other)
        : data(other.data.ptr)
        , grad(other.grad.ptr)
        , initialized(other.initialized)
    {
        static_assert(!Owner, "Copy constructor is only supported for non-owning tiles.");
        static_assert(Layout::Size == OtherLayout::Size, "Expected Size == OtherLayout::Size");
    }

    // initialize from an existing tile's memory
    inline CUDA_CALLABLE tile_shared_t(T* data, T* grad = nullptr, bool initialized = true)
        : data(data)
        , grad(grad)
        , initialized(initialized)
    {
    }

    inline CUDA_CALLABLE ~tile_shared_t()
    {
        if (Owner) {
            // update our per-thread shared memory allocator
            if (data.ptr)
                tile_shared_storage_t::alloc(-Layout::Size * int(sizeof(T)));

            if (grad.ptr)
                tile_shared_storage_t::alloc(-Layout::Size * int(sizeof(T)));
        }
    }

    // assign from a register tile
    inline CUDA_CALLABLE auto& operator=(const tile_register_t<Type, tile_layout_register_t<typename Layout::Shape>>& t)
    {
        assign(t);
        return *this;
    }

    // construct from another shared tile, this constructor
    // is invoked for reshape operations like `wp.tile_transpose()`
    // or `wp::copy()`
    template <typename OtherT, typename OtherLayout, bool OtherOwner>
    inline CUDA_CALLABLE auto& operator=(const tile_shared_t<OtherT, OtherLayout, OtherOwner>& rhs)
    {
        // check dimensions are compatible
        static_assert(Layout::Size == OtherLayout::Size, "Expected Size == OtherLayout::Size");


        if (Owner) {
            // if the tile owns the data we need to copy
            assign(rhs);
        } else {
            // alias tile directly
            data.ptr = rhs.data.ptr;
            grad.ptr = rhs.grad.ptr;
            initialized = rhs.initialized;
        }

        return *this;
    }

    inline CUDA_CALLABLE auto& operator=(const tile_shared_t& rhs)
    {
        if (Owner) {
            // if the tile owns the data we need to copy
            assign(rhs);
        } else {
            // alias tile directly
            data.ptr = rhs.data.ptr;
            grad.ptr = rhs.grad.ptr;
            initialized = rhs.initialized;
        }

        return *this;
    }

    // assign from a global tile (load)

    template <bool BoundsCheck, bool Aligned>
    inline CUDA_CALLABLE auto& operator=(const tile_global_t<T, typename Layout::Shape, BoundsCheck, Aligned>& t)
    {
        copy_from_global<tile_global_t<T, typename Layout::Shape, BoundsCheck, Aligned>>(t);
        return *this;
    }

    // assign from a constant value
    inline CUDA_CALLABLE auto& operator=(const T& x)
    {
        // sync if we are re-initializing data so that any threads that are still
        // reading from this tile can complete their work, e.g.: if re-assigning
        // to a tile during a dynamic loop
        if (initialized)
            WP_TILE_SYNC();

        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM)
            data(i) = x;

        initialized = true;
        WP_TILE_SYNC();
        return *this;
    }

    // no-init assignment: leave data unchanged - the rvalue side of tile_empty
    inline CUDA_CALLABLE auto& operator=(tile_empty_t) { return *this; }

    // define the += operator which is used during backward pass codegen
    // when returning a register tile from a user defined function
    template <typename OtherLayout> inline CUDA_CALLABLE auto& operator+=(const tile_register_t<T, OtherLayout>& rhs)
    {
        grad_add(rhs);
        return *this;
    }

    inline CUDA_CALLABLE auto& operator+=(const tile_shared_t<T, Layout>& rhs)
    {
        grad_add(rhs);
        return *this;
    }

    // in-place zero
    inline CUDA_CALLABLE void zero()
    {
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM)
            data(i) = T {};

        WP_TILE_SYNC();
    }

    // extract a single tile element to a native type
    inline CUDA_CALLABLE Type extract(const typename Layout::Coord& c) { return data(c); }

    // backward of scalar extraction
    inline CUDA_CALLABLE void adj_extract(const typename Layout::Coord& c, Type adj_ret)
    {
        // since multiple threads may extract the same element
        // we need to accumulate using atomic operations
        tile_adj_atomic_add_value(&grad(c), adj_ret);

        WP_TILE_SYNC();
    }

    // add scalar value onto a single tile element
    inline CUDA_CALLABLE void add_inplace(const typename Layout::Coord& c, const Type& x)
    {
        // since multiple threads may add to the same element
        // we need to accumulate using atomic operations
        tile_atomic_add_value(&data(c), x);

        WP_TILE_SYNC();
    }

    // backward of inplace scalar addition
    inline CUDA_CALLABLE void adj_add_inplace(const typename Layout::Coord& c, Type& adj_x) { adj_x += grad(c); }

    // subtract scalar value from a single tile element
    inline CUDA_CALLABLE void sub_inplace(const typename Layout::Coord& c, const Type& x)
    {
        // since multiple threads may add to the same element
        // we need to accumulate using atomic operations
        tile_atomic_add_value(&data(c), -x);

        WP_TILE_SYNC();
    }

    // backward of inplace scalar subtraction
    inline CUDA_CALLABLE void adj_sub_inplace(const typename Layout::Coord& c, Type& adj_x) { adj_x -= grad(c); }

    // perform AND between a scalar value and a single tile element
    inline CUDA_CALLABLE void bit_and_inplace(const typename Layout::Coord& c, const Type& x)
    {
        // since multiple threads may access the same element
        // we need to access using atomic operations
        wp::atomic_and(&data(c), x);

        WP_TILE_SYNC();
    }

    // backward of inplace scalar AND
    inline CUDA_CALLABLE void adj_bit_and_inplace(const typename Layout::Coord& c, Type& adj_x)
    {
        // nop: integer atomic suppressor (bitwise ops on integer tiles have no gradient)
    }


    // perform OR between a scalar value and a single tile element
    inline CUDA_CALLABLE void bit_or_inplace(const typename Layout::Coord& c, const Type& x)
    {
        // since multiple threads may access the same element
        // we need to access using atomic operations
        wp::atomic_or(&data(c), x);

        WP_TILE_SYNC();
    }

    // backward of inplace scalar OR
    inline CUDA_CALLABLE void adj_bit_or_inplace(const typename Layout::Coord& c, Type& adj_x)
    {
        // nop: integer atomic suppressor (bitwise ops on integer tiles have no gradient)
    }

    // perform XOR between a scalar value and a single tile element
    inline CUDA_CALLABLE void bit_xor_inplace(const typename Layout::Coord& c, const Type& x)
    {
        // since multiple threads may access the same element
        // we need to access using atomic operations
        wp::atomic_xor(&data(c), x);

        WP_TILE_SYNC();
    }

    // backward of inplace scalar XOR
    inline CUDA_CALLABLE void adj_bit_xor_inplace(const typename Layout::Coord& c, Type& adj_x)
    {
        // nop: integer atomic suppressor (bitwise ops on integer tiles have no gradient)
    }

    // copy register tile to shared
    template <typename Tile> inline CUDA_CALLABLE void assign(const Tile& tile)
    {
        if (initialized)
            WP_TILE_SYNC();

        WP_PRAGMA_UNROLL
        for (int i = 0; i < Tile::Layout::NumRegs; ++i) {
            const int linear = Tile::Layout::linear_from_register(i);

            // handle case where tile size is not
            // aligned to block dimensions
            if (!Tile::Layout::valid(linear))
                break;

            data(linear) = tile.data[i];
        }

        initialized = true;
        WP_TILE_SYNC();
    }

    // shared tile deep copy
    template <typename OtherT, typename OtherLayout, bool OtherOwner>
    inline CUDA_CALLABLE void assign(const tile_shared_t<OtherT, OtherLayout, OtherOwner>& tile)
    {
        // check dimensions are compatible
        static_assert(Layout::Size == OtherLayout::Size, "Expected Size == OtherLayout::Size");

        if (initialized)
            WP_TILE_SYNC();

        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
            auto c = Layout::coord_from_linear(i);
            data(c) = tile.data(c);
        }

        initialized = true;
        WP_TILE_SYNC();
    }

    // in-place gradient zero
    inline CUDA_CALLABLE void grad_zero()
    {
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM)
            grad(i) = T {};

        WP_TILE_SYNC();
    }


    // accumulate gradients onto this tile
    template <typename Tile> inline CUDA_CALLABLE void grad_add(const Tile& tile)
    {
        WP_PRAGMA_UNROLL
        for (int i = 0; i < Tile::Layout::NumRegs; ++i) {
            const int linear = Tile::Layout::linear_from_register(i);

            // handle case where tile size is not
            // aligned to block dimensions
            if (!Tile::Layout::valid(linear))
                break;

            // if the destination layout is unique (no broadcast dimensions)
            // then we can use regular non-atomic accmulation
            if constexpr (Layout::Unique)
                grad(linear) += tile.data[i];
            else
                // use shared memory atomics to accumulate gradients
                // since for broadcast tiles (e.g.: a bias vector) multiple incoming threads
                // may map to a single location in shared memory
                // Convert contributions to this tile's gradient dtype before accumulation.
                tile_adj_atomic_add_value(&grad(linear), T(tile.data[i]));
        }

        WP_TILE_SYNC();
    }

    // accumulate gradients onto this tile from another shared tile
    inline CUDA_CALLABLE void grad_add(const tile_shared_t<T, Layout>& tile)
    {
        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
            auto c = Layout::coord_from_linear(i);
            grad(c) += tile.grad(c);
        }

        WP_TILE_SYNC();
    }

    // accumulate gradient onto this tile from a global array
    inline CUDA_CALLABLE void grad_add(const tile_global_t<T, typename Layout::Shape>& global)
    {
        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
            auto c = Layout::coord_from_linear(i);
            T g = global.load_grad(c);

            if constexpr (Layout::Unique) {
                // if the destination layout is unique (no broadcast dimensions)
                // then we can use regular non-atomic accumulation
                grad(c) += g;
            } else {
                // use shared memory atomics to accumulate gradients
                // since for broadcast tiles (e.g.: a bias vector) multiple incoming threads
                // may map to a single location in shared memory
                tile_adj_atomic_add_value(&grad(c), g);
            }
        }

        WP_TILE_SYNC();
    }

    // zero the gradient in a global array for the elements covered by this tile
    template <typename Global> inline CUDA_CALLABLE void grad_zero_global(const Global& global)
    {
        WP_PRAGMA_UNROLL
        for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
            auto c = Layout::coord_from_linear(i);
            int64_t idx;
            if (global.index(c, idx))
                global.data.grad[idx] = T();
        }

        WP_TILE_SYNC();
    }

    // copy shared tile to register
    inline CUDA_CALLABLE auto grad_to_register()
    {
        using Tile = tile_register_t<T, tile_layout_register_t<typename Layout::Shape>>;
        Tile out;

        WP_PRAGMA_UNROLL
        for (int i = 0; i < Tile::Layout::NumRegs; ++i) {
            const int linear = Tile::Layout::linear_from_register(i);
            out(i) = Tile::Layout::valid(linear) ? grad(linear) : T {};
        }

        return out;
    }

    // copy shared tile to register
    inline CUDA_CALLABLE auto copy_to_register() const
    {

        auto out = tile_register_like(this);

        using Layout = typename decltype(out)::Layout;

        WP_PRAGMA_UNROLL
        for (int i = 0; i < Layout::NumRegs; ++i) {
            const int linear = Layout::linear_from_register(i);

            if (!Layout::valid(linear))
                break;

            out(i) = data(linear);
        }

        return out;
    }

    // Store a tile from shared memory to global memory.
    // Same three CUDA paths as copy_from_global; CPU always uses the scalar path.
    template <typename Global> inline CUDA_CALLABLE void copy_to_global(const Global& dest)
    {

#if defined(__CUDA_ARCH__)
        if constexpr (Layout::Shape::N >= 2) {
            using Check = tile_vectorized_check_t<T, typename Layout::Shape>;

            if constexpr (Global::is_aligned) {
                Check::validate_aligned_compile_time();
                static_assert(
                    Layout::Dense,
                    "aligned=True requires dense shared layout (not transposed, broadcast, or a non-contiguous view)"
                );
            }

            if constexpr (Check::size_aligned && Layout::Dense) {
                int64_t base_bytes = 0;
                bool do_vectorized = false;

                if constexpr (Global::is_aligned) {
                    tile_coord_t<Layout::Shape::N> zero_coord {};
                    base_bytes = dest.byte_offset_from_coord(zero_coord);
                    Check::validate_aligned_runtime(dest, base_bytes);
                    do_vectorized = true;
                } else {
                    do_vectorized = Check::tile_can_vectorize(dest, base_bytes);
                }

                if (do_vectorized) {
                    char* dest_bytes = reinterpret_cast<char*>(dest.data.data) + base_bytes;
                    float4* dest128 = reinterpret_cast<float4*>(dest_bytes);
                    assert(((uint64_t)data.ptr) % sizeof(float4) == 0 && "shared tile pointer not 16-byte aligned");
                    const float4* src128 = reinterpret_cast<const float4*>(data.ptr);

                    using F4Layout
                        = tile_layout_strided_t<typename tile_shape_f4<typename Layout::Shape, (int)sizeof(T)>::type>;

                    WP_TILE_COPY_FOR(F4Layout::Size, !Global::is_aligned)
                    {
                        auto c = F4Layout::coord_from_linear(i);
                        int global_idx = c[Layout::Shape::N - 1];
                        WP_PRAGMA_UNROLL
                        for (int d = 0; d < Layout::Shape::N - 1; ++d) {
                            global_idx += (dest.data.strides[d] / (int)sizeof(float4)) * c[d];
                        }
                        dest128[global_idx] = src128[i];
                    }
                    WP_TILE_COPY_END

                    return;
                }
            }
        }

        // Coalesced byte-copy store: threads write contiguous floats for perfect
        // memory coalescing. Only for large element types (>16 bytes) where the
        // scalar path's per-element stores stride across multiple cache lines.
        // Small types are already naturally coalesced in the scalar path, and the
        // runtime eligibility checks add overhead that exceeds any benefit.
        if constexpr (
            sizeof(T) > sizeof(float4) && Layout::Dense && (Layout::Size * (int)sizeof(T)) % (int)sizeof(float) == 0
        ) {
            static_assert(
                sizeof(T) % sizeof(float) == 0,
                "Coalesced byte-copy requires sizeof(T) to be a multiple of sizeof(float)"
            );
            constexpr int total_bytes = Layout::Size * (int)sizeof(T);
            constexpr int num_floats = total_bytes / (int)sizeof(float);

            if (tile_can_coalesce<T, typename Layout::Shape>(dest)) {
                int64_t base_bytes = 0;
                for (int d = 0; d < Layout::Shape::N; ++d)
                    base_bytes += int64_t(dest.offset[d]) * dest.data.strides[d];

                float* dst = reinterpret_cast<float*>(reinterpret_cast<char*>(dest.data.data) + base_bytes);
                const float* src = reinterpret_cast<const float*>(data.ptr);

                for (int i = WP_TILE_THREAD_IDX; i < num_floats; i += WP_TILE_BLOCK_DIM)
                    dst[i] = src[i];

                return;
            }
        }

#endif  // defined(__CUDA_ARCH__)

        // Scalar path: element-by-element, handles non-contiguous arrays,
        // transposed shared tiles, and partial tiles with OOB skipping.
        {
            using Shape = typename Layout::Shape;

            if constexpr (Shape::N == 1) {
                const int byte_stride = dest.data.strides[0];
                const int64_t base_bytes = int64_t(dest.offset[0]) * byte_stride;

                WP_TILE_COPY_FOR(Layout::Size, false)
                {
                    bool valid = true;
                    if constexpr (Global::bounds_check) {
                        if (dest.offset[0] + i >= dest.data.shape[0])
                            valid = false;
                    }

                    if (valid)
                        *reinterpret_cast<T*>(
                            reinterpret_cast<char*>(dest.data.data) + base_bytes + i * int64_t(byte_stride)
                        ) = data(i);
                }
                WP_TILE_COPY_END
            } else {
                using Iter = tile_coord_iter_t<Shape>;
                Iter iter;
                if (WP_TILE_THREAD_IDX < Layout::Size)
                    iter.init(Layout::coord_from_linear(WP_TILE_THREAD_IDX), dest.data.strides, dest.offset.indices);

                WP_PRAGMA_UNROLL
                for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
                    bool valid = true;
                    if constexpr (Global::bounds_check) {
                        WP_PRAGMA_UNROLL
                        for (int d = 0; d < Shape::N; ++d) {
                            if (dest.offset[d] + iter.coord[d] >= dest.data.shape[d])
                                valid = false;
                        }
                    }

                    if (valid)
                        *reinterpret_cast<T*>(reinterpret_cast<char*>(dest.data.data) + iter.byte_offset) = data(i);
                    iter.advance(WP_TILE_BLOCK_DIM);
                }
            }
        }
    }

    // Load a tile from global memory into shared memory.
    //
    // Single-lane CPU execution (WP_TILE_BLOCK_DIM == 1) loads one row at a time
    // with independent per-element addresses, which LLVM may vectorize.
    // Cooperative CPU execution uses the scalar fallback (path 3). CUDA execution
    // attempts three paths in order:
    //
    //   1. Vectorized float4 (2D+ only)
    //      Reinterprets both global and shared memory as float4 arrays for 128-bit
    //      wide loads. Requires float4-aligned last dimension, contiguous array,
    //      aligned base address, tile in-bounds, and non-transposed shared layout.
    //      Gated on N >= 2 because 1D tiles see no benefit (the scalar flat-stride
    //      path is already optimal, and including vectorization templates in the 1D
    //      compilation unit degrades NVRTC's optimization of the scalar path).
    //
    //   2. Coalesced byte-copy (large element types only, sizeof(T) > 16)
    //      Copies raw bytes as float* with thread-striped access for perfect memory
    //      coalescing. Avoids the scalar path's per-element strided access pattern
    //      which causes cache line waste for large types like mat33/mat44/mat66.
    //      Requires contiguous array, tile in-bounds, tile spans full inner dims,
    //      and non-transposed shared layout.
    //
    //   3. Scalar fallback
    //      Per-element loads with bounds-checked zero-padding for OOB elements.
    //      Handles non-contiguous arrays, partial tiles, transposed layouts, and
    //      cooperative CPU execution. Uses flat byte-offset indexing for 1D,
    //      incremental coordinate iteration (tile_coord_iter_t) for N-D.
    //
    template <typename Global> inline CUDA_CALLABLE void copy_from_global(const Global& src)
    {
        if (initialized)
            WP_TILE_SYNC();

#if !defined(__CUDA_ARCH__)
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            // Independent addresses let LLVM vectorize CPU loads without the
            // coordinate dependencies carried by the cooperative iterator.
            using Shape = typename Layout::Shape;
            constexpr int last = Shape::N - 1;
            constexpr int width = Shape::dim(last);
            for (int row = 0; row < Layout::Size; row += width) {
                auto c = Layout::coord_from_linear(row);
                bool valid = true;
                if constexpr (Global::bounds_check) {
                    for (int d = 0; d < last; ++d) {
                        if (src.offset[d] + c[d] >= src.data.shape[d])
                            valid = false;
                    }
                }
                const int64_t base = src.byte_offset_from_coord(c);
                for (int col = 0; col < width; ++col) {
                    c[last] = col;
                    bool element_valid = valid;
                    if constexpr (Global::bounds_check)
                        element_valid = element_valid && src.offset[last] + col < src.data.shape[last];
                    data(c) = element_valid ? *reinterpret_cast<const T*>(
                                                  reinterpret_cast<const char*>(src.data.data) + base
                                                  + int64_t(col) * src.data.strides[last]
                                              )
                                            : T {};
                }
            }
            initialized = true;
            return;
        }
#endif

#if defined(__CUDA_ARCH__)
        if constexpr (Layout::Shape::N >= 2) {
            using Check = tile_vectorized_check_t<T, typename Layout::Shape>;

            if constexpr (Global::is_aligned) {
                Check::validate_aligned_compile_time();
                static_assert(
                    Layout::Dense,
                    "aligned=True requires dense shared layout (not transposed, broadcast, or a non-contiguous view)"
                );
            }

            if constexpr (Check::size_aligned && Layout::Dense) {
                int64_t base_bytes = 0;
                bool do_vectorized = false;

                if constexpr (Global::is_aligned) {
                    tile_coord_t<Layout::Shape::N> zero_coord {};
                    base_bytes = src.byte_offset_from_coord(zero_coord);
                    Check::validate_aligned_runtime(src, base_bytes);
                    do_vectorized = true;
                } else {
                    do_vectorized = Check::tile_can_vectorize(src, base_bytes);
                }

                if (do_vectorized) {
                    const char* src_bytes = reinterpret_cast<const char*>(src.data.data) + base_bytes;
                    const float4* src128 = reinterpret_cast<const float4*>(src_bytes);
                    assert(((uint64_t)data.ptr) % sizeof(float4) == 0 && "shared tile pointer not 16-byte aligned");
                    float4* dest128 = reinterpret_cast<float4*>(data.ptr);

                    using F4Layout
                        = tile_layout_strided_t<typename tile_shape_f4<typename Layout::Shape, (int)sizeof(T)>::type>;

                    WP_TILE_COPY_FOR(F4Layout::Size, !Global::is_aligned)
                    {
                        auto c = F4Layout::coord_from_linear(i);
                        int global_idx = c[Layout::Shape::N - 1];
                        WP_PRAGMA_UNROLL
                        for (int d = 0; d < Layout::Shape::N - 1; ++d) {
                            global_idx += (src.data.strides[d] / (int)sizeof(float4)) * c[d];
                        }
                        dest128[i] = src128[global_idx];
                    }
                    WP_TILE_COPY_END

                    initialized = true;
                    WP_TILE_SYNC();
                    return;
                }
            }
        }

        // Coalesced byte-copy load: threads load contiguous floats for perfect
        // memory coalescing. Only for large element types (>16 bytes) where the
        // scalar path's per-element loads stride across multiple cache lines.
        // Small types are already naturally coalesced in the scalar path.
        if constexpr (
            sizeof(T) > sizeof(float4) && Layout::Dense && (Layout::Size * (int)sizeof(T)) % (int)sizeof(float) == 0
        ) {
            static_assert(
                sizeof(T) % sizeof(float) == 0,
                "Coalesced byte-copy requires sizeof(T) to be a multiple of sizeof(float)"
            );
            constexpr int total_bytes = Layout::Size * (int)sizeof(T);
            constexpr int num_floats = total_bytes / (int)sizeof(float);

            if (tile_can_coalesce<T, typename Layout::Shape>(src)) {
                int64_t base_bytes = 0;
                for (int d = 0; d < Layout::Shape::N; ++d)
                    base_bytes += int64_t(src.offset[d]) * src.data.strides[d];

                const float* gsrc
                    = reinterpret_cast<const float*>(reinterpret_cast<const char*>(src.data.data) + base_bytes);
                float* dst = reinterpret_cast<float*>(data.ptr);

                for (int i = WP_TILE_THREAD_IDX; i < num_floats; i += WP_TILE_BLOCK_DIM)
                    dst[i] = gsrc[i];

                initialized = true;
                WP_TILE_SYNC();
                return;
            }
        }

#endif  // defined(__CUDA_ARCH__)

        // Scalar path: element-by-element, handles non-contiguous arrays and
        // partial tiles with out-of-bounds zero-padding.
        {
            using Shape = typename Layout::Shape;

            if constexpr (Shape::N == 1) {
                const int byte_stride = src.data.strides[0];
                const int64_t base_bytes = int64_t(src.offset[0]) * byte_stride;

                WP_TILE_COPY_FOR(Layout::Size, false)
                {
                    bool valid = true;
                    if constexpr (Global::bounds_check) {
                        if (src.offset[0] + i >= src.data.shape[0])
                            valid = false;
                    }

                    data(i) = valid
                        ? *reinterpret_cast<const T*>(
                              reinterpret_cast<const char*>(src.data.data) + base_bytes + i * int64_t(byte_stride)
                          )
                        : T {};
                }
                WP_TILE_COPY_END
            } else {
                using Iter = tile_coord_iter_t<Shape>;
                Iter iter;
                if (WP_TILE_THREAD_IDX < Layout::Size)
                    iter.init(Layout::coord_from_linear(WP_TILE_THREAD_IDX), src.data.strides, src.offset.indices);

                WP_PRAGMA_UNROLL
                for (int i = WP_TILE_THREAD_IDX; i < Layout::Size; i += WP_TILE_BLOCK_DIM) {
                    bool valid = true;
                    if constexpr (Global::bounds_check) {
                        WP_PRAGMA_UNROLL
                        for (int d = 0; d < Shape::N; ++d) {
                            if (src.offset[d] + iter.coord[d] >= src.data.shape[d])
                                valid = false;
                        }
                    }

                    data(i) = valid
                        ? *reinterpret_cast<const T*>(reinterpret_cast<const char*>(src.data.data) + iter.byte_offset)
                        : T {};
                    iter.advance(WP_TILE_BLOCK_DIM);
                }
            }
        }

        initialized = true;
        WP_TILE_SYNC();
    }

    template <typename Global> inline CUDA_CALLABLE auto atomic_add(Global& dest)
    {
        return copy_to_register().atomic_add(dest);
    }

    template <typename Global> inline CUDA_CALLABLE auto atomic_add_grad(Global& dest)
    {
        return grad_to_register().atomic_add_grad(dest);
    }

    // overload for integral types
    inline CUDA_CALLABLE void print_value(int x) const { printf("%d", x); }

    // overload for floating point types
    template <typename ValueType> inline CUDA_CALLABLE void print_value(ValueType x) const { printf("%g", x); }

    template <int Level = 0> inline CUDA_CALLABLE void print_values(const Storage& storage, int index = 0) const
    {
        using Shape = typename Layout::Shape;

        if constexpr (Level < Shape::N) {
            if constexpr (Level == Shape::N - 1) {
                // Special handling for 1D case
                printf("[");
                for (int i = 0; i < Shape::dim(Level); ++i) {
                    print_value(storage(index + i));

                    if (i < Shape::dim(Level) - 1) {
                        printf(" ");
                    }
                }
                printf("]");
            } else if constexpr (Level == Shape::N - 2) {
                // Special handling for 2D case
                printf("[");
                for (int i = 0; i < Shape::dim(Level); ++i) {
                    printf("[");
                    for (int j = 0; j < Shape::dim(Level + 1); ++j) {
                        print_value(storage(index));

                        if (j < Shape::dim(Level + 1) - 1) {
                            printf(" ");
                        }

                        ++index;
                    }

                    printf("]");

                    // next row
                    if (i < Shape::dim(Level) - 1) {
                        printf("\n");

                        // indent next row
                        for (int i = 0; i <= Shape::N - 2; ++i)
                            printf(" ");
                    }
                }
                printf("]");
            } else {
                printf("[");
                for (int i = 0; i < Shape::dim(Level); ++i) {
                    print_values<Level + 1>(storage, index + i * Shape::dim(Level));
                    if (i < Shape::dim(Level) - 1) {
                        printf("\n\n");

                        // indent next row
                        for (int i = 0; i <= Level; ++i)
                            printf(" ");
                    }
                }
                printf("]");
            }
        }
    }

    inline CUDA_CALLABLE void print(bool reverse = false) const
    {
        if (WP_TILE_THREAD_IDX != 0)
            return;

        if (reverse)
            print_values(grad);
        else
            print_values(data);

        printf(" = tile(shape=(");
        for (int i = 0; i < Layout::Shape::N; ++i) {
            printf("%d", Layout::Shape::dim(i));
            if (i != Layout::Shape::N - 1)
                printf(",");
        }

        printf("), storage=shared)\n");
    }
};


template <typename T, typename L> inline CUDA_CALLABLE void tile_register_t<T, L>::print_from_shared(T* smem) const
{
    tile_shared_t<T, tile_layout_strided_t<typename L::Shape>, false> scratch(smem, nullptr);

    scratch.assign(*this);

    WP_TILE_SYNC();

    if (WP_TILE_THREAD_IDX == 0) {
        scratch.print_values(scratch.data, 0);

        printf(" = tile(shape=(");
        for (int i = 0; i < L::Shape::N; ++i) {
            printf("%d", L::Shape::dim(i));
            if (i != L::Shape::N - 1)
                printf(",");
        }

        printf("), storage=register)\n");
    }

    WP_TILE_SYNC();
}

template <typename T, typename L> CUDA_CALLABLE void tile_register_t<T, L>::print() const
{
    // Create a temporary shared tile so that we can print it deterministically.
#if defined(__CUDA_ARCH__)
    __shared__ T smem[L::Size];
    print_from_shared(smem);
#else
    if constexpr (WP_TILE_BLOCK_DIM == 1) {
        // Preserve the legacy one-lane path without using the shared allocator.
        T smem[L::Size];
        print_from_shared(smem);
    } else {
        // Register-tile elements are distributed across fibers, so all lanes
        // must populate the same temporary tile before lane 0 prints it.
        wp_block_shared<T[L::Size]> smem_holder;
        print_from_shared(*smem_holder);
    }
#endif
}

// print entry points
template <typename T, typename L> inline CUDA_CALLABLE void print(const tile_register_t<T, L>& t) { t.print(); }

template <typename T, typename L>
inline CUDA_CALLABLE void adj_print(const tile_register_t<T, L>& t, const tile_register_t<T, L>& a)
{
    a.print();
}

template <typename T, typename L, bool Owner> inline CUDA_CALLABLE void print(const tile_shared_t<T, L, Owner>& t)
{
    t.print();
}

template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE void adj_print(const tile_shared_t<T, L, Owner>& t, const tile_shared_t<T, L, Owner>& a)
{
    a.print(true);
}

template <typename T, typename L, bool O> inline CUDA_CALLABLE int len(const tile_shared_t<T, L, O>& t)
{
    return L::Shape::dim(0);
}

template <typename T, typename L> inline CUDA_CALLABLE int len(const tile_register_t<T, L>& t)
{
    return L::Shape::dim(0);
}

// where specialization for register/shared tiles
template <typename C, typename T, typename LRegister, typename LShared, bool Owner>
inline CUDA_CALLABLE auto
where(const C& cond, const tile_register_t<T, LRegister>& a, const tile_shared_t<T, LShared, Owner>& b)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    return (!!cond) ? a : b.copy_to_register();
}

template <typename C, typename T, typename LRegister, typename LShared, bool Owner>
inline CUDA_CALLABLE auto
where(const C& cond, const tile_shared_t<T, LShared, Owner>& a, const tile_register_t<T, LRegister>& b)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    return (!!cond) ? a.copy_to_register() : b;
}

template <typename C, typename T, typename L, bool Owner>
inline CUDA_CALLABLE auto where(const C& cond, const tile_shared_t<T, L, Owner>& a, const tile_shared_t<T, L, Owner>& b)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    return (!!cond) ? tile_shared_t<T, L, false>(a.data.ptr, a.grad.ptr)
                    : tile_shared_t<T, L, false>(b.data.ptr, b.grad.ptr);
}

template <typename C, typename T, typename L, bool LOwner, bool ROwner>
inline CUDA_CALLABLE auto
where(const C& cond, const tile_shared_t<T, L, LOwner>& a, const tile_shared_t<T, L, ROwner>& b)
{
    // The double NOT operator !! casts to bool without compiler warnings.
    return (!!cond) ? tile_shared_t<T, L, false>(a.data.ptr, a.grad.ptr)
                    : tile_shared_t<T, L, false>(b.data.ptr, b.grad.ptr);
}

// adj_where same as in builtin.h

// copy specialization for shared tiles, the lvalue this gets assigned to is owning, thus, this invokes the copy assign
// path
template <typename T, typename L, bool Owner> inline CUDA_CALLABLE auto copy(const tile_shared_t<T, L, Owner>& t)
{
    return tile_shared_t<T, L, false>(t.data.ptr, t.grad.ptr);
}

template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE void adj_copy(
    const tile_shared_t<T, L, Owner>& src, tile_shared_t<T, L, Owner>& adj_src, tile_shared_t<T, L, Owner>& adj_dest
)
{
    adj_src += adj_dest;
    adj_dest.grad_zero();
}

// ---------------------------------------------------------------------------
// Direct element access helpers — read/write tile elements without copying
// to intermediate register tiles.  Dispatched at compile time by tile type.
// ---------------------------------------------------------------------------

// Read one element from a register tile (indexed by register slot).
template <typename T, typename L>
inline CUDA_CALLABLE T tile_read(const tile_register_t<T, L>& tile, int reg, int /*linear*/)
{
    return tile.data[reg];
}

// Read one element from a shared tile (indexed by linear position).
template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE T tile_read(const tile_shared_t<T, L, Owner>& tile, int /*reg*/, int linear)
{
    return tile.data(linear);
}

// Add a value to one element of a register tile.
template <typename T, typename L>
inline CUDA_CALLABLE void tile_add(tile_register_t<T, L>& tile, int reg, int /*linear*/, T val)
{
    tile.data[reg] += val;
}

// Add a value to one element of a shared tile.
template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE void tile_add(tile_shared_t<T, L, Owner>& tile, int /*reg*/, int linear, T val)
{
    if constexpr (L::Unique)
        tile.data(linear) += val;
    else
        tile_atomic_add_value(&tile.data(linear), val);
}

// ---------------------------------------------------------------------------

// helpers to allocate shared tiles
template <typename T, typename Shape, typename Strides, bool RequiresGrad> inline CUDA_CALLABLE auto tile_alloc_empty()
{
    constexpr int size = Shape::size();
    T* data = (T*)tile_shared_storage_t::alloc(size * sizeof(T));
    T* grad = nullptr;

#if FP_CHECK

    // initialize tile to quiet nan
    uint32_t qnanbits = 0x7FC00000;
    float qnan;
    memcpy(&qnan, &qnanbits, sizeof(qnan));

    for (int i = WP_TILE_THREAD_IDX; i < size; i += WP_TILE_BLOCK_DIM)
        data[i] = T(qnan);

    WP_TILE_SYNC();

#endif  // FP_CHECK


    if (RequiresGrad) {
        grad = (T*)tile_shared_storage_t::alloc(size * sizeof(T));

        for (int i = WP_TILE_THREAD_IDX; i < size; i += WP_TILE_BLOCK_DIM)
            grad[i] = T {};

        WP_TILE_SYNC();
    }

    return tile_shared_t<T, tile_layout_strided_t<Shape, Strides>>(data, grad);
}


//-----------------------------------------------------------------------------------------------------
// High level entry points for each op (correspond to one Warp builtin)

// construct a tile from a local SIMT value (one per-thread)
template <typename T> inline CUDA_CALLABLE auto tile(const T& x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<WP_TILE_BLOCK_DIM>>> result;

    using Layout = typename decltype(result)::Layout;
    static_assert(Layout::NumRegs == 1, "Expected Layout::NumRegs == 1");

    result.data[0] = x;
    return result;
}

// overload for constructing a tile from a per-thread vector
template <typename T, unsigned Length> inline CUDA_CALLABLE auto tile(const wp::vec_t<Length, T>& x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<Length, WP_TILE_BLOCK_DIM>>> result;

    using Layout = typename decltype(result)::Layout;
    static_assert(Layout::NumRegs == Length, "Expected Layout::NumRegs == Length");

    for (unsigned i = 0; i < Length; ++i)
        result.data[i] = x[i];

    return result;
}

// overload for constructing a tile from a per-thread matrix
template <unsigned Rows, unsigned Cols, typename T> inline CUDA_CALLABLE auto tile(const wp::mat_t<Rows, Cols, T>& x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<Rows, Cols, WP_TILE_BLOCK_DIM>>> result;

    using Layout = typename decltype(result)::Layout;
    static_assert(Layout::NumRegs == Rows * Cols, "Expected Layout::NumRegs == Rows*Cols");

    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            result.data[i * Cols + j] = x.data[i][j];

    return result;
}

// it is sufficient to use a single adjoint for all tile overload funcs
// it is also necessary, because we don't provide a dispatch_func for adjoint calls
// so the compiler will default to choosing based on argument types
template <typename T, typename AdjTile> inline CUDA_CALLABLE void adj_tile(const T& x, T& adj_x, AdjTile& adj_ret)
{
    static_assert(
        AdjTile::Layout::Shape::dim(AdjTile::Layout::Shape::N - 1) == WP_TILE_BLOCK_DIM,
        "Expected AdjTile::Layout::Shape::dim(AdjTile::Layout::Shape::N - 1) == WP_TILE_BLOCK_DIM"
    );

    auto adj_reg = adj_ret.copy_to_register();

    if constexpr (AdjTile::Layout::Shape::N == 1) {
        adj_x += adj_reg.data[0];
    } else if constexpr (AdjTile::Layout::Shape::N == 2) {
        for (unsigned i = 0; i < AdjTile::Layout::Shape::dim(0); ++i)
            adj_x[i] += adj_reg.data[i];
    } else if constexpr (AdjTile::Layout::Shape::N == 3) {
        for (unsigned i = 0; i < AdjTile::Layout::Shape::dim(0); ++i)
            for (unsigned j = 0; j < AdjTile::Layout::Shape::dim(1); ++j)
                adj_x.data[i][j] += adj_reg.data[i * AdjTile::Layout::Shape::dim(1) + j];
    }
}


template <typename Tile> inline CUDA_CALLABLE auto untile(Tile& tile)
{
    // code-gen should have set the tile to
    // have exactly the block dimension so
    // there is exactly one value per-thread
    auto reg = tile.copy_to_register();

    constexpr int N = Tile::Layout::Shape::N;

    // scalar case
    if constexpr (N == 1) {
        return reg.data[0];
    }

    // vector case
    if constexpr (N == 2) {
        constexpr int Length = Tile::Layout::Shape::dim(0);
        wp::vec_t<Length, typename Tile::Type> v;
        for (int i = 0; i < Length; ++i)
            v[i] = reg.data[i];

        return v;
    }

    // matrix case
    if constexpr (N == 3) {
        constexpr int Rows = Tile::Layout::Shape::dim(0);
        constexpr int Cols = Tile::Layout::Shape::dim(1);
        wp::mat_t<Rows, Cols, typename Tile::Type> m;
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j)
                m.data[i][j] = reg.data[i * Cols + j];

        return m;
    }
}

template <typename Tile, typename Value>
inline CUDA_CALLABLE void adj_untile(Tile& tile, Tile& adj_tile, Value& adj_ret)
{
    auto adj = adj_tile.copy_to_register();

    constexpr int N = Tile::Layout::Shape::N;

    // scalar case
    if constexpr (N == 1) {
        adj.data[0] += adj_ret;
    }

    // vector case
    if constexpr (N == 2) {
        constexpr int Length = Tile::Layout::Shape::dim(0);
        for (int i = 0; i < Length; ++i)
            adj.data[i] += adj_ret[i];
    }

    // matrix case
    if constexpr (N == 3) {
        constexpr int Rows = Tile::Layout::Shape::dim(0);
        constexpr int Cols = Tile::Layout::Shape::dim(1);
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j)
                adj.data[i * Cols + j] += adj_ret.data[i][j];
    }

    adj_tile.assign(adj);
}

// zero initialized tile
template <typename T, unsigned... Shape> inline CUDA_CALLABLE auto tile_zeros()
{
    // tile variable assignment operator will handle initialization (since lhs could be shared/register tile)
    return T {};
}

// uninitialized tile
template <typename T, unsigned... Shape> inline CUDA_CALLABLE auto tile_empty()
{
    // tile variable assignment operator will route to operator=(tile_empty_t),
    // leaving the LHS uninitialized. Caller is responsible for overwriting
    // every element before any read - matches np.empty semantics.
    return tile_empty_t {};
}

// one-initialized tile
template <typename T, unsigned... Shape> inline CUDA_CALLABLE auto tile_ones()
{
    // tile variable assignment operator will handle initialization (since lhs could be shared/register tile)
    return T(1);
}

// value-initialized tile
template <typename T, unsigned... Shape> inline CUDA_CALLABLE auto tile_full(T x)
{
    // tile variable assignment operator will handle initialization (since lhs could be shared/register tile)
    return x;
}

// tile initialized from a specific thread's value (broadcasts value from thread_idx to all threads)
template <typename T, unsigned... Shape> inline CUDA_CALLABLE auto tile_from_thread(T value, int thread_idx)
{
#if defined(__CUDA_ARCH__)
    assert(thread_idx >= 0 && thread_idx < blockDim.x);

    // Use a single shared memory element for the broadcast
    __shared__ T scratch;

    // Sync before writing to scratch (in case it was used by a previous operation)
    WP_TILE_SYNC();

    // The designated thread writes its value to shared memory
    if (WP_TILE_THREAD_IDX == thread_idx) {
        scratch = value;
    }

    // Sync to ensure the write is visible to all threads
    WP_TILE_SYNC();

    // All threads read the broadcast value
    // tile variable assignment operator will handle initialization (since lhs could be shared/register tile)
    return scratch;
#else
    assert(thread_idx >= 0 && thread_idx < WP_TILE_BLOCK_DIM);

    if constexpr (WP_TILE_BLOCK_DIM == 1) {
        return value;
    } else {
        wp_block_shared<T> scratch_holder;
        T& scratch = *scratch_holder;

        WP_TILE_SYNC();
        if (WP_TILE_THREAD_IDX == thread_idx)
            scratch = value;
        WP_TILE_SYNC();
        T result = scratch;
        WP_TILE_SYNC();
        return result;
    }
#endif
}

// tile initialized with random integers
template <unsigned... Shape> inline CUDA_CALLABLE auto tile_randi(uint32 rng)
{
    auto out = tile_register_t<int, tile_layout_register_t<tile_shape_t<Shape...>>>();

    using Layout = typename decltype(out)::Layout;

    uint32 rng_tid = rand_pcg(uint32(WP_TILE_THREAD_IDX) + rng);

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        // handle case where tile size is not
        // aligned to block dimensions
        if (!Layout::valid(linear))
            break;

        out.data[i] = randi(rng_tid);
    }

    return out;
}

// tile initialized with random integers in range [min, max)
template <unsigned... Shape> inline CUDA_CALLABLE auto tile_randi(uint32 rng, int min, int max)
{
    auto out = tile_register_t<int, tile_layout_register_t<tile_shape_t<Shape...>>>();

    using Layout = typename decltype(out)::Layout;

    uint32 rng_tid = rand_pcg(uint32(WP_TILE_THREAD_IDX) + rng);

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        // handle case where tile size is not
        // aligned to block dimensions
        if (!Layout::valid(linear))
            break;

        out.data[i] = randi(rng_tid, min, max);
    }

    return out;
}

// tile initialized with random floats in range [0, 1)
template <unsigned... Shape> inline CUDA_CALLABLE auto tile_randf(uint32 rng)
{
    auto out = tile_register_t<float32, tile_layout_register_t<tile_shape_t<Shape...>>>();

    using Layout = typename decltype(out)::Layout;

    uint32 rng_tid = rand_pcg(uint32(WP_TILE_THREAD_IDX) + rng);

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        // handle case where tile size is not
        // aligned to block dimensions
        if (!Layout::valid(linear))
            break;

        out.data[i] = randf(rng_tid);
    }

    return out;
}

// tile initialized with random floats in range [min, max)
template <unsigned... Shape> inline CUDA_CALLABLE auto tile_randf(uint32 rng, float min, float max)
{
    auto out = tile_register_t<float32, tile_layout_register_t<tile_shape_t<Shape...>>>();

    using Layout = typename decltype(out)::Layout;

    uint32 rng_tid = rand_pcg(uint32(WP_TILE_THREAD_IDX) + rng);

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        // handle case where tile size is not
        // aligned to block dimensions
        if (!Layout::valid(linear))
            break;

        out.data[i] = randf(rng_tid, min, max);
    }

    return out;
}

// tile with evenly spaced values
template <typename T, int Len> inline CUDA_CALLABLE auto tile_arange(T start, T stop, T step)
{
    auto out = tile_register<T, Len>();

    using Layout = typename decltype(out)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        // handle case where tile size is not
        // aligned to block dimensions
        if (!Layout::valid(linear))
            break;

        out.data[i] = start + linear * step;
    }

    return out;
}

template <typename T, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_arange(T start, T stop, T step, T& adj_start, T& adj_stop, T& adj_step, AdjTile& adj_ret)
{
    // MISSINGADJOINT: output[i] = start + i*step, so adj_start += sum(adj_ret) and adj_step +=
    // sum(i * adj_ret[i]); stop is non-differentiable
}

// entry point for load operations, these just return a reference to a global memory array + coordinate
// Aligned: when true, indicates caller guarantees 16-byte alignment and full tile bounds (skips runtime checks)
template <typename T, bool BoundsCheck, bool Aligned, unsigned... Shape, typename... Offset>
inline CUDA_CALLABLE auto tile_load(array_t<T>& src, Offset... offset)
{
    return tile_global_t<T, tile_shape_t<Shape...>, BoundsCheck, Aligned>(src, tile_coord(offset...));
}

// used for indexed loads and stores
template <typename T, typename IndicesTile, typename Coord>
inline CUDA_CALLABLE bool
compute_index(array_t<T>& src, IndicesTile& indices, int axis, Coord offset, Coord c, int64_t& out)
{
    // Byte total can exceed 2 GiB; accumulate in 64-bit.
    int64_t byte_index = 0;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Coord::size(); ++i) {
        if (i == axis) {
            // global = offset_coord + index_mapped_coord
            int index_along_axis = offset[i] + indices.data(c[i]);

            // out of bounds on either side predicates to zero, so a -1 index
            // acts as a padding sentinel (no physical zero row required)
            if (index_along_axis < 0 || index_along_axis >= src.shape[i])
                return false;
            else
                byte_index += int64_t(src.strides[i]) * index_along_axis;
        } else {
            // global = offset_coord + coord
            int g = offset[i] + c[i];

            // handle out of bounds case (both sides)
            if (g < 0 || g >= src.shape[i])
                return false;
            else
                byte_index += int64_t(src.strides[i]) * g;
        }
    }

    // array strides are in bytes so we convert to elements
    out = byte_index / sizeof(T);
    return true;
}


template <unsigned... Shape, typename T, typename IndicesTile, typename... Offset>
inline CUDA_CALLABLE auto tile_load_indexed(array_t<T>& src, IndicesTile& indices, int axis, Offset... offset)
{
    auto out = tile_register_t<T, tile_layout_register_t<tile_shape_t<Shape...>>>();
    auto offset_coord = tile_coord(offset...);

    out.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(src, indices, axis, offset_coord, c, i))
            out.data[reg] = src.data[i];
        else
            out.data[reg] = T {};
    });

    return out;
}


// entry point for tile store operations
template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline CUDA_CALLABLE void tile_store(array_t<T>& dest, int x, Tile& src)
{
    src.copy_to_global(tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck, Aligned>(dest, tile_coord(x)));
}
template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline CUDA_CALLABLE void tile_store(array_t<T>& dest, int x, int y, Tile& src)
{
    src.copy_to_global(tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck, Aligned>(dest, tile_coord(x, y)));
}
template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline CUDA_CALLABLE void tile_store(array_t<T>& dest, int x, int y, int z, Tile& src)
{
    src.copy_to_global(tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck, Aligned>(dest, tile_coord(x, y, z)));
}
template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline CUDA_CALLABLE void tile_store(array_t<T>& dest, int x, int y, int z, int w, Tile& src)
{
    src.copy_to_global(
        tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck, Aligned>(dest, tile_coord(x, y, z, w))
    );
}

template <typename T, int M, typename Tile, typename Coord>
inline CUDA_CALLABLE void tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    Coord offset,
    Tile& src
)
{
    auto src_reg = src.copy_to_register();

    src_reg.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(dest, indices, axis, offset, c, i))
            dest.data[i] = src_reg.data[reg];
    });
}

// entry point for tile index store operations
template <typename T, int M, typename Tile>
inline CUDA_CALLABLE void tile_store_indexed(
    array_t<T>& dest, tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices, int axis, int x, Tile& src
)
{
    tile_store_indexed(dest, indices, axis, tile_coord(x), src);
}
template <typename T, int M, typename Tile>
inline CUDA_CALLABLE void tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    Tile& src
)
{
    tile_store_indexed(dest, indices, axis, tile_coord(x, y), src);
}
template <typename T, int M, typename Tile>
inline CUDA_CALLABLE void tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    Tile& src
)
{
    tile_store_indexed(dest, indices, axis, tile_coord(x, y, z), src);
}
template <typename T, int M, typename Tile>
inline CUDA_CALLABLE void tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    int w,
    Tile& src
)
{
    tile_store_indexed(dest, indices, axis, tile_coord(x, y, z, w), src);
}


// compiler struggles with these if they are one line
template <typename T, bool BoundsCheck, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add(array_t<T>& dest, int x, Tile& src)
{
    tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck> global(dest, tile_coord(x));
    return src.atomic_add(global);
}
template <typename T, bool BoundsCheck, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add(array_t<T>& dest, int x, int y, Tile& src)
{
    tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck> global(dest, tile_coord(x, y));
    return src.atomic_add(global);
}
template <typename T, bool BoundsCheck, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add(array_t<T>& dest, int x, int y, int z, Tile& src)
{
    tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck> global(dest, tile_coord(x, y, z));
    return src.atomic_add(global);
}
template <typename T, bool BoundsCheck, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add(array_t<T>& dest, int x, int y, int z, int w, Tile& src)
{
    tile_global_t<T, typename Tile::Layout::Shape, BoundsCheck> global(dest, tile_coord(x, y, z, w));
    return src.atomic_add(global);
}

template <typename T, int M, typename Tile, typename Coord>
inline CUDA_CALLABLE auto tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    Coord offset,
    Tile& src
)
{
    auto src_reg = src.copy_to_register();
    auto ret_reg = tile_register_like<Tile>();

    src_reg.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(dest, indices, axis, offset, c, i))
            ret_reg.data[reg] = tile_atomic_add_value(&dest.data[i], src_reg.data[reg]);
        else
            ret_reg.data[reg] = T {};
    });

    return ret_reg;
}

// entry point for tile index atomic add operations
template <typename T, int M, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add_indexed(
    array_t<T>& dest, tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices, int axis, int x, Tile& src
)
{
    return tile_atomic_add_indexed(dest, indices, axis, tile_coord(x), src);
}

template <typename T, int M, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    Tile& src
)
{
    return tile_atomic_add_indexed(dest, indices, axis, tile_coord(x, y), src);
}

template <typename T, int M, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    Tile& src
)
{
    return tile_atomic_add_indexed(dest, indices, axis, tile_coord(x, y, z), src);
}

template <typename T, int M, typename Tile>
inline CUDA_CALLABLE auto tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    int w,
    Tile& src
)
{
    return tile_atomic_add_indexed(dest, indices, axis, tile_coord(x, y, z, w), src);
}


//-------------------------------------
// Adjoints

template <typename T, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void adj_tile_load(array_t<T>& src, Coord c, array_t<T>& adj_src, Coord adj_c, AdjTile& adj_ret)
{
    tile_global_t<T, typename AdjTile::Layout::Shape> dest(src, c);

    // we allow users to override grad of src
    if (adj_src.data)
        dest.data.grad = adj_src.data;

    if (dest.data.grad == nullptr)
        return;

    adj_ret.atomic_add_grad(dest);
}

template <typename T, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load(array_t<T>& src, int x, array_t<T>& adj_src, int adj_x, AdjTile& adj_ret)
{
    adj_tile_load(src, tile_coord(x), adj_src, tile_coord(0), adj_ret);
}
template <typename T, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_load(array_t<T>& src, int x, int y, array_t<T>& adj_src, int adj_x, int adj_y, AdjTile& adj_ret)
{
    adj_tile_load(src, tile_coord(x, y), adj_src, tile_coord(0, 0), adj_ret);
}
template <typename T, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load(
    array_t<T>& src, int x, int y, int z, array_t<T>& adj_src, int adj_x, int adj_y, int adj_z, AdjTile& adj_ret
)
{
    adj_tile_load(src, tile_coord(x, y, z), adj_src, tile_coord(0, 0, 0), adj_ret);
}
template <typename T, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load(
    array_t<T>& src,
    int x,
    int y,
    int z,
    int w,
    array_t<T>& adj_src,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_ret
)
{
    adj_tile_load(src, tile_coord(x, y, z, w), adj_src, tile_coord(0, 0, 0, 0), adj_ret);
}

template <typename T, typename IndicesTile, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void adj_tile_load_indexed(
    array_t<T>& src,
    IndicesTile& indices,
    int axis,
    Coord offset,
    array_t<T>& adj_src,
    IndicesTile& adj_indices,
    int adj_axis,
    Coord adj_offset,
    AdjTile& adj_ret
)
{
    // we allow users to override grad of src
    if (adj_src.data)
        src.grad = adj_src.data;

    if (src.grad == nullptr)
        return;

    auto adj_ret_reg = adj_ret.grad_to_register();

    adj_ret_reg.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(src, indices, axis, offset, c, i))
            tile_adj_atomic_add_value(&src.grad[i], adj_ret_reg.data[reg]);
    });
}

template <typename T, typename IndicesTile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load_indexed(
    array_t<T>& src,
    IndicesTile& indices,
    int axis,
    int x,
    array_t<T>& adj_src,
    IndicesTile& adj_indices,
    int adj_axis,
    int adj_x,
    AdjTile& adj_ret
)
{
    adj_tile_load_indexed(src, indices, axis, tile_coord(x), adj_src, adj_indices, adj_axis, tile_coord(0), adj_ret);
}
template <typename T, typename IndicesTile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load_indexed(
    array_t<T>& src,
    IndicesTile& indices,
    int axis,
    int x,
    int y,
    array_t<T>& adj_src,
    IndicesTile& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    AdjTile& adj_ret
)
{
    adj_tile_load_indexed(
        src, indices, axis, tile_coord(x, y), adj_src, adj_indices, adj_axis, tile_coord(0, 0), adj_ret
    );
}
template <typename T, typename IndicesTile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load_indexed(
    array_t<T>& src,
    IndicesTile& indices,
    int axis,
    int x,
    int y,
    int z,
    array_t<T>& adj_src,
    IndicesTile& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    AdjTile& adj_ret
)
{
    adj_tile_load_indexed(
        src, indices, axis, tile_coord(x, y, z), adj_src, adj_indices, adj_axis, tile_coord(0, 0, 0), adj_ret
    );
}
template <typename T, typename IndicesTile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_load_indexed(
    array_t<T>& src,
    IndicesTile& indices,
    int axis,
    int x,
    int y,
    int z,
    int w,
    array_t<T>& adj_src,
    IndicesTile& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_ret
)
{
    adj_tile_load_indexed(
        src, indices, axis, tile_coord(x, y, z, w), adj_src, adj_indices, adj_axis, tile_coord(0, 0, 0, 0), adj_ret
    );
}

template <typename T, typename Tile, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void
adj_tile_store(array_t<T>& dest, Coord c, Tile& t, array_t<T>& adj_dest, Coord adj_c, AdjTile& adj_t)
{
    tile_global_t<T, typename AdjTile::Layout::Shape> src(dest, c);

    // we allow users to override grad of src
    if (adj_dest.data)
        src.data.grad = adj_dest.data;

    if (src.data.grad == nullptr)
        return;

    adj_t.grad_add(src);
    adj_t.grad_zero_global(src);
}

template <typename T, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_store(array_t<T>& dest, int x, Tile& t, array_t<T>& adj_dest, int adj_x, AdjTile& adj_t)
{
    adj_tile_store(dest, tile_coord(x), t, adj_dest, tile_coord(0), adj_t);
}
template <typename T, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_store(array_t<T>& dest, int x, int y, Tile& t, array_t<T>& adj_dest, int adj_x, int adj_y, AdjTile& adj_t)
{
    adj_tile_store(dest, tile_coord(x, y), t, adj_dest, tile_coord(0, 0), adj_t);
}
template <typename T, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store(
    array_t<T>& dest,
    int x,
    int y,
    int z,
    Tile& t,
    array_t<T>& adj_dest,
    int adj_x,
    int adj_y,
    int adj_z,
    AdjTile& adj_t
)
{
    adj_tile_store(dest, tile_coord(x, y, z), t, adj_dest, tile_coord(0, 0, 0), adj_t);
}
template <typename T, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store(
    array_t<T>& dest,
    int x,
    int y,
    int z,
    int w,
    Tile& t,
    array_t<T>& adj_dest,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_t
)
{
    adj_tile_store(dest, tile_coord(x, y, z, w), t, adj_dest, tile_coord(0, 0, 0, 0), adj_t);
}

template <typename T, int M, typename Tile, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void adj_tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    Coord offset,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    Coord adj_offset,
    AdjTile& adj_t
)
{
    // we allow users to override grad of src
    if (adj_dest.data)
        dest.grad = adj_dest.data;

    if (dest.grad == nullptr)
        return;

    auto adj_t_reg = tile_register_like<Tile>();

    adj_t_reg.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(dest, indices, axis, offset, c, i)) {
            adj_t_reg.data[reg] += dest.grad[i];
            dest.grad[i] = T();
        }
    });

    // write adjoints back
    adj_t.grad_add(adj_t_reg);
}

template <typename T, int M, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    AdjTile& adj_t
)
{
    adj_tile_store_indexed(
        dest, indices, axis, tile_coord(x), t, adj_dest, adj_indices, adj_axis, tile_coord(0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    AdjTile& adj_t
)
{
    adj_tile_store_indexed(
        dest, indices, axis, tile_coord(x, y), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    AdjTile& adj_t
)
{
    adj_tile_store_indexed(
        dest, indices, axis, tile_coord(x, y, z), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0, 0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_store_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    int w,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_t
)
{
    adj_tile_store_indexed(
        dest, indices, axis, tile_coord(x, y, z, w), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0, 0, 0), adj_t
    );
}

template <typename T, typename Tile, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void
adj_tile_atomic_add(array_t<T>& dest, Coord c, Tile& t, array_t<T>& adj_dest, Coord adj_c, AdjTile& adj_t)
{
    tile_global_t<T, typename AdjTile::Layout::Shape> src(dest, c);

    // we allow users to override grad of src
    if (adj_dest.data)
        src.data.grad = adj_dest.data;

    if (src.data.grad == nullptr)
        return;

    adj_t.grad_add(src);
}

template <typename T, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void
adj_tile_atomic_add(array_t<T>& dest, int x, Tile& t, array_t<T>& adj_dest, int adj_x, AdjTile& adj_t, AdjRet& adj_ret)
{
    adj_tile_atomic_add(dest, tile_coord(x), t, adj_dest, tile_coord(adj_x), adj_t);
}
template <typename T, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add(
    array_t<T>& dest, int x, int y, Tile& t, array_t<T>& adj_dest, int adj_x, int adj_y, AdjTile& adj_t, AdjRet& adj_ret
)
{
    adj_tile_atomic_add(dest, tile_coord(x, y), t, adj_dest, tile_coord(adj_x, adj_y), adj_t);
}
template <typename T, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add(
    array_t<T>& dest,
    int x,
    int y,
    int z,
    Tile& t,
    array_t<T>& adj_dest,
    int adj_x,
    int adj_y,
    int adj_z,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add(dest, tile_coord(x, y, z), t, adj_dest, tile_coord(adj_x, adj_y, adj_z), adj_t);
}
template <typename T, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add(
    array_t<T>& dest,
    int x,
    int y,
    int z,
    int w,
    Tile& t,
    array_t<T>& adj_dest,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add(dest, tile_coord(x, y, z, w), t, adj_dest, tile_coord(adj_x, adj_y, adj_z, adj_w), adj_t);
}

template <typename T, int M, typename Tile, typename AdjTile, typename Coord>
inline CUDA_CALLABLE void adj_tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    Coord offset,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    Coord adj_offset,
    AdjTile& adj_t
)
{
    // we allow users to override grad of src
    if (adj_dest.data)
        dest.grad = adj_dest.data;

    if (dest.grad == nullptr)
        return;

    auto adj_t_reg = tile_register_like<Tile>();

    adj_t_reg.apply([&](int reg, auto c) {
        int64_t i;
        if (compute_index(dest, indices, axis, offset, c, i))
            adj_t_reg.data[reg] += dest.grad[i];
    });

    // write adjoints back
    adj_t.grad_add(adj_t_reg);
}

template <typename T, int M, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add_indexed(
        dest, indices, axis, tile_coord(x), t, adj_dest, adj_indices, adj_axis, tile_coord(0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add_indexed(
        dest, indices, axis, tile_coord(x, y), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add_indexed(
        dest, indices, axis, tile_coord(x, y, z), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0, 0), adj_t
    );
}
template <typename T, int M, typename Tile, typename AdjTile, typename AdjRet>
inline CUDA_CALLABLE void adj_tile_atomic_add_indexed(
    array_t<T>& dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& indices,
    int axis,
    int x,
    int y,
    int z,
    int w,
    Tile& t,
    array_t<T>& adj_dest,
    tile_shared_t<int, tile_layout_strided_t<tile_shape_t<M>>>& adj_indices,
    int adj_axis,
    int adj_x,
    int adj_y,
    int adj_z,
    int adj_w,
    AdjTile& adj_t,
    AdjRet& adj_ret
)
{
    adj_tile_atomic_add_indexed(
        dest, indices, axis, tile_coord(x, y, z, w), t, adj_dest, adj_indices, adj_axis, tile_coord(0, 0, 0, 0), adj_t
    );
}

// ============================================================================
// Helpers to convert tile_map arguments to register tiles
// These allow tile_map to accept both tiles and scalar constants as arguments
// ============================================================================

// Convert an argument to a register tile. If already a tile, copies to register.
// If a non-tile constant (scalar, vec, or mat), creates a constant register tile with the given shape.
template <typename Shape, typename T> inline CUDA_CALLABLE auto to_tile(T& x)
{
    if constexpr (is_tile_type<T>::value) {
        return x.copy_to_register();
    } else {
        // x is a non-tile constant, create a constant tile
        return tile_register_t<T, tile_layout_register_t<Shape>>(x);
    }
}

// Const version for non-tile constants passed by const ref
template <typename Shape, typename T> inline CUDA_CALLABLE auto to_tile(const T& x)
{
    if constexpr (is_tile_type<T>::value) {
        return x.copy_to_register();
    } else {
        return tile_register_t<T, tile_layout_register_t<Shape>>(x);
    }
}


// Adjoint counterpart to to_tile: accumulates adjoints from register tile back to original argument
template <typename Shape, typename T, typename AdjReg>
inline CUDA_CALLABLE void adj_to_tile(T& adj_arg, AdjReg& adj_reg)
{
    if constexpr (is_tile_type<T>::value) {
        adj_arg.grad_add(adj_reg);
    } else {
        // Scalar: accumulate all elements into the scalar adjoint
        using Layout = typename AdjReg::Layout;
        for (int i = 0; i < Layout::NumRegs; ++i) {
            adj_arg += adj_reg.data[i];
        }
    }
}

// ============================================================================

// unary map - return type deduced from operation result
template <typename Tile, typename Fwd> inline CUDA_CALLABLE auto tile_map(Fwd op, Tile& a)
{
    using Shape = typename Tile::Layout::Shape;
    auto a_reg = a.copy_to_register();

    // Deduce return type from operation result
    using ReturnType = decltype(op(a_reg.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();

    using Layout = typename decltype(out)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        out.data[i] = op(a_reg.data[i]);
    }

    return out;
}


template <typename Tile, typename AdjTile, typename Fwd, typename Adj>
inline CUDA_CALLABLE void adj_tile_map(Fwd op, Tile& a, Adj adj_op, Tile& adj_a, AdjTile& adj_ret)
{
    auto a_reg = a.copy_to_register();
    auto adj_a_reg = tile_register_like<Tile>();
    auto adj_ret_reg = adj_ret.grad_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        adj_op(a_reg.data[i], adj_a_reg.data[i], adj_ret_reg.data[i]);
    }

    // write adjoints back
    adj_a.grad_add(adj_a_reg);
}

// binary map - TileA is always a tile, B can be a tile or scalar constant
// Return type deduced from operation result
template <typename TileA, typename B, typename Fwd> inline CUDA_CALLABLE auto tile_map(Fwd op, TileA& a, const B& b)
{
    using Shape = typename TileA::Layout::Shape;

    auto a_reg = a.copy_to_register();
    auto b_reg = to_tile<Shape>(b);

    // Deduce return type from operation result
    using ReturnType = decltype(op(a_reg.data[0], b_reg.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();

    using Layout = typename decltype(out)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        out.data[i] = op(a_reg.data[i], b_reg.data[i]);
    }

    return out;
}

template <typename TileA, typename B, typename AdjB, typename Fwd, typename Adj, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_map(Fwd op, TileA& a, const B& b, Adj adj_op, TileA& adj_a, AdjB& adj_b, AdjTile& adj_ret)
{
    using Shape = typename TileA::Layout::Shape;

    auto a_reg = a.copy_to_register();
    auto b_reg = to_tile<Shape>(b);

    auto adj_a_reg = tile_register_like<TileA>();
    auto adj_b_reg = tile_register_like<Shape, AdjB>();

    auto adj_ret_reg = adj_ret.grad_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        adj_op(a_reg.data[i], b_reg.data[i], adj_a_reg.data[i], adj_b_reg.data[i], adj_ret_reg.data[i]);
    }

    adj_a.grad_add(adj_a_reg);
    adj_to_tile<Shape>(adj_b, adj_b_reg);
}

// ============================================================================
// Variadic tile_map (N = 3 to 8 inputs) - for user-defined functions only
// T1 is always a tile (provides shape), other args can be tiles or scalar constants
// ============================================================================

// N = 3
template <typename Fwd, typename T1, typename T2, typename T3>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    using ReturnType = decltype(op(r1.data[0], r2.data[0], r3.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i] = op(r1.data[i], r2.data[i], r3.data[i]);
    return out;
}

// N = 4
template <typename Fwd, typename T1, typename T2, typename T3, typename T4>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3, T4& t4)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    using ReturnType = decltype(op(r1.data[0], r2.data[0], r3.data[0], r4.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i] = op(r1.data[i], r2.data[i], r3.data[i], r4.data[i]);
    return out;
}

// N = 5
template <typename Fwd, typename T1, typename T2, typename T3, typename T4, typename T5>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3, T4& t4, T5& t5)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    using ReturnType = decltype(op(r1.data[0], r2.data[0], r3.data[0], r4.data[0], r5.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i] = op(r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i]);
    return out;
}

// N = 6
template <typename Fwd, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3, T4& t4, T5& t5, T6& t6)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    using ReturnType = decltype(op(r1.data[0], r2.data[0], r3.data[0], r4.data[0], r5.data[0], r6.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i] = op(r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i]);
    return out;
}

// N = 7
template <typename Fwd, typename T1, typename T2, typename T3, typename T4, typename T5, typename T6, typename T7>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3, T4& t4, T5& t5, T6& t6, T7& t7)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    auto r7 = to_tile<Shape>(t7);
    using ReturnType = decltype(op(r1.data[0], r2.data[0], r3.data[0], r4.data[0], r5.data[0], r6.data[0], r7.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i] = op(r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i], r7.data[i]);
    return out;
}

// N = 8
template <
    typename Fwd,
    typename T1,
    typename T2,
    typename T3,
    typename T4,
    typename T5,
    typename T6,
    typename T7,
    typename T8>
inline CUDA_CALLABLE auto tile_map(Fwd op, T1& t1, T2& t2, T3& t3, T4& t4, T5& t5, T6& t6, T7& t7, T8& t8)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    auto r7 = to_tile<Shape>(t7);
    auto r8 = to_tile<Shape>(t8);
    using ReturnType
        = decltype(op(r1.data[0], r2.data[0], r3.data[0], r4.data[0], r5.data[0], r6.data[0], r7.data[0], r8.data[0]));
    auto out = tile_register_t<ReturnType, tile_layout_register_t<Shape>>();
    using Layout = typename decltype(out)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        out.data[i]
            = op(r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i], r7.data[i], r8.data[i]);
    return out;
}

// N = 3
template <typename Fwd, typename T1, typename T2, typename T3, typename Adj, typename AdjTile>
inline CUDA_CALLABLE void
adj_tile_map(Fwd op, T1& t1, T2& t2, T3& t3, Adj adj_op, T1& adj_t1, T2& adj_t2, T3& adj_t3, AdjTile& adj_ret)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(r1.data[i], r2.data[i], r3.data[i], adj_r1.data[i], adj_r2.data[i], adj_r3.data[i], adj_ret_reg.data[i]);
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
}

// N = 4
template <typename Fwd, typename T1, typename T2, typename T3, typename T4, typename Adj, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_map(
    Fwd op, T1& t1, T2& t2, T3& t3, T4& t4, Adj adj_op, T1& adj_t1, T2& adj_t2, T3& adj_t3, T4& adj_t4, AdjTile& adj_ret
)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_r4 = tile_register_like<Shape, T4>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(
            r1.data[i], r2.data[i], r3.data[i], r4.data[i], adj_r1.data[i], adj_r2.data[i], adj_r3.data[i],
            adj_r4.data[i], adj_ret_reg.data[i]
        );
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
    adj_to_tile<Shape>(adj_t4, adj_r4);
}

// N = 5
template <typename Fwd, typename T1, typename T2, typename T3, typename T4, typename T5, typename Adj, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_map(
    Fwd op,
    T1& t1,
    T2& t2,
    T3& t3,
    T4& t4,
    T5& t5,
    Adj adj_op,
    T1& adj_t1,
    T2& adj_t2,
    T3& adj_t3,
    T4& adj_t4,
    T5& adj_t5,
    AdjTile& adj_ret
)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_r4 = tile_register_like<Shape, T4>();
    auto adj_r5 = tile_register_like<Shape, T5>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(
            r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], adj_r1.data[i], adj_r2.data[i], adj_r3.data[i],
            adj_r4.data[i], adj_r5.data[i], adj_ret_reg.data[i]
        );
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
    adj_to_tile<Shape>(adj_t4, adj_r4);
    adj_to_tile<Shape>(adj_t5, adj_r5);
}

// N = 6
template <
    typename Fwd,
    typename T1,
    typename T2,
    typename T3,
    typename T4,
    typename T5,
    typename T6,
    typename Adj,
    typename AdjTile>
inline CUDA_CALLABLE void adj_tile_map(
    Fwd op,
    T1& t1,
    T2& t2,
    T3& t3,
    T4& t4,
    T5& t5,
    T6& t6,
    Adj adj_op,
    T1& adj_t1,
    T2& adj_t2,
    T3& adj_t3,
    T4& adj_t4,
    T5& adj_t5,
    T6& adj_t6,
    AdjTile& adj_ret
)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_r4 = tile_register_like<Shape, T4>();
    auto adj_r5 = tile_register_like<Shape, T5>();
    auto adj_r6 = tile_register_like<Shape, T6>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(
            r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i], adj_r1.data[i], adj_r2.data[i],
            adj_r3.data[i], adj_r4.data[i], adj_r5.data[i], adj_r6.data[i], adj_ret_reg.data[i]
        );
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
    adj_to_tile<Shape>(adj_t4, adj_r4);
    adj_to_tile<Shape>(adj_t5, adj_r5);
    adj_to_tile<Shape>(adj_t6, adj_r6);
}

// N = 7
template <
    typename Fwd,
    typename T1,
    typename T2,
    typename T3,
    typename T4,
    typename T5,
    typename T6,
    typename T7,
    typename Adj,
    typename AdjTile>
inline CUDA_CALLABLE void adj_tile_map(
    Fwd op,
    T1& t1,
    T2& t2,
    T3& t3,
    T4& t4,
    T5& t5,
    T6& t6,
    T7& t7,
    Adj adj_op,
    T1& adj_t1,
    T2& adj_t2,
    T3& adj_t3,
    T4& adj_t4,
    T5& adj_t5,
    T6& adj_t6,
    T7& adj_t7,
    AdjTile& adj_ret
)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    auto r7 = to_tile<Shape>(t7);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_r4 = tile_register_like<Shape, T4>();
    auto adj_r5 = tile_register_like<Shape, T5>();
    auto adj_r6 = tile_register_like<Shape, T6>();
    auto adj_r7 = tile_register_like<Shape, T7>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(
            r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i], r7.data[i], adj_r1.data[i],
            adj_r2.data[i], adj_r3.data[i], adj_r4.data[i], adj_r5.data[i], adj_r6.data[i], adj_r7.data[i],
            adj_ret_reg.data[i]
        );
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
    adj_to_tile<Shape>(adj_t4, adj_r4);
    adj_to_tile<Shape>(adj_t5, adj_r5);
    adj_to_tile<Shape>(adj_t6, adj_r6);
    adj_to_tile<Shape>(adj_t7, adj_r7);
}

// N = 8
template <
    typename Fwd,
    typename T1,
    typename T2,
    typename T3,
    typename T4,
    typename T5,
    typename T6,
    typename T7,
    typename T8,
    typename Adj,
    typename AdjTile>
inline CUDA_CALLABLE void adj_tile_map(
    Fwd op,
    T1& t1,
    T2& t2,
    T3& t3,
    T4& t4,
    T5& t5,
    T6& t6,
    T7& t7,
    T8& t8,
    Adj adj_op,
    T1& adj_t1,
    T2& adj_t2,
    T3& adj_t3,
    T4& adj_t4,
    T5& adj_t5,
    T6& adj_t6,
    T7& adj_t7,
    T8& adj_t8,
    AdjTile& adj_ret
)
{
    using Shape = typename T1::Layout::Shape;
    auto r1 = t1.copy_to_register();
    auto r2 = to_tile<Shape>(t2);
    auto r3 = to_tile<Shape>(t3);
    auto r4 = to_tile<Shape>(t4);
    auto r5 = to_tile<Shape>(t5);
    auto r6 = to_tile<Shape>(t6);
    auto r7 = to_tile<Shape>(t7);
    auto r8 = to_tile<Shape>(t8);
    auto adj_r1 = tile_register_like<T1>();
    auto adj_r2 = tile_register_like<Shape, T2>();
    auto adj_r3 = tile_register_like<Shape, T3>();
    auto adj_r4 = tile_register_like<Shape, T4>();
    auto adj_r5 = tile_register_like<Shape, T5>();
    auto adj_r6 = tile_register_like<Shape, T6>();
    auto adj_r7 = tile_register_like<Shape, T7>();
    auto adj_r8 = tile_register_like<Shape, T8>();
    auto adj_ret_reg = adj_ret.grad_to_register();
    using Layout = typename decltype(r1)::Layout;
    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i)
        adj_op(
            r1.data[i], r2.data[i], r3.data[i], r4.data[i], r5.data[i], r6.data[i], r7.data[i], r8.data[i],
            adj_r1.data[i], adj_r2.data[i], adj_r3.data[i], adj_r4.data[i], adj_r5.data[i], adj_r6.data[i],
            adj_r7.data[i], adj_r8.data[i], adj_ret_reg.data[i]
        );
    adj_t1.grad_add(adj_r1);
    adj_to_tile<Shape>(adj_t2, adj_r2);
    adj_to_tile<Shape>(adj_t3, adj_r3);
    adj_to_tile<Shape>(adj_t4, adj_r4);
    adj_to_tile<Shape>(adj_t5, adj_r5);
    adj_to_tile<Shape>(adj_t6, adj_r6);
    adj_to_tile<Shape>(adj_t7, adj_r7);
    adj_to_tile<Shape>(adj_t8, adj_r8);
}

// Builtins registered with require_original_output_arg=True (e.g. exp, sqrt, div, pow) have adjoints that also take
// the forward result, e.g. adj_exp(x, ret, adj_x, adj_ret). These helpers call that form when the adjoint accepts it,
// recomputing ret as adj_cw_div does below, and otherwise the form without it that user functions and other builtins
// use. Passing 0 makes overload resolution prefer the `int` overload whenever its return type is well-formed.
template <typename AdjOp, typename Op, typename T, typename AdjT, typename AdjRet>
inline CUDA_CALLABLE auto tile_map_call_adj(AdjOp adj_op, Op op, T x, AdjT& adj_x, AdjRet adj_ret, int)
    -> decltype(adj_op(x, op(x), adj_x, adj_ret), void())
{
    adj_op(x, op(x), adj_x, adj_ret);
}

template <typename AdjOp, typename Op, typename T, typename AdjT, typename AdjRet>
inline CUDA_CALLABLE void tile_map_call_adj(AdjOp adj_op, Op op, T x, AdjT& adj_x, AdjRet adj_ret, long)
{
    adj_op(x, adj_x, adj_ret);
}

template <typename AdjOp, typename Op, typename T, typename U, typename AdjT, typename AdjU, typename AdjRet>
inline CUDA_CALLABLE auto
tile_map_call_adj(AdjOp adj_op, Op op, T x, U y, AdjT& adj_x, AdjU& adj_y, AdjRet adj_ret, int)
    -> decltype(adj_op(x, y, op(x, y), adj_x, adj_y, adj_ret), void())
{
    adj_op(x, y, op(x, y), adj_x, adj_y, adj_ret);
}

template <typename AdjOp, typename Op, typename T, typename U, typename AdjT, typename AdjU, typename AdjRet>
inline CUDA_CALLABLE void
tile_map_call_adj(AdjOp adj_op, Op op, T x, U y, AdjT& adj_x, AdjU& adj_y, AdjRet adj_ret, long)
{
    adj_op(x, y, adj_x, adj_y, adj_ret);
}

// We wrap the operator in a lambda so that we don't have to do overload resolution for things like e.g.: wp.sin()
// this is important because many of the builtin operators don't follow particular conventions on references for
// the `adj_ret` parameter, which means it's not possible to figure out the overload we need using simple casting.
// The return type is automatically deduced from the operation result using decltype.
// adj_op reaches tile_map_call_adj() through a forwarding lambda whose return type is decltype(adj_op(args...)), so
// a call with the wrong arguments is a substitution failure rather than a hard error.

#define tile_unary_map(op, a) tile_map([](auto x) { return op(x);}, a)
#define adj_tile_unary_map(op, a, adj_op, adj_a, adj_ret) adj_tile_map([](auto x) { return op(x);}, a, [](auto x, auto& adj_x, auto adj_ret) { wp::tile_map_call_adj([](auto&&... args) -> decltype(adj_op(args...)) { return adj_op(args...);}, [](auto x) { return op(x);}, x, adj_x, adj_ret, 0);}, adj_a, adj_ret)

#define tile_binary_map(op, a, b) tile_map([](auto x, auto y) { return op(x, y);}, a, b)
#define adj_tile_binary_map(op, a, b, adj_op, adj_a, adj_b, adj_ret) adj_tile_map([](auto x, auto y) { return op(x, y);}, a, b, [](auto x, auto y, auto& adj_x, auto& adj_y, auto adj_ret) { wp::tile_map_call_adj([](auto&&... args) -> decltype(adj_op(args...)) { return adj_op(args...);}, [](auto x, auto y) { return op(x, y);}, x, y, adj_x, adj_y, adj_ret, 0);}, adj_a, adj_b, adj_ret)

// Wrapper for scalar adj_div to match the 5-arg interface expected by adj_tile_binary_map.
// Scalar adj_div takes 6 args (includes ret), but adj_tile_binary_map only passes 5.
// Trade-off: we recompute ret here, which duplicates work from the forward pass, but allows
// using the uniform 5-arg adjoint interface for tile operations.
template <typename T> inline CUDA_CALLABLE void adj_cw_div(T a, T b, T& adj_a, T& adj_b, T adj_ret)
{
    T ret = div(a, b);
    adj_div(a, b, ret, adj_a, adj_b, adj_ret);
}

// -tile (unary neg)
template <typename Tile> inline CUDA_CALLABLE auto tile_neg(Tile& a) { return tile_unary_map(wp::neg, a); }

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_neg(Tile& a, Tile& adj_a, AdjTile& adj_ret)
{
    adj_tile_unary_map(wp::neg, a, wp::adj_neg, adj_a, adj_ret);
}


// tile + tile
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_add(TileA& a, TileB& b)
{
    return tile_binary_map(add, a, b);
}

// add overloads get called in user function adjoints generated by codegen (adj_tile += adj_ret)
template <typename T, typename L>
inline CUDA_CALLABLE auto add(tile_register_t<T, L>& a, const tile_register_t<T, L>& b)
{
    return tile_add(a, b);
}

template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE auto add(tile_shared_t<T, L, Owner>& a, const tile_shared_t<T, L, Owner>& b)
{
    return tile_add(a, b);
}

template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE auto add(tile_register_t<T, L>& a, const tile_shared_t<T, L, Owner>& b)
{
    return tile_add(a, b);
}

template <typename T, typename L, bool Owner>
inline CUDA_CALLABLE auto add(tile_shared_t<T, L, Owner>& a, const tile_register_t<T, L>& b)
{
    return tile_add(a, b);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_add(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b, AdjTile& adj_c)
{
    adj_tile_binary_map(add, a, b, adj_add, adj_a, adj_b, adj_c);
}

// tile - tile
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_sub(TileA& a, TileB& b)
{
    return tile_binary_map(sub, a, b);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_sub(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b, AdjTile& adj_c)
{
    adj_tile_binary_map(sub, a, b, adj_sub, adj_a, adj_b, adj_c);
}


// tile * scalar/vec/mat (Python always generates calls with tile first)
template <typename Tile, typename S> inline CUDA_CALLABLE auto tile_mul(Tile& a, const S& s)
{
    // tile_binary_map will automatically promote scalar s to a constant tile
    return tile_binary_map(mul, a, s);
}

template <typename Tile, typename S, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_mul(Tile& a, const S& s, Tile& adj_a, S& adj_s, AdjTile& adj_c)
{
    adj_tile_binary_map(mul, a, s, adj_mul, adj_a, adj_s, adj_c);
}


// tile * tile (element-wise)
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_mul_elementwise(TileA& a, TileB& b)
{
    return tile_binary_map(mul, a, b);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_mul_elementwise(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b, AdjTile& adj_c)
{
    adj_tile_binary_map(mul, a, b, adj_mul, adj_a, adj_b, adj_c);
}


// tile / scalar/vec/mat
// SFINAE: Tile must be a tile type (has Layout::Shape)
template <typename Tile, typename S, typename = typename Tile::Layout::Shape>
inline CUDA_CALLABLE auto tile_div(Tile& a, const S& s)
{
    // tile_binary_map will automatically promote scalar s to a constant tile
    return tile_binary_map(div, a, s);
}

template <typename Tile, typename S, typename AdjTile, typename = typename Tile::Layout::Shape>
inline CUDA_CALLABLE void adj_tile_div(Tile& a, const S& s, Tile& adj_a, S& adj_s, AdjTile& adj_c)
{
    adj_tile_binary_map(div, a, s, adj_cw_div, adj_a, adj_s, adj_c);
}


// scalar/vec/mat / tile
// SFINAE: Tile must be a tile type (has Layout::Shape)
template <typename S, typename Tile, typename = typename Tile::Layout::Shape>
inline CUDA_CALLABLE auto tile_div(const S& s, Tile& a)
{
    using Shape = typename Tile::Layout::Shape;
    auto s_tile = to_tile<Shape>(s);
    return tile_binary_map(div, s_tile, a);
}

template <typename S, typename Tile, typename AdjTile, typename = typename Tile::Layout::Shape>
inline CUDA_CALLABLE void adj_tile_div(const S& s, Tile& a, S& adj_s, Tile& adj_a, AdjTile& adj_c)
{
    using Shape = typename Tile::Layout::Shape;
    auto s_tile = to_tile<Shape>(s);
    auto adj_s_tile = tile_register_like<Shape, S>();

    adj_tile_binary_map(div, s_tile, a, adj_cw_div, adj_s_tile, adj_a, adj_c);

    adj_to_tile<Shape>(adj_s, adj_s_tile);
}


// tile / tile (element-wise)
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_div_elementwise(TileA& a, TileB& b)
{
    return tile_binary_map(div, a, b);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_div_elementwise(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b, AdjTile& adj_c)
{
    adj_tile_binary_map(div, a, b, adj_cw_div, adj_a, adj_b, adj_c);
}


// tile & tile
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_bit_and(TileA& a, TileB& b)
{
    return tile_binary_map(bit_and, a, b);
}

// tile | tile
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_bit_or(TileA& a, TileB& b)
{
    return tile_binary_map(bit_or, a, b);
}

// tile ^ tile
template <typename TileA, typename TileB> inline CUDA_CALLABLE auto tile_bit_xor(TileA& a, TileB& b)
{
    return tile_binary_map(bit_xor, a, b);
}


template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_add_inplace(TileA& a, TileB& b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace addition");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace addition");

    auto a_reg = a.copy_to_register();
    auto b_reg = b.copy_to_register();

    using Layout = typename decltype(b_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        a_reg.data[i] += b_reg.data[i];
    }

    a.assign(a_reg);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void adj_tile_add_inplace(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace addition");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace addition");

    // allocate storage for adjoints
    auto adj_a_reg = adj_a.grad_to_register();
    auto adj_b_reg = tile_register_like<TileB>();

    using Layout = typename decltype(adj_a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        adj_b_reg.data[i] += adj_a_reg.data[i];
    }

    adj_b.grad_add(adj_b_reg);
}

// Fused dest += alpha * src (AXPY) — avoids creating an intermediate tile.
// Accesses each tile in its native storage (register or shared) without
// copying to intermediate register tiles.
template <typename TileDest, typename TileSrc>
inline CUDA_CALLABLE void tile_axpy(
    decltype(tensordot(typename TileDest::Type {}, typename TileDest::Type {})) alpha, TileSrc& src, TileDest& dest
)
{
    using ShapeDest = typename TileDest::Layout::Shape;
    using ShapeSrc = typename TileSrc::Layout::Shape;

    static_assert(ShapeDest::N == ShapeSrc::N, "Tile shapes must match for tile_axpy");
    static_assert(ShapeDest::size() == ShapeSrc::size(), "Tile sizes must match for tile_axpy");

    // Use the register layout to drive the per-thread iteration.
    using RegLayout = tile_layout_register_t<ShapeDest>;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < RegLayout::NumRegs; ++i) {
        const int linear = RegLayout::linear_from_register(i);

        if (!RegLayout::valid(linear))
            break;

        // Read src in its native storage, FMA, write directly to dest.
        auto src_val = tile_read(src, i, linear);
        tile_add(dest, i, linear, src_val * alpha);
    }

    WP_TILE_SYNC();
}

// adj_tile_axpy is defined in tile_reduce.h (needs warp shuffle for adj_alpha reduction)

template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_sub_inplace(TileA& a, TileB& b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace subtraction");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace subtraction");

    // work with register tiles for inplace operations, regardless of the storage type of the input tiles
    auto a_reg = a.copy_to_register();
    auto b_reg = b.copy_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        a_reg.data[i] -= b_reg.data[i];
    }

    a.assign(a_reg);
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void adj_tile_sub_inplace(TileA& a, TileB& b, AdjTileA& adj_a, AdjTileB& adj_b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace subtraction");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace subtraction");

    // allocate storage for adjoints
    auto adj_a_reg = adj_a.grad_to_register();
    auto adj_b_reg = tile_register_like<TileB>();

    using Layout = typename decltype(adj_a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        adj_b_reg.data[i] -= adj_a_reg.data[i];
    }

    adj_b.grad_add(adj_b_reg);
}

template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_bit_and_inplace(TileA& a, TileB& b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace bitwise AND");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace bitwise AND");

    // work with register tiles for inplace operations, regardless of the storage type of the input tiles
    auto a_reg = a.copy_to_register();
    auto b_reg = b.copy_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        a_reg.data[i] &= b_reg.data[i];
    }

    a.assign(a_reg);
}

template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_bit_or_inplace(TileA& a, TileB& b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace bitwise OR");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace bitwise OR");

    // work with register tiles for inplace operations, regardless of the storage type of the input tiles
    auto a_reg = a.copy_to_register();
    auto b_reg = b.copy_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        a_reg.data[i] |= b_reg.data[i];
    }

    a.assign(a_reg);
}

template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_bit_xor_inplace(TileA& a, TileB& b)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;

    // verify shapes and sizes are compatible
    static_assert(ShapeA::N == ShapeB::N, "Tile shapes must match for inplace bitwise XOR");
    static_assert(ShapeA::size() == ShapeB::size(), "Tile sizes must match for inplace bitwise XOR");

    // work with register tiles for inplace operations, regardless of the storage type of the input tiles
    auto a_reg = a.copy_to_register();
    auto b_reg = b.copy_to_register();

    using Layout = typename decltype(a_reg)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        a_reg.data[i] ^= b_reg.data[i];
    }

    a.assign(a_reg);
}


template <int Count, typename... Indices> inline CUDA_CALLABLE tile_coord_t<Count> tile_coord_prefix(Indices... indices)
{
    static_assert(sizeof...(Indices) >= Count, "Not enough indices to form tile coordinate");

    int values[] = { static_cast<int>(indices)... };
    tile_coord_t<Count> coord {};
    for (int dim = 0; dim < Count; ++dim) {
        coord[dim] = values[dim];
    }
    return coord;
}

template <int Index, typename... Indices> inline CUDA_CALLABLE int tile_index_arg(Indices... indices)
{
    int values[] = { static_cast<int>(indices)... };
    return values[Index];
}

template <typename Tile, typename... Indices> inline CUDA_CALLABLE auto tile_extract_impl(Tile& t, Indices... indices)
{
    constexpr int Rank = Tile::Layout::Shape::N;
    constexpr int NumIndices = sizeof...(Indices);
    auto coord = tile_coord_prefix<Rank>(indices...);

    if constexpr (NumIndices == Rank) {
        return t.extract(coord);
    } else if constexpr (is_vector<typename Tile::Type>::value && NumIndices == Rank + 1) {
        return t.extract(coord)[tile_index_arg<Rank>(indices...)];
    } else if constexpr (is_matrix<typename Tile::Type>::value && NumIndices == Rank + 1) {
        return t.extract(coord).get_row(tile_index_arg<Rank>(indices...));
    } else if constexpr (is_matrix<typename Tile::Type>::value && NumIndices == Rank + 2) {
        return extract(t.extract(coord), tile_index_arg<Rank>(indices...), tile_index_arg<Rank + 1>(indices...));
    } else {
        static_assert(always_false<Tile>::value, "tile_extract index count is incompatible with tile dtype and rank");
    }
}

template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i) { return tile_extract_impl(t, i); }
template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i, int j) { return tile_extract_impl(t, i, j); }
template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i, int j, int k)
{
    return tile_extract_impl(t, i, j, k);
}
template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i, int j, int k, int l)
{
    return tile_extract_impl(t, i, j, k, l);
}
template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i, int j, int k, int l, int m)
{
    return tile_extract_impl(t, i, j, k, l, m);
}
template <typename Tile> CUDA_CALLABLE auto tile_extract(Tile& t, int i, int j, int k, int l, int m, int n)
{
    return tile_extract_impl(t, i, j, k, l, m, n);
}

template <typename Tile, typename AdjTile, typename AdjType, typename... Indices>
inline CUDA_CALLABLE void adj_tile_extract_impl(Tile& t, AdjTile& adj_t, AdjType adj_ret, Indices... indices)
{
    (void)t;

    constexpr int Rank = Tile::Layout::Shape::N;
    constexpr int NumIndices = sizeof...(Indices);
    auto coord = tile_coord_prefix<Rank>(indices...);

    if constexpr (NumIndices == Rank) {
        adj_t.adj_extract(coord, adj_ret);
    } else if constexpr (is_vector<typename Tile::Type>::value && NumIndices == Rank + 1) {
        typename Tile::Type vector_adj {};
        vector_adj[tile_index_arg<Rank>(indices...)] = adj_ret;
        adj_t.adj_extract(coord, vector_adj);
    } else if constexpr (is_matrix<typename Tile::Type>::value && NumIndices == Rank + 1) {
        typename Tile::Type matrix_adj {};
        matrix_adj.set_row(tile_index_arg<Rank>(indices...), adj_ret);
        adj_t.adj_extract(coord, matrix_adj);
    } else if constexpr (is_matrix<typename Tile::Type>::value && NumIndices == Rank + 2) {
        typename Tile::Type matrix_adj {};
        matrix_adj.element_ref(tile_index_arg<Rank>(indices...), tile_index_arg<Rank + 1>(indices...)) = adj_ret;
        adj_t.adj_extract(coord, matrix_adj);
    } else {
        static_assert(
            always_false<Tile>::value, "adj_tile_extract index count is incompatible with tile dtype and rank"
        );
    }
}

template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_extract(Tile& t, int i, AdjTile& adj_t, int adj_i, typename Tile::Type adj_ret)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i);
}
template <typename Tile, typename AdjTile, typename AdjType>
CUDA_CALLABLE void adj_tile_extract(Tile& t, int i, int j, AdjTile& adj_t, int adj_i, int adj_j, AdjType adj_ret)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i, j);
}
template <typename Tile, typename AdjTile, typename AdjType>
CUDA_CALLABLE void
adj_tile_extract(Tile& t, int i, int j, int k, AdjTile& adj_t, int adj_i, int adj_j, int adj_k, AdjType adj_ret)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i, j, k);
}
template <typename Tile, typename AdjTile, typename AdjType>
CUDA_CALLABLE void adj_tile_extract(
    Tile& t, int i, int j, int k, int l, AdjTile& adj_t, int adj_i, int adj_j, int adj_k, int adj_l, AdjType adj_ret
)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i, j, k, l);
}
template <typename Tile, typename AdjTile, typename AdjType>
CUDA_CALLABLE void adj_tile_extract(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    int m,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    int adj_m,
    AdjType adj_ret
)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i, j, k, l, m);
}
template <typename Tile, typename AdjTile, typename AdjType>
CUDA_CALLABLE void adj_tile_extract(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    int m,
    int n,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    int adj_m,
    int adj_n,
    AdjType adj_ret
)
{
    adj_tile_extract_impl(t, adj_t, adj_ret, i, j, k, l, m, n);
}

// Per-thread scatter-add into a shared tile.
// All threads must call this cooperatively; each thread whose
// `has_value` is true atomically adds `value` at the given index.
//
// Multiple threads may target the same index — atomics ensure correctness.
// A synchronization barrier follows so the updated values are visible to
// all threads after the call returns.
template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, typename Tile::Type value, bool has_value)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0)));
    if (has_value)
        tile_atomic_add_value(&t.data(tile_coord(i)), value);
    WP_TILE_SYNC();
}

template <bool Atomic, typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, typename Tile::Type value, bool has_value)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0)));
    if (has_value) {
        if constexpr (Atomic)
            tile_atomic_add_value(&t.data(tile_coord(i)), value);
        else
            t.data(tile_coord(i)) += value;
    }
    WP_TILE_SYNC();
}

template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, int j, typename Tile::Type value, bool has_value)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1)));
    if (has_value)
        tile_atomic_add_value(&t.data(tile_coord(i, j)), value);
    WP_TILE_SYNC();
}

template <bool Atomic, typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, int j, typename Tile::Type value, bool has_value)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1)));
    if (has_value) {
        if constexpr (Atomic)
            tile_atomic_add_value(&t.data(tile_coord(i, j)), value);
        else
            t.data(tile_coord(i, j)) += value;
    }
    WP_TILE_SYNC();
}

template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, int j, int k, typename Tile::Type value, bool has_value)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2))
    );
    if (has_value)
        tile_atomic_add_value(&t.data(tile_coord(i, j, k)), value);
    WP_TILE_SYNC();
}

template <bool Atomic, typename Tile>
inline CUDA_CALLABLE void tile_scatter_add(Tile& t, int i, int j, int k, typename Tile::Type value, bool has_value)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2))
    );
    if (has_value) {
        if constexpr (Atomic)
            tile_atomic_add_value(&t.data(tile_coord(i, j, k)), value);
        else
            t.data(tile_coord(i, j, k)) += value;
    }
    WP_TILE_SYNC();
}

template <typename Tile>
inline CUDA_CALLABLE void
tile_scatter_add(Tile& t, int i, int j, int k, int l, typename Tile::Type value, bool has_value)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2) && l >= 0 && l < Tile::Layout::Shape::dim(3))
    );
    if (has_value)
        tile_atomic_add_value(&t.data(tile_coord(i, j, k, l)), value);
    WP_TILE_SYNC();
}

template <bool Atomic, typename Tile>
inline CUDA_CALLABLE void
tile_scatter_add(Tile& t, int i, int j, int k, int l, typename Tile::Type value, bool has_value)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2) && l >= 0 && l < Tile::Layout::Shape::dim(3))
    );
    if (has_value) {
        if constexpr (Atomic)
            tile_atomic_add_value(&t.data(tile_coord(i, j, k, l)), value);
        else
            t.data(tile_coord(i, j, k, l)) += value;
    }
    WP_TILE_SYNC();
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0)));
    if (t.grad.ptr && has_value)
        adj_value += t.grad(tile_coord(i));
    WP_TILE_SYNC();
}

// Adjoint for non-atomic variant (delegates to atomic adjoint)
template <bool Atomic, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    adj_tile_scatter_add(t, i, value, has_value, adj_t, adj_i, adj_value, adj_has_value);
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    assert(!has_value || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1)));
    if (t.grad.ptr && has_value)
        adj_value += t.grad(tile_coord(i, j));
    WP_TILE_SYNC();
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    int k,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2))
    );
    if (t.grad.ptr && has_value)
        adj_value += t.grad(tile_coord(i, j, k));
    WP_TILE_SYNC();
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    int& adj_l,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    assert(
        !has_value
        || (i >= 0 && i < Tile::Layout::Shape::dim(0) && j >= 0 && j < Tile::Layout::Shape::dim(1) && k >= 0
            && k < Tile::Layout::Shape::dim(2) && l >= 0 && l < Tile::Layout::Shape::dim(3))
    );
    if (t.grad.ptr && has_value)
        adj_value += t.grad(tile_coord(i, j, k, l));
    WP_TILE_SYNC();
}

// Adjoints for non-atomic ND variants (delegate to atomic adjoints)
template <bool Atomic, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    adj_tile_scatter_add(t, i, j, value, has_value, adj_t, adj_i, adj_j, adj_value, adj_has_value);
}

template <bool Atomic, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    int k,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    adj_tile_scatter_add(t, i, j, k, value, has_value, adj_t, adj_i, adj_j, adj_k, adj_value, adj_has_value);
}

template <bool Atomic, typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_add(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    int& adj_l,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    adj_tile_scatter_add(t, i, j, k, l, value, has_value, adj_t, adj_i, adj_j, adj_k, adj_l, adj_value, adj_has_value);
}


// Per-thread write into a shared tile.
// All threads must call this cooperatively; each thread whose
// `has_value` is true writes `value` at index `i`.
//
// Each index should be written by at most one thread per call. If multiple
// threads write to the same index, the result is undefined (data race in the
// forward pass, incorrect gradients in the backward pass).
template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_masked(Tile& t, int i, typename Tile::Type value, bool has_value)
{
    if (has_value)
        t.data(tile_coord(i)) = value;
    WP_TILE_SYNC();
}

template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_masked(Tile& t, int i, int j, typename Tile::Type value, bool has_value)
{
    if (has_value)
        t.data(tile_coord(i, j)) = value;
    WP_TILE_SYNC();
}
template <typename Tile>
inline CUDA_CALLABLE void tile_scatter_masked(Tile& t, int i, int j, int k, typename Tile::Type value, bool has_value)
{
    if (has_value)
        t.data(tile_coord(i, j, k)) = value;
    WP_TILE_SYNC();
}
template <typename Tile>
inline CUDA_CALLABLE void
tile_scatter_masked(Tile& t, int i, int j, int k, int l, typename Tile::Type value, bool has_value)
{
    if (has_value)
        t.data(tile_coord(i, j, k, l)) = value;
    WP_TILE_SYNC();
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_masked(
    Tile& t,
    int i,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    if (t.grad.ptr && has_value) {
        adj_value += t.grad(tile_coord(i));
        t.grad(tile_coord(i)) = typename Tile::Type {};
    }
    WP_TILE_SYNC();
}
template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_masked(
    Tile& t,
    int i,
    int j,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    if (t.grad.ptr && has_value) {
        adj_value += t.grad(tile_coord(i, j));
        t.grad(tile_coord(i, j)) = typename Tile::Type {};
    }
    WP_TILE_SYNC();
}
template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_masked(
    Tile& t,
    int i,
    int j,
    int k,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    if (t.grad.ptr && has_value) {
        adj_value += t.grad(tile_coord(i, j, k));
        t.grad(tile_coord(i, j, k)) = typename Tile::Type {};
    }
    WP_TILE_SYNC();
}
template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_scatter_masked(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    typename Tile::Type value,
    bool has_value,
    AdjTile& adj_t,
    int& adj_i,
    int& adj_j,
    int& adj_k,
    int& adj_l,
    typename Tile::Type& adj_value,
    bool& adj_has_value
)
{
    if (t.grad.ptr && has_value) {
        adj_value += t.grad(tile_coord(i, j, k, l));
        t.grad(tile_coord(i, j, k, l)) = typename Tile::Type {};
    }
    WP_TILE_SYNC();
}


template <typename Tile> CUDA_CALLABLE void tile_add_inplace(Tile& t, int i, typename Tile::Type value)
{
    t.add_inplace(tile_coord(i), value);
}
template <typename Tile> CUDA_CALLABLE void tile_add_inplace(Tile& t, int i, int j, typename Tile::Type value)
{
    t.add_inplace(tile_coord(i, j), value);
}
template <typename Tile> CUDA_CALLABLE void tile_add_inplace(Tile& t, int i, int j, int k, typename Tile::Type value)
{
    t.add_inplace(tile_coord(i, j, k), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_add_inplace(Tile& t, int i, int j, int k, int l, typename Tile::Type value)
{
    t.add_inplace(tile_coord(i, j, k, l), value);
}

template <typename Tile> CUDA_CALLABLE void tile_sub_inplace(Tile& t, int i, typename Tile::Type value)
{
    t.sub_inplace(tile_coord(i), value);
}
template <typename Tile> CUDA_CALLABLE void tile_sub_inplace(Tile& t, int i, int j, typename Tile::Type value)
{
    t.sub_inplace(tile_coord(i, j), value);
}
template <typename Tile> CUDA_CALLABLE void tile_sub_inplace(Tile& t, int i, int j, int k, typename Tile::Type value)
{
    t.sub_inplace(tile_coord(i, j, k), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_sub_inplace(Tile& t, int i, int j, int k, int l, typename Tile::Type value)
{
    t.sub_inplace(tile_coord(i, j, k, l), value);
}

template <typename Tile> CUDA_CALLABLE void tile_bit_and_inplace(Tile& t, int i, typename Tile::Type value)
{
    t.bit_and_inplace(tile_coord(i), value);
}
template <typename Tile> CUDA_CALLABLE void tile_bit_and_inplace(Tile& t, int i, int j, typename Tile::Type value)
{
    t.bit_and_inplace(tile_coord(i, j), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_bit_and_inplace(Tile& t, int i, int j, int k, typename Tile::Type value)
{
    t.bit_and_inplace(tile_coord(i, j, k), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_bit_and_inplace(Tile& t, int i, int j, int k, int l, typename Tile::Type value)
{
    t.bit_and_inplace(tile_coord(i, j, k, l), value);
}

template <typename Tile> CUDA_CALLABLE void tile_bit_or_inplace(Tile& t, int i, typename Tile::Type value)
{
    t.bit_or_inplace(tile_coord(i), value);
}
template <typename Tile> CUDA_CALLABLE void tile_bit_or_inplace(Tile& t, int i, int j, typename Tile::Type value)
{
    t.bit_or_inplace(tile_coord(i, j), value);
}
template <typename Tile> CUDA_CALLABLE void tile_bit_or_inplace(Tile& t, int i, int j, int k, typename Tile::Type value)
{
    t.bit_or_inplace(tile_coord(i, j, k), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_bit_or_inplace(Tile& t, int i, int j, int k, int l, typename Tile::Type value)
{
    t.bit_or_inplace(tile_coord(i, j, k, l), value);
}

template <typename Tile> CUDA_CALLABLE void tile_bit_xor_inplace(Tile& t, int i, typename Tile::Type value)
{
    t.bit_xor_inplace(tile_coord(i), value);
}
template <typename Tile> CUDA_CALLABLE void tile_bit_xor_inplace(Tile& t, int i, int j, typename Tile::Type value)
{
    t.bit_xor_inplace(tile_coord(i, j), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_bit_xor_inplace(Tile& t, int i, int j, int k, typename Tile::Type value)
{
    t.bit_xor_inplace(tile_coord(i, j, k), value);
}
template <typename Tile>
CUDA_CALLABLE void tile_bit_xor_inplace(Tile& t, int i, int j, int k, int l, typename Tile::Type value)
{
    t.bit_xor_inplace(tile_coord(i, j, k, l), value);
}

template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_add_inplace(
    Tile& t, int i, typename Tile::Type value, AdjTile& adj_t, int adj_i, typename Tile::Type& adj_value
)
{
    adj_t.adj_add_inplace(tile_coord(i), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_add_inplace(
    Tile& t,
    int i,
    int j,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_add_inplace(tile_coord(i, j), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_add_inplace(
    Tile& t,
    int i,
    int j,
    int k,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_add_inplace(tile_coord(i, j, k), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_add_inplace(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_add_inplace(tile_coord(i, j, k, l), adj_value);
}

template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_sub_inplace(
    Tile& t, int i, typename Tile::Type value, AdjTile& adj_t, int adj_i, typename Tile::Type& adj_value
)
{
    adj_t.adj_sub_inplace(tile_coord(i), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_sub_inplace(
    Tile& t,
    int i,
    int j,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_sub_inplace(tile_coord(i, j), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_sub_inplace(
    Tile& t,
    int i,
    int j,
    int k,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_sub_inplace(tile_coord(i, j, k), adj_value);
}
template <typename Tile, typename AdjTile>
CUDA_CALLABLE void adj_tile_sub_inplace(
    Tile& t,
    int i,
    int j,
    int k,
    int l,
    typename Tile::Type value,
    AdjTile& adj_t,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    typename Tile::Type& adj_value
)
{
    adj_t.adj_sub_inplace(tile_coord(i, j, k, l), adj_value);
}


// FFT / IFFT macros and implementations live in tile_fft.h. They forward to
// `wp::tile_fft_entry`, which selects between CPU sequential, GPU cooperative,
// or cuFFTDx LTO at template-instantiation time based on `wp_is_null_func`.
// tile_fft.h opens its own `namespace wp { ... }`, so we close the surrounding
// one to avoid nesting it as `wp::wp`.
}  // namespace wp
#include "tile_fft.h"
namespace wp {

template <typename Tile> inline CUDA_CALLABLE auto tile_transpose(Tile& t)
{
    static_assert(Tile::Layout::Shape::N == 2, "Expected Tile::Layout::Shape::N == 2");

    // alias incoming tile
    constexpr int M = Tile::Layout::Shape::dim(0);
    constexpr int N = Tile::Layout::Shape::dim(1);

    constexpr int StrideM = Tile::Layout::Stride::dim(0);
    constexpr int StrideN = Tile::Layout::Stride::dim(1);

    return tile_shared_t<
        typename Tile::Type, tile_layout_strided_t<tile_shape_t<N, M>, tile_stride_t<StrideN, StrideM>>, false>(
        t.data.ptr, t.grad.ptr
    );
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_transpose(Tile& t, Tile& adj_t, AdjTile& adj_ret)
{
    auto a = tile_transpose(adj_ret);
    auto& b = adj_t;

    adj_t.assign(tile_add(a, b));
}

template <int N, int StrideN, typename Tile> inline CUDA_CALLABLE auto tile_broadcast(Tile& t)
{
    // alias incoming tile with new strides
    return tile_shared_t<typename Tile::Type, tile_layout_strided_t<tile_shape_t<N>, tile_stride_t<StrideN>>, false>(
        t.data.ptr, t.grad.ptr
    );
}

template <int M, int N, int StrideM, int StrideN, typename Tile> inline CUDA_CALLABLE auto tile_broadcast(Tile& t)
{
    // alias incoming tile with new strides
    return tile_shared_t<
        typename Tile::Type, tile_layout_strided_t<tile_shape_t<M, N>, tile_stride_t<StrideM, StrideN>>, false>(
        t.data.ptr, t.grad.ptr
    );
}

template <int M, int N, int O, int StrideM, int StrideN, int StrideO, typename Tile>
inline CUDA_CALLABLE auto tile_broadcast(Tile& t)
{
    // alias incoming tile with new strides
    return tile_shared_t<
        typename Tile::Type, tile_layout_strided_t<tile_shape_t<M, N, O>, tile_stride_t<StrideM, StrideN, StrideO>>,
        false>(t.data.ptr, t.grad.ptr);
}

template <int M, int N, int O, int P, int StrideM, int StrideN, int StrideO, int StrideP, typename Tile>
inline CUDA_CALLABLE auto tile_broadcast(Tile& t)
{
    // alias incoming tile with new strides
    return tile_shared_t<
        typename Tile::Type,
        tile_layout_strided_t<tile_shape_t<M, N, O, P>, tile_stride_t<StrideM, StrideN, StrideO, StrideP>>, false>(
        t.data.ptr, t.grad.ptr
    );
}

template <typename Tile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_broadcast(Tile& t, Tile& adj_t, AdjTile& adj_ret)
{
    // nop, since memory is aliased, grads already accumulated
}


template <typename ReturnTile, typename Tile, typename... Indices>
inline CUDA_CALLABLE auto tile_view(Tile& t, Indices... indices)
{
    auto c = tile_coord(indices...);

    // return new tile with same strides
    typename Tile::Type* data_ptr = &t.data(c);
    typename Tile::Type* grad_ptr = nullptr;

    if (t.grad.ptr)
        grad_ptr = &t.grad(c);

    return ReturnTile(data_ptr, grad_ptr);
}


// Gather along a single axis: out[..., k, ...] = src[..., indices[k], ...].
// `indices` is a 1D tile of integers whose length equals the output extent along
// `axis`. The result is a register tile (a fresh copy, not an alias of `src`).
template <unsigned... Shape, typename Tile, typename IndicesTile>
inline CUDA_CALLABLE auto tile_slice_indexed(Tile& src, IndicesTile& indices, int axis)
{
    using T = typename Tile::Type;
    using SrcShape = typename Tile::Layout::Shape;
    auto out = tile_register_t<T, tile_layout_register_t<tile_shape_t<Shape...>>>();

    out.apply([&](int reg, auto c) {
        auto sc = c;
        // wrap negative indices against the source axis length (NumPy semantics)
        int idx = indices.data(c[axis]);
        if (idx < 0)
            idx += SrcShape::dim(axis);
        sc.indices[axis] = idx;
        out.data[reg] = src.data(sc);
    });

    return out;
}

template <unsigned... Shape, typename Tile, typename IndicesTile, typename AdjTile>
inline CUDA_CALLABLE void adj_tile_slice_indexed(
    Tile& src, IndicesTile& indices, int axis, Tile& adj_src, IndicesTile& adj_indices, int adj_axis, AdjTile& adj_ret
)
{
    // scatter gradients from the gathered result back onto the selected source
    // rows; multiple output rows may map to the same source row (duplicate
    // indices) so the accumulation must be atomic
    if (src.grad.ptr == nullptr)
        return;

    using SrcShape = typename Tile::Layout::Shape;
    auto adj_ret_reg = adj_ret.grad_to_register();

    adj_ret_reg.apply([&](int reg, auto c) {
        auto sc = c;
        // wrap negative indices to match the forward gather
        int idx = indices.data(c[axis]);
        if (idx < 0)
            idx += SrcShape::dim(axis);
        sc.indices[axis] = idx;
        tile_adj_atomic_add_value(&src.grad(sc), adj_ret_reg.data[reg]);
    });

    WP_TILE_SYNC();
}


template <typename ReturnTile, typename Tile> inline CUDA_CALLABLE auto tile_squeeze(Tile& t)
{
    // ReturnTile layout is set in builtins.py
    typename Tile::Type* data_ptr = t.data.ptr;
    typename Tile::Type* grad_ptr = nullptr;

    if (t.grad.ptr)
        grad_ptr = t.grad.ptr;

    return ReturnTile(data_ptr, grad_ptr);
}

template <typename Tile, typename AdjTile, typename AdjReturnTile>
inline CUDA_CALLABLE void adj_tile_squeeze(Tile& t, AdjTile& adj_t, AdjReturnTile& adj_ret)
{
    // nop, since memory is aliased, grads already accumulated
}


template <typename ReturnTile, typename Tile> inline CUDA_CALLABLE auto tile_reshape(Tile& t)
{
    // ReturnTile layout is set in builtins.py
    typename Tile::Type* data_ptr = t.data.ptr;
    typename Tile::Type* grad_ptr = nullptr;

    if (t.grad.ptr)
        grad_ptr = t.grad.ptr;

    return ReturnTile(data_ptr, grad_ptr);
}

template <typename Tile, typename AdjTile, typename AdjReturnTile>
inline CUDA_CALLABLE void adj_tile_reshape(Tile& t, AdjTile& adj_t, AdjReturnTile& adj_ret)
{
    // nop, since memory is aliased, grads already accumulated
}


template <typename ReturnTile, typename Tile> inline CUDA_CALLABLE auto tile_astype(Tile& t)
{
    // verify shapes and sizes are compatible
    using ShapeIn = typename Tile::Layout::Shape;
    using ShapeOut = typename ReturnTile::Layout::Shape;

    static_assert(ShapeIn::N == ShapeOut::N, "Tile shapes must match for data type casting");
    static_assert(ShapeIn::size() == ShapeOut::size(), "Tile sizes must match for data type casting");

    // work with register tiles for type casting
    auto t_reg = t.copy_to_register();
    auto result = tile_register_like<ReturnTile>();

    using Layout = typename decltype(result)::Layout;

    WP_PRAGMA_UNROLL
    for (int i = 0; i < Layout::NumRegs; ++i) {
        const int linear = Layout::linear_from_register(i);

        if (!Layout::valid(linear))
            break;

        result.data[i] = static_cast<typename ReturnTile::Type>(t_reg.data[i]);
    }

    return result;
}

template <typename Tile, typename AdjTile, typename AdjReturnTile>
inline CUDA_CALLABLE void adj_tile_astype(Tile& t, AdjTile& adj_t, AdjReturnTile& adj_ret)
{
    // gradients only flow between float conversions
    if constexpr (
        (is_same<typename AdjTile::Type, wp::float16>::value
#ifndef WP_NO_BFLOAT16
         || is_same<typename AdjTile::Type, wp::bfloat16>::value
#endif
         || is_same<typename AdjTile::Type, wp::float32>::value || is_same<typename AdjTile::Type, wp::float64>::value)
        && (is_same<typename AdjReturnTile::Type, wp::float16>::value
#ifndef WP_NO_BFLOAT16
            || is_same<typename AdjReturnTile::Type, wp::bfloat16>::value
#endif
            || is_same<typename AdjReturnTile::Type, wp::float32>::value
            || is_same<typename AdjReturnTile::Type, wp::float64>::value)
    ) {
        auto adj_ret_reg = adj_ret.grad_to_register();
        auto adj_t_reg = tile_register_like<AdjTile>();

        using Layout = typename decltype(adj_t_reg)::Layout;

        WP_PRAGMA_UNROLL
        for (int i = 0; i < Layout::NumRegs; ++i) {
            adj_t_reg.data[i] += static_cast<typename AdjTile::Type>(adj_ret_reg.data[i]);
        }

        adj_t.grad_add(adj_t_reg);
    }
}


template <typename T, typename SharedLayout, bool Owner>
inline CUDA_CALLABLE void assign(
    tile_shared_t<T, SharedLayout, Owner>& dest,
    const tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& src
)
{
    dest = src;
}

template <typename T, typename SharedLayout, bool Owner>
inline CUDA_CALLABLE void adj_assign(
    tile_shared_t<T, SharedLayout, Owner>& dest,
    const tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& src,
    tile_shared_t<T, SharedLayout, Owner>& adj_dest,
    tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& adj_src
)
{
    using RegLayout = tile_layout_register_t<typename SharedLayout::Shape>;

    (void)src;
    (void)adj_dest;

    if (dest.grad.ptr == nullptr) {
        return;
    }

    WP_PRAGMA_UNROLL
    for (int i = 0; i < RegLayout::NumRegs; ++i) {
        const int linear = RegLayout::linear_from_register(i);
        if (!RegLayout::valid(linear))
            break;

        adj_src.data[i] += dest.grad(linear);
    }

    WP_TILE_SYNC();
    // Overwritten destinations do not contribute to the pre-assignment dest value.
    for (int i = WP_TILE_THREAD_IDX; i < SharedLayout::Size; i += WP_TILE_BLOCK_DIM) {
        dest.grad(i) = T {};
    }
    WP_TILE_SYNC();
}

template <typename T, typename SharedLayout, bool Owner>
inline CUDA_CALLABLE void assign(
    tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& dest,
    const tile_shared_t<T, SharedLayout, Owner>& src
)
{
    dest.assign(src.copy_to_register());
}

template <typename T, typename SharedLayout, bool Owner>
inline CUDA_CALLABLE void adj_assign(
    tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& dest,
    const tile_shared_t<T, SharedLayout, Owner>& src,
    tile_register_t<T, tile_layout_register_t<typename SharedLayout::Shape>>& adj_dest,
    tile_shared_t<T, SharedLayout, Owner>& adj_src
)
{
    (void)dest;
    (void)src;

    if (adj_src.grad.ptr != nullptr) {
        adj_src.grad_add(adj_dest);
    }

    // Overwritten destinations do not contribute to the pre-assignment dest value.
    adj_dest.zero();
}


template <typename TileA, typename Scalar, typename... Indices>
inline CUDA_CALLABLE void tile_element_assign(TileA& dest, const Scalar& src, Indices... indices)
{
    constexpr int Rank = TileA::Layout::Shape::N;
    constexpr int NumIndices = sizeof...(Indices);
    auto coord = tile_coord_prefix<Rank>(indices...);

    if constexpr (NumIndices == Rank) {
        dest.data(coord) = src;
    } else if constexpr (is_vector<typename TileA::Type>::value && NumIndices == Rank + 1) {
        dest.data(coord)[tile_index_arg<Rank>(indices...)] = src;
    } else if constexpr (is_matrix<typename TileA::Type>::value && NumIndices == Rank + 1) {
        dest.data(coord).set_row(tile_index_arg<Rank>(indices...), src);
    } else if constexpr (is_matrix<typename TileA::Type>::value && NumIndices == Rank + 2) {
        dest.data(coord).element_ref(tile_index_arg<Rank>(indices...), tile_index_arg<Rank + 1>(indices...)) = src;
    } else {
        static_assert(always_false<TileA>::value, "assign index count is incompatible with tile dtype and rank");
    }

    WP_TILE_SYNC();
}

template <typename TileA, typename Scalar, typename... Indices>
inline CUDA_CALLABLE void tile_element_adj_assign(TileA& dest, Scalar& adj_src, Indices... indices)
{
    if (dest.grad.ptr == nullptr) {
        return;
    }

    constexpr int Rank = TileA::Layout::Shape::N;
    constexpr int NumIndices = sizeof...(Indices);
    auto coord = tile_coord_prefix<Rank>(indices...);

    if constexpr (NumIndices == Rank) {
        adj_src += dest.grad(coord);
        dest.grad(coord) = typename TileA::Type {};
    } else if constexpr (is_vector<typename TileA::Type>::value && NumIndices == Rank + 1) {
        adj_src += dest.grad(coord)[tile_index_arg<Rank>(indices...)];
        dest.grad(coord)[tile_index_arg<Rank>(indices...)] = Scalar {};
    } else if constexpr (is_matrix<typename TileA::Type>::value && NumIndices == Rank + 1) {
        adj_src += dest.grad(coord).get_row(tile_index_arg<Rank>(indices...));
        dest.grad(coord).set_row(tile_index_arg<Rank>(indices...), Scalar {});
    } else if constexpr (is_matrix<typename TileA::Type>::value && NumIndices == Rank + 2) {
        adj_src += extract(dest.grad(coord), tile_index_arg<Rank>(indices...), tile_index_arg<Rank + 1>(indices...));
        dest.grad(coord).element_ref(tile_index_arg<Rank>(indices...), tile_index_arg<Rank + 1>(indices...))
            = Scalar {};
    } else {
        static_assert(always_false<TileA>::value, "adj_assign index count is incompatible with tile dtype and rank");
    }

    WP_TILE_SYNC();
}

template <typename TileA, typename Scalar> inline CUDA_CALLABLE void assign(TileA& dest, int i, const Scalar& src)
{
    tile_element_assign(dest, src, i);
}
template <typename TileA, typename Scalar>
inline CUDA_CALLABLE void assign(TileA& dest, int i, int j, const Scalar& src)
{
    tile_element_assign(dest, src, i, j);
}
template <typename TileA, typename Scalar>
inline CUDA_CALLABLE void assign(TileA& dest, int i, int j, int k, const Scalar& src)
{
    tile_element_assign(dest, src, i, j, k);
}
template <typename TileA, typename Scalar>
inline CUDA_CALLABLE void assign(TileA& dest, int i, int j, int k, int l, const Scalar& src)
{
    tile_element_assign(dest, src, i, j, k, l);
}
template <typename TileA, typename Scalar>
inline CUDA_CALLABLE void assign(TileA& dest, int i, int j, int k, int l, int m, const Scalar& src)
{
    tile_element_assign(dest, src, i, j, k, l, m);
}
template <typename TileA, typename Scalar>
inline CUDA_CALLABLE void assign(TileA& dest, int i, int j, int k, int l, int m, int n, const Scalar& src)
{
    tile_element_assign(dest, src, i, j, k, l, m, n);
}


template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void
adj_assign(TileA& dest, int i, const Scalar& src, AdjTileA& adj_dest, int adj_i, Scalar& adj_src)
{
    tile_element_adj_assign(dest, adj_src, i);
}
template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void
adj_assign(TileA& dest, int i, int j, const Scalar& src, AdjTileA& adj_dest, int adj_i, int adj_j, Scalar& adj_src)
{
    tile_element_adj_assign(dest, adj_src, i, j);
}
template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void adj_assign(
    TileA& dest,
    int i,
    int j,
    int k,
    const Scalar& src,
    AdjTileA& adj_dest,
    int adj_i,
    int adj_j,
    int adj_k,
    Scalar& adj_src
)
{
    tile_element_adj_assign(dest, adj_src, i, j, k);
}
template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void adj_assign(
    TileA& dest,
    int i,
    int j,
    int k,
    int l,
    const Scalar& src,
    AdjTileA& adj_dest,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    Scalar& adj_src
)
{
    tile_element_adj_assign(dest, adj_src, i, j, k, l);
}
template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void adj_assign(
    TileA& dest,
    int i,
    int j,
    int k,
    int l,
    int m,
    const Scalar& src,
    AdjTileA& adj_dest,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    int adj_m,
    Scalar& adj_src
)
{
    tile_element_adj_assign(dest, adj_src, i, j, k, l, m);
}
template <typename TileA, typename AdjTileA, typename Scalar>
inline CUDA_CALLABLE void adj_assign(
    TileA& dest,
    int i,
    int j,
    int k,
    int l,
    int m,
    int n,
    const Scalar& src,
    AdjTileA& adj_dest,
    int adj_i,
    int adj_j,
    int adj_k,
    int adj_l,
    int adj_m,
    int adj_n,
    Scalar& adj_src
)
{
    tile_element_adj_assign(dest, adj_src, i, j, k, l, m, n);
}

template <typename TileA, typename TileB, int N>
inline CUDA_CALLABLE void tile_assign(TileA& dest, TileB& src, const tile_coord_t<N>& offset)
{
    // Snapshot the source into registers before any thread writes the
    // destination: dest may be a view overlapping src (e.g. t[1:] = t[:-1]),
    // and NumPy assignment semantics require every read to observe the
    // pre-assignment source values.
    auto staged = src.copy_to_register();

    // ensure all reads complete before any writes to (potentially aliasing) dest
    WP_TILE_SYNC();

    tile_assign(dest, staged, offset);
}

template <typename TileA, typename T, typename Layout, int N>
inline CUDA_CALLABLE void tile_assign(TileA& dest, tile_register_t<T, Layout>& src, const tile_coord_t<N>& offset)
{
    WP_PRAGMA_UNROLL
    for (int reg = 0; reg < Layout::NumRegs; ++reg) {
        int linear = Layout::linear_from_register(reg);
        if (!Layout::valid(linear)) {
            break;
        }

        auto c = Layout::coord_from_linear(linear);
        dest.data(c + offset) = src.data[reg];
    }

    WP_TILE_SYNC();
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB, int N, int AdjN>
inline CUDA_CALLABLE void adj_tile_assign(
    TileA& dest,
    TileB& src,
    tile_coord_t<N> offset,
    AdjTileA& adj_dest,
    AdjTileB& adj_src,
    tile_coord_t<AdjN> adj_offset
)
{
    using Layout = typename TileB::Layout;

    (void)adj_dest;
    (void)adj_src;
    (void)adj_offset;

    if (dest.grad.ptr == nullptr) {
        return;
    }

    // Stage the incoming gradients in registers before mutating anything:
    // src may be a view overlapping dest (e.g. t[1:] = t[:-1]), so the reads,
    // the zeroing, and the accumulation must not interleave.
    // GradLayout covers the same source-view coordinates as Layout; it just
    // iterates them in register order so staged values match accumulation.
    using GradLayout = tile_layout_register_t<typename Layout::Shape>;
    tile_register_t<typename TileA::Type, GradLayout> staged;

    // linear_from_register() is monotone, so after the first invalid
    // register slot all later slots are invalid too. grad_add() uses the
    // same guard before reading staged.data[reg].
    WP_PRAGMA_UNROLL
    for (int reg = 0; reg < GradLayout::NumRegs; ++reg) {
        int linear = GradLayout::linear_from_register(reg);
        if (!GradLayout::valid(linear)) {
            break;
        }
        staged.data[reg] = dest.grad(GradLayout::coord_from_linear(linear) + offset);
    }

    // all gradient reads must complete before the destination gradients are zeroed
    WP_TILE_SYNC();

    // Overwritten destinations do not contribute to the pre-assignment dest value.
    // This Layout loop zeroes the same coordinate set staged above, only in
    // the source tile layout order instead of register order.
    WP_PRAGMA_UNROLL
    for (int t = WP_TILE_THREAD_IDX; t < Layout::Size; t += WP_TILE_BLOCK_DIM) {
        dest.grad(Layout::coord_from_linear(t) + offset) = typename TileA::Type {};
    }

    // zeroing must complete before accumulating into (potentially aliasing) src gradients
    WP_TILE_SYNC();

    // src may be a broadcast view whose coordinates share one gradient element;
    // grad_add() accumulates atomically for such non-unique layouts
    src.grad_add(staged);
}

template <
    typename TileA,
    typename T,
    typename Layout,
    typename AdjTileA,
    typename AdjT,
    typename AdjLayout,
    int N,
    int AdjN>
inline CUDA_CALLABLE void adj_tile_assign(
    TileA& dest,
    tile_register_t<T, Layout>& src,
    tile_coord_t<N> offset,
    AdjTileA& adj_dest,
    tile_register_t<AdjT, AdjLayout>& adj_src,
    tile_coord_t<AdjN> adj_offset
)
{
    static_assert(
        Layout::Size == AdjLayout::Size,
        "adj_tile_assign: src and adj_src register tiles must have the same number of elements"
    );

    (void)src;
    (void)adj_dest;
    (void)adj_offset;

    if (dest.grad.ptr == nullptr) {
        return;
    }

    WP_PRAGMA_UNROLL
    for (int reg = 0; reg < Layout::NumRegs; ++reg) {
        int linear = Layout::linear_from_register(reg);
        if (!Layout::valid(linear)) {
            break;
        }

        auto c = Layout::coord_from_linear(linear);
        auto dst_c = c + offset;
        adj_src.data[reg] += dest.grad(dst_c);
        // Overwritten destinations do not contribute to the pre-assignment dest value.
        dest.grad(dst_c) = typename TileA::Type {};
    }

    WP_TILE_SYNC();
}


// codegen entry points, which emit calls like `tile_assign(dest, src, i, j, k)`
// a better approach here would be for codegen to just directly generate `tile_assign(dest, src, tile_coord(i, j, k))`
// i.e.: call the above implementation methods directly, then we could remove these overloads
template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_assign(TileA& dest, TileB& src, int i)
{
    tile_assign(dest, src, tile_coord(i));
}
template <typename TileA, typename TileB> inline CUDA_CALLABLE void tile_assign(TileA& dest, TileB& src, int i, int j)
{
    tile_assign(dest, src, tile_coord(i, j));
}
template <typename TileA, typename TileB>
inline CUDA_CALLABLE void tile_assign(TileA& dest, TileB& src, int i, int j, int k)
{
    tile_assign(dest, src, tile_coord(i, j, k));
}
template <typename TileA, typename TileB>
inline CUDA_CALLABLE void tile_assign(TileA& dest, TileB& src, int i, int j, int k, int l)
{
    tile_assign(dest, src, tile_coord(i, j, k, l));
}

template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void adj_tile_assign(TileA& dest, TileB& src, int i, AdjTileA& adj_dest, AdjTileB& adj_src, int)
{
    adj_tile_assign(dest, src, tile_coord(i), adj_dest, adj_src, tile_coord(0));
}
template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void
adj_tile_assign(TileA& dest, TileB& src, int i, int j, AdjTileA& adj_dest, AdjTileB& adj_src, int, int)
{
    adj_tile_assign(dest, src, tile_coord(i, j), adj_dest, adj_src, tile_coord(0));
}
template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void
adj_tile_assign(TileA& dest, TileB& src, int i, int j, int k, AdjTileA& adj_dest, AdjTileB& adj_src, int, int, int)
{
    adj_tile_assign(dest, src, tile_coord(i, j, k), adj_dest, adj_src, tile_coord(0));
}
template <typename TileA, typename TileB, typename AdjTileA, typename AdjTileB>
inline CUDA_CALLABLE void adj_tile_assign(
    TileA& dest, TileB& src, int i, int j, int k, int l, AdjTileA& adj_dest, AdjTileB& adj_src, int, int, int, int
)
{
    adj_tile_assign(dest, src, tile_coord(i, j, k, l), adj_dest, adj_src, tile_coord(0));
}


template <typename TileA, typename TileB, typename TileC>
inline CUDA_CALLABLE TileC& tile_diag_add(TileA& a, TileB& b, TileC& c)
{
    using ShapeA = typename TileA::Layout::Shape;
    using ShapeB = typename TileB::Layout::Shape;
    using ShapeC = typename TileC::Layout::Shape;

    static_assert(ShapeA::dim(0) == ShapeA::dim(1), "Expected ShapeA::dim(0) == ShapeA::dim(1)");
    static_assert(ShapeB::dim(0) == ShapeA::dim(0), "Expected ShapeB::dim(0) == ShapeA::dim(0)");
    static_assert(ShapeC::dim(0) == ShapeA::dim(0), "Expected ShapeC::dim(0) == ShapeA::dim(0)");
    static_assert(ShapeC::dim(0) == ShapeC::dim(1), "Expected ShapeC::dim(0) == ShapeC::dim(1)");

    c = a;

    for (int t = WP_TILE_THREAD_IDX; t < ShapeA::dim(0); t += WP_TILE_BLOCK_DIM) {
        c.data(tile_coord(t, t)) += b.data(tile_coord(t));
    }

    WP_TILE_SYNC();

    return c;
}

template <typename TileA, typename TileB, typename TileC, typename AdjTileA, typename AdjTileB, typename AdjTileC>
inline CUDA_CALLABLE void
adj_tile_diag_add(TileA& a, TileB& b, TileC& c, AdjTileA& adj_a, AdjTileB& adj_b, AdjTileC& adj_c, AdjTileC& adj_ret)
{
    // MISSINGADJOINT: adj_a += adj_ret (element-wise); adj_b += diagonal of adj_ret
}


// ---------------------------------------------------------
// Tile Stack
// ---------------------------------------------------------

template <typename T, int Capacity> struct tile_stack_t {
    static_assert(Capacity > 0, "tile_stack_t capacity must be positive");

    T* data;
    int* count;

    // Default constructor: null pointers so the destructor is a safe no-op.
    // Used for adjoint variables which are never allocated.
    inline CUDA_CALLABLE tile_stack_t()
        : data(nullptr)
        , count(nullptr)
    {
    }

    // Move constructor: transfer ownership and nullify source so its destructor
    // is a no-op. Required because the user-declared destructor suppresses
    // implicit move generation, leaving only a copy constructor that would
    // cause a double-free if NRVO is not applied in tile_stack_alloc().
    inline CUDA_CALLABLE tile_stack_t(tile_stack_t&& other)
        : data(other.data)
        , count(other.count)
    {
        other.data = nullptr;
        other.count = nullptr;
    }

    // Delete copy constructor: copying would duplicate the shared-memory
    // pointers and cause a double-free when both objects are destroyed.
    tile_stack_t(const tile_stack_t&) = delete;

    // Assignment from int: initialize count and zero data.
    // Follows the tile pattern where operator= handles initialization
    // (cinit allocates, the forward call triggers init via assignment).
    inline CUDA_CALLABLE tile_stack_t& operator=(int)
    {
#if defined(__CUDA_ARCH__)
        if (WP_TILE_THREAD_IDX == 0)
            *count = 0;
        for (int i = WP_TILE_THREAD_IDX; i < Capacity; i += WP_TILE_BLOCK_DIM)
            data[i] = T {};
#else
        // Redundant initialization keeps the stack valid if lane 0, or any
        // sparse subset of lanes, returned before construction.
        *count = 0;
        if constexpr (WP_TILE_BLOCK_DIM == 1) {
            for (int i = WP_TILE_THREAD_IDX; i < Capacity; i += WP_TILE_BLOCK_DIM)
                data[i] = T {};
        } else {
            for (int i = 0; i < Capacity; ++i)
                data[i] = T {};
        }
#endif
        WP_TILE_SYNC();
        return *this;
    }

    inline CUDA_CALLABLE ~tile_stack_t()
    {
        // LIFO: free counter first (allocated last), then data.
        // Null-pointer guard: adjoint variables are default-constructed with
        // null pointers and must not decrement the allocator.
        if (count)
            tile_shared_storage_t::alloc(-tile_align(sizeof(int)));
        if (data)
            tile_shared_storage_t::alloc(-tile_align(sizeof(T) * Capacity));
    }
};

// Allocate-only factory -- called from cinit() at declaration time.
// Data and count are left uninitialized; the forward call initializes via operator=(int).
template <typename T, int Capacity> inline CUDA_CALLABLE tile_stack_t<T, Capacity> tile_stack_alloc()
{
    tile_stack_t<T, Capacity> s;
    s.data = (T*)tile_shared_storage_t::alloc(sizeof(T) * Capacity);
    s.count = (int*)tile_shared_storage_t::alloc(sizeof(int));
    return s;
}

// Forward call -- returns int{} (0); triggers operator=(int) on the already-allocated struct.
template <typename T, int Capacity> inline CUDA_CALLABLE int tile_stack_init() { return int {}; }

template <typename T, int Capacity>
inline CUDA_CALLABLE int tile_stack_push(tile_stack_t<T, Capacity>& s, T value, bool has_value)
{
    // Leading barrier: ensures any preceding tile_stack_count reads of s.count
    // are complete before this thread writes to s.count via atomic_add.
    // Without this, a count read and a push write could race across threads.
    WP_TILE_SYNC();
    int idx = -1;
    if (has_value) {
        int old = wp::atomic_add(s.count, 1);
        idx = old;
        if (idx < Capacity)
            s.data[idx] = value;
    }
    // Barrier ensures all atomic increments and data writes are visible.
    WP_TILE_SYNC();
    // Non-atomic clamp is safe: the preceding barrier guarantees all atomics are
    // complete, and the following barrier ensures all threads see the clamped value
    // before any subsequent operation.
#if defined(__CUDA_ARCH__)
    if (WP_TILE_THREAD_IDX == 0 && *s.count > Capacity)
#else
    if (*s.count > Capacity)
#endif
        *s.count = Capacity;
    WP_TILE_SYNC();
    return (has_value && idx >= 0 && idx < Capacity) ? idx : -1;
}

template <typename T, int Capacity>
inline CUDA_CALLABLE void tile_stack_pop(tile_stack_t<T, Capacity>& s, T& out_value, int& out_slot)
{
    // Leading barrier: see tile_stack_push comment.
    WP_TILE_SYNC();
    int old = wp::atomic_add(s.count, -1);
    int slot = old - 1;
    bool success = (slot >= 0 && slot < Capacity);
    out_value = T {};
    out_slot = success ? slot : -1;
    if (success)
        out_value = s.data[slot];
    // Barrier ensures all atomic decrements and data reads are visible.
    WP_TILE_SYNC();
    // Count may be deeply negative (all threads decrement atomically).
    // Non-atomic clamp is safe: barriers bracket this write (see push comment).
#if defined(__CUDA_ARCH__)
    if (WP_TILE_THREAD_IDX == 0 && *s.count < 0)
#else
    if (*s.count < 0)
#endif
        *s.count = 0;
    WP_TILE_SYNC();
}

template <typename T, int Capacity> inline CUDA_CALLABLE void tile_stack_clear(tile_stack_t<T, Capacity>& s)
{
    // Leading barrier: see tile_stack_push comment.
    WP_TILE_SYNC();
#if defined(__CUDA_ARCH__)
    if (WP_TILE_THREAD_IDX == 0)
        *s.count = 0;
#else
    *s.count = 0;
#endif
    WP_TILE_SYNC();
}

template <typename T, int Capacity> inline CUDA_CALLABLE int tile_stack_count(tile_stack_t<T, Capacity>& s)
{
    // No WP_TILE_SYNC() needed here. Every operation that writes s.count
    // (tile_stack_init, tile_stack_push, tile_stack_pop, tile_stack_clear)
    // ends with WP_TILE_SYNC(), which acts as both a barrier and a shared
    // memory fence. By the time any thread reaches this call the count is
    // already stable and visible. Interleaved tile operations (tile_load,
    // tile_matmul, etc.) also issue their own WP_TILE_SYNC() calls and
    // cannot alias the stack's bump-allocated storage, so they do not
    // invalidate this guarantee. Omitting the barriers means this function
    // is not cooperative: it may be called by a single thread or from within
    // a divergent branch without deadlocking.
    return *s.count;
}

}  // namespace wp


#ifdef __clang__
#pragma clang diagnostic pop
#endif
