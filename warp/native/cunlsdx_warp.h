// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Glue between warp.optim.least_squares and the vendored cuNLSDx minimizers (warp/native/cunlsdx).
//
// warp.optim.least_squares generates, per problem structure, six Warp functions (load, store,
// plus, linearize, constrain, bound) over a generated Args struct. The internal builtin
// `cunlsdx_minimize` passes them here as callables, with the cuSolverDx LTO entry points when the
// minimizer uses them; this header wraps them into a cuNLSDx evaluator and a linear-solver policy
// and runs one minimizer on one problem.

#pragma once

#if defined(__CUDACC__)
#include "cunlsdx/cunlsdx.cuh"
#endif

namespace wp {
namespace cunlsdx_glue {

// Which minimizer a call runs (warp.optim.least_squares._native.Kind).
enum Kind : int {
    kGaussNewton = 0,
    kLevenbergMarquardt = 1,
    kAugmentedLagrangian = 2,
};

#if defined(__CUDACC__)

// The cuNLSDx evaluator contract, answered by the generated Warp functions. Buffers are handed
// to them as Warp arrays: the scratch states and steps, and one instance's block (rows, Jacobian,
// columns, and three ints of metadata: first row, rows, columns).
template <
    class ShapeT,
    class Args,
    class Load,
    class Store,
    class Plus,
    class Linearize,
    class Constrain,
    class BoundFn>
struct Evaluator {
    using Shape = ShapeT;

    Args& args;
    Load load_fn;
    Store store_fn;
    Plus plus_fn;
    Linearize linearize_fn;
    Constrain constrain_fn;
    BoundFn bound_fn;

    template <class T> static CUDA_CALLABLE array_t<T> view(const T* data, int size)
    {
        return array_t<T>(const_cast<T*>(data), size);
    }

    __device__ void load(int p, int s, float* x) const { load_fn(args, p, s, view(x, Shape::ambient)); }

    __device__ void store(int p, int s, const float* x) const { store_fn(args, p, s, view(x, Shape::ambient)); }

    __device__ void plus(int s, const float* x, const float* d, float* y) const
    {
        plus_fn(args, s, view(x, Shape::ambient), view(d, Shape::tangent), view(y, Shape::ambient));
    }

    __device__ float linearize(int p, int f, const float* x, ::cunlsdx::Linearization& out) const
    {
        int32 meta[3];
        const float cost = linearize_fn(
            args, p, f, view(x, Shape::ambient), view(out.residuals, Shape::max_rows),
            view(out.jacobian, Shape::max_rows * Shape::max_columns), view(out.columns, Shape::max_columns),
            view(meta, 3), int32(out.want_jacobian)
        );
        describe(out, meta);
        return cost;
    }

    __device__ void constrain(int p, int c, const float* x, ::cunlsdx::Linearization& out) const
    {
        int32 meta[3];
        constrain_fn(
            args, p, c, view(x, Shape::ambient), view(out.residuals, Shape::max_rows),
            view(out.jacobian, Shape::max_rows * Shape::max_columns), view(out.columns, Shape::max_columns),
            view(meta, 3), int32(out.want_jacobian)
        );
        describe(out, meta);
    }

    __device__::cunlsdx::Bound bound(int p, int i, const float* x) const
    {
        const vec_t<3, float32> b = bound_fn(args, p, i, view(x, Shape::ambient));
        return { b[0], b[1], b[2] };
    }

private:
    static __device__ void describe(::cunlsdx::Linearization& out, const int32* meta)
    {
        out.first_row = meta[0];
        out.num_rows = meta[1];
        out.num_columns = meta[2];
    }
};

// cuSolverDx Cholesky through Warp's LTO entry points (potrf, potrs on a row-major N x N lower
// triangle in shared memory), collective over the block they were built for.
template <class Potrf, class Potrs> struct LtoCholesky {
    Potrf potrf;
    Potrs potrs;
    int* info;  // one int of shared memory

    template <int N, class Group> __device__ bool Factorize(float* A) const
    {
        if (Group::Lane() == 0) {
            *info = 0;
        }
        Group::Sync();
        potrf(A, info);
        Group::Sync();
        return *info == 0;
    }

    template <int N, class Group> __device__ void Solve(const float* L, float* b) const
    {
        potrs(const_cast<float*>(L), b);
        Group::Sync();
    }
};

// The cuNLSDx execution: BlockDim threads per problem, or one thread per problem (BlockDim 1).
template <int BlockDim> struct ExecOf {
    using type = ::cunlsdx::Block<BlockDim>;
};
template <> struct ExecOf<1> {
    using type = ::cunlsdx::Thread;
};

// The cuNLSDx minimizer class of a Kind.
template <int K, class Shape, class Exec, class Linear> struct MinimizerOf;
template <class Shape, class Exec, class Linear> struct MinimizerOf<kGaussNewton, Shape, Exec, Linear> {
    using type = ::cunlsdx::GaussNewton<Shape, Exec, Linear>;
};
template <class Shape, class Exec, class Linear> struct MinimizerOf<kLevenbergMarquardt, Shape, Exec, Linear> {
    using type = ::cunlsdx::LevenbergMarquardt<Shape, Exec, Linear>;
};
template <class Shape, class Exec, class Linear> struct MinimizerOf<kAugmentedLagrangian, Shape, Exec, Linear> {
    using type = ::cunlsdx::AugmentedLagrangian<Shape, Exec, Linear>;
};

// The Python mirrors of the minimizer's structs and sizes must match C++.
template <class Minimizer, int SolveStateBytes, int ScratchBytes, int OptionsBytes> __device__ void check()
{
    static_assert(
        sizeof(typename Minimizer::SolveState) == SolveStateBytes,
        "cunlsdx_minimize: the SolveState size differs between Python and C++"
    );
    static_assert(
        Minimizer::scratch_bytes == ScratchBytes, "cunlsdx_minimize: the scratch size differs between Python and C++"
    );
    static_assert(
        sizeof(typename Minimizer::Options) == OptionsBytes,
        "cunlsdx_minimize: the options struct differs between Python and C++"
    );
    static_assert(sizeof(::cunlsdx::Result) == 24, "cunlsdx_minimize: ls.Result must mirror cunlsdx::Result");
}

// Runs a minimizer on one problem and writes its result (by the group's first thread). The
// options, per-problem state and results live in the generated Args struct (fields `options`,
// `solve_state` and `result`), whose Python mirrors have the C++ layouts (checked in minimize).
template <class Minimizer, class EvaluatorT, class Args>
__device__ void run(Minimizer& minimizer, const EvaluatorT& evaluator, Args& args, int problem, int start, int budget)
{
    namespace dx = ::cunlsdx;
    using State = typename Minimizer::SolveState;
    const auto& options = *reinterpret_cast<const typename Minimizer::Options*>(args.options.data);
    State& state = reinterpret_cast<State*>(args.solve_state.data)[problem];
    const dx::Result r = minimizer.minimize(evaluator, problem, options, state, static_cast<dx::Start>(start), budget);
    if (Minimizer::Group::Lane() == 0) {
        reinterpret_cast<dx::Result*>(args.result.data)[problem] = r;
    }
    Minimizer::Group::Sync();  // the result is visible to the whole group on return
}

// One minimizer on one problem. With BlockDim > 1 every thread of the block calls it (Warp's
// tiled launch) and the scratch is shared memory; with BlockDim 1 each thread solves its own
// problem with its scratch in local memory (a plain launch). Potrf and Potrs are cuSolverDx LTO
// entry points, or 0 for the built-in Cholesky.
template <
    int K,
    int Tangent,
    int Ambient,
    int Rows,
    int States,
    int Factors,
    int EqualityRows,
    int InequalityRows,
    int Constraints,
    int Bounded,
    int MaxRows,
    int MaxColumns,
    int Storage,
    int BlockDim,
    int SolveStateBytes,
    int ScratchBytes,
    int OptionsBytes,
    class Potrf,
    class Potrs,
    class Args,
    class Load,
    class Store,
    class Plus,
    class Linearize,
    class Constrain,
    class BoundFn>
__device__ void minimize(
    Potrf potrf,
    Potrs potrs,
    Load load,
    Store store,
    Plus plus,
    Linearize linearize,
    Constrain constrain,
    BoundFn bound,
    Args& args,
    int problem,
    int start,
    int budget
)
{
    namespace dx = ::cunlsdx;
    using Shape = dx::Shape<
        dx::Tangent<Tangent>, dx::Ambient<Ambient>, dx::Rows<Rows>, dx::States<States>, dx::Factors<Factors>,
        dx::EqualityRows<EqualityRows>, dx::InequalityRows<InequalityRows>, dx::Constraints<Constraints>,
        dx::Bounded<Bounded>, dx::MaxRows<MaxRows>, dx::MaxColumns<MaxColumns>, dx::JacobianStorage<Storage>>;
    using Exec = typename ExecOf<BlockDim>::type;
    const Evaluator<Shape, Args, Load, Store, Plus, Linearize, Constrain, BoundFn> evaluator {
        args, load, store, plus, linearize, constrain, bound
    };

    if constexpr (BlockDim == 1) {
        using Minimizer = typename MinimizerOf<K, Shape, Exec, dx::linear::BlockCholesky>::type;
        check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
        float4 scratch[(ScratchBytes + 15) / 16];
        Minimizer minimizer(scratch);
        run(minimizer, evaluator, args, problem, start, budget);
    } else {
        static_assert(BlockDim == WP_TILE_BLOCK_DIM, "cunlsdx_minimize: launch with the minimizer's block_dim");
        void* scratch = tile_shared_storage_t::alloc(ScratchBytes);
        if constexpr (wp_is_null_func<Potrf>::value) {
            using Minimizer = typename MinimizerOf<K, Shape, Exec, dx::linear::BlockCholesky>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            Minimizer minimizer(scratch);
            run(minimizer, evaluator, args, problem, start, budget);
        } else {
            using Linear = LtoCholesky<Potrf, Potrs>;
            using Minimizer = typename MinimizerOf<K, Shape, Exec, Linear>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            __shared__ int info;
            Minimizer minimizer(scratch, Linear { potrf, potrs, &info });
            run(minimizer, evaluator, args, problem, start, budget);
        }
        tile_shared_storage_t::alloc(-ScratchBytes);
    }
}

#endif  // __CUDACC__

}  // namespace cunlsdx_glue
}  // namespace wp
