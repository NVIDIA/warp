// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Glue between warp.optim.least_squares and the vendored cuNLSDx minimizers (warp/native/cunlsdx).
//
// warp.optim.least_squares generates, per problem structure, six Warp functions (load, store,
// plus, linearize, constrain, bound) over a generated Args struct. The internal builtin
// `cunlsdx_minimize` passes them here as callables, with the problem's blocks as template ints
// and the cuSolverDx LTO entry points when the minimizer uses them; this header turns them into a
// cuNLSDx Shape, evaluator and linear solver and runs one minimizer on one problem.

#pragma once

#if defined(__CUDACC__)
#if defined(_DEBUG) && !defined(CUNLSDX_DEBUG)
#define CUNLSDX_DEBUG  // Warp's debug mode turns on cuNLSDx's evaluator checks
#endif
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

// ---- The problem's Shape, from a flat list of ints ---------------------------------------------
//
// Warp passes the blocks as template ints: NS state blocks (count, ambient, tangent), NF factor
// blocks (count, residual dim, columns) and NC constraint blocks (inequality, count, residual
// dim, columns), back to back. These templates turn them into the cuNLSDx Shape.

template <int... V> struct IntList { };

template <class Acc, int N, class List, bool More = (N > 0)> struct TakeStates {
    using type = Acc;
    using rest = List;
};
template <class... B, int N, int C, int A, int T, int... V>
struct TakeStates<::cunlsdx::States<B...>, N, IntList<C, A, T, V...>, true>
    : TakeStates<::cunlsdx::States<B..., ::cunlsdx::StateBlock<::cunlsdx::Dims<A, T>, C>>, N - 1, IntList<V...>> { };

template <class Acc, int N, class List, bool More = (N > 0)> struct TakeFactors {
    using type = Acc;
    using rest = List;
};
template <class... B, int N, int C, int D, int K, int... V>
struct TakeFactors<::cunlsdx::Factors<B...>, N, IntList<C, D, K, V...>, true>
    : TakeFactors<::cunlsdx::Factors<B..., ::cunlsdx::FactorBlock<C, D, K>>, N - 1, IntList<V...>> { };

template <int Inequality, int C, int D, int K> struct ConstraintBlockOf {
    using type = ::cunlsdx::Equalities<C, D, K>;
};
template <int C, int D, int K> struct ConstraintBlockOf<1, C, D, K> {
    using type = ::cunlsdx::Inequalities<C, D, K>;
};

template <class Acc, int N, class List, bool More = (N > 0)> struct TakeConstraints {
    using type = Acc;
    using rest = List;
};
template <class... B, int N, int I, int C, int D, int K, int... V>
struct TakeConstraints<::cunlsdx::Constraints<B...>, N, IntList<I, C, D, K, V...>, true>
    : TakeConstraints<
          ::cunlsdx::Constraints<B..., typename ConstraintBlockOf<I, C, D, K>::type>,
          N - 1,
          IntList<V...>> { };

template <int NS, int NF, int NC, int... Layout> struct ShapeOf {
    using StatesT = TakeStates<::cunlsdx::States<>, NS, IntList<Layout...>>;
    using FactorsT = TakeFactors<::cunlsdx::Factors<>, NF, typename StatesT::rest>;
    using ConstraintsT = TakeConstraints<::cunlsdx::Constraints<>, NC, typename FactorsT::rest>;
    using type = ::cunlsdx::Shape<typename StatesT::type, typename FactorsT::type, typename ConstraintsT::type>;
};

// ---- The evaluator ------------------------------------------------------------------------------

// The cuNLSDx evaluator contract, answered by the generated Warp functions. Buffers are handed to
// them as Warp arrays: the scratch states and steps, and one instance's residuals, Jacobian and
// columns, plus two ints the function writes: whether the instance is active, and how many
// Jacobian columns it wrote. Which residuals the instance owns comes from the Shape.
template <class ShapeT, class Args, class Load, class Store, class Plus, class Linearize, class Constrain>
struct Evaluator {
    using Shape = ShapeT;
    using Out = ::cunlsdx::Linearization<Shape>;

    Args& args;
    Load load_fn;
    Store store_fn;
    Plus plus_fn;
    Linearize linearize_fn;
    Constrain constrain_fn;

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

    __device__ float linearize(int p, int f, const float* x, Out& out) const
    {
        int32 meta[2];
        const float cost = linearize_fn(
            args, p, f, view(x, Shape::ambient), view(out.residual_data(), Out::kMaxResidualDim),
            view(out.jacobian_data(), Out::kMaxResidualDim * Out::kMaxColumns),
            view(out.column_data(), Out::kMaxColumns), view(meta, 2), int32(out.want_jacobian())
        );
        return describe(out, meta) ? cost : out.deactivate();
    }

    __device__ void constrain(int p, int c, const float* x, Out& out) const
    {
        int32 meta[2];
        constrain_fn(
            args, p, c, view(x, Shape::ambient), view(out.residual_data(), Out::kMaxResidualDim),
            view(out.jacobian_data(), Out::kMaxResidualDim * Out::kMaxColumns),
            view(out.column_data(), Out::kMaxColumns), view(meta, 2), int32(out.want_jacobian())
        );
        if (!describe(out, meta)) {
            out.deactivate();
        }
    }

private:
    // Records the columns the generated function wrote; returns whether the instance is active.
    static __device__ bool describe(Out& out, const int32* meta)
    {
        if (!meta[0]) {
            return false;
        }
        out.set_num_columns(meta[1]);
#if defined(CUNLSDX_DEBUG)
        for (int c = 0; c < meta[1]; ++c) {
            CUNLSDX_CHECK(
                out.column(c) >= 0 && out.column(c) < Shape::tangent, "column %d of block %d is %d (n = %d)\n", c,
                out.block(), out.column(c), Shape::tangent
            );
        }
#endif
        return true;
    }
};

// The same evaluator for a problem with box bounds: adds bound(), which the minimizer detects.
template <class Base, class BoundFn> struct BoundedEvaluator : Base {
    BoundFn bound_fn;

    __device__::cunlsdx::Bound bound(int p, int i, const float* x) const
    {
        const vec_t<3, float32> b = bound_fn(this->args, p, i, Base::view(x, Base::Shape::ambient));
        return { b[0], b[1], b[2] };
    }
};

// ---- Linear solver ------------------------------------------------------------------------------

// cuSolverDx Cholesky through Warp's LTO entry points (potrf, potrs on a row-major N x N lower
// triangle in shared memory), collective over the block they were built for. potrf's status goes
// to the solver's scratch.
template <class Potrf, class Potrs> struct LtoCholesky {
    Potrf potrf;
    Potrs potrs;

    template <int N, class Group> static constexpr int ScratchBytes() { return sizeof(int); }

    template <int N, class Group> __device__ bool Factorize(float* A, void* scratch) const
    {
        int* info = static_cast<int*>(scratch);
        if (Group::Lane() == 0) {
            *info = 0;
        }
        Group::Sync();
        potrf(A, info);
        Group::Sync();
        return *info == 0;
    }

    template <int N, class Group> __device__ void Solve(float* A, float* b, void*) const { potrs(A, b); }
};

// ---- Execution ----------------------------------------------------------------------------------

// The cuNLSDx execution: TileDim threads per problem in blocks of BlockDim threads. TileDim 1: one
// problem per thread; TileDim == BlockDim: one per block; in between: BlockDim / TileDim per block.
template <int BlockDim, int TileDim> struct ExecOf {
    using type = ::cunlsdx::Tile<TileDim>;
};
template <int BlockDim> struct ExecOf<BlockDim, BlockDim> {
    using type = ::cunlsdx::Block<BlockDim>;
};
template <int BlockDim> struct ExecOf<BlockDim, 1> {
    using type = ::cunlsdx::Thread;
};
template <> struct ExecOf<1, 1> {
    using type = ::cunlsdx::Thread;
};

// The Jacobian storage (warp.optim.least_squares._native.Storage): 0 dense, 1 accumulate.
template <int StorageKind> struct StorageOf {
    using type = ::cunlsdx::Dense;
};
template <> struct StorageOf<1> {
    using type = ::cunlsdx::Accumulate;
};

// The cuNLSDx minimizer class of a Kind.
template <int K, class Shape, class Exec, class Storage, class Linear> struct MinimizerOf;
template <class Shape, class Exec, class Storage, class Linear>
struct MinimizerOf<kGaussNewton, Shape, Exec, Storage, Linear> {
    using type = ::cunlsdx::GaussNewton<Shape, Exec, Storage, Linear>;
};
template <class Shape, class Exec, class Storage, class Linear>
struct MinimizerOf<kLevenbergMarquardt, Shape, Exec, Storage, Linear> {
    using type = ::cunlsdx::LevenbergMarquardt<Shape, Exec, Storage, Linear>;
};
template <class Shape, class Exec, class Storage, class Linear>
struct MinimizerOf<kAugmentedLagrangian, Shape, Exec, Storage, Linear> {
    using type = ::cunlsdx::AugmentedLagrangian<Shape, Exec, Storage, Linear>;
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

// Builds the minimizer for the execution and runs it on one problem.
template <
    int K,
    class Shape,
    class Storage,
    int BlockDim,
    int TileDim,
    int SolveStateBytes,
    int ScratchBytes,
    int OptionsBytes,
    class Potrf,
    class Potrs,
    class EvaluatorT,
    class Args>
__device__ void
solve_one(Potrf potrf, Potrs potrs, const EvaluatorT& evaluator, Args& args, int problem, int start, int budget)
{
    namespace dx = ::cunlsdx;
    using Exec = typename ExecOf<BlockDim, TileDim>::type;

    if constexpr (TileDim == 1) {
        // One problem per thread: the scratch is a local array.
        using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, dx::linear::Cholesky>::type;
        check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
        float4 scratch[(ScratchBytes + 15) / 16];
        Minimizer minimizer(scratch);
        run(minimizer, evaluator, args, problem, start, budget);
    } else {
        static_assert(BlockDim == WP_TILE_BLOCK_DIM, "cunlsdx_minimize: launch with the minimizer's block_dim");
        // One scratch slice per problem of the block (one for Block execution).
        constexpr int kProblems = BlockDim / TileDim;
        char* shared = static_cast<char*>(tile_shared_storage_t::alloc(kProblems * ScratchBytes));
        void* scratch = shared + (static_cast<int>(threadIdx.x) / TileDim) * ScratchBytes;
        if constexpr (wp_is_null_func<Potrf>::value) {
            using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, dx::linear::Cholesky>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            Minimizer minimizer(scratch);
            run(minimizer, evaluator, args, problem, start, budget);
        } else {
            static_assert(TileDim == BlockDim, "cunlsdx_minimize: cuSolverDx needs one problem per block");
            using Linear = LtoCholesky<Potrf, Potrs>;
            using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, Linear>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            Minimizer minimizer(scratch, Linear { potrf, potrs });
            run(minimizer, evaluator, args, problem, start, budget);
        }
        tile_shared_storage_t::alloc(-kProblems * ScratchBytes);
    }
}

// One minimizer on one problem: every thread of the problem's group calls it (the whole block,
// the problem's tile, or the thread). Potrf and Potrs are cuSolverDx LTO entry points, or 0 for
// the built-in Cholesky. Layout is the flat block list described at ShapeOf.
template <
    int K,
    int StorageKind,
    int BlockDim,
    int TileDim,
    int Bounded,
    int SolveStateBytes,
    int ScratchBytes,
    int OptionsBytes,
    int NS,
    int NF,
    int NC,
    int... Layout,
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
    using Shape = typename ShapeOf<NS, NF, NC, Layout...>::type;
    using Storage = typename StorageOf<StorageKind>::type;
    using Base = Evaluator<Shape, Args, Load, Store, Plus, Linearize, Constrain>;
    const Base base { args, load, store, plus, linearize, constrain };
    if constexpr (Bounded) {
        const BoundedEvaluator<Base, BoundFn> evaluator { base, bound };
        solve_one<K, Shape, Storage, BlockDim, TileDim, SolveStateBytes, ScratchBytes, OptionsBytes>(
            potrf, potrs, evaluator, args, problem, start, budget
        );
    } else {
        solve_one<K, Shape, Storage, BlockDim, TileDim, SolveStateBytes, ScratchBytes, OptionsBytes>(
            potrf, potrs, base, args, problem, start, budget
        );
    }
}

#endif  // __CUDACC__

}  // namespace cunlsdx_glue
}  // namespace wp
