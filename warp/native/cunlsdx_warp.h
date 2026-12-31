// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Glue between warp.optim.least_squares and the vendored cuNLSDx minimizers (warp/native/cunlsdx).
//
// warp.optim.least_squares generates, per problem structure, Warp functions over a generated Args
// struct: load, store, plus, bound, and the factor and constraint terms by block. The internal
// builtin `cunlsdx_minimize` passes them here as callables, with the problem's blocks as template
// ints and the cuSolverDx LTO entry points when the minimizer uses them; this header turns them
// into a cuNLSDx Shape, Problem and linear solver and runs one minimizer on one problem.

#pragma once

#if defined(__CUDACC__)
#if defined(_DEBUG) && !defined(CUNLSDX_DEBUG)
#define CUNLSDX_DEBUG  // Warp's debug mode turns on cuNLSDx's checks of the generated factors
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

// ---- The problem --------------------------------------------------------------------------------
//
// Warp generates, per problem structure, functions over its Args struct: load / store / plus of
// one state, bound of one tangent coordinate, and linearize_terms / constrain_terms (instance k of
// the term of block b: residuals, Jacobian, columns, and two ints it writes, whether the instance
// is active and how many Jacobian columns it wrote). Here they become the parts of a cuNLSDx
// Problem.

template <class T> CUDA_CALLABLE array_t<T> view(const T* data, int size)
{
    return array_t<T>(const_cast<T*>(data), size);
}

// Where the states live: the user's arrays, through the generated load / store / plus.
template <class Shape, class Args, class Load, class Store, class Plus> struct WarpStates {
    Args& args;
    Load load_fn;
    Store store_fn;
    Plus plus_fn;

    __device__ __forceinline__ void load(int index, int s, float* x) const
    {
        load_fn(args, index, s, view(x, Shape::ambient));
    }

    __device__ __forceinline__ void store(int index, int s, const float* x) const
    {
        store_fn(args, index, s, view(x, Shape::ambient));
    }

    __device__ __forceinline__ void plus(int s, const float* x, const float* d, float* y) const
    {
        plus_fn(args, s, view(x, Shape::ambient), view(d, Shape::tangent), view(y, Shape::ambient));
    }
};

// The factor (or constraint) of one block: the generated function of the block's terms, called
// with this block's index (Warp routes every term through one function, so each is inlined).
template <class Shape, class Args, class Fn, int Block> struct WarpTerm {
    using Out = ::cunlsdx::Linearization<Shape>;

    Args& args;
    Fn fn;

    __device__ __forceinline__ float linearize(int index, int k, const float* x, Out& out) const
    {
        auto& data = ::cunlsdx::detail::LinearizationAccess::Data(out);
        using Data = ::cunlsdx::detail::LinearizationData<Shape::max_residual_dim, Shape::max_columns>;
        int32 meta[2];
        const float cost = fn(
            args, index, Block, k, view(x, Shape::ambient), view(data.residuals, Data::kMaxResidualDim),
            view(data.jacobian, Data::kMaxResidualDim * Data::kMaxColumns), view(data.columns, Data::kMaxColumns),
            view(meta, 2), int32(data.want_jacobian)
        );
        if (!meta[0]) {
            return out.deactivate();
        }
        data.SetNumColumns(meta[1]);
#if defined(CUNLSDX_DEBUG)
        for (int c = 0; c < meta[1]; ++c) {
            CUNLSDX_CHECK(
                data.columns[c] >= 0 && data.columns[c] < Shape::tangent, "column %d of block %d is %d (n = %d)\n", c,
                data.block, data.columns[c], Shape::tangent
            );
        }
#endif
        return cost;
    }
};

// Box bounds through the generated bound function.
template <class Shape, class Args, class BoundFn> struct WarpBounds {
    Args& args;
    BoundFn bound_fn;

    __device__ __forceinline__::cunlsdx::Bound bound(int index, int i, const float* x) const
    {
        const vec_t<3, float32> b = bound_fn(args, index, i, view(x, Shape::ambient));
        return { b[0], b[1], b[2] };
    }
};

template <int... I> struct Seq { };
template <int N, int... I> struct MakeSeq : MakeSeq<N - 1, N - 1, I...> { };
template <int... I> struct MakeSeq<0, I...> {
    using type = Seq<I...>;
};

// The Problem: one WarpTerm per factor block and per constraint block.
template <
    class Shape,
    class Args,
    class StatesT,
    class BoundsT,
    class Linearize,
    class Constrain,
    class FSeq,
    class CSeq>
struct ProblemOf;
template <class Shape, class Args, class StatesT, class BoundsT, class Linearize, class Constrain, int... F, int... C>
struct ProblemOf<Shape, Args, StatesT, BoundsT, Linearize, Constrain, Seq<F...>, Seq<C...>> {
    using type = ::cunlsdx::Problem<
        Shape,
        StatesT,
        ::cunlsdx::Factors<WarpTerm<Shape, Args, Linearize, F>...>,
        ::cunlsdx::Constraints<WarpTerm<Shape, Args, Constrain, C>...>,
        BoundsT>;

    static __device__ type
    make(const StatesT& states, const BoundsT& bounds, Args& args, Linearize linearize, Constrain constrain)
    {
        return type { states,
                      { WarpTerm<Shape, Args, Linearize, F> { args, linearize }... },
                      { WarpTerm<Shape, Args, Constrain, C> { args, constrain }... },
                      bounds };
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
template <class Minimizer, class ProblemT, class Args>
__device__ void
run(Minimizer& minimizer, const ProblemT& problem, Args& args, int index, int start_mode, int iteration_budget)
{
    namespace dx = ::cunlsdx;
    using State = typename Minimizer::SolveState;
    const auto& options = *reinterpret_cast<const typename Minimizer::Options*>(args.options.data);
    State& state = reinterpret_cast<State*>(args.solve_state.data)[index];
    const dx::Result r
        = minimizer.minimize(problem, index, options, state, static_cast<dx::Start>(start_mode), iteration_budget);
    if (Minimizer::Group::Lane() == 0) {
        reinterpret_cast<dx::Result*>(args.result.data)[index] = r;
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
    class ProblemT,
    class Args>
__device__ void solve_one(
    Potrf potrf, Potrs potrs, const ProblemT& problem, Args& args, int index, int start_mode, int iteration_budget
)
{
    namespace dx = ::cunlsdx;
    using Exec = typename ExecOf<BlockDim, TileDim>::type;

    if constexpr (TileDim == 1) {
        // One problem per thread: the scratch is a local array.
        using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, dx::linear::Cholesky>::type;
        check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
        float4 scratch[(ScratchBytes + 15) / 16];
        Minimizer minimizer(scratch);
        run(minimizer, problem, args, index, start_mode, iteration_budget);
    } else {
        static_assert(BlockDim == WP_TILE_BLOCK_DIM, "cunlsdx_minimize: launch with the minimizer's block_dim");
        // One scratch slice per problem of the block (one for Block execution), at tile index x
        // ScratchBytes: every tile of the block must use this layout, which the Python side
        // enforces per module (_native._check_tile_layout).
        constexpr int kProblems = BlockDim / TileDim;
        char* shared = static_cast<char*>(tile_shared_storage_t::alloc(kProblems * ScratchBytes));
        void* scratch = shared + (static_cast<int>(threadIdx.x) / TileDim) * ScratchBytes;
        if constexpr (wp_is_null_func<Potrf>::value) {
            using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, dx::linear::Cholesky>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            Minimizer minimizer(scratch);
            run(minimizer, problem, args, index, start_mode, iteration_budget);
        } else {
            static_assert(TileDim == BlockDim, "cunlsdx_minimize: cuSolverDx needs one problem per block");
            using Linear = LtoCholesky<Potrf, Potrs>;
            using Minimizer = typename MinimizerOf<K, Shape, Exec, Storage, Linear>::type;
            check<Minimizer, SolveStateBytes, ScratchBytes, OptionsBytes>();
            Minimizer minimizer(scratch, Linear { potrf, potrs });
            run(minimizer, problem, args, index, start_mode, iteration_budget);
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
    class BoundFn,
    class Linearize,
    class Constrain>
__device__ void minimize(
    Potrf potrf,
    Potrs potrs,
    Load load,
    Store store,
    Plus plus,
    BoundFn bound,
    Linearize linearize,
    Constrain constrain,
    Args& args,
    int index,
    int start_mode,
    int iteration_budget
)
{
    namespace dx = ::cunlsdx;
    using Shape = typename ShapeOf<NS, NF, NC, Layout...>::type;
    using Storage = typename StorageOf<StorageKind>::type;
    using States = WarpStates<Shape, Args, Load, Store, Plus>;
    using FactorSeq = typename MakeSeq<NF>::type;
    using ConstraintSeq = typename MakeSeq<NC>::type;
    const States states { args, load, store, plus };
    if constexpr (Bounded) {
        using Bounds = WarpBounds<Shape, Args, BoundFn>;
        using Builder = ProblemOf<Shape, Args, States, Bounds, Linearize, Constrain, FactorSeq, ConstraintSeq>;
        const auto problem = Builder::make(states, Bounds { args, bound }, args, linearize, constrain);
        solve_one<K, Shape, Storage, BlockDim, TileDim, SolveStateBytes, ScratchBytes, OptionsBytes>(
            potrf, potrs, problem, args, index, start_mode, iteration_budget
        );
    } else {
        using Builder = ProblemOf<Shape, Args, States, dx::NoBounds, Linearize, Constrain, FactorSeq, ConstraintSeq>;
        const auto problem = Builder::make(states, dx::NoBounds {}, args, linearize, constrain);
        solve_one<K, Shape, Storage, BlockDim, TileDim, SolveStateBytes, ScratchBytes, OptionsBytes>(
            potrf, potrs, problem, args, index, start_mode, iteration_budget
        );
    }
}

#endif  // __CUDACC__

}  // namespace cunlsdx_glue
}  // namespace wp
