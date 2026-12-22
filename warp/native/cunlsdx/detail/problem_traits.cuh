/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file problem_traits.cuh
 * @brief What a Problem (problem.cuh) is built from and checked with: a tuple of factor objects
 * and the traits that detect optional members (no <tuple> or <type_traits> under NVRTC).
 */

#pragma once

namespace cunlsdx {
namespace detail {

/** @brief Whether two types are the same (no <type_traits> under NVRTC). */
template <class A, class B>
struct IsSame {
  static constexpr bool value = false;
};
template <class A>
struct IsSame<A, A> {
  static constexpr bool value = true;
};

/** @brief Whether P has plus(int, const float*, const float*, float*). */
template <class P>
struct HasPlus {
  template <class T>
  static constexpr auto Check(int) -> decltype(static_cast<const T*>(nullptr)->plus(
                                                   0, static_cast<const float*>(nullptr),
                                                   static_cast<const float*>(nullptr),
                                                   static_cast<float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class T>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<P>(0);
};

/** @brief Whether P has bound(int, int, const float*): the problem has box bounds. */
template <class P>
struct HasBound {
  template <class T>
  static constexpr auto Check(int) -> decltype(static_cast<const T*>(nullptr)->bound(
                                                   0, 0, static_cast<const float*>(nullptr)),
                                               true) {
    return true;
  }
  template <class T>
  static constexpr bool Check(...) {
    return false;
  }
  static constexpr bool value = Check<P>(0);
};

/** @brief A tuple of factor (or constraint) objects, one per block (no <tuple> under NVRTC). */
template <class... T>
struct Tuple;

template <>
struct Tuple<> {
  /** @brief Calls f(element b) and returns its result (never reached for an empty tuple). */
  template <class F>
  __device__ __forceinline__ float Apply(int, F&&) const {
    return 0.f;
  }
};

template <class Head, class... Rest>
struct Tuple<Head, Rest...> {
  Head head;
  Tuple<Rest...> rest;

  __host__ __device__ Tuple(Head h, Rest... r) : head(h), rest(r...) {}

  /** @brief Calls f(element b) and returns its float result. */
  template <class F>
  __device__ __forceinline__ float Apply(int b, F&& f) const {
    return b == 0 ? f(head) : rest.Apply(b - 1, f);
  }
};

}  // namespace detail
}  // namespace cunlsdx
