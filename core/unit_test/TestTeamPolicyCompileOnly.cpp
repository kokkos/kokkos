// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif
#include <type_traits>
#include <utility>

namespace {

// In a research prototype where we derived from TeamPolicy we saw
// an issue with copy construction that this test reproduces.
struct DerivedPolicy : Kokkos::TeamPolicy<> {
  using base = Kokkos::TeamPolicy<>;

  using base::base;

  explicit DerivedPolicy(const base& policy) : base(policy) {}
};

[[maybe_unused]] DerivedPolicy make_derived_policy(
    const Kokkos::TeamPolicy<>& policy) {
  return DerivedPolicy(policy);
}

using Kokkos::Experimental::StaticVectorLength;

/// The StaticVectorLength<N> of a TeamPolicy, found among any other properties.
/// N is 0, meaning the vector length is only known at run time, if none is
/// given.
template <class... Properties>
constexpr int static_vector_length_of = Kokkos::TeamPolicy<
    Properties...>::traits::static_vector_length::vector_length;

static_assert(StaticVectorLength<>::vector_length == 0);
static_assert(StaticVectorLength<8>::vector_length == 8);
static_assert(static_vector_length_of<> == 0);
static_assert(static_vector_length_of<StaticVectorLength<4>> == 4);
static_assert(static_vector_length_of<Kokkos::DefaultExecutionSpace,
                                      Kokkos::Schedule<Kokkos::Dynamic>,
                                      StaticVectorLength<16>> == 16);

#ifdef KOKKOS_ENABLE_CUDA
// Operations without an overload for the static member type use the run-time
// member's.
static_assert(
    std::is_base_of_v<
        Kokkos::TeamPolicy<Kokkos::Cuda>::member_type,
        Kokkos::TeamPolicy<Kokkos::Cuda, StaticVectorLength<4>>::member_type>);

using cuda_static_member_t =
    Kokkos::TeamPolicy<Kokkos::Cuda, StaticVectorLength<4>>::member_type;

// TeamVectorRange over the static member type keeps that type, so its
// operations use the StaticVectorLength overloads.
static_assert(
    std::is_same_v<decltype(Kokkos::TeamVectorRange(
                                std::declval<const cuda_static_member_t&>(), 8)
                                .member),
                   const cuda_static_member_t&>);
static_assert(std::is_same_v<
              decltype(Kokkos::TeamVectorRange(
                           std::declval<const cuda_static_member_t&>(), 2, 8)
                           .member),
              const cuda_static_member_t&>);
#endif

}  // namespace
