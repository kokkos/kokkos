// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_STATIC_VECTOR_LENGTH_TRAIT_HPP
#define KOKKOS_STATIC_VECTOR_LENGTH_TRAIT_HPP

#include <Kokkos_Macros.hpp>
#include <traits/Kokkos_PolicyTraitAdaptor.hpp>
#include <traits/Kokkos_Traits_fwd.hpp>
#include <traits/Kokkos_PolicyTraitMatcher.hpp>

namespace Kokkos::Experimental {

// VectorLength == 0 means the vector length is only known at run time.
template <int VectorLength = 0>
struct StaticVectorLength {
  using static_vector_length = StaticVectorLength;
  using type                 = StaticVectorLength<VectorLength>;
  constexpr static int vector_length{VectorLength};

  static_assert(VectorLength >= 0,
                "Kokkos Error: StaticVectorLength must be non-negative");
};

}  // end namespace Kokkos::Experimental

namespace Kokkos::Impl {

//==============================================================================
// <editor-fold desc="trait specification"> {{{1

template <class StaticVectorLengthParam, class AnalyzeNextTrait>
struct StaticVectorLengthMixin : AnalyzeNextTrait {
  using base_t = AnalyzeNextTrait;
  using base_t::base_t;

  static constexpr bool vector_length_is_defaulted = false;

  static_assert(base_t::vector_length_is_defaulted,
                "Kokkos Error: More than one StaticVectorLengthTrait specified "
                "is given.");

  using static_vector_length = StaticVectorLengthParam;
};

struct StaticVectorLengthTrait
    : TraitSpecificationBase<StaticVectorLengthTrait> {
  struct base_traits {
    static constexpr bool vector_length_is_defaulted = true;

    using static_vector_length = Kokkos::Experimental::StaticVectorLength<>;
    KOKKOS_IMPL_MSVC_NVCC_EBO_WORKAROUND
  };
  template <class StaticVectorLengthParam, class AnalyzeNextTrait>
  using mixin_matching_trait =
      StaticVectorLengthMixin<StaticVectorLengthParam, AnalyzeNextTrait>;
};
}  // end namespace Kokkos::Impl

// </editor-fold> end trait specification }}}1
//==============================================================================

//==============================================================================
// <editor-fold desc="PolicyTraitMatcher specialization"> {{{1

namespace Kokkos::Impl {

template <int VectorLength>
struct PolicyTraitMatcher<
    StaticVectorLengthTrait,
    Kokkos::Experimental::StaticVectorLength<VectorLength>> : std::true_type {};

// </editor-fold> end PolicyTraitMatcher specialization }}}1
//==============================================================================

}  // end namespace Kokkos::Impl

#endif  // KOKKOS_STATIC_VECTOR_LENGTH_TRAIT_HPP
