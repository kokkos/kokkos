// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_OPENACC_PARALLEL_FOR_TEAM_HPP
#define KOKKOS_OPENACC_PARALLEL_FOR_TEAM_HPP

#include <OpenACC/Kokkos_OpenACC_Team.hpp>
#include <OpenACC/Kokkos_OpenACC_FunctorAdapter.hpp>

#ifdef KOKKOS_ENABLE_OPENACC_COLLAPSE_HIERARCHICAL_CONSTRUCTS

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------
// Hierarchical Parallelism -> Team level implementation
template <class FunctorType, class... Properties>
class Kokkos::Impl::ParallelFor<FunctorType, Kokkos::TeamPolicy<Properties...>,
                                Kokkos::Experimental::OpenACC> {
 private:
  using Policy = Kokkos::Impl::TeamPolicyInternal<Kokkos::Experimental::OpenACC,
                                                  Properties...>;
  Kokkos::Experimental::Impl::FunctorAdapter<
      FunctorType, Policy, Kokkos::Experimental::Impl::RoutineClause::seq>
      m_functor;
  using Member = typename Policy::member_type;

  const Policy m_policy;

 public:
  inline void execute() const {
    auto league_size   = m_policy.league_size();
    auto team_size     = m_policy.team_size();
    auto vector_length = m_policy.impl_vector_length();

    int const async_arg = m_policy.space().acc_async_queue();

    auto const a_functor(m_functor);

#pragma acc parallel loop gang vector num_gangs(league_size) \
    vector_length(team_size* vector_length) copyin(a_functor) async(async_arg)
    for (int i = 0; i < league_size * team_size * vector_length; i++) {
      int league_id = i / (team_size * vector_length);
      typename Policy::member_type team(league_id, league_size, team_size,
                                        vector_length);
      a_functor(team);
    }
  }

  inline ParallelFor(const FunctorType& arg_functor, Policy arg_policy)
      : m_functor(arg_functor), m_policy(std::move(arg_policy)) {}
};

namespace Kokkos {

// Hierarchical Parallelism -> Team thread level implementation
#pragma acc routine seq
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for_impl(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
  using thread_handle_t = Impl::ThreadHandleType<Impl::OpenACCTeamMember>;

  iType j_start = loop_boundaries.member.team_rank() /
                  loop_boundaries.member.vector_length();
  iType j_end  = loop_boundaries.end;
  iType j_step = loop_boundaries.member.team_size();
  if (j_start >= loop_boundaries.start) {
#pragma acc loop seq
    for (iType j = j_start; j < j_end; j += j_step) {
      if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
        lambda(j);
      } else if constexpr (Impl::is_invocable_by_handle<
                               iType, Lambda, Impl::OpenACCTeamMember>) {
        lambda(thread_handle_t(loop_boundaries.member), j);
      } else {
        static_assert(Kokkos::Impl::always_false<Lambda>::value,
                      "Kokkos::parallel_for(TeamThreadRange) closure must be "
                      "invocable with (iType) or (ThreadHandleType, iType)");
      }
    }
  }
}

#pragma acc routine seq
template <typename iType, class Lambda>
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
  requires Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>
#endif
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
#pragma acc routine seq
template <typename iType, class Lambda>
  requires(!Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>)
KOKKOS_DEPRECATED_WITH_COMMENT("Do not take indices by non-const reference")
    KOKKOS_INLINE_FUNCTION
    void parallel_for(const Impl::TeamThreadRangeBoundariesStruct<
                          iType, Impl::OpenACCTeamMember>& loop_boundaries,
                      const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}
#endif

// Hierarchical Parallelism -> Thread vector level implementation
#pragma acc routine seq
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for_impl(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::OpenACCTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
    iType j_start = loop_boundaries.member.team_rank() %
                    loop_boundaries.member.vector_length();
    iType j_end  = loop_boundaries.end;
    iType j_step = loop_boundaries.member.vector_length();
    if (j_start >= loop_boundaries.start) {
#pragma acc loop seq
      for (iType j = j_start; j < j_end; j += j_step) {
        lambda(j);
      }
    }
  } else {
    static_assert(Kokkos::Impl::always_false<Lambda>::value,
                  "Kokkos::parallel_for(ThreadVectorRange) closure must be "
                  "invocable with (iType) or (ThreadHandleType, iType)");
  }
}

#pragma acc routine seq
template <typename iType, class Lambda>
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
  requires Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>
#endif
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::OpenACCTeamMember>& loop_boundaries,
    const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
#pragma acc routine seq
template <typename iType, class Lambda>
  requires(!Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>)
KOKKOS_DEPRECATED_WITH_COMMENT("Do not take indices by non-const reference")
    KOKKOS_INLINE_FUNCTION
    void parallel_for(const Impl::ThreadVectorRangeBoundariesStruct<
                          iType, Impl::OpenACCTeamMember>& loop_boundaries,
                      const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}
#endif

// Hierarchical Parallelism -> Team vector level implementation
#pragma acc routine seq
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for_impl(
    const Impl::TeamVectorRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
  if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
    iType j_start = loop_boundaries.member.team_rank() %
                    loop_boundaries.member.vector_length();
    iType j_end  = loop_boundaries.end;
    iType j_step = loop_boundaries.member.vector_length();
    if (j_start >= loop_boundaries.start) {
#pragma acc loop seq
      for (iType j = j_start; j < j_end; j += j_step) {
        lambda(j);
      }
    }
  } else {
    static_assert(Kokkos::Impl::always_false<Lambda>::value,
                  "Kokkos::parallel_for(TeamVectorRange) closure must be "
                  "invocable with (iType) or (ThreadHandleType, iType)");
  }
}

#pragma acc routine seq
template <typename iType, class Lambda>
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
  requires Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>
#endif
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
#pragma acc routine seq
template <typename iType, class Lambda>
  requires(!Impl::is_invocable_functor<iType, Lambda, Impl::OpenACCTeamMember>)
KOKKOS_DEPRECATED_WITH_COMMENT("Do not take indices by non-const reference")
    KOKKOS_INLINE_FUNCTION
    void parallel_for(const Impl::TeamVectorRangeBoundariesStruct<
                          iType, Impl::OpenACCTeamMember>& loop_boundaries,
                      const Lambda& lambda) {
  parallel_for_impl<iType, Lambda>(loop_boundaries, lambda);
}
#endif

}  // namespace Kokkos

#else  // KOKKOS_ENABLE_OPENACC_COLLAPSE_HIERARCHICAL_CONSTRUCTS

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------
// Hierarchical Parallelism -> Team level implementation
template <class FunctorType, class... Properties>
class Kokkos::Impl::ParallelFor<FunctorType, Kokkos::TeamPolicy<Properties...>,
                                Kokkos::Experimental::OpenACC> {
 private:
  using Policy = Kokkos::Impl::TeamPolicyInternal<Kokkos::Experimental::OpenACC,
                                                  Properties...>;
  Kokkos::Experimental::Impl::FunctorAdapter<
      FunctorType, Policy, Kokkos::Experimental::Impl::RoutineClause::worker>
      m_functor;
  using Member = typename Policy::member_type;

  const Policy m_policy;

 public:
  inline void execute() const {
    auto league_size   = m_policy.league_size();
    auto team_size     = m_policy.team_size();
    auto vector_length = m_policy.impl_vector_length();

    int const async_arg = m_policy.space().acc_async_queue();

    auto const a_functor(m_functor);

#pragma acc parallel loop gang num_gangs(league_size) num_workers(team_size) \
    vector_length(vector_length) copyin(a_functor) async(async_arg)
    for (int i = 0; i < league_size; i++) {
      int league_id = i;
      typename Policy::member_type team(league_id, league_size, team_size,
                                        vector_length);
      a_functor(team);
    }
  }

  inline ParallelFor(const FunctorType& arg_functor, Policy arg_policy)
      : m_functor(arg_functor), m_policy(std::move(arg_policy)) {}
};

namespace Kokkos {

// Hierarchical Parallelism -> Team thread level implementation
#pragma acc routine worker
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
#pragma acc loop worker
  for (iType j = loop_boundaries.start; j < loop_boundaries.end; j++) {
    if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
      lambda(j);
    } else {
      static_assert(Kokkos::Impl::always_false<Lambda>::value,
                    "Kokkos::parallel_for(TeamThreadRange) closure must be "
                    "invocable with (iType) or (ThreadHandleType, iType)");
    }
  }
}

// Hierarchical Parallelism -> Thread vector level implementation
#pragma acc routine vector
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::OpenACCTeamMember>& loop_boundaries,
    const Lambda& lambda) {
#pragma acc loop vector
  for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++) {
    if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
      lambda(i);
    } else {
      static_assert(Kokkos::Impl::always_false<Lambda>::value,
                    "Kokkos::parallel_for(ThreadVectorRange) closure must be "
                    "invocable with (iType) or (ThreadHandleType, iType)");
    }
  }
}

// Hierarchical Parallelism -> Team vector level implementation
#pragma acc routine vector
template <typename iType, class Lambda>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<iType, Impl::OpenACCTeamMember>&
        loop_boundaries,
    const Lambda& lambda) {
#pragma acc loop vector
  for (iType i = loop_boundaries.start; i < loop_boundaries.end; i++) {
    if constexpr (Impl::is_invocable_by_index<iType, Lambda>) {
      lambda(i);
    } else {
      static_assert(Kokkos::Impl::always_false<Lambda>::value,
                    "Kokkos::parallel_for(TeamVectorRange) closure must be "
                    "invocable with (iType) or (ThreadHandleType, iType)");
    }
  }
}

}  // namespace Kokkos

#endif /* #ifdef KOKKOS_ENABLE_OPENACC_COLLAPSE_HIERARCHICAL_CONSTRUCTS */

#endif /* #ifndef KOKKOS_OPENACC_PARALLEL_FOR_TEAM_HPP */
