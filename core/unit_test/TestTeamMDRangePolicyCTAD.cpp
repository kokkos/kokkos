// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif
#include <type_traits>
#include <cstdint>

namespace {

struct TestTeamThreadMDRangeCTAD {
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using TeamHandle = TeamPolicy::member_type;

  KOKKOS_FUNCTION void operator()(TeamHandle const& team_handle) const {
    // Rank 2 TeamThreadMDRange
    {
      // Default index int
      Kokkos::TeamThreadMDRange md_range(team_handle, 0, 0);
      static_assert(
          std::is_same_v<Kokkos::TeamThreadMDRange<Kokkos::Rank<2>, TeamHandle>,
                         decltype(md_range)>);
    }

    // Rank 3 TeamThreadMDRange
    {
      // All signed -> std::common_type_t<int, int64_t> -> int64_t
      Kokkos::TeamThreadMDRange md_range(team_handle, (int64_t)0, 0, 0);
      static_assert(
          std::is_same_v<
              Kokkos::TeamThreadMDRange<Kokkos::Rank<3>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 4 TeamThreadMDRange
    {
      // Mixed sign -> int
      Kokkos::TeamThreadMDRange md_range(team_handle, (uint64_t)0, (int64_t)0,
                                         0, 0);
      static_assert(std::is_same_v<
                    Kokkos::TeamThreadMDRange<Kokkos::Rank<4>, TeamHandle, int>,
                    decltype(md_range)>);
    }

    // Rank 5 TeamThreadMDRange
    {
      // C-style array constructor, all unsigned -> std::common_type_t<unsigned,
      // uint64_t> -> uint64_t
      unsigned lower[5] = {0, 0, 0, 0, 0};
      uint64_t upper[5] = {0, 0, 0, 0, 0};
      Kokkos::TeamThreadMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::TeamThreadMDRange<Kokkos::Rank<5>, TeamHandle, uint64_t>,
              decltype(md_range)>);
    }

    // Rank 6 TeamThreadMDRange
    {
      // C-style array constructor, mixed sign -> int
      int64_t lower[6]  = {0, 0, 0, 0, 0, 0};
      uint64_t upper[6] = {0, 0, 0, 0, 0, 0};
      Kokkos::TeamThreadMDRange md_range(team_handle, lower, upper);
      static_assert(std::is_same_v<
                    Kokkos::TeamThreadMDRange<Kokkos::Rank<6>, TeamHandle, int>,
                    decltype(md_range)>);
    }

    // Rank 7 TeamThreadMDRange
    {
      // Kokkos::Array constructor
      Kokkos::Array<int64_t, 7> lower{0, 0, 0, 0, 0, 0, 0};
      Kokkos::Array<int64_t, 7> upper{0, 0, 0, 0, 0, 0, 0};
      Kokkos::TeamThreadMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::TeamThreadMDRange<Kokkos::Rank<7>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 8 TeamThreadMDRange
    {
      Kokkos::TeamThreadMDRange md_range(team_handle, 0, 0, 0, 0, 0, 0, 0, 0);
      static_assert(
          std::is_same_v<Kokkos::TeamThreadMDRange<Kokkos::Rank<8>, TeamHandle>,
                         decltype(md_range)>);
    }
  }

  TestTeamThreadMDRangeCTAD() {
    Kokkos::parallel_for(TeamPolicy(0, Kokkos::AUTO), *this);
  }
};

struct TestTeamVectorMDRangeCTAD {
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using TeamHandle = TeamPolicy::member_type;

  KOKKOS_FUNCTION void operator()(TeamHandle const& team_handle) const {
    // Rank 2 TeamVectorMDRange
    {
      // Default index int
      Kokkos::TeamVectorMDRange md_range(team_handle, 0, 0);
      static_assert(
          std::is_same_v<Kokkos::TeamVectorMDRange<Kokkos::Rank<2>, TeamHandle>,
                         decltype(md_range)>);
    }

    // Rank 3 TeamVectorMDRange
    {
      // All signed -> std::common_type_t<int, int64_t> -> int64_t
      Kokkos::TeamVectorMDRange md_range(team_handle, (int64_t)0, 0, 0);
      static_assert(
          std::is_same_v<
              Kokkos::TeamVectorMDRange<Kokkos::Rank<3>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 4 TeamVectorMDRange
    {
      // Mixed sign -> int
      Kokkos::TeamVectorMDRange md_range(team_handle, (uint64_t)0, (int64_t)0,
                                         0, 0);
      static_assert(std::is_same_v<
                    Kokkos::TeamVectorMDRange<Kokkos::Rank<4>, TeamHandle, int>,
                    decltype(md_range)>);
    }

    // Rank 5 TeamVectorMDRange
    {
      // C-style array constructor, all unsigned -> std::common_type_t<unsigned,
      // uint64_t> -> uint64_t
      unsigned lower[5] = {0, 0, 0, 0, 0};
      uint64_t upper[5] = {0, 0, 0, 0, 0};
      Kokkos::TeamVectorMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::TeamVectorMDRange<Kokkos::Rank<5>, TeamHandle, uint64_t>,
              decltype(md_range)>);
    }

    // Rank 6 TeamVectorMDRange
    {
      // C-style array constructor, mixed sign -> int
      int64_t lower[6]  = {0, 0, 0, 0, 0, 0};
      uint64_t upper[6] = {0, 0, 0, 0, 0, 0};
      Kokkos::TeamVectorMDRange md_range(team_handle, lower, upper);
      static_assert(std::is_same_v<
                    Kokkos::TeamVectorMDRange<Kokkos::Rank<6>, TeamHandle, int>,
                    decltype(md_range)>);
    }

    // Rank 7 TeamVectorMDRange
    {
      // Kokkos::Array constructor
      Kokkos::Array<int64_t, 7> lower{0, 0, 0, 0, 0, 0, 0};
      Kokkos::Array<int64_t, 7> upper{0, 0, 0, 0, 0, 0, 0};
      Kokkos::TeamVectorMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::TeamVectorMDRange<Kokkos::Rank<7>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 8 TeamVectorMDRange
    {
      Kokkos::TeamVectorMDRange md_range(team_handle, 0, 0, 0, 0, 0, 0, 0, 0);
      static_assert(
          std::is_same_v<Kokkos::TeamVectorMDRange<Kokkos::Rank<8>, TeamHandle>,
                         decltype(md_range)>);
    }
  }

  TestTeamVectorMDRangeCTAD() {
    Kokkos::parallel_for(TeamPolicy(0, Kokkos::AUTO), *this);
  }
};

struct TestThreadVectorMDRangeCTAD {
  using TeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using TeamHandle = TeamPolicy::member_type;

  KOKKOS_FUNCTION void operator()(TeamHandle const& team_handle) const {
    // Rank 2 ThreadVectorMDRange
    {
      // Default index int
      Kokkos::ThreadVectorMDRange md_range(team_handle, 0, 0);
      static_assert(std::is_same_v<
                    Kokkos::ThreadVectorMDRange<Kokkos::Rank<2>, TeamHandle>,
                    decltype(md_range)>);
    }

    // Rank 3 ThreadVectorMDRange
    {
      // All signed -> std::common_type_t<int, int64_t> -> int64_t
      Kokkos::ThreadVectorMDRange md_range(team_handle, (int64_t)0, 0, 0);
      static_assert(
          std::is_same_v<
              Kokkos::ThreadVectorMDRange<Kokkos::Rank<3>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 4 ThreadVectorMDRange
    {
      // Mixed sign -> int
      Kokkos::ThreadVectorMDRange md_range(team_handle, (uint64_t)0, (int64_t)0,
                                           0, 0);
      static_assert(
          std::is_same_v<
              Kokkos::ThreadVectorMDRange<Kokkos::Rank<4>, TeamHandle, int>,
              decltype(md_range)>);
    }

    // Rank 5 ThreadVectorMDRange
    {
      // C-style array constructor, all unsigned -> std::common_type_t<unsigned,
      // uint64_t> -> uint64_t
      unsigned lower[5] = {0, 0, 0, 0, 0};
      uint64_t upper[5] = {0, 0, 0, 0, 0};
      Kokkos::ThreadVectorMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<Kokkos::ThreadVectorMDRange<Kokkos::Rank<5>,
                                                     TeamHandle, uint64_t>,
                         decltype(md_range)>);
    }

    // Rank 6 ThreadVectorMDRange
    {
      // C-style array constructor, mixed sign -> int
      int64_t lower[6]  = {0, 0, 0, 0, 0, 0};
      uint64_t upper[6] = {0, 0, 0, 0, 0, 0};
      Kokkos::ThreadVectorMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::ThreadVectorMDRange<Kokkos::Rank<6>, TeamHandle, int>,
              decltype(md_range)>);
    }

    // Rank 7 ThreadVectorMDRange
    {
      // Kokkos::Array constructor
      Kokkos::Array<int64_t, 7> lower{0, 0, 0, 0, 0, 0, 0};
      Kokkos::Array<int64_t, 7> upper{0, 0, 0, 0, 0, 0, 0};
      Kokkos::ThreadVectorMDRange md_range(team_handle, lower, upper);
      static_assert(
          std::is_same_v<
              Kokkos::ThreadVectorMDRange<Kokkos::Rank<7>, TeamHandle, int64_t>,
              decltype(md_range)>);
    }

    // Rank 8 ThreadVectorMDRange
    {
      Kokkos::ThreadVectorMDRange md_range(team_handle, 0, 0, 0, 0, 0, 0, 0, 0);
      static_assert(std::is_same_v<
                    Kokkos::ThreadVectorMDRange<Kokkos::Rank<8>, TeamHandle>,
                    decltype(md_range)>);
    }
  }

  TestThreadVectorMDRangeCTAD() {
    Kokkos::parallel_for(TeamPolicy(0, Kokkos::AUTO), *this);
  }
};

}  // namespace
