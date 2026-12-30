// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>
#include <TestCuda_Category.hpp>

namespace Test {

namespace {

constexpr int warp_size = 32;

using elect_policy =
    Kokkos::TeamPolicy<Kokkos::Cuda,
                       Kokkos::Experimental::StaticVectorLength<warp_size>>;

/// Records, for every lane of every team thread, whether each overload of
/// Impl::cuda_vector_is_elected elected it, and the leader_lane it reported.
struct VectorElectFunctor {
  Kokkos::View<int***, Kokkos::CudaSpace> elected;
  Kokkos::View<int***, Kokkos::CudaSpace> elected_with_lane;
  Kokkos::View<unsigned***, Kokkos::CudaSpace> leader_lane;

  __device__ void record(const elect_policy::member_type& team) const {
    const int league = team.league_rank();
    const int rank   = team.team_rank();
    const int lane   = threadIdx.x;

    elected(league, rank, lane) = Kokkos::Impl::cuda_vector_is_elected();

    unsigned leader;
    elected_with_lane(league, rank, lane) =
        Kokkos::Impl::cuda_vector_is_elected(leader);
    leader_lane(league, rank, lane) = leader;
  }

  KOKKOS_FUNCTION void operator()(const elect_policy::member_type& team) const {
    (void)team;
    KOKKOS_IF_ON_DEVICE((record(team);))
  }
};

}  // namespace

/// Impl::cuda_vector_is_elected elects exactly one lane of each warp, and the
/// overload with leader_lane reports that lane to every lane. elect.sync does
/// not specify which lane it elects, so the test checks the lane each warp
/// reports rather than a fixed one.
TEST(cuda, vector_is_elected) {
  constexpr int league_size = 4;
  constexpr int team_size   = 4;

  VectorElectFunctor functor{
      Kokkos::View<int***, Kokkos::CudaSpace>("elected", league_size, team_size,
                                              warp_size),
      Kokkos::View<int***, Kokkos::CudaSpace>("elected_with_lane", league_size,
                                              team_size, warp_size),
      Kokkos::View<unsigned***, Kokkos::CudaSpace>("leader_lane", league_size,
                                                   team_size, warp_size)};
  Kokkos::parallel_for(elect_policy(league_size, team_size), functor);

  auto elected =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, functor.elected);
  auto elected_with_lane = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, functor.elected_with_lane);
  auto leader_lane = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},
                                                         functor.leader_lane);

  for (int league = 0; league < league_size; ++league) {
    for (int rank = 0; rank < team_size; ++rank) {
      int num_elected           = 0;
      int num_elected_with_lane = 0;
      int elected_lane          = -1;
      for (int lane = 0; lane < warp_size; ++lane) {
        num_elected += elected(league, rank, lane);
        if (elected_with_lane(league, rank, lane)) {
          ++num_elected_with_lane;
          elected_lane = lane;
        }
        EXPECT_EQ(leader_lane(league, rank, lane), leader_lane(league, rank, 0))
            << "lanes disagree on leader_lane in league " << league
            << ", team thread " << rank;
      }
      EXPECT_EQ(num_elected, 1)
          << "league " << league << ", team thread " << rank;
      ASSERT_EQ(num_elected_with_lane, 1)
          << "league " << league << ", team thread " << rank;
      EXPECT_EQ(leader_lane(league, rank, 0),
                static_cast<unsigned>(elected_lane))
          << "league " << league << ", team thread " << rank;
    }
  }
}

}  // namespace Test
