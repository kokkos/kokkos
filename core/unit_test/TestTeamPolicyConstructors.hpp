// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
import kokkos.core_impl;
#else
#include <Kokkos_Core.hpp>
#endif
#include <string>

namespace {

struct SomeTag {};

struct FunctorFor {
  KOKKOS_FUNCTION
  void operator()(
      Kokkos::TeamPolicy<TEST_EXECSPACE>::member_type const&) const {}

  KOKKOS_FUNCTION
  void operator()(
      SomeTag, Kokkos::TeamPolicy<TEST_EXECSPACE>::member_type const&) const {}
};

template <typename Policy>
void test_run_time_parameters() {
  int league_size = 131;

  using ParallelTag      = Kokkos::ParallelForTag;
  int max_team_size      = Policy{}.team_size_max(FunctorFor{}, ParallelTag{});
  const int team_size    = std::min(max_team_size, 4);
  int chunk_size         = 4;
  int per_team_scratch   = 1024;
  int per_thread_scratch = 16;
  int scratch_size       = per_team_scratch + per_thread_scratch * team_size;

  Policy p1(league_size, team_size);
  ASSERT_EQ(p1.league_size(), league_size);
  ASSERT_EQ(p1.team_size(), team_size);
  ASSERT_GT(p1.chunk_size(), 0);
  ASSERT_EQ(p1.scratch_size(0), 0u);
  ASSERT_GT(p1.team_size_max(FunctorFor(), ParallelTag()), 0);
  ASSERT_GT(p1.team_size_recommended(FunctorFor(), ParallelTag()), 0);

  Policy p2 = p1.set_chunk_size(chunk_size);
  ASSERT_EQ(p1.league_size(), league_size);
  ASSERT_EQ(p1.team_size(), team_size);
  ASSERT_EQ(p1.chunk_size(), chunk_size);
  ASSERT_EQ(p1.scratch_size(0), 0u);

  ASSERT_EQ(p2.league_size(), league_size);
  ASSERT_EQ(p2.team_size(), team_size);
  ASSERT_EQ(p2.chunk_size(), chunk_size);
  ASSERT_EQ(p2.scratch_size(0), 0u);

  Policy p3 = p2.set_scratch_size(0, Kokkos::PerTeam(per_team_scratch));
  ASSERT_EQ(p2.league_size(), league_size);
  ASSERT_EQ(p2.team_size(), team_size);
  ASSERT_EQ(p2.chunk_size(), chunk_size);
  ASSERT_EQ(p2.scratch_size(0), size_t(per_team_scratch));
  ASSERT_EQ(p3.league_size(), league_size);
  ASSERT_EQ(p3.team_size(), team_size);
  ASSERT_EQ(p3.chunk_size(), chunk_size);
  ASSERT_EQ(p3.scratch_size(0), size_t(per_team_scratch));

  Policy p4 = p2.set_scratch_size(0, Kokkos::PerThread(per_thread_scratch));
  ASSERT_EQ(p2.league_size(), league_size);
  ASSERT_EQ(p2.team_size(), team_size);
  ASSERT_EQ(p2.chunk_size(), chunk_size);
  ASSERT_EQ(p2.scratch_size(0), size_t(scratch_size));
  ASSERT_EQ(p4.league_size(), league_size);
  ASSERT_EQ(p4.team_size(), team_size);
  ASSERT_EQ(p4.chunk_size(), chunk_size);
  ASSERT_EQ(p4.scratch_size(0), size_t(scratch_size));

  Policy p5 = p2.set_scratch_size(0, Kokkos::PerThread(per_thread_scratch),
                                  Kokkos::PerTeam(per_team_scratch));
  ASSERT_EQ(p2.league_size(), league_size);
  ASSERT_EQ(p2.team_size(), team_size);
  ASSERT_EQ(p2.chunk_size(), chunk_size);
  ASSERT_EQ(p2.scratch_size(0), size_t(scratch_size));
  ASSERT_EQ(p5.league_size(), league_size);
  ASSERT_EQ(p5.team_size(), team_size);
  ASSERT_EQ(p5.chunk_size(), chunk_size);
  ASSERT_EQ(p5.scratch_size(0), size_t(scratch_size));

  Policy p6 = p2.set_scratch_size(0, Kokkos::PerTeam(per_team_scratch),
                                  Kokkos::PerThread(per_thread_scratch));
  ASSERT_EQ(p2.league_size(), league_size);
  ASSERT_EQ(p2.team_size(), team_size);
  ASSERT_EQ(p2.chunk_size(), chunk_size);
  ASSERT_EQ(p2.scratch_size(0), size_t(scratch_size));
  ASSERT_EQ(p6.league_size(), league_size);
  ASSERT_EQ(p6.team_size(), team_size);
  ASSERT_EQ(p6.chunk_size(), chunk_size);
  ASSERT_EQ(p6.scratch_size(0), size_t(scratch_size));

  Policy p7 = p3.set_scratch_size(0, Kokkos::PerTeam(per_team_scratch),
                                  Kokkos::PerThread(per_thread_scratch));
  ASSERT_EQ(p3.league_size(), league_size);
  ASSERT_EQ(p3.team_size(), team_size);
  ASSERT_EQ(p3.chunk_size(), chunk_size);
  ASSERT_EQ(p3.scratch_size(0), size_t(scratch_size));
  ASSERT_EQ(p7.league_size(), league_size);
  ASSERT_EQ(p7.team_size(), team_size);
  ASSERT_EQ(p7.chunk_size(), chunk_size);
  ASSERT_EQ(p7.scratch_size(0), size_t(scratch_size));

  Policy p8;  // default constructed
  ASSERT_EQ(p8.league_size(), 0);
  ASSERT_EQ(p8.scratch_size(0), 0u);
  ASSERT_GT(p8.team_size_max(FunctorFor(), ParallelTag()), 0);
  ASSERT_GT(p8.team_size_recommended(FunctorFor(), ParallelTag()), 0);
  p8 = p3;  // call assignment operator
  ASSERT_EQ(p3.league_size(), league_size);
  ASSERT_EQ(p3.team_size(), team_size);
  ASSERT_EQ(p3.chunk_size(), chunk_size);
  ASSERT_EQ(p3.scratch_size(0), size_t(scratch_size));
  ASSERT_EQ(p8.league_size(), league_size);
  ASSERT_EQ(p8.team_size(), team_size);
  ASSERT_EQ(p8.chunk_size(), chunk_size);
  ASSERT_EQ(p8.scratch_size(0), size_t(scratch_size));

  Policy p9(league_size, Kokkos::AUTO);
  ASSERT_EQ(p9.league_size(), league_size);
  ASSERT_GT(p9.team_size_max(FunctorFor(), ParallelTag()), 0);
  ASSERT_GT(p9.team_size_recommended(FunctorFor(), ParallelTag()), 0);

  Policy p10(league_size, team_size, Kokkos::AUTO);
  ASSERT_EQ(p10.league_size(), league_size);
  ASSERT_EQ(p10.team_size(), team_size);
  ASSERT_GT(p10.team_size_max(FunctorFor(), ParallelTag()), 0);
  ASSERT_GT(p10.team_size_recommended(FunctorFor(), ParallelTag()), 0);

  Policy p11(league_size, Kokkos::AUTO, Kokkos::AUTO);
  ASSERT_EQ(p11.league_size(), league_size);
  ASSERT_GT(p11.team_size_max(FunctorFor(), ParallelTag()), 0);
  ASSERT_GT(p11.team_size_recommended(FunctorFor(), ParallelTag()), 0);
}

TEST(TEST_CATEGORY, team_policy_runtime_parameters) {
  using TestExecSpace   = TEST_EXECSPACE;
  using DynamicSchedule = Kokkos::Schedule<Kokkos::Dynamic>;
  using LongIndex       = Kokkos::IndexType<long>;

  // clang-format off
  test_run_time_parameters<Kokkos::TeamPolicy<TestExecSpace                                             >>();
  test_run_time_parameters<Kokkos::TeamPolicy<TestExecSpace,   DynamicSchedule, LongIndex               >>();
  test_run_time_parameters<Kokkos::TeamPolicy<LongIndex,       TestExecSpace,   DynamicSchedule         >>();
  test_run_time_parameters<Kokkos::TeamPolicy<DynamicSchedule, LongIndex,       TestExecSpace,   SomeTag>>();
  // clang-format on
}

// The execution space is defaulted if not given to the constructor.
TEST(TEST_CATEGORY, team_policy_default_space) {
  using policy_t = Kokkos::TeamPolicy<TEST_EXECSPACE>;

  policy_t defaulted(42, Kokkos::AUTO);

  ASSERT_EQ(defaulted.space(), TEST_EXECSPACE{});
}

// The execution space instance can be updated.
TEST(TEST_CATEGORY, team_policy_impl_set_space) {
  using policy_t = Kokkos::TeamPolicy<TEST_EXECSPACE>;

  const auto [exec_old, exec_new] =
      Kokkos::Experimental::partition_space(TEST_EXECSPACE{}, 1, 1);

  const policy_t policy_old(exec_old, 42, Kokkos::AUTO);
  ASSERT_EQ(policy_old.space(), exec_old);

  const policy_t policy_new(Kokkos::Impl::PolicyUpdate{}, policy_old, exec_new);

  ASSERT_EQ(policy_new.space(), exec_new);
  ASSERT_EQ(policy_new.league_size(), 42);
}

/// The N of the StaticVectorLength<N> policy tests. Constructing such a policy
/// aborts on backends whose vector_length_max() is less than N, which skip
/// these tests.
constexpr int static_vector_length = 4;
// The mismatch tests need N / 2 and 1 to be valid vector lengths other than N,
// which fails for N = 1. The mismatch check does not depend on N, and
// TestTeamVector.hpp runs StaticVectorLength<1> policies.
static_assert(static_vector_length >= 2,
              "static_vector_length must be at least 2");

using static_vector_length_policy = Kokkos::TeamPolicy<
    TEST_EXECSPACE,
    Kokkos::Experimental::StaticVectorLength<static_vector_length>>;

/// A StaticVectorLength<N> policy can be constructed in every form on every
/// backend and never tunes its vector length. On Cuda it runs with vector
/// length N.
TEST(TEST_CATEGORY, team_policy_static_vector_length) {
  using policy_t       = static_vector_length_policy;
  constexpr int length = static_vector_length;

  if (policy_t::vector_length_max() < length) {
    GTEST_SKIP() << "vector length " << length
                 << " exceeds vector_length_max()";
  }

  const TEST_EXECSPACE space;
  const policy_t policies[] = {
      policy_t(),
      policy_t(1, 1),
      policy_t(1, Kokkos::AUTO),
      policy_t(1, 1, length),
      policy_t(1, Kokkos::AUTO, length),
      policy_t(1, 1, Kokkos::AUTO),
      policy_t(1, Kokkos::AUTO, Kokkos::AUTO),
      policy_t(space, 1, 1),
      policy_t(space, 1, Kokkos::AUTO),
      policy_t(space, 1, 1, length),
      policy_t(space, 1, Kokkos::AUTO, length),
      policy_t(space, 1, 1, Kokkos::AUTO),
      policy_t(space, 1, Kokkos::AUTO, Kokkos::AUTO),
  };

  for (const auto& policy : policies) {
    ASSERT_FALSE(policy.impl_auto_vector_length());
  }

#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
    for (const auto& policy : policies) {
      ASSERT_EQ(policy.impl_vector_length(), length);
    }
  }
#endif
}

/// On Cuda, converting a policy into a StaticVectorLength<N> one keeps a vector
/// length of N and maps AUTO to N.
TEST(TEST_CATEGORY, team_policy_static_vector_length_conversion) {
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
    using runtime_t      = Kokkos::TeamPolicy<TEST_EXECSPACE>;
    using static_t       = static_vector_length_policy;
    constexpr int length = static_vector_length;

    ASSERT_EQ(static_t(runtime_t(1, 1, length)).impl_vector_length(), length);

    const static_t from_auto(runtime_t(1, 1, Kokkos::AUTO));
    ASSERT_EQ(from_auto.impl_vector_length(), length);
    ASSERT_FALSE(from_auto.impl_auto_vector_length());

    ASSERT_EQ(runtime_t(static_t(1, 1)).impl_vector_length(), length);
  } else
#endif
  {
    GTEST_SKIP() << "Only Cuda checks the vector length of converted policies";
  }
}

TEST(TEST_CATEGORY_DEATH, team_policy_invalid_league_size) {
  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(-1, 1),
               "Kokkos::TeamPolicy error: league_size \\(-1\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(-2, Kokkos::AUTO),
               "Kokkos::TeamPolicy error: league_size \\(-2\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(-3, 1, 1),
               "Kokkos::TeamPolicy error: league_size \\(-3\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(-4, Kokkos::AUTO, 1),
               "Kokkos::TeamPolicy error: league_size \\(-4\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(-5, 1, Kokkos::AUTO),
               "Kokkos::TeamPolicy error: league_size \\(-5\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(
      Kokkos::TeamPolicy<TEST_EXECSPACE>(-6, Kokkos::AUTO, Kokkos::AUTO),
      "Kokkos::TeamPolicy error: league_size \\(-6\\) must be greater than or "
      "equal to 0");

  const TEST_EXECSPACE space{};
  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -1, 1),
               "Kokkos::TeamPolicy error: league_size \\(-1\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -2, Kokkos::AUTO),
               "Kokkos::TeamPolicy error: league_size \\(-2\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -3, 1, 1),
               "Kokkos::TeamPolicy error: league_size \\(-3\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -4, Kokkos::AUTO, 1),
               "Kokkos::TeamPolicy error: league_size \\(-4\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -5, 1, Kokkos::AUTO),
               "Kokkos::TeamPolicy error: league_size \\(-5\\) must be greater "
               "than or equal to 0");

  EXPECT_DEATH(
      Kokkos::TeamPolicy<TEST_EXECSPACE>(space, -6, Kokkos::AUTO, Kokkos::AUTO),
      "Kokkos::TeamPolicy error: league_size \\(-6\\) must be greater than or "
      "equal to 0");
}

TEST(TEST_CATEGORY_DEATH, team_policy_invalid_team_size) {
  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, 0),
               "Kokkos::TeamPolicy error: team_size \\(0\\) must be greater "
               "than or equal to 1");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, -1, 1),
               "Kokkos::TeamPolicy error: team_size \\(-1\\) must be greater "
               "than or equal to 1");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, -2, Kokkos::AUTO),
               "Kokkos::TeamPolicy error: team_size \\(-2\\) must be greater "
               "than or equal to 1");
}

TEST(TEST_CATEGORY_DEATH, team_policy_invalid_vector_length) {
  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, 1, -1),
               "Kokkos::TeamPolicy error: vector_length \\(-1\\) must be "
               "greater than or equal to 1");

  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, Kokkos::AUTO, -2),
               "Kokkos::TeamPolicy error: vector_length \\(-2\\) must be "
               "greater than or equal to 1");

#ifndef KOKKOS_ENABLE_DEPRECATED_CODE_5
  auto const max_allowed =
      Kokkos::TeamPolicy<TEST_EXECSPACE>::vector_length_max();
  EXPECT_DEATH(Kokkos::TeamPolicy<TEST_EXECSPACE>(1, 1, max_allowed + 1),
               std::string("Kokkos::TeamPolicy error: vector_length \\(") +
                   std::to_string(max_allowed + 1) +
                   "\\) exceeds the maximum allowed \\(" +
                   std::to_string(max_allowed) + "\\)");
  EXPECT_DEATH(
      Kokkos::TeamPolicy<TEST_EXECSPACE>(1, Kokkos::AUTO, max_allowed + 2),
      std::string("Kokkos::TeamPolicy error: vector_length \\(") +
          std::to_string(max_allowed + 2) +
          "\\) exceeds the maximum allowed \\(" + std::to_string(max_allowed) +
          "\\)");

  EXPECT_DEATH(
      Kokkos::TeamPolicy<TEST_EXECSPACE>(1, 1, 3),
      "Kokkos::TeamPolicy error: vector_length \\(3\\) must be a power of 2");

  EXPECT_DEATH(
      Kokkos::TeamPolicy<TEST_EXECSPACE>(1, Kokkos::AUTO, 5),
      "Kokkos::TeamPolicy error: vector_length \\(5\\) must be a power of 2");
#endif
}

/// A StaticVectorLength<N> policy aborts when given a vector length other than
/// N.
TEST(TEST_CATEGORY_DEATH, team_policy_static_vector_length_mismatch) {
  using policy_t       = static_vector_length_policy;
  constexpr int length = static_vector_length;

  if (policy_t::vector_length_max() < length) {
    GTEST_SKIP() << "vector length " << length
                 << " exceeds vector_length_max()";
  }

  auto mismatch = [](int vector_length) {
    return "Kokkos::TeamPolicy error: vector_length \\(" +
           std::to_string(vector_length) +
           "\\) does not match StaticVectorLength \\(" +
           std::to_string(length) + "\\)";
  };

  EXPECT_DEATH(policy_t(1, 1, length / 2), mismatch(length / 2));

  EXPECT_DEATH(policy_t(1, Kokkos::AUTO, 2 * length), mismatch(2 * length));

  EXPECT_DEATH(policy_t(TEST_EXECSPACE{}, 1, 1, 1), mismatch(1));

  EXPECT_DEATH(policy_t(TEST_EXECSPACE{}, 1, Kokkos::AUTO, 4 * length),
               mismatch(4 * length));
}

/// On Cuda, converting a policy into a StaticVectorLength<N> one aborts if the
/// source has a vector length other than N or AUTO.
TEST(TEST_CATEGORY_DEATH,
     team_policy_static_vector_length_conversion_mismatch) {
#ifdef KOKKOS_ENABLE_CUDA
  if constexpr (std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
    using runtime_t      = Kokkos::TeamPolicy<TEST_EXECSPACE>;
    using static_t       = static_vector_length_policy;
    constexpr int length = static_vector_length;

    EXPECT_DEATH(
        static_t(runtime_t(1, 1, length / 2)),
        "Kokkos::TeamPolicy<Cuda>: Converted policy has vector length " +
            std::to_string(length / 2) +
            ", which does not match StaticVectorLength " +
            std::to_string(length));
  } else
#endif
  {
    GTEST_SKIP() << "Only Cuda checks the vector length of converted policies";
  }
}

}  // namespace
