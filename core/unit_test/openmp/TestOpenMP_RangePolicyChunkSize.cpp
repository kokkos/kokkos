// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif
#include <TestOpenMP_Category.hpp>
#include <omp.h>

#include <set>

namespace {

using StaticPolicy =
    Kokkos::RangePolicy<Kokkos::OpenMP, Kokkos::Schedule<Kokkos::Static>, int>;

// Runs a parallel_for over the policy and records, for each iteration, the
// OpenMP thread that executed it as well as the size of the OpenMP team that
// actually executed the loop (which may differ from the thread pool size,
// e.g. with OMP_DYNAMIC or OMP_THREAD_LIMIT). Returns the team size, or -1 if
// it was not consistent across iterations.
template <class Policy>
int record_owners(Policy const& policy,
                  Kokkos::View<int*, Kokkos::HostSpace> const& owner) {
  int const n = policy.end() - policy.begin();
  Kokkos::View<int*, Kokkos::HostSpace> team_size("team_size", n);
  // Plain host lambda: omp_get_thread_num/omp_get_num_threads are host-only.
  Kokkos::parallel_for(policy, [=](int i) {
    owner(i)     = omp_get_thread_num();
    team_size(i) = omp_get_num_threads();
  });
  Kokkos::fence();

  int const actual = n > 0 ? team_size(0) : 0;
  for (int i = 1; i < n; ++i) {
    if (team_size(i) != actual) return -1;
  }
  return actual;
}

// Check that a user-specified chunk size is honored by parallel_for with a
// static schedule, i.e. iterations are distributed round-robin among threads
// in blocks of exactly chunk_size iterations.
void check_static_chunk_size(StaticPolicy const& policy, int chunk_size) {
  ASSERT_TRUE(policy.impl_has_user_chunk_size());
  ASSERT_EQ(policy.chunk_size(), chunk_size);

  int const n = policy.end() - policy.begin();
  Kokkos::View<int*, Kokkos::HostSpace> owner("owner", n);
  int const num_threads = record_owners(policy, owner);
  ASSERT_GT(num_threads, 0) << "inconsistent OpenMP team size";
  if (num_threads < 2) {
    GTEST_SKIP() << "requires an OpenMP team of at least two threads";
  }

  for (int i = 0; i < n; ++i) {
    int const expected = (i / chunk_size) % num_threads;
    ASSERT_EQ(owner(i), expected)
        << "iteration " << i << " with chunk_size " << chunk_size << " and "
        << num_threads << " threads";
  }
}

TEST(openmp, range_policy_chunk_size_user_specified_flag) {
  // Default constructed range: chunk size is computed automatically.
  StaticPolicy const default_policy(0, 100);
  ASSERT_FALSE(default_policy.impl_has_user_chunk_size());
  ASSERT_GT(default_policy.chunk_size(), 0);

  // A chunk size of 0 means AUTO and must not be considered user-specified.
  ASSERT_FALSE(
      StaticPolicy(0, 100).set_chunk_size(0).impl_has_user_chunk_size());
  ASSERT_FALSE(
      StaticPolicy(0, 100, Kokkos::ChunkSize(0)).impl_has_user_chunk_size());

  // Explicit positive chunk sizes are user-specified.
  ASSERT_TRUE(
      StaticPolicy(0, 100).set_chunk_size(4).impl_has_user_chunk_size());
  ASSERT_TRUE(
      StaticPolicy(0, 100, Kokkos::ChunkSize(4)).impl_has_user_chunk_size());

  // Resetting to AUTO clears the flag again.
  ASSERT_FALSE(StaticPolicy(0, 100)
                   .set_chunk_size(4)
                   .set_chunk_size(0)
                   .impl_has_user_chunk_size());

  // The flag is preserved when converting between policies.
  Kokkos::RangePolicy<Kokkos::OpenMP, int> const converted(
      StaticPolicy(0, 100).set_chunk_size(4));
  ASSERT_TRUE(converted.impl_has_user_chunk_size());
}

TEST(openmp, range_policy_static_schedule_honors_user_chunk_size) {
#ifdef KOKKOS_INTERNAL_DISABLE_NATIVE_OPENMP
  GTEST_SKIP() << "requires native OpenMP parallel for";
#endif
  int const n = 16 * Kokkos::OpenMP().impl_thread_pool_size();

  for (int chunk_size : {1, 2, 4}) {
    check_static_chunk_size(StaticPolicy(0, n).set_chunk_size(chunk_size),
                            chunk_size);
    if (IsSkipped()) return;
    check_static_chunk_size(StaticPolicy(0, n, Kokkos::ChunkSize(chunk_size)),
                            chunk_size);
    if (IsSkipped()) return;
  }
}

#ifdef KOKKOS_COMPILER_GNU
// With GCC, a static RangePolicy without a user-specified chunk size must keep
// using the default schedule(static), i.e. each thread executes at most one
// contiguous block of iterations.
TEST(openmp, range_policy_static_schedule_default_distribution_gcc) {
#ifdef KOKKOS_INTERNAL_DISABLE_NATIVE_OPENMP
  GTEST_SKIP() << "requires native OpenMP parallel for";
#endif
  int const n = 16 * Kokkos::OpenMP().impl_thread_pool_size();
  StaticPolicy const policy(0, n);
  ASSERT_FALSE(policy.impl_has_user_chunk_size());

  Kokkos::View<int*, Kokkos::HostSpace> owner("owner", n);
  int const num_threads = record_owners(policy, owner);
  ASSERT_GT(num_threads, 0) << "inconsistent OpenMP team size";
  if (num_threads < 2) {
    GTEST_SKIP() << "requires an OpenMP team of at least two threads";
  }

  std::set<int> finished;
  for (int i = 0; i < n; ++i) {
    ASSERT_GE(owner(i), 0);
    ASSERT_LT(owner(i), num_threads);
    if (i > 0 && owner(i) != owner(i - 1)) {
      ASSERT_TRUE(finished.insert(owner(i - 1)).second)
          << "thread " << owner(i - 1)
          << " executed more than one block of iterations";
    }
    ASSERT_EQ(finished.count(owner(i)), 0u)
        << "thread " << owner(i)
        << " executed more than one block of iterations (iteration " << i
        << ")";
  }
}
#endif

}  // namespace
