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

#include <cstdint>
#include <limits>
#include <regex>
#include <type_traits>

namespace {

template <class IndexType>
void construct_mdrange_policy_variable_type() {
  (void)Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>{
      Kokkos::Array<IndexType, 2>{}, Kokkos::Array<IndexType, 2>{}};

  (void)Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>{
      {{IndexType(0), IndexType(0)}}, {{IndexType(2), IndexType(2)}}};

  (void)Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>{
      {IndexType(0), IndexType(0)}, {IndexType(2), IndexType(2)}};
}

TEST(TEST_CATEGORY, md_range_policy_construction_from_arrays) {
  {
    // Check that rank-1 construction from actual 1-element bounds objects
    // works.
    using IndexType = unsigned long long;
    Kokkos::Array<IndexType, 1> lower{0};
    Kokkos::Array<IndexType, 1> upper{2};
    Kokkos::Array<IndexType, 1> tile{4};

    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<1>,
                          Kokkos::IndexType<IndexType>>
        p1(lower, upper);
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<1>,
                          Kokkos::IndexType<IndexType>>
        p2(lower, upper, tile);
  }
  {
    // Check that construction from Kokkos::Array of the specified index type
    // works.
    using IndexType = unsigned long long;
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                          Kokkos::IndexType<IndexType>>
        p1(Kokkos::Array<IndexType, 2>{{0, 1}},
           Kokkos::Array<IndexType, 2>{{2, 3}});
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                          Kokkos::IndexType<IndexType>>
        p2(Kokkos::Array<IndexType, 2>{{0, 1}},
           Kokkos::Array<IndexType, 2>{{2, 3}});
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                          Kokkos::IndexType<IndexType>>
        p3(Kokkos::Array<IndexType, 2>{{0, 1}},
           Kokkos::Array<IndexType, 2>{{2, 3}},
           Kokkos::Array<IndexType, 1>{{4}});
  }
  {
    // Check that construction from double-braced initializer list
    // works.
    using index_type = unsigned long long;
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>> p1({{0, 1}},
                                                              {{2, 3}});
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                          Kokkos::IndexType<index_type>>
        p2({{0, 1}}, {{2, 3}});
  }
  {
    // Check that construction from Kokkos::Array of long compiles for backwards
    // compability.  This was broken in
    // https://github.com/kokkos/kokkos/pull/3527/commits/88ea8eec6567c84739d77bdd25fdbc647fae28bb#r512323639
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>> p1(
        Kokkos::Array<long, 2>{{0, 1}}, Kokkos::Array<long, 2>{{2, 3}});
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>> p2(
        Kokkos::Array<long, 2>{{0, 1}}, Kokkos::Array<long, 2>{{2, 3}});
    Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>> p3(
        Kokkos::Array<long, 2>{{0, 1}}, Kokkos::Array<long, 2>{{2, 3}},
        Kokkos::Array<long, 1>{{4}});
  }

  // Check that construction from various index types works.
  construct_mdrange_policy_variable_type<char>();
  construct_mdrange_policy_variable_type<int>();
  construct_mdrange_policy_variable_type<unsigned long>();
  construct_mdrange_policy_variable_type<std::int64_t>();
}

TEST(TEST_CATEGORY_DEATH, md_range_policy_bounds_unsafe_narrowing_conversions) {
  using Rank1Policy = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<1>,
                                            Kokkos::IndexType<unsigned>>;
  using Rank2Policy = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                                            Kokkos::IndexType<unsigned>>;

  std::string msg =
      "Kokkos::MDRangePolicy bound type error: an unsafe implicit conversion "
      "is "
      "performed on a bound (-1) in dimension (0), which may not preserve its "
      "original value.\n";
  std::string expected = std::regex_replace(msg, std::regex("\\(|\\)"), "\\$&");

  ASSERT_DEATH({ (void)Rank1Policy({-1}, {2}); }, expected);
  ASSERT_DEATH({ (void)Rank2Policy({-1, 0}, {2, 3}); }, expected);
}

TEST(TEST_CATEGORY_DEATH, md_range_policy_invalid_bounds) {
  using Rank1Policy = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<1>>;
  using Rank2Policy = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>;

  auto rank2_dim0 =
      (Rank2Policy::inner_direction == Kokkos::Iterate::Right) ? 1 : 0;

  auto expected_msg = [](int dimension) {
    std::string msg =
        "Kokkos::MDRangePolicy bounds error: The lower bound (100) is greater "
        "than its upper bound (90) in dimension " +
        std::to_string(dimension) + ".\n";
    // escape the parentheses in the regex to match the error message
    return std::regex_replace(msg, std::regex("\\(|\\)"), "\\$&");
  };

  ASSERT_DEATH({ (void)Rank1Policy({100}, {90}); }, expected_msg(0));
  ASSERT_DEATH(
      {
        (void)Rank2Policy({100, 100}, {90, 90});
      },
      expected_msg(rank2_dim0));
}

// Verify that we get an error if the user requests tile dimensions too large
// for the specified LaunchBounds.
TEST(TEST_CATEGORY_DEATH, md_range_policy_tile_dims_exceed_launch_bounds) {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (!std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
#elif defined(KOKKOS_ENABLE_HIP)
  if constexpr (!std::is_same_v<TEST_EXECSPACE, Kokkos::HIP>) {
#endif
    GTEST_SKIP()
        << "LaunchBounds verification only applies to CUDA and HIP backends";
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  }

  // Check error message when user provided tile dims exceed user specified
  // LaunchBounds.
  std::string msg =
      "Kokkos::MDRangePolicy tile dimensions error: Product of tile "
      "dimensions (256) is greater than the maximum specified via "
      "LaunchBounds (32) - choose smaller tile dims\n";

  std::string expected = std::regex_replace(msg, std::regex("\\(|\\)"), "\\$&");

  using Policy = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>,
                                       Kokkos::LaunchBounds<32>>;
  ASSERT_DEATH({ (void)Policy({0, 0}, {128, 128}, {64, 4}); }, expected);
#endif
}

#if defined(KOKKOS_ENABLE_CUDA)
void test_tile_dims_and_max_threads_dimensions() {
  using Policy = Kokkos::MDRangePolicy<
      TEST_EXECSPACE,
      Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

  const Policy defaults({0, 0, 0}, {1, 1, 1});
  const auto max_threads_dims = defaults.impl_max_threads_dimensions();
  const int max_tile_product  = defaults.max_total_tile_size();

  bool tested_any_dimension         = false;
  constexpr const char* dim_names[] = {"x", "y", "z"};
  for (int dim = 0; dim < 3; ++dim) {
    const int limit = max_threads_dims[dim];
    // The MDRangePolicy constructor aborts if the tile product exceeds
    // max_total_tile_size, so the per-dimension limit can only be exceeded on
    // its own if it is below that product limit.
    if (limit >= max_tile_product) continue;
    tested_any_dimension = true;
    SCOPED_TRACE(std::string("blockDim.") + dim_names[dim]);

    // With Iterate::Right, tile dimension 2 - dim maps to blockDim[dim].
    const int tile_dim     = 2 - dim;
    const auto make_policy = [&](int extent, int tile_size) {
      typename Policy::point_type upper{1, 1, 1};
      typename Policy::tile_type tile{1, 1, 1};
      upper[tile_dim] = extent;
      tile[tile_dim]  = tile_size;
      return Policy({0, 0, 0}, upper, tile);
    };

    // A tile at the limit must launch and visit every index.
    Kokkos::View<int*, TEST_EXECSPACE> visits("visits", 2 * limit);
    Kokkos::parallel_for(
        make_policy(2 * limit, limit), KOKKOS_LAMBDA(int i, int j, int k) {
          const int index[3] = {i, j, k};
          visits(index[tile_dim]) += 1;
        });
    const auto visits_h =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, visits);
    for (int i = 0; i < 2 * limit; ++i) {
      EXPECT_EQ(visits_h(i), 1) << " at index " << i;
    }

    // A tile one past the limit must be rejected.
    const auto policy = make_policy(limit + 1, limit + 1);
    ASSERT_THROW(
        {
          try {
            Kokkos::parallel_for(policy, KOKKOS_LAMBDA(int, int, int){});
          } catch (const std::runtime_error& e) {
            const std::string expected =
                std::string("tile sizes give blockDim.") + dim_names[dim] +
                " = " + std::to_string(limit + 1) +
                ", but the device allows at most " + std::to_string(limit) +
                " threads in the " + dim_names[dim] + " dimension of a block";
            EXPECT_NE(std::string(e.what()).find(expected), std::string::npos)
                << "Expected:\n  " << expected << "\nGot:\n  " << e.what();
            throw;
          }
        },
        std::runtime_error);
  }

  if (!tested_any_dimension) {
    GTEST_SKIP() << "Every block dimension limit is at least the maximum tile "
                    "product, so tile sizes cannot exceed one";
  }
}
#endif

// Verify that a tile dimension at the device limit on threads in that
// dimension of a block runs, and that one exceeding the limit is an error.
TEST(TEST_CATEGORY, md_range_policy_tile_dims_max_threads_dims) {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
    test_tile_dims_and_max_threads_dimensions();
  } else
#endif
  {
    GTEST_SKIP() << "Block dimension verification only applies to the CUDA "
                    "backend";
  }
}

// Test tile size recommendation
template <int Rank, Kokkos::Iterate InnerDirection>
void test_get_tile_size() {
  using Policy =
      Kokkos::MDRangePolicy<TEST_EXECSPACE,
                            Kokkos::Rank<Rank, InnerDirection, InnerDirection>>;

  using tile_type = typename Policy::tile_type;
  using point_t   = typename Policy::point_type;

  point_t lower{};
  point_t upper{};

  const int dim_length = 32;

  for (int i = 0; i < Rank; i++) {
    lower[i] = 0;
    upper[i] = dim_length;
  }

  {
    Policy policy_default(lower, upper);
    auto rec_tile_sizes      = policy_default.tile_size_recommended();
    auto internal_tile_sizes = policy_default.tile_size();

    for (std::size_t i = 0; i < Rank; ++i) {
      EXPECT_EQ(rec_tile_sizes[i], internal_tile_sizes[i])
          << " incorrect recommended tile size returned for rank " << i;
    }
  }

  {
    tile_type user_tile_sizes{};
    for (int i = 0; i < Rank; i++) {
      user_tile_sizes[i] = 2;
    }

    Policy policy(lower, upper, user_tile_sizes);

    auto rec_tile_sizes = policy.tile_size_recommended();

    int prod_rec_tile_size = 1;
    for (std::size_t i = 0; i < Rank; ++i) {
      EXPECT_GT(rec_tile_sizes[i], 0)
          << " invalid default tile size for rank " << i;
      prod_rec_tile_size *= rec_tile_sizes[i];
    }
    EXPECT_LE(prod_rec_tile_size, policy.max_total_tile_size());
  }
}

template <int... Ranks>
void test_get_tile_size_for_ranks(std::integer_sequence<int, Ranks...>) {
  (test_get_tile_size<Ranks, Kokkos::Iterate::Left>(), ...);
  (test_get_tile_size<Ranks, Kokkos::Iterate::Right>(), ...);
}

// Check that tile_size_recommended() returns valid tile sizes consistent with
// internal tile dimensions
TEST(TEST_CATEGORY, md_range_policy_get_tile_size) {
  constexpr auto ranks = std::integer_sequence<int, 1, 2, 3, 4, 5, 6>{};
  test_get_tile_size_for_ranks(ranks);
}

template <int Rank, int MaxTperB, Kokkos::Iterate InnerDirection>
void test_default_tiles_respect_launch_bounds() {
  using policy_t =
      Kokkos::MDRangePolicy<TEST_EXECSPACE,
                            Kokkos::Rank<Rank, InnerDirection, InnerDirection>,
                            Kokkos::LaunchBounds<MaxTperB>>;
  using point_t    = typename policy_t::point_type;
  using index_type = typename policy_t::index_type;

  point_t lower{};
  point_t upper{};
  for (int i = 0; i < Rank; i++) {
    lower[i] = 0;
    upper[i] = 32;
  }

  policy_t policy_with_default_tile(lower, upper);

  EXPECT_LE(policy_with_default_tile.impl_prod_tile_dims(),
            static_cast<index_type>(MaxTperB))
      << " for Rank-" << Rank << " with LaunchBounds<" << MaxTperB << ">"
      << " and InnerDirection "
      << (InnerDirection == Kokkos::Iterate::Left ? "Left" : "Right");
}

// Expand ranks (1, 2, 3, 4, 5, 6)
template <int MaxTperB, Kokkos::Iterate InnerDirection, int... Ranks>
void test_default_tiles_for_ranks(std::integer_sequence<int, Ranks...>) {
  (test_default_tiles_respect_launch_bounds<Ranks, MaxTperB, InnerDirection>(),
   ...);
}

// Expand launch bounds (256, 128, 64, 32, 16)
template <int... MaxTperBs>
void test_default_tiles_for_all_configs(
    std::integer_sequence<int, MaxTperBs...>) {
  constexpr auto ranks = std::integer_sequence<int, 1, 2, 3, 4, 5, 6>{};
  (test_default_tiles_for_ranks<MaxTperBs, Kokkos::Iterate::Left>(ranks), ...);
  (test_default_tiles_for_ranks<MaxTperBs, Kokkos::Iterate::Right>(ranks), ...);
}

// Check that MDRangePolicy auto-computed tile sizes never exceed user-specified
// LaunchBounds
TEST(TEST_CATEGORY, md_range_policy_default_tiles_respect_launch_bounds) {
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (!std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>) {
#elif defined(KOKKOS_ENABLE_HIP)
    if constexpr (!std::is_same_v<TEST_EXECSPACE, Kokkos::HIP>) {
#endif
    GTEST_SKIP()
        << "LaunchBounds verification only applies to CUDA and HIP backends";
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  }
  // Verify that auto-computed tiles never exceed LaunchBounds.
  test_default_tiles_for_all_configs(
      std::integer_sequence<int, 256, 128, 64, 32, 16>{});
#endif
}

// The execution space is defaulted if not given to the constructor.
TEST(TEST_CATEGORY, md_range_policy_default_space) {
  using policy_t = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>;

  policy_t defaulted({42, 47}, {666, 999});

  ASSERT_EQ(defaulted.space(), TEST_EXECSPACE{});
}

// Test public accessors
TEST(TEST_CATEGORY, md_range_policy_accessors) {
  using policy_2d     = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>;
  using point_type_2d = typename policy_2d::point_type;
  using tile_type_2d  = typename policy_2d::tile_type;
  const point_type_2d lower_2d = {-1, +1};
  const point_type_2d upper_2d = {24, 25};
  const tile_type_2d tile_2d   = {10, 5};

  policy_2d policy_2d_test{lower_2d, upper_2d, tile_2d};

  // Resizing tiles
  const tile_type_2d new_tile_2d = {4, 8};
  policy_2d_test.impl_change_tile_size(new_tile_2d);
  ASSERT_EQ(policy_2d_test.lower(), lower_2d);
  ASSERT_EQ(policy_2d_test.upper(), upper_2d);
  ASSERT_EQ(policy_2d_test.tile_size(), new_tile_2d);

  // Converting constructor
  struct dummy_worktag {};
  using policy_2d_with_worktag =
      Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>, dummy_worktag>;
  policy_2d_with_worktag converted_policy(policy_2d_test);

  ASSERT_EQ(converted_policy.lower(), lower_2d);
  ASSERT_EQ(converted_policy.upper(), upper_2d);
  ASSERT_EQ(converted_policy.tile_size(), new_tile_2d);
  ASSERT_EQ(converted_policy.impl_tile_end(), policy_2d_test.impl_tile_end());
  ASSERT_EQ(converted_policy.impl_num_tiles(), policy_2d_test.impl_num_tiles());
  ASSERT_EQ(converted_policy.impl_prod_tile_dims(),
            policy_2d_test.impl_prod_tile_dims());
  ASSERT_EQ(converted_policy.impl_tune_tile_size(),
            policy_2d_test.impl_tune_tile_size());
  ASSERT_EQ(converted_policy.max_total_tile_size(),
            policy_2d_test.max_total_tile_size());
  ASSERT_EQ(converted_policy.impl_max_threads_dimensions(),
            policy_2d_test.impl_max_threads_dimensions());
}

// The execution space instance can be updated.
TEST(TEST_CATEGORY, md_range_policy_impl_set_space) {
  using policy_t = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>;

  const auto [exec_old, exec_new] =
      Kokkos::Experimental::partition_space(TEST_EXECSPACE{}, 1, 1);

  const policy_t policy_old(exec_old, {42, 47}, {666, 999});
  ASSERT_EQ(policy_old.space(), exec_old);

  const policy_t policy_new(Kokkos::Impl::PolicyUpdate{}, policy_old, exec_new);
  ASSERT_EQ(policy_new.space(), exec_new);
  ASSERT_EQ(policy_new.lower(), (typename policy_t::point_type{42, 47}));
  ASSERT_EQ(policy_new.upper(), (typename policy_t::point_type{666, 999}));
}

TEST(TEST_CATEGORY, md_range_policy_recommendation_below_int_max) {
  using index_type               = std::int32_t;
  constexpr index_type max_index = std::numeric_limits<index_type>::max();
  using policy_type =
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<2>,
                            Kokkos::IndexType<index_type>>;

  // Explicit tiles must not trigger overflow in the unused recommendation.
  policy_type explicit_tiles({0, 0}, {1, max_index - 1}, {1, 1});
  EXPECT_EQ(explicit_tiles.impl_num_tiles(), max_index - 1);
  EXPECT_EQ(explicit_tiles.tile_size()[0], 1);
  EXPECT_EQ(explicit_tiles.tile_size()[1], 1);
  const auto recommendation = explicit_tiles.tile_size_recommended();
  EXPECT_EQ(recommendation[0], 1);
  EXPECT_EQ(recommendation[1], max_index - 1);

  // The automatically chosen tile must also avoid overflow during ceil-div.
  policy_type automatic_tiles({0, 0}, {1, max_index - 1});
  EXPECT_EQ(automatic_tiles.tile_size()[0], 1);
  EXPECT_EQ(automatic_tiles.tile_size()[1], max_index - 1);
  EXPECT_EQ(automatic_tiles.impl_num_tiles(), 1);
  EXPECT_EQ(automatic_tiles.impl_prod_tile_dims(), max_index - 1);
  EXPECT_TRUE(automatic_tiles.impl_tune_tile_size());

  // Iterate::Left must apply the same shrinking guard in reverse order.
  using left_policy_type = Kokkos::MDRangePolicy<
      Kokkos::DefaultHostExecutionSpace,
      Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>,
      Kokkos::IndexType<index_type>>;
  left_policy_type left_tiles({0, 0}, {max_index - 1, 1});
  EXPECT_EQ(left_tiles.tile_size()[0], max_index - 1);
  EXPECT_EQ(left_tiles.tile_size()[1], 1);
  EXPECT_EQ(left_tiles.impl_prod_tile_dims(), max_index - 1);
  EXPECT_EQ(left_tiles.impl_num_tiles(), 1);
}

TEST(TEST_CATEGORY, md_range_policy_tile_product_at_int_limit) {
  using policy_type =
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<2>>;
  constexpr int max_tile_product = std::numeric_limits<int>::max();

  // Equality with the maximum is valid; only an excess must be rejected.
  policy_type policy({0, 0}, {1, 1}, {max_tile_product, 1});
  EXPECT_EQ(policy.impl_prod_tile_dims(), max_tile_product);
  EXPECT_EQ(policy.impl_num_tiles(), 1);
}

TEST(TEST_CATEGORY, md_range_policy_tile_product_above_int_max) {
  using index_type = std::int64_t;

  using policy_type =
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<3>,
                            Kokkos::IndexType<index_type>>;
  constexpr int max_tile_product = std::numeric_limits<int>::max();
  auto large_work_range      = static_cast<index_type>(max_tile_product) + 1;
  auto half_large_work_range = large_work_range / 2;

  policy_type policy({0, 0, 0}, {4, 4, large_work_range});

  // when the innermost extent is more than max_tile_product
  // recommended tile size should set the other tile extents to 1 but
  // retain that innermost extent in the recommended tile sizes.
  // The final tile size should be such that even this innermost
  // extent is halved, in order to fit within max_tile_product.
  ASSERT_EQ(large_work_range, policy.upper()[2]);
  ASSERT_EQ(1, policy.tile_size_recommended()[1]);
  ASSERT_EQ(large_work_range, policy.tile_size_recommended()[2]);
  ASSERT_EQ(1, policy.tile_size()[0]);
  ASSERT_EQ(half_large_work_range, policy.tile_size()[2]);
  ASSERT_EQ(32, policy.impl_num_tiles());
}

TEST(TEST_CATEGORY_DEATH, md_range_policy_explicit_tile_product_overflow) {
  using policy_type =
      Kokkos::MDRangePolicy<Kokkos::DefaultHostExecutionSpace, Kokkos::Rank<2>>;
  ASSERT_DEATH(
      {
        (void)policy_type({0, 0}, {2, 2}, {46341, 46341});
      },
      "Product of tile dimensions is greater than the maximum total tile size");
}

}  // namespace
