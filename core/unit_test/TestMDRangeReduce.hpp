// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif

namespace {

template <typename T>
void MDRangeReduceTester([[maybe_unused]] int bound, int k) {
  const auto policy_MD = Kokkos::MDRangePolicy<Kokkos::Rank<2>, TEST_EXECSPACE>(
      {0, 0}, {bound, 2});

  // No explicit fence() calls needed because result is in HostSpace
  {
    T lor_MD = 0;
    Kokkos::parallel_reduce(
        policy_MD,
        KOKKOS_LAMBDA(const int i, const int, T& res) { res = res || i == k; },
        Kokkos::LOr<T>(lor_MD));
    EXPECT_EQ(lor_MD, 1);
  }
  {
    // Stick just a few true values in the Logical-OR reduction space,
    // to try to make sure every value is being captured
    T land_MD = 0;
    Kokkos::parallel_reduce(
        policy_MD, KOKKOS_LAMBDA(const int, const int, T& res) { res = 1; },
        Kokkos::LAnd<T>(land_MD));
    EXPECT_EQ(land_MD, 1);
  }
}

TEST(TEST_CATEGORY, mdrange_parallel_reduce_primitive_types) {
  auto doit = [](int bound, int k) {
    MDRangeReduceTester<bool>(bound, k);
    MDRangeReduceTester<signed char>(bound, k);
    MDRangeReduceTester<int8_t>(bound, k);
    MDRangeReduceTester<int16_t>(bound, k);
    MDRangeReduceTester<int32_t>(bound, k);
    MDRangeReduceTester<int64_t>(bound, k);
  };

// FIXME_NEXTSILICON: full sequence very slow in handoff 1.3.0-120
#ifdef KOKKOS_ENABLE_NEXTSILICON
  if constexpr (std::is_same_v<TEST_EXECSPACE,
                               Kokkos::Experimental::NextSilicon>) {
    for (int bound : {0, 7000}) {
      for (int k : {0, 3500, 6999}) {
        if (k < bound) doit(bound, k);
      }
    }
    SUCCEED() << "ran shorter NextSilicon test";
    return;
  }
#endif
  for (int bound : {0, 1, 7, 32, 65, 7000}) {
    for (int k = 0; k < bound; ++k) {
      doit(bound, k);
    }
  }
}

// Functor for reduction tests, reducing over a 3D View into a 1D View
template <typename T>
struct MDArrayReduceFunctor {
  using value_type = T[];

  const int value_count;
  Kokkos::View<T***, TEST_EXECSPACE> m_input_view;

  MDArrayReduceFunctor(const Kokkos::View<T***, TEST_EXECSPACE>& input_view,
                       int reduce_view_size)
      : value_count(reduce_view_size), m_input_view(input_view) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(const int i, const int j, value_type sum) const {
    for (int k = 0; k < value_count; ++k) {
      sum[k] += m_input_view(i, j, k);
    }
  }

  KOKKOS_INLINE_FUNCTION
  void init(value_type update) const {
    for (int k = 0; k < value_count; ++k) {
      update[k] = 0;
    }
  }

  KOKKOS_INLINE_FUNCTION void final(value_type) const {}
};

template <typename T>
void MDRangeReduceViewTester(int view_size, int reduce_view_size, int tile_x,
                             int tile_y) {
  using PolicyType = Kokkos::MDRangePolicy<TEST_EXECSPACE, Kokkos::Rank<2>>;
  using point_t    = typename PolicyType::point_type;
  using tile_t     = typename PolicyType::tile_type;

  point_t lower_bound{0, 0};
  point_t upper_bound{view_size, view_size};
  tile_t tile{tile_x, tile_y};

  Kokkos::View<T***, TEST_EXECSPACE> data_3D("data_3D", view_size, view_size,
                                             reduce_view_size);
  Kokkos::View<T*, TEST_EXECSPACE> data_1D("data_1D", reduce_view_size);

  Kokkos::deep_copy(data_1D, static_cast<T>(0.0));
  Kokkos::deep_copy(data_3D, static_cast<T>(1.0));

  PolicyType policy(lower_bound, upper_bound, tile);
  MDArrayReduceFunctor<T> functor(data_3D, reduce_view_size);

  // Perform MDRange parallel reduce with 1D View as reduction result
  Kokkos::parallel_reduce(policy, functor, data_1D);
  Kokkos::fence();

  // Verify results on host
  auto host_data_1D =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, data_1D);
  for (int i = 0; i < reduce_view_size; i++) {
    ASSERT_EQ(host_data_1D(i), T(view_size * view_size))
        << " with"
        << " i: " << i << ", view_size: " << view_size
        << ", reduce_view_size: " << reduce_view_size << ", tile: {" << tile_x
        << "," << tile_y << "}";
  }
}

TEST(TEST_CATEGORY, mdrange_parallel_reduce_view_type) {
#if defined(KOKKOS_ENABLE_OPENACC)
  GTEST_SKIP() << "FIXME_OPENACC custom reduction with MDRangePolicy is not "
                  "yet implemented";
#else
  for (int view_size : {10, 15, 16, 17, 31, 32, 55, 111}) {
    for (int reduce_view_size : {1, 2, 3, 15, 16, 17, 31, 32, 33, 64}) {
      for (std::pair<int, int> tile_size :
           {std::make_pair(5, 5), std::make_pair(16, 16), std::make_pair(32, 4),
            std::make_pair(4, 32)}) {
        MDRangeReduceViewTester<double>(view_size, reduce_view_size,
                                        tile_size.first, tile_size.second);
        MDRangeReduceViewTester<float>(view_size, reduce_view_size,
                                       tile_size.first, tile_size.second);
        MDRangeReduceViewTester<int32_t>(view_size, reduce_view_size,
                                         tile_size.first, tile_size.second);
        MDRangeReduceViewTester<int16_t>(view_size, reduce_view_size,
                                         tile_size.first, tile_size.second);
      }
    }
  }
#endif
}

TEST(TEST_CATEGORY, mdrange_parallel_reduce_view_size_limit) {
#if defined(KOKKOS_ENABLE_OPENACC)
  GTEST_SKIP() << "FIXME_OPENACC custom reduction with MDRangePolicy is not "
                  "yet implemented";
#else
  const int view_size        = 100;
  const int reduce_view_size = 1000;
  const int tile_x           = 32;
  const int tile_y           = 4;
  if constexpr (
#if defined(KOKKOS_ENABLE_CUDA)
      std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>
#elif defined(KOKKOS_ENABLE_HIP)
      std::is_same_v<TEST_EXECSPACE, Kokkos::HIP>
#elif defined(KOKKOS_ENABLE_SYCL)
      std::is_same_v<TEST_EXECSPACE, Kokkos::SYCL>
#else
      false
#endif
  ) {
    EXPECT_THROW(MDRangeReduceViewTester<double>(view_size, reduce_view_size,
                                                 tile_x, tile_y),
                 std::runtime_error);
  } else {
    EXPECT_NO_THROW(MDRangeReduceViewTester<double>(view_size, reduce_view_size,
                                                    tile_x, tile_y));
  }
#endif
}

}  // namespace
