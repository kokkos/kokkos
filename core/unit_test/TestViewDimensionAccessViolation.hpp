// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <fstream>
#include <regex>
#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif

#include <gtest/gtest.h>

template <class View, class ExecutionSpace>
struct TestViewDimensionAccessViolation {
  View v;
  static constexpr auto rank = View::rank;

  struct ExtentTag {};
  struct StrideTag {};

  KOKKOS_FUNCTION void operator()(ExtentTag, int) const { v.extent(rank); }

  KOKKOS_FUNCTION void operator()(StrideTag, int) const { v.stride(rank); }

  TestViewDimensionAccessViolation(View w, ExecutionSpace const& s,
                                   std::string const& matcher)
      : v(std::move(w)) {
#ifndef KOKKOS_ENABLE_DEPRECATED_CODE_5
    std::string outfile("output_freopen_extent_" + std::to_string(v.rank()) +
                        ".txt");
    EXPECT_DEATH(
        {
          std::freopen(outfile.c_str(), "w", stdout);
          Kokkos::parallel_for(
              Kokkos::RangePolicy<ExecutionSpace, ExtentTag>(s, 0, 1), *this);
          Kokkos::fence();
          std::fclose(stdout);
        },
        ".*");
    std::ifstream out(outfile.c_str(), std::ios::in);
    std::string captured(std::istreambuf_iterator<char>{out}, {});
    EXPECT_TRUE(std::regex_search(captured, std::regex(matcher)))
        << "here is what was printed to stdout \"" << captured << "\"\n";
#endif

    std::string outfile2("output_freopen_stride_" + std::to_string(v.rank()) +
                         ".txt");
    EXPECT_DEATH(
        {
          std::freopen(outfile2.c_str(), "w", stdout);
          Kokkos::parallel_for(
              Kokkos::RangePolicy<ExecutionSpace, StrideTag>(s, 0, 1), *this);
          Kokkos::fence();
          std::fclose(stdout);
        },
        ".*");
    std::ifstream stride_out(outfile2.c_str(), std::ios::in);
    std::string stride_captured(std::istreambuf_iterator<char>{stride_out}, {});
    EXPECT_TRUE(std::regex_search(stride_captured, std::regex(matcher)))
        << "here is what was printed to stdout \"" << stride_captured << "\"\n";
  }
};

template <class View, class ExecutionSpace>
void test_view_dimension_access_violation(View v, ExecutionSpace const& s,
                                          std::string const& matcher) {
  TestViewDimensionAccessViolation<View, ExecutionSpace>(std::move(v), s,
                                                         matcher);
}

template <class View, class LblOrPtr, std::size_t... Is>
auto make_view_impl(LblOrPtr x, std::index_sequence<Is...>) {
  return View(x, (Is + 1)...);
}

template <class View, class LblOrPtr>
auto make_view(LblOrPtr x) {
  return make_view_impl<View>(std::move(x),
                              std::make_index_sequence<View::rank>());
}

template <class ExecutionSpace>
void test_view_dimension_access_violations_from_host() {
  Kokkos::DefaultHostExecutionSpace const host_exec_space{};
  // clang-format off
  using V0 = Kokkos::View<int,         ExecutionSpace>;
  using V1 = Kokkos::View<int*,        ExecutionSpace>;
  using V2 = Kokkos::View<int**,       ExecutionSpace>;
  using V3 = Kokkos::View<int***,      ExecutionSpace>;
  using V4 = Kokkos::View<int****,     ExecutionSpace>;
  using V5 = Kokkos::View<int*****,    ExecutionSpace>;
  using V6 = Kokkos::View<int******,   ExecutionSpace>;
  using V7 = Kokkos::View<int*******,  ExecutionSpace>;
  using V8 = Kokkos::View<int********, ExecutionSpace>;
  using UV0 = Kokkos::View<int,         ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV1 = Kokkos::View<int*,        ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV2 = Kokkos::View<int**,       ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV3 = Kokkos::View<int***,      ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV4 = Kokkos::View<int****,     ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV5 = Kokkos::View<int*****,    ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV6 = Kokkos::View<int******,   ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV7 = Kokkos::View<int*******,  ExecutionSpace, Kokkos::MemoryUnmanaged>;
  using UV8 = Kokkos::View<int********, ExecutionSpace, Kokkos::MemoryUnmanaged>;
  std::string const lbl = "my_label";
  std::string const matcher = ".*my_label|UNAVAILABLE.*";
  std::string const unmanag = ".*UNMANAGED.*";
  test_view_dimension_access_violation(make_view<V0>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V1>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V2>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V3>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V4>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V5>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V6>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V7>(lbl), host_exec_space, matcher);
  test_view_dimension_access_violation(make_view<V8>(lbl), host_exec_space, matcher);
  V0 v0("v0");  // obtain a valid pointer for an allocation in the right space
  int* const ptr = v0.data();
  test_view_dimension_access_violation(make_view<UV0>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV1>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV2>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV3>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV4>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV5>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV6>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV7>(ptr), host_exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV8>(ptr), host_exec_space, unmanag);
  // clang-format on
}

template <class ExecutionSpace>
void test_view_dimension_access_violations_from_device() {
  ExecutionSpace const exec_space{};
  // clang-format off
  using V0 = Kokkos::View<int,         Kokkos::HostSpace>;
  using V1 = Kokkos::View<int*,        Kokkos::HostSpace>;
  using V2 = Kokkos::View<int**,       Kokkos::HostSpace>;
  using V3 = Kokkos::View<int***,      Kokkos::HostSpace>;
  using V4 = Kokkos::View<int****,     Kokkos::HostSpace>;
  using V5 = Kokkos::View<int*****,    Kokkos::HostSpace>;
  using V6 = Kokkos::View<int******,   Kokkos::HostSpace>;
  using V7 = Kokkos::View<int*******,  Kokkos::HostSpace>;
  using V8 = Kokkos::View<int********, Kokkos::HostSpace>;
  using UV0 = Kokkos::View<int,         Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV1 = Kokkos::View<int*,        Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV2 = Kokkos::View<int**,       Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV3 = Kokkos::View<int***,      Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV4 = Kokkos::View<int****,     Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV5 = Kokkos::View<int*****,    Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV6 = Kokkos::View<int******,   Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV7 = Kokkos::View<int*******,  Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  using UV8 = Kokkos::View<int********, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
  std::string const lbl = "my_label";
  std::string const matcher = ".*my_label|UNAVAILABLE.*";
  std::string const unmanag = ".*UNMANAGED.*";
  test_view_dimension_access_violation(make_view<V0>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V1>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V2>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V3>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V4>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V5>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V6>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V7>(lbl), exec_space, matcher);
  test_view_dimension_access_violation(make_view<V8>(lbl), exec_space, matcher);
  V0 v0("v0");  // obtain a valid pointer for an allocation in the right space
  int* const ptr = v0.data();
  test_view_dimension_access_violation(make_view<UV0>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV1>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV2>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV3>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV4>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV5>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV6>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV7>(ptr), exec_space, unmanag);
  test_view_dimension_access_violation(make_view<UV8>(ptr), exec_space, unmanag);
  // clang-format on
}

TEST(TEST_CATEGORY_DEATH, view_dimension_access_violations_from_host) {
  using ExecutionSpace = TEST_EXECSPACE;

  test_view_dimension_access_violations_from_host<ExecutionSpace>();
}

TEST(TEST_CATEGORY_DEATH, view_dimension_access_violations_from_device) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");

  using ExecutionSpace = TEST_EXECSPACE;

  test_view_dimension_access_violations_from_device<ExecutionSpace>();
}
