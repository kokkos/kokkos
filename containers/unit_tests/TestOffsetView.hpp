// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

/*
 * FIXME the OffsetView class is really not very well tested.
 */
#ifndef CONTAINERS_UNIT_TESTS_TESTOFFSETVIEW_HPP_
#define CONTAINERS_UNIT_TESTS_TESTOFFSETVIEW_HPP_

#include <gtest/gtest.h>
#include <array>
#include <span>
#include <type_traits>
#include <utility>
#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
import kokkos.offset_view;
#else
#include <Kokkos_Core.hpp>
#include <Kokkos_OffsetView.hpp>
#endif
#include <Kokkos_Timer.hpp>

namespace Test {

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_IMPL_DISABLE_DEPRECATED_WARNINGS_PUSH()
template <typename Scalar, typename Device>
void test_offsetview_construction_deprecated() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar***, Device>;

  // begins and ends (exclusive) for the 2D test view
  std::array<int64_t, 3> begins3D = {{-1, -2, -4}};
  std::array<int64_t, 3> ends3D   = {{4, 3, 5}};
  {
    offset_view_type o1;
    ASSERT_FALSE(o1.is_allocated());

    o1 = offset_view_type("o1", {-1, 4}, {-2, 3}, {-4, 5});
    offset_view_type o2(o1);
    offset_view_type o3("o3", {-1, 4}, {-2, 3}, {-4, 5});

    ASSERT_TRUE(o1.is_allocated());
    ASSERT_TRUE(o2.is_allocated());
    ASSERT_TRUE(o3.is_allocated());
  }

  offset_view_type ov("firstOV", begins3D, ends3D);
  offset_view_type deprecated("deprecated", {begins3D[0], ends3D[0] - 1},
                              {begins3D[1], ends3D[1] - 1},
                              {begins3D[2], ends3D[2] - 1});

  ASSERT_EQ("deprecated", deprecated.label());

  for (unsigned int i = 0; i < ov.rank(); i++) {
    ASSERT_EQ(ov.begin(i), deprecated.begin(i));
    ASSERT_EQ(ov.end(i), deprecated.end(i));
    ASSERT_EQ(ov.extent(i), deprecated.extent(i));
  }

  {
    using offset_view_2d_type =
        Kokkos::Experimental::OffsetView<Scalar**, Device>;
    using range_type = std::pair<int64_t, int64_t>;

    const Kokkos::Array<int64_t, 2> begins2D = {-1, 2};
    const Kokkos::Array<int64_t, 2> ends2D   = {4, 7};
    offset_view_2d_type expected("expected", begins2D, ends2D);

    offset_view_2d_type from_label("from_label", range_type{-1, 3},
                                   range_type{2, 6});
    offset_view_2d_type from_prop(Kokkos::view_alloc("from_prop"),
                                  range_type{-1, 3}, range_type{2, 6});

    ASSERT_EQ("from_label", from_label.label());
    ASSERT_EQ("from_prop", from_prop.label());
    for (unsigned int i = 0; i < expected.rank(); ++i) {
      ASSERT_EQ(expected.begin(i), from_label.begin(i));
      ASSERT_EQ(expected.end(i), from_label.end(i));
      ASSERT_EQ(expected.extent(i), from_label.extent(i));
      ASSERT_EQ(expected.begin(i), from_prop.begin(i));
      ASSERT_EQ(expected.end(i), from_prop.end(i));
      ASSERT_EQ(expected.extent(i), from_prop.extent(i));
    }
  }
}

template <typename Scalar, typename Device>
void test_offsetview_construction_deprecated_death() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar***, Device>;

  // Regular expression syntax on Windows is a pain. `.` does not match `\n`.
  // Feel free to make it work if you have time to spare.
#ifdef _WIN32
#define SKIP_REGEX_ON_WINDOWS(REGEX) ""
#else
#define SKIP_REGEX_ON_WINDOWS(REGEX) REGEX
#endif

  // Ranges given for dimensions >= rank must be invalid_range()
  ASSERT_DEATH(
      (offset_view_type("deprecated", {-1, 3}, {-2, 2}, {-4, 4}, {10, 12})),
      SKIP_REGEX_ON_WINDOWS(
          "Kokkos::Experimental::OffsetView ERROR: OffsetView with "
          "label=\\(\"deprecated\"\\) and rank=\\(3\\)"
          ".*"
          "Dimension 3 was initialized with index begin=\\(10\\) but has to "
          "be set to 'OffsetView::invalid_index\\(\\)' in all dimensions "
          "larger than or equal to rank \\(3\\)!"));

#undef SKIP_REGEX_ON_WINDOWS
}

template <typename Scalar, typename Device>
void test_offsetview_unmanaged_construction_deprecated() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar**, Device>;

  // Preallocated memory
  Kokkos::View<Scalar, Device> s("s");
  Scalar* ptr = s.data();  // obtain a pointer into the right address space

  // Constructors mixing Kokkos::Array and brace-init lists
  const Kokkos::Array<int64_t, 2> begins{{-3, 5}};
  const Kokkos::Array<int64_t, 2> ends{{2, 10}};
  offset_view_type expected(ptr, begins, ends);
  offset_view_type array_list(ptr, begins, {2, 10});
  offset_view_type list_array(ptr, {-3, 5}, ends);

  ASSERT_EQ(expected, array_list);
  ASSERT_EQ(expected, list_array);
}

template <typename Scalar, typename Device>
void test_offsetview_unmanaged_construction_deprecated_death() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar***, Device>;
  using index_array_type = Kokkos::Array<int64_t, 3>;

  // Preallocated memory
  Kokkos::View<Scalar***, Device> v("v", 2, 3, 4);
  Scalar* ptr = v.data();  // obtain a pointer into the right address space

  // Regular expression syntax on Windows is a pain. `.` does not match `\n`.
  // Feel free to make it work if you have time to spare.
#ifdef _WIN32
#define SKIP_REGEX_ON_WINDOWS(REGEX) ""
#else
#define SKIP_REGEX_ON_WINDOWS(REGEX) REGEX
#endif

  const index_array_type begins = {{0, 0, 0}};
  const index_array_type ends   = {{1, 1, 1}};

  // Constructors mixing Kokkos::Array and brace-init lists check the size of
  // the list
  ASSERT_DEATH(
      offset_view_type(ptr, begins, {1}),
      SKIP_REGEX_ON_WINDOWS(
          "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
          ".*"
          "ends\\.size\\(\\) \\(1\\) != Rank \\(3\\)"));
  ASSERT_DEATH(
      offset_view_type(ptr, {0, 0, 0, 0}, ends),
      SKIP_REGEX_ON_WINDOWS(
          "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
          ".*"
          "begins\\.size\\(\\) \\(4\\) != Rank \\(3\\)"));

#undef SKIP_REGEX_ON_WINDOWS
}
KOKKOS_IMPL_DISABLE_DEPRECATED_WARNINGS_POP()
#endif

template <typename Scalar, typename Device>
void test_offsetview_construction() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar**, Device>;
  using view_type        = Kokkos::View<Scalar**, Device>;

  // begins and ends (exclusive) for the 2D test view
  Kokkos::Array<int64_t, 2> begins2D = {{-1, -2}};
  Kokkos::Array<int64_t, 2> ends2D   = {{4, 3}};

  {
    offset_view_type o1;
    ASSERT_FALSE(o1.is_allocated());

    o1 = offset_view_type("o1", begins2D, ends2D);
    offset_view_type o2(o1);
    offset_view_type o3("o3", begins2D, ends2D);

    ASSERT_TRUE(o1.is_allocated());
    ASSERT_TRUE(o2.is_allocated());
    ASSERT_TRUE(o3.is_allocated());
  }

  offset_view_type ov("firstOV", begins2D, ends2D);

  ASSERT_EQ("firstOV", ov.label());

  ASSERT_EQ(2u, ov.rank());

  ASSERT_EQ(ov.begin(0), -1);
  ASSERT_EQ(ov.end(0), 4);

  ASSERT_EQ(ov.begin(1), -2);
  ASSERT_EQ(ov.end(1), 3);

  ASSERT_EQ(ov.extent(0), 5u);
  ASSERT_EQ(ov.extent(1), 5u);

  {
    Kokkos::Experimental::OffsetView<Scalar*, Device> offsetV1("OneDOffsetView",
                                                               {-1}, {4});

    Kokkos::RangePolicy<Device, int> rangePolicy1(offsetV1.begin(0),
                                                  offsetV1.end(0));
    Kokkos::parallel_for(
        rangePolicy1, KOKKOS_LAMBDA(const int i) { offsetV1(i) = 1; });
    Kokkos::fence();

    int OVResult = 0;
    Kokkos::parallel_reduce(
        rangePolicy1,
        KOKKOS_LAMBDA(const int i, int& updateMe) { updateMe += offsetV1(i); },
        OVResult);

    Kokkos::fence();
    ASSERT_EQ(OVResult, offsetV1.end(0) - offsetV1.begin(0))
        << "found wrong number of elements in OffsetView that was summed.";
  }
  {  // test deep copy of scalar const value into mirro
    const int constVal = 6;
    typename offset_view_type::host_mirror_type hostOffsetView =
        Kokkos::create_mirror_view(ov);

    Kokkos::deep_copy(hostOffsetView, constVal);

    for (int i = hostOffsetView.begin(0); i < hostOffsetView.end(0); ++i) {
      for (int j = hostOffsetView.begin(1); j < hostOffsetView.end(1); ++j) {
        ASSERT_EQ(hostOffsetView(i, j), constVal)
            << "Bad data found in OffsetView";
      }
    }
  }

  const int ovmin0 = ov.begin(0);
  const int ovend0 = ov.end(0);
  const int ovmin1 = ov.begin(1);
  const int ovend1 = ov.end(1);

  using range_type =
      Kokkos::MDRangePolicy<Device, Kokkos::Rank<2>, Kokkos::IndexType<int> >;
  using point_type = typename range_type::point_type;

  range_type rangePolicy2D(point_type{{ovmin0, ovmin1}},
                           point_type{{ovend0, ovend1}});

  const int constValue = 9;
  Kokkos::parallel_for(
      rangePolicy2D,
      KOKKOS_LAMBDA(const int i, const int j) { ov(i, j) = constValue; });

  // test offsetview to offsetviewmirror deep copy
  typename offset_view_type::host_mirror_type hostOffsetView =
      Kokkos::create_mirror_view(ov);

  Kokkos::deep_copy(hostOffsetView, ov);

  for (int i = hostOffsetView.begin(0); i < hostOffsetView.end(0); ++i) {
    for (int j = hostOffsetView.begin(1); j < hostOffsetView.end(1); ++j) {
      ASSERT_EQ(hostOffsetView(i, j), constValue)
          << "Bad data found in OffsetView";
    }
  }

  int OVResult = 0;
  Kokkos::parallel_reduce(
      rangePolicy2D,
      KOKKOS_LAMBDA(const int i, const int j, int& updateMe) {
        updateMe += ov(i, j);
      },
      OVResult);

  int answer = 0;
  for (int i = ov.begin(0); i < ov.end(0); ++i) {
    for (int j = ov.begin(1); j < ov.end(1); ++j) {
      answer += constValue;
    }
  }

  ASSERT_EQ(OVResult, answer) << "Bad data found in OffsetView";

  {
    offset_view_type ovCopy(ov);
    ASSERT_EQ(ovCopy == ov, true)
        << "Copy constructor or equivalence operator broken";
  }

  {
    offset_view_type ovAssigned = ov;
    ASSERT_EQ(ovAssigned == ov, true)
        << "Assignment operator or equivalence operator broken";
  }

  {  // construct OffsetView from a View plus begins array
    const int extent0 = 100;
    const int extent1 = 200;
    const int extent2 = 300;
    Kokkos::View<Scalar***, Device> view3D("view3D", extent0, extent1, extent2);

    Kokkos::deep_copy(view3D, 1);

    using range3_type = Kokkos::MDRangePolicy<Device, Kokkos::Rank<3>,
                                              Kokkos::IndexType<int64_t> >;
    using point3_type = typename range3_type::point_type;

    typename point3_type::value_type begins0 = -10, begins1 = -20,
                                     begins2 = -30;
    Kokkos::Array<int64_t, 3> begins         = {{begins0, begins1, begins2}};
    Kokkos::Experimental::OffsetView<Scalar***, Device> offsetView3D(view3D,
                                                                     begins);

    range3_type rangePolicy3DZero(point3_type{{0, 0, 0}},
                                  point3_type{{extent0, extent1, extent2}});

    int view3DSum = 0;
    Kokkos::parallel_reduce(
        rangePolicy3DZero,
        KOKKOS_LAMBDA(const int i, const int j, int k, int& updateMe) {
          updateMe += view3D(i, j, k);
        },
        view3DSum);

    range3_type rangePolicy3D(
        point3_type{{begins0, begins1, begins2}},
        point3_type{{begins0 + extent0, begins1 + extent1, begins2 + extent2}});
    int offsetView3DSum = 0;

    Kokkos::parallel_reduce(
        rangePolicy3D,
        KOKKOS_LAMBDA(const int i, const int j, int k, int& updateMe) {
          updateMe += offsetView3D(i, j, k);
        },
        offsetView3DSum);

    ASSERT_EQ(view3DSum, offsetView3DSum)
        << "construction of OffsetView from View and begins array broken.";
  }
  view_type viewFromOV = ov.view();

  {
    offset_view_type ovFromV = viewFromOV;
    ASSERT_EQ(ovFromV == viewFromOV, true)
        << "Construction of OffsetView from View by assignment (implicit "
           "conversion) or equivalence operator OffsetView == View broken";
  }

  {  // test offsetview to view deep copy
    view_type aView("aView", ov.extent(0), ov.extent(1));
    Kokkos::deep_copy(aView, ov);

    int sum = 0;
    Kokkos::parallel_reduce(
        rangePolicy2D,
        KOKKOS_LAMBDA(const int i, const int j, int& updateMe) {
          updateMe += ov(i, j) - aView(i - ov.begin(0), j - ov.begin(1));
        },
        sum);

    ASSERT_EQ(sum, 0) << "deep_copy(view, offsetView) broken.";
  }

  {  // test view to  offsetview deep copy
    view_type aView("aView", ov.extent(0), ov.extent(1));

    Kokkos::deep_copy(aView, 99);
    Kokkos::deep_copy(ov, aView);

    int sum = 0;
    Kokkos::parallel_reduce(
        rangePolicy2D,
        KOKKOS_LAMBDA(const int i, const int j, int& updateMe) {
          updateMe += ov(i, j) - aView(i - ov.begin(0), j - ov.begin(1));
        },
        sum);

    ASSERT_EQ(sum, 0) << "deep_copy(offsetView, view) broken.";
  }
}

template <typename Scalar, typename Device>
void test_offsetview_unmanaged_construction() {
  // Preallocated memory
  Kokkos::View<Scalar, Device> s("s");
  Scalar* ptr = s.data();  // obtain a pointer into the right address space

  {
    // Constructing an OffsetView directly around our preallocated memory
    Kokkos::Array<int64_t, 1> begins1{{2}};
    Kokkos::Array<int64_t, 1> ends1{{3}};
    Kokkos::Experimental::OffsetView<Scalar*, Device> ov1(ptr, begins1, ends1);

    // Constructing an OffsetView around an unmanaged View of our preallocated
    // memory
    Kokkos::View<Scalar*, Device> v1(ptr, ends1[0] - begins1[0]);
    Kokkos::Experimental::OffsetView<Scalar*, Device> ovv1(v1, begins1);

    // They should match
    ASSERT_EQ(ovv1, ov1)
        << "OffsetView unmanaged construction fails for rank 1";
  }

  {
    Kokkos::Array<int64_t, 2> begins2{{-2, -7}};
    Kokkos::Array<int64_t, 2> ends2{{5, -3}};
    Kokkos::Experimental::OffsetView<Scalar**, Device> ov2(ptr, begins2, ends2);

    Kokkos::View<Scalar**, Device> v2(ptr, ends2[0] - begins2[0],
                                      ends2[1] - begins2[1]);
    Kokkos::Experimental::OffsetView<Scalar**, Device> ovv2(v2, begins2);

    ASSERT_EQ(ovv2, ov2)
        << "OffsetView unmanaged construction fails for rank 2";
  }

  {
    Kokkos::Array<int64_t, 3> begins3{{2, 3, 5}};
    Kokkos::Array<int64_t, 3> ends3{{7, 11, 13}};
    Kokkos::Experimental::OffsetView<Scalar***, Device> ovv3(ptr, begins3,
                                                             ends3);

    Kokkos::View<Scalar***, Device> v3(ptr, ends3[0] - begins3[0],
                                       ends3[1] - begins3[1],
                                       ends3[2] - begins3[2]);
    Kokkos::Experimental::OffsetView<Scalar***, Device> ov3(v3, begins3);

    ASSERT_EQ(ovv3, ov3)
        << "OffsetView unmanaged construction fails for rank 3";
  }

  {
    // Fixed-size ranges (std::array and std::span) and brace-init lists
    // construct the same OffsetView.
    std::array<int64_t, 2> arr_begins{{-3, 5}};
    std::array<int, 2> arr_ends{{2, 10}};
    std::span<int, 2> span_ends{arr_ends};
    Kokkos::Experimental::OffsetView<Scalar**, Device> bb(ptr, arr_begins,
                                                          span_ends);
    Kokkos::Experimental::OffsetView<Scalar**, Device> ii(ptr, {-3, 5},
                                                          {2, 10});

    ASSERT_EQ(bb, ii);
  }
}

template <typename Scalar, typename Device>
void test_offsetview_unmanaged_construction_death() {
  // Preallocated memory
  Kokkos::View<Scalar, Device> s("s");
  Scalar* ptr = s.data();  // obtain a pointer into the right address space

  // Regular expression syntax on Windows is a pain. `.` does not match `\n`.
  // Feel free to make it work if you have time to spare.
#ifdef _WIN32
#define SKIP_REGEX_ON_WINDOWS(REGEX) ""
#else
#define SKIP_REGEX_ON_WINDOWS(REGEX) REGEX
#endif

  {
    using offset_view_type = Kokkos::Experimental::OffsetView<Scalar*, Device>;

    // Range calculations must be positive
    (void)offset_view_type(ptr, {0}, {1});
    (void)offset_view_type(ptr, {0}, {0});
    ASSERT_DEATH(
        offset_view_type(ptr, {0}, {-1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "\\(ends\\[0\\] \\(-1\\) - begins\\[0\\] \\(0\\)\\) must be "
            "non-negative"));
  }

  {
    using offset_view_type = Kokkos::Experimental::OffsetView<Scalar*, Device>;

    // Range calculations must not overflow
    (void)offset_view_type(ptr, {0}, {0x7fffffffffffffffl});
    ASSERT_DEATH(
        offset_view_type(ptr, {-1}, {0x7fffffffffffffffl}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "\\(ends\\[0\\] \\(9223372036854775807\\) - begins\\[0\\] "
            "\\(-1\\)\\) "
            "overflows"));
    ASSERT_DEATH(
        offset_view_type(ptr, {-0x7fffffffffffffffl - 1},
                         {0x7fffffffffffffffl}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "\\(ends\\[0\\] \\(9223372036854775807\\) - begins\\[0\\] "
            "\\(-9223372036854775808\\)\\) "
            "overflows"));
    ASSERT_DEATH(
        offset_view_type(ptr, {-0x7fffffffffffffffl - 1}, {0}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "\\(ends\\[0\\] \\(0\\) - begins\\[0\\] "
            "\\(-9223372036854775808\\)\\) "
            "overflows"));
  }

  {
    using offset_view_type = Kokkos::Experimental::OffsetView<Scalar**, Device>;

    // Should throw when the rank of begins and/or ends doesn't match that
    // of OffsetView
    ASSERT_DEATH(
        offset_view_type(ptr, {0}, {1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(1\\) != Rank \\(2\\)"
            ".*"
            "ends\\.size\\(\\) \\(1\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0}, {1, 1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(1\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0}, {1, 1, 1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(1\\) != Rank \\(2\\)"
            ".*"
            "ends\\.size\\(\\) \\(3\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0, 0}, {1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "ends\\.size\\(\\) \\(1\\) != Rank \\(2\\)"));
    (void)offset_view_type(ptr, {0, 0}, {1, 1});
    ASSERT_DEATH(
        offset_view_type(ptr, {0, 0}, {1, 1, 1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "ends\\.size\\(\\) \\(3\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0, 0, 0}, {1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(3\\) != Rank \\(2\\)"
            ".*"
            "ends\\.size\\(\\) \\(1\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0, 0, 0}, {1, 1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(3\\) != Rank \\(2\\)"));
    ASSERT_DEATH(
        offset_view_type(ptr, {0, 0, 0}, {1, 1, 1}),
        SKIP_REGEX_ON_WINDOWS(
            "Kokkos::Experimental::OffsetView ERROR: label=\\(\"UNMANAGED\"\\)"
            ".*"
            "begins\\.size\\(\\) \\(3\\) != Rank \\(2\\)"
            ".*"
            "ends\\.size\\(\\) \\(3\\) != Rank \\(2\\)"));
  }
#undef SKIP_REGEX_ON_WINDOWS
}

// Checks of the begins/ends given to the OffsetView constructors: lists that
// are too small or too large for the rank and begins holding
// OffsetView::invalid_index().
template <typename Scalar, typename Device>
void test_offsetview_range_checks_death() {
  using offset_view_type = Kokkos::Experimental::OffsetView<Scalar***, Device>;
  using index_array_type = Kokkos::Array<int64_t, 3>;

  // Preallocated memory
  Kokkos::View<Scalar***, Device> v("v", 2, 3, 4);
  Scalar* ptr = v.data();  // obtain a pointer into the right address space

  // Regular expression syntax on Windows is a pain. `.` does not match `\n`.
  // Feel free to make it work if you have time to spare.
#ifdef _WIN32
#define SKIP_REGEX_ON_WINDOWS(REGEX) ""
#else
#define SKIP_REGEX_ON_WINDOWS(REGEX) REGEX
#endif

#define OFFSETVIEW_ERROR(LABEL) \
  "Kokkos::Experimental::OffsetView ERROR: label=\\(\"" LABEL "\"\\)"

  const index_array_type ends           = {{1, 1, 1}};
  const index_array_type invalid_begins = {
      {0, 0, offset_view_type::invalid_index()}};

  {
    // Managed OffsetView: the label is taken from the constructor properties
    (void)offset_view_type("o", {0, 0, 0}, {1, 1, 1});
    ASSERT_DEATH(offset_view_type("o", {0}, {1, 1, 1}),
                 SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
                     "o") ".*"
                          "begins\\.size\\(\\) \\(1\\) != Rank "
                          "\\(3\\)"));
    ASSERT_DEATH(offset_view_type("o", {0, 0, 0}, {1, 1, 1, 1}),
                 SKIP_REGEX_ON_WINDOWS(
                     OFFSETVIEW_ERROR("o") ".*"
                                           "ends\\.size\\(\\) \\(4\\) != Rank "
                                           "\\(3\\)"));
    ASSERT_DEATH(offset_view_type(
                     "o", {0, 0, offset_view_type::invalid_index()}, {1, 1, 1}),
                 SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
                     "o") ".*"
                          "The number of offsets provided in begins "
                          "\\( 2 \\) must equal the dynamic rank \\( 3 "
                          "\\)"));
    ASSERT_DEATH(offset_view_type("o", invalid_begins, ends),
                 SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
                     "o") ".*"
                          "The number of offsets provided in begins "
                          "\\( 2 \\) must equal the dynamic rank \\( 3 "
                          "\\)"));
    // Constructor properties without a label
    ASSERT_DEATH(
        offset_view_type(Kokkos::view_alloc(Kokkos::WithoutInitializing), {0},
                         {1, 1, 1}),
        SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
            "") ".*"
                "begins\\.size\\(\\) \\(1\\) != Rank \\(3\\)"));
  }

  {
    // Unmanaged OffsetView: begins holding invalid_index()
    ASSERT_DEATH(offset_view_type(
                     ptr, {offset_view_type::invalid_index(), 0, 0}, {1, 1, 1}),
                 SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
                     "UNMANAGED") ".*"
                                  "The number of offsets provided in begins "
                                  "\\( 2 \\) must equal the dynamic rank \\( 3 "
                                  "\\)"));
    ASSERT_DEATH(offset_view_type(ptr, invalid_begins, ends),
                 SKIP_REGEX_ON_WINDOWS(OFFSETVIEW_ERROR(
                     "UNMANAGED") ".*"
                                  "The number of offsets provided in begins "
                                  "\\( 2 \\) must equal the dynamic rank \\( 3 "
                                  "\\)"));
  }

#undef OFFSETVIEW_ERROR
#undef SKIP_REGEX_ON_WINDOWS
}

template <typename Scalar, typename Device>
void test_offsetview_subview() {
  {  // test subview 1
    Kokkos::Experimental::OffsetView<Scalar*, Device> sliceMe("offsetToSlice",
                                                              {-10}, {21});
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0);
      ASSERT_EQ(offsetSubview.rank(), 0u) << "subview of offset is broken.";
    }
  }
  {  // test subview 2
    Kokkos::Experimental::OffsetView<Scalar***, Device> sliceMe(
        "offsetToSlice", {-10, -20, -30}, {21, 31, 41});
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(), -2, 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }

    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
  }

  {  // test subview rank 3

    Kokkos::Experimental::OffsetView<Scalar***, Device> sliceMe(
        "offsetToSlice", {-10, -20, -30}, {21, 31, 41});

    // slice 1
    {
      auto offsetSubview =
          Kokkos::subview(sliceMe, Kokkos::ALL(), Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview.rank(), 2u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview =
          Kokkos::subview(sliceMe, Kokkos::ALL(), 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 2u) << "subview of offset is broken.";
    }

    {
      auto offsetSubview =
          Kokkos::subview(sliceMe, 0, Kokkos::ALL(), Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 2u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, Kokkos::ALL(),
                                           Kokkos::make_pair(-30, -21));
      ASSERT_EQ(offsetSubview.rank(), 2u) << "subview of offset is broken.";

      ASSERT_EQ(offsetSubview.begin(0), -20);
      ASSERT_EQ(offsetSubview.end(0), 31);
      ASSERT_EQ(offsetSubview.begin(1), 0);
      ASSERT_EQ(offsetSubview.end(1), 9);

      using range_type = Kokkos::MDRangePolicy<Device, Kokkos::Rank<2>,
                                               Kokkos::IndexType<int> >;
      using point_type = typename range_type::point_type;

      const int b0 = offsetSubview.begin(0);
      const int b1 = offsetSubview.begin(1);

      const int e0 = offsetSubview.end(0);
      const int e1 = offsetSubview.end(1);

      range_type rangeP2D(point_type{{b0, b1}}, point_type{{e0, e1}});

      Kokkos::parallel_for(
          rangeP2D,
          KOKKOS_LAMBDA(const int i, const int j) { offsetSubview(i, j) = 6; });

      int sum = 0;
      Kokkos::parallel_reduce(
          rangeP2D,
          KOKKOS_LAMBDA(const int i, const int j, int& updateMe) {
            updateMe += offsetSubview(i, j);
          },
          sum);

      ASSERT_EQ(sum, 6 * (e0 - b0) * (e1 - b1));
    }

    // slice 2
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(), 0, 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }

    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
  }

  {  // test subview rank 4

    Kokkos::Experimental::OffsetView<Scalar****, Device> sliceMe(
        "offsetToSlice", {-10, -20, -30, -40}, {21, 31, 41, 51});

    // slice 1
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview.rank(), 3u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(),
                                           Kokkos::ALL(), 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 3u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(), 0,
                                           Kokkos::ALL(), Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 3u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, Kokkos::ALL(),
                                           Kokkos::ALL(), Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 3u) << "subview of offset is broken.";
    }

    // slice 2
    auto offsetSubview2a =
        Kokkos::subview(sliceMe, Kokkos::ALL(), Kokkos::ALL(), 0, 0);
    ASSERT_EQ(offsetSubview2a.rank(), 2u) << "subview of offset is broken.";
    {
      auto offsetSubview2b =
          Kokkos::subview(sliceMe, Kokkos::ALL(), 0, Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview2b.rank(), 2u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview2b =
          Kokkos::subview(sliceMe, Kokkos::ALL(), 0, 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview2b.rank(), 2u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview2b =
          Kokkos::subview(sliceMe, 0, Kokkos::ALL(), 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview2b.rank(), 2u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview2b =
          Kokkos::subview(sliceMe, 0, 0, Kokkos::ALL(), Kokkos::ALL());
      ASSERT_EQ(offsetSubview2b.rank(), 2u) << "subview of offset is broken.";
    }
    // slice 3
    {
      auto offsetSubview = Kokkos::subview(sliceMe, Kokkos::ALL(), 0, 0, 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, Kokkos::ALL(), 0, 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, 0, Kokkos::ALL(), 0);
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
    {
      auto offsetSubview = Kokkos::subview(sliceMe, 0, 0, 0, Kokkos::ALL());
      ASSERT_EQ(offsetSubview.rank(), 1u) << "subview of offset is broken.";
    }
  }
}

template <class InputIt, class T, class BinaryOperation>
KOKKOS_INLINE_FUNCTION T std_accumulate(InputIt first, InputIt last, T init,
                                        BinaryOperation op) {
  for (; first != last; ++first) {
    init = op(std::move(init), *first);
  }
  return init;
}

KOKKOS_INLINE_FUNCTION int element(std::initializer_list<int> il) {
  return std_accumulate(il.begin(), il.end(), 0,
                        [](int l, int r) { return l * 10 + r; });
}

template <typename DEVICE>
void test_offsetview_offsets_rank1() {
  using data_type        = int*;
  using view_type        = Kokkos::View<data_type, DEVICE>;
  using index_type       = Kokkos::IndexType<int>;
  using execution_policy = Kokkos::RangePolicy<DEVICE, index_type>;
  using offset_view_type = Kokkos::Experimental::OffsetView<data_type, DEVICE>;

  view_type v("View1", 10);
  Kokkos::parallel_for(
      "For1", execution_policy(0, v.extent_int(0)),
      KOKKOS_LAMBDA(const int i) { v(i) = element({i}); });

  int errors;
  Kokkos::parallel_reduce(
      "Reduce1", execution_policy(-3, 4),
      KOKKOS_LAMBDA(const int ii, int& lerrors) {
        offset_view_type ov(v, {ii});
        lerrors += (ov(3) != element({3 - ii}));
        lerrors += (ov[3] != element({3 - ii}));
      },
      errors);

  ASSERT_EQ(0, errors);
}

template <typename DEVICE>
void test_offsetview_offsets_rank2() {
  using data_type        = int**;
  using view_type        = Kokkos::View<data_type, DEVICE>;
  using index_type       = Kokkos::IndexType<int>;
  using execution_policy = Kokkos::RangePolicy<DEVICE, index_type>;
  using offset_view_type = Kokkos::Experimental::OffsetView<data_type, DEVICE>;

  view_type v("View2", 10, 10);
  Kokkos::parallel_for(
      "For2", execution_policy(0, v.extent_int(0)), KOKKOS_LAMBDA(const int i) {
        for (int j = 0; j != v.extent_int(1); ++j) {
          v(i, j) = element({i, j});
        }
      });

  int errors;
  Kokkos::parallel_reduce(
      "Reduce2", execution_policy(-3, 4),
      KOKKOS_LAMBDA(const int ii, int& lerrors) {
        for (int jj = -3; jj <= 3; ++jj) {
          offset_view_type ov(v, {ii, jj});
          lerrors += (ov(3, 3) != element({3 - ii, 3 - jj}));
        }
      },
      errors);

  ASSERT_EQ(0, errors);
}

template <typename DEVICE>
void test_offsetview_offsets_rank3() {
  using data_type        = int***;
  using view_type        = Kokkos::View<data_type, DEVICE>;
  using index_type       = Kokkos::IndexType<int>;
  using execution_policy = Kokkos::RangePolicy<DEVICE, index_type>;
  using offset_view_type = Kokkos::Experimental::OffsetView<data_type, DEVICE>;

  view_type v("View3", 10, 10, 10);
  Kokkos::parallel_for(
      "For3", execution_policy(0, v.extent_int(0)), KOKKOS_LAMBDA(const int i) {
        for (int j = 0; j != v.extent_int(1); ++j) {
          for (int k = 0; k != v.extent_int(2); ++k) {
            v(i, j, k) = element({i, j, k});
          }
        }
      });

  int errors;
  Kokkos::parallel_reduce(
      "Reduce3", execution_policy(-3, 4),
      KOKKOS_LAMBDA(const int ii, int& lerrors) {
        for (int jj = -3; jj <= 3; ++jj) {
          for (int kk = -3; kk <= 3; ++kk) {
            offset_view_type ov(v, {ii, jj, kk});
            lerrors += (ov(3, 3, 3) != element({3 - ii, 3 - jj, 3 - kk}));
          }
        }
      },
      errors);

  ASSERT_EQ(0, errors);
}

namespace {
template <class Left, class Right>
KOKKOS_INLINE_FUNCTION bool check_equal(const Left& l, const Right& r) {
  return l == r && !(l != r);
}
}  // namespace

// OffsetView equivalence is defined as View equivalence of view() plus
// matching begins. Comparing an OffsetView with a View ignores the begins.
template <typename Device>
void test_offset_view_equality_operator() {
  using SCALAR           = int;
  using offset_view_type = Kokkos::Experimental::OffsetView<SCALAR***, Device>;
  using view_type        = Kokkos::View<SCALAR***, Device>;

  view_type v("v", 3, 4, 5);

  {
    // The underlying views have to match
    offset_view_type ov(v, {-1, 2, 0});
    ASSERT_TRUE(check_equal(ov, offset_view_type(v, {-1, 2, 0})));

    // Check a runtime parameter of the underlying view
    view_type other("otherV", 3, 4, 5);
    ASSERT_FALSE(check_equal(ov, offset_view_type(other, {-1, 2, 0})));

    // Check a compiletime parameter of the underlying view
    using other_offset_view_type =
        Kokkos::Experimental::OffsetView<SCALAR***, Kokkos::LayoutStride>;
    ASSERT_FALSE(check_equal(offset_view_type(), other_offset_view_type()));
    // Ensure that operator== also compiles for different dimensional views
    using other_rank_offset_view_type =
        Kokkos::Experimental::OffsetView<SCALAR**>;
    ASSERT_FALSE(
        check_equal(offset_view_type(), other_rank_offset_view_type()));
  }

  {
    // Same View, the begins have to match
    offset_view_type ov(v, {-1, 2, 0});
    ASSERT_TRUE(check_equal(ov, offset_view_type(v, {-1, 2, 0})));
    ASSERT_FALSE(check_equal(ov, offset_view_type(v, {0, 2, 0})));
    ASSERT_FALSE(check_equal(ov, offset_view_type(v, {-1, 3, 0})));
  }

  {
    offset_view_type ov1(v, {0, 0, 0});
    ASSERT_TRUE(check_equal(ov1, v));
    offset_view_type ov2(v, {1, 2, 0});
    ASSERT_FALSE(check_equal(ov2, v));
  }

  {
    // The comparison operators are usable inside a kernel
    offset_view_type ov(v, {-1, 2, 0});
    int errors = 0;

    Kokkos::parallel_reduce(
        Kokkos::RangePolicy<Device>(0, 1),
        KOKKOS_LAMBDA(const int, int& l_errors) {
          // Unmanaged OffsetView with ends = begins + extents of v
          offset_view_type same(v.data(), {-1, 2, 0}, {2, 6, 5});
          offset_view_type shifted(v.data(), {0, 2, 0}, {3, 6, 5});
          offset_view_type smaller(v.data(), {-1, 2, 1}, {2, 6, 4});
          if (!check_equal(ov, same)) ++l_errors;
          if (check_equal(ov, shifted)) ++l_errors;
          if (check_equal(ov, smaller)) ++l_errors;
          // View and OffsetView are only equal if begins() are zero
          if (check_equal(v, same)) ++l_errors;
        },
        errors);
    ASSERT_EQ(errors, 0);
  }
}

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
TEST(TEST_CATEGORY, offsetview_construction_deprecated) {
  test_offsetview_construction_deprecated<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY_DEATH, offsetview_construction_deprecated) {
  test_offsetview_construction_deprecated_death<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_unmanaged_construction_deprecated) {
  test_offsetview_unmanaged_construction_deprecated<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY_DEATH, offsetview_unmanaged_construction_deprecated) {
  test_offsetview_unmanaged_construction_deprecated_death<int,
                                                          TEST_EXECSPACE>();
}
#endif

TEST(TEST_CATEGORY, offsetview_construction) {
  test_offsetview_construction<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_unmanaged_construction) {
  test_offsetview_unmanaged_construction<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY_DEATH, offsetview_unmanaged_construction) {
  test_offsetview_unmanaged_construction_death<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY_DEATH, offsetview_range_checks) {
  test_offsetview_range_checks_death<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_subview) {
  test_offsetview_subview<int, TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_offsets_rank1) {
  test_offsetview_offsets_rank1<TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_offsets_rank2) {
  test_offsetview_offsets_rank2<TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_offsets_rank3) {
  test_offsetview_offsets_rank3<TEST_EXECSPACE>();
}

TEST(TEST_CATEGORY, offsetview_equality_operator) {
  test_offset_view_equality_operator<TEST_EXECSPACE>();
}

}  // namespace Test

#endif /* CONTAINERS_UNIT_TESTS_TESTOFFSETVIEW_HPP_ */
