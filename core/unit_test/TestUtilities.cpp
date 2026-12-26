// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <TestUtilities.hpp>

void test_utilities() {
  Test::test_is_specialization_of();
  Test::test_to_underlying();
  Test::test_is_scoped_enum();
  Test::test_is_non_cv_floating_point();
}
