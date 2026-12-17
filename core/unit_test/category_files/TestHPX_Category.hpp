// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_NUMBER
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#undef TEST_CATEGORY_FIXTURE
#define TEST_CATEGORY hpx
#define TEST_CATEGORY_NUMBER 3
#define TEST_CATEGORY_DEATH hpx_DeathTest
#define TEST_EXECSPACE Kokkos::Experimental::HPX
#define TEST_CATEGORY_FIXTURE(name) hpx_##name
