// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_NUMBER
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#undef TEST_CATEGORY_FIXTURE
#define TEST_CATEGORY threads
#define TEST_CATEGORY_NUMBER 1
#define TEST_CATEGORY_DEATH threads_DeathTest
#define TEST_EXECSPACE Kokkos::Threads
#define TEST_CATEGORY_FIXTURE(name) threads_##name
