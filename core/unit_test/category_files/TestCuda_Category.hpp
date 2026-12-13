// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_NUMBER
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#undef TEST_CATEGORY_FIXTURE
#define TEST_CATEGORY cuda
#define TEST_CATEGORY_NUMBER 5
#define TEST_CATEGORY_DEATH cuda_DeathTest
#define TEST_EXECSPACE Kokkos::Cuda
#define TEST_CATEGORY_FIXTURE(name) cuda_##name
