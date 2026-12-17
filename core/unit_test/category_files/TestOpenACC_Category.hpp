// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_NUMBER
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#undef TEST_CATEGORY_FIXTURE
#define TEST_CATEGORY openacc
#define TEST_CATEGORY_NUMBER 8
#define TEST_CATEGORY_DEATH openacc_DeathTest
#define TEST_EXECSPACE Kokkos::Experimental::OpenACC
#define TEST_CATEGORY_FIXTURE(name) openacc_##name
