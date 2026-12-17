// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#define TEST_CATEGORY sycl_shared_usm
#define TEST_CATEGORY_DEATH sycl_shared_usm_DeathTest
#define TEST_EXECSPACE Kokkos::SYCLSharedUSMSpace
