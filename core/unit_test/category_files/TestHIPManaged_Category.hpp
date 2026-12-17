// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#undef TEST_CATEGORY
#undef TEST_CATEGORY_DEATH
#undef TEST_EXECSPACE
#define TEST_CATEGORY hip_managed
#define TEST_CATEGORY_DEATH hip_managed_DeathTest
#define TEST_EXECSPACE Kokkos::HIPManagedSpace
