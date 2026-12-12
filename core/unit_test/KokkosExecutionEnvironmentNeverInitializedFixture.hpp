// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TEST_EXECUTION_ENVIRONMENT_NEVER_INITIALIZED_FIXTURE_HPP
#define KOKKOS_TEST_EXECUTION_ENVIRONMENT_NEVER_INITIALIZED_FIXTURE_HPP

#include <gtest/gtest.h>

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_InitializeFinalize.hpp>
#endif

/**
 * Fixture that checks Kokkos is neither initialized nor finalized before and
 * after each test.
 */
class KokkosExecutionEnvironmentNeverInitialized : public ::testing::Test {
  static void checkNeverInitialized() {
    ASSERT_FALSE(Kokkos::is_initialized());
    ASSERT_FALSE(Kokkos::is_finalized());
  }

 protected:
  void SetUp() override { checkNeverInitialized(); }

  void TearDown() override { checkNeverInitialized(); }
};

#endif
