// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <desul/atomics/Lock_Array.hpp>

namespace {

struct Triple {
  int a, b, c;
};

using desul::Impl::lock_address_openacc;
using desul::Impl::openacc_locked_load;
using desul::Impl::openacc_locked_store;
using desul::Impl::unlock_address_openacc;
using Scope = desul::MemoryScopeDevice;

// Threads update plain data under the lock.  int16_t elements 0 and 1
// share a word, hence a lock; element 0 stays untouched as a canary.
TEST(openacc_lock_array, mutual_exclusion_on_device) {
  constexpr int n = 4096;
  auto* const s   = new int16_t[4]();
  auto* const t   = new Triple();
  s[0]            = 7;
#pragma acc data copy(s[0 : 4], t[0 : 1])
  {
#pragma acc parallel loop gang vector
    for (int i = 0; i < n; ++i) {
      bool done = false;
      for (long k = 0; k < 100000000L && !done; ++k) {
        if (lock_address_openacc(&s[1], Scope())) {
          int16_t v = openacc_locked_load(&s[1]);
          openacc_locked_store(&s[1], static_cast<int16_t>(v + 1));
          Triple x = openacc_locked_load(t);
          x.a += 1;
          x.b += 2;
          x.c += 3;
          openacc_locked_store(t, x);
          unlock_address_openacc(&s[1], Scope());
          done = true;
        }
      }
    }
  }
  EXPECT_EQ(s[0], 7);
  EXPECT_EQ(s[1], n);
  EXPECT_EQ(s[2], 0);
  EXPECT_EQ(s[3], 0);
  EXPECT_EQ(t->a, n);
  EXPECT_EQ(t->b, 2 * n);
  EXPECT_EQ(t->c, 3 * n);
  delete[] s;
  delete t;
}

TEST(openacc_lock_array, lock_is_exclusive_on_host) {
  int x = 0;
  EXPECT_TRUE(lock_address_openacc(&x, Scope()));
  EXPECT_FALSE(lock_address_openacc(&x, Scope()));
  unlock_address_openacc(&x, Scope());
  EXPECT_TRUE(lock_address_openacc(&x, Scope()));
  unlock_address_openacc(&x, Scope());
}

}  // namespace
