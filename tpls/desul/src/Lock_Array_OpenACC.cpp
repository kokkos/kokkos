/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#include <desul/atomics/Lock_Array.hpp>

namespace desul {
namespace Impl {

int32_t OPENACC_SPACE_ATOMIC_LOCKS[OPENACC_SPACE_ATOMIC_MASK + 1] = {};

namespace {
bool openacc_locks_initialized = false;
}

template <typename T>
void init_lock_arrays_openacc() {
  if (openacc_locks_initialized) return;
  // The host copy is all zeros, so this zeroes the device copy.
#pragma acc update device(OPENACC_SPACE_ATOMIC_LOCKS)
  openacc_locks_initialized = true;
}

template <typename T>
void finalize_lock_arrays_openacc() {
  openacc_locks_initialized = false;
}

template void init_lock_arrays_openacc<int>();
template void finalize_lock_arrays_openacc<int>();

}  // namespace Impl
}  // namespace desul
