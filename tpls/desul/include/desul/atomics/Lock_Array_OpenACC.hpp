/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_LOCK_ARRAY_OPENACC_HPP_
#define DESUL_ATOMICS_LOCK_ARRAY_OPENACC_HPP_

#include <cstdint>

#include <desul/atomics/Macros.hpp>

namespace desul {
namespace Impl {

#define OPENACC_SPACE_ATOMIC_MASK 0x1FFFF

/// \brief Lock array.  The definition lives in Lock_Array_OpenACC.cpp.
///
/// This is a global array, mapped to the device with `acc declare create`.
/// The host copy is zero-initialized.  init_lock_arrays_openacc copies it
/// to the device, so the device copy starts out zeroed as well.
DESUL_IMPL_EXPORT extern int32_t OPENACC_SPACE_ATOMIC_LOCKS[OPENACC_SPACE_ATOMIC_MASK + 1];
#pragma acc declare create(OPENACC_SPACE_ATOMIC_LOCKS)

/// \brief After this call, the device lock array is zeroed.
///
/// This call is idempotent.  It must be called after the OpenACC
/// device has been selected.
template <typename /*AlwaysInt*/ = int>
void init_lock_arrays_openacc();

/// \brief Counterpart of init_lock_arrays_openacc.  Idempotent.
template <typename /*AlwaysInt*/ = int>
void finalize_lock_arrays_openacc();

}  // namespace Impl
}  // namespace desul

#endif  // DESUL_ATOMICS_LOCK_ARRAY_OPENACC_HPP_
