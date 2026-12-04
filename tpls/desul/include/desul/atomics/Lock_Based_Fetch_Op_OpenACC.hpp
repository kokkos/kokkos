/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_LOCK_BASED_FETCH_OP_OPENACC_HPP_
#define DESUL_ATOMICS_LOCK_BASED_FETCH_OP_OPENACC_HPP_

#include <desul/atomics/Common.hpp>
#include <desul/atomics/Compare_Exchange_OpenACC.hpp>
#include <desul/atomics/Lock_Array.hpp>
#include <desul/atomics/Operator_Function_Objects.hpp>
#include <desul/atomics/Thread_Fence.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

// `if(acc_on_device(...))` doesn't work like `if constexpr`; you
// can't put `static_assert(false)` inside it.  One way to trigger a
// build-time error inside `if(acc_on_device(...))` is to call a
// declared but undefined function, such as one of the functions
// below.  Build errors will show up at link time (not at compile
// time) with the name of the function.

#pragma acc routine seq
void device_atomic_fetch_oper_is_unsupported_in_OpenACC_backend();

template <class Oper,
          class T,
          class MemoryOrder,
          class MemoryScope,
          std::enable_if_t<!device_atomic_always_lock_free<T>, int> = 0>
inline T device_atomic_fetch_oper(const Oper& op,
                                  T* const dest,
                                  dont_deduce_this_parameter_t<const T> val,
                                  MemoryOrder /*order*/,
                                  MemoryScope scope) {
  if (acc_on_device(acc_device_not_host)) {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_fetch_oper.
    device_atomic_fetch_oper_is_unsupported_in_OpenACC_backend();
  }
  // Acquire a lock for the address
  while (!lock_address((void*)dest, scope)) {
  }

  device_atomic_thread_fence(MemoryOrderAcquire(), scope);
  T return_val{};
  if constexpr (!std::is_same_v<Oper, _store_fetch_operator<T, const T>>)
    return_val = *dest;
  *dest = op.apply(return_val, val);
  device_atomic_thread_fence(MemoryOrderRelease(), scope);
  unlock_address((void*)dest, scope);
  return return_val;
}

}  // namespace Impl
}  // namespace desul

#endif
