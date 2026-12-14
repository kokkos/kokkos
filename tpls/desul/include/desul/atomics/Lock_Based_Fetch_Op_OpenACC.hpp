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
  T return_val{};
  // With OpenACC, all atomic_* operations go to device_atomic_*, even
  // on host.  On device, use the device lock array.  The critical
  // section sits inside the retry loop, so that a thread that holds
  // the lock can always make progress.
  if (acc_on_device(acc_device_not_host)) {
    bool done = false;
    while (!done) {
      if (lock_address_openacc((void*)dest, scope)) {
        if constexpr (!std::is_same_v<Oper, _store_fetch_operator<T, const T>>)
          return_val = openacc_locked_load(dest);
        openacc_locked_store(dest, T(op.apply(return_val, val)));
        unlock_address_openacc((void*)dest, scope);
        done = true;
      }
    }
    return return_val;
  }
  // Host: acquire a lock for the address from the host lock array.
  while (!lock_address((void*)dest, scope)) {
  }
  device_atomic_thread_fence(MemoryOrderAcquire(), scope);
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
