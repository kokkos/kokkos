/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_COMPARE_EXCHANGE_OPENACC_HPP_
#define DESUL_ATOMICS_COMPARE_EXCHANGE_OPENACC_HPP_

#include <openacc.h>

#include <desul/atomics/Common.hpp>
#include <desul/atomics/Lock_Array_OpenACC.hpp>
#include <desul/atomics/Lock_Free_Types_OpenACC.hpp>
#include <desul/atomics/Thread_Fence_OpenACC.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

#ifdef __NVCOMPILER

// Types that are not lock free (see device_atomic_always_lock_free)
// use the device lock array.  The lock array also works on host, where
// OpenACC parallel regions may run on multiple threads.

#pragma acc routine seq
template <class T, class MemoryOrder, class MemoryScope>
T device_atomic_exchange(T* dest, T value, MemoryOrder, MemoryScope scope) {
  // With OpenACC, the DESUL_IF_ON_HOST macro is always empty.  (This
  // is because `if target` and acc_on_device don't work like `if
  // constexpr`.)  Thus, all atomic_* operations go unconditionally to
  // device_atomic_* in OpenACC builds, even if they are happening on
  // "host" (not inside an OpenACC parallel region).  We thus call the
  // corresponding host_atomic_* operation if we're on host.
  //
  // This requires that we work around an issue: the code protected by
  // `if (acc_on_device(acc_device_host))` still needs to be
  // well-formed for use in an OpenACC parallel region.  host_atomic_*
  // ends up calling GCC intrinsics.
  if constexpr (std::is_integral_v<T> || std::is_pointer_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_exchange(dest, value, MemoryOrder(), MemoryScope());
    }
  }
  if constexpr (std::is_arithmetic_v<T> && ((sizeof(T) == 4) || (sizeof(T) == 8))) {
    T return_val;
#pragma acc atomic capture
    {
      return_val = *dest;
      *dest = value;
    }
    return return_val;
  } else {
    // The critical section sits inside the retry loop, so that a thread
    // that holds the lock can always make progress.
    T return_val{};
    bool done = false;
    while (!done) {
      if (lock_address_openacc((void*)dest, scope)) {
        return_val = openacc_locked_load(dest);
        openacc_locked_store(dest, value);
        unlock_address_openacc((void*)dest, scope);
        done = true;
      }
    }
    return return_val;
  }
}

#pragma acc routine seq
template <class T, class MemoryOrder, class MemoryScope>
T device_atomic_compare_exchange(
    T* dest, T compare, T value, MemoryOrder, MemoryScope scope) {
  if constexpr (std::is_integral_v<T> || std::is_pointer_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_compare_exchange(dest, compare, value, MemoryOrder(), scope);
    }
  }
  // Any trivially copyable 4- or 8-byte type (e.g., float, double,
  // complex<float>) is compared and swapped bitwise through the
  // same-size integer type.  CUDA declares atomicCAS only for integer
  // types, so this also covers floating point in `-cuda` builds.
  // The generic atomic_load, and the lock-free fetch_op, require this
  // for every type that device_atomic_always_lock_free says is lock free.
  if constexpr (std::is_trivially_copyable_v<T> &&
                ((sizeof(T) == 4) || (sizeof(T) == 8))) {
    static_assert(sizeof(unsigned int) == 4);
    static_assert(sizeof(unsigned long long int) == 8);
    // Using uint32_t and uint64_t here leads to interesting build errors.
    // This calls for more investigation, but not now.
    using cas_t =
        std::conditional_t<(sizeof(T) == 4), unsigned int, unsigned long long int>;
    // __builtin_bit_cast, not reinterpret_cast on the values: with `-cuda`,
    // type punning a float through a pointer makes nvc++ emit invalid IR.
    const cas_t return_val = atomicCAS(reinterpret_cast<cas_t*>(dest),
                                       __builtin_bit_cast(cas_t, compare),
                                       __builtin_bit_cast(cas_t, value));
    return __builtin_bit_cast(T, return_val);
  } else {
    T current_val{};
    bool done = false;
    while (!done) {
      if (lock_address_openacc((void*)dest, scope)) {
        current_val = openacc_locked_load(dest);
        if (current_val == compare) openacc_locked_store(dest, value);
        unlock_address_openacc((void*)dest, scope);
        done = true;
      }
    }
    return current_val;
  }
}

#else  // not NVHPC

#pragma acc routine seq
template <class T, class MemoryOrder, class MemoryScope>
T device_atomic_exchange(T* dest, T value, MemoryOrder, MemoryScope) {
  if constexpr (std::is_arithmetic_v<T>) {
    T return_val;
#pragma acc atomic capture
    {
      return_val = *dest;
      *dest = value;
    }
    return return_val;
  } else {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_exchange for types that are not
    // arithmetic types.
    device_atomic_exchange_for_non_arithmetic_types_is_unsupported_in_OpenACC_backend();

    //  Acquire a lock for the address
    // while (!lock_address_openacc((void*)dest, scope)) {
    // }
    // device_atomic_thread_fence(MemoryOrderAcquire(), scope);
    T return_val = *dest;
    *dest = value;
    // device_atomic_thread_fence(MemoryOrderRelease(), scope);
    // unlock_address_openacc((void*)dest, scope);
    return return_val;
  }
}

#pragma acc routine seq
template <class T, class MemoryOrder, class MemoryScope>
T device_atomic_compare_exchange(
    T* dest, T compare, T value, MemoryOrder, MemoryScope scope) {
  // FIXME_OPENACC DESUL's OpenACC backend does not currently support
  // device_atomic_compare_exchange.
  device_atomic_compare_exchange_is_unsupported_in_OpenACC_backend();

  T current_val = *dest;
  // Acquire a lock for the address
  // while (!lock_address_openacc((void*)dest, scope)) {
  //}
  // device_atomic_thread_fence(MemoryOrderAcquire(), scope);
  if (current_val == compare) {
    *dest = value;
    // device_atomic_thread_fence(MemoryOrderRelease(), scope);
  }
  // unlock_address_openacc((void*)dest, scope);
  return current_val;
}

#endif

}  // namespace Impl
}  // namespace desul

#endif
