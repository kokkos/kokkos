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
#include <desul/atomics/Lock_Free_Types_OpenACC.hpp>
#include <desul/atomics/Thread_Fence_OpenACC.hpp>
#include <type_traits>

namespace desul {
namespace Impl {

#ifdef __NVCOMPILER

// `if(acc_on_device(...))` doesn't work like `if constexpr`; you
// can't put `static_assert(false)` inside it.  One way to trigger a
// build-time error inside `if(acc_on_device(...))` is to call a
// declared but undefined function, such as one of the functions
// below.  Build errors will show up at link time (not at compile
// time) with the name of the function.

#pragma acc routine seq
void device_atomic_exchange_for_non_arithmetic_types_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
void device_atomic_compare_exchange_for_general_types_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
void device_atomic_exchange_for_non_arithmetic_types_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
void device_atomic_compare_exchange_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
template <class T, class MemoryOrder, class MemoryScope>
T device_atomic_exchange(T* dest, T value, MemoryOrder, MemoryScope /*scope*/) {
  // With OpenACC, the DESUL_IF_ON_HOST macro is always empty.  (This
  // is because `if (acc_on_device(...))` does not work like `if
  // constexpr`.)  Thus, all atomic_* operations go unconditionally to
  // device_atomic_* in OpenACC builds, even if they are invoked on
  // "host" (not inside an OpenACC compute region).
  //
  // OpenACC atomic pragmas are NOT atomic outside of compute regions.
  // Thus, any host code that invokes those pragmas wouldn't actually
  // do atomic updates.  This would be a problem for reference counts
  // of shared allocations (e.g., for Kokkos::View) when accessed by
  // multiple threads (not necessarily Kokkos' threads) on host.  We
  // address that by calling the corresponding host_atomic_* operation
  // on host.
  //
  // This requires that we work around an issue: the code protected by
  // `if (acc_on_device(acc_device_host))` still needs to be
  // well-formed in compute regions.  host_atomic_exchange ends up
  // calling the GCC intrinsic __atomic_exchange.  With nvc++, this
  // intrinsic is not well formed in compute regions for float and
  // double.  Letting float and double through results in build errors
  // like the following.
  //
  // nvvmCompileProgram: failed with error 9: NVVM_ERROR_COMPILATION
  // nvnvvmd: error: /tmp/nvaccPHIYi7hsvWxM_.gpu (13033, 45): parse
  //   atomicrmw value and pointer type do not match
  // NVC++-F-0155-Compiler failed to translate accelerator region (see
  //   -Minfo messages): Device compiler exited with error status code
  //   (...)
  //
  // The work-around is to exclude floating-point types.  Support for
  // integer and pointer types on host makes it possible for reference
  // counts for shared allocations to be thread safe, so we focus on
  // these types.
  //
  // This work-around could be improved by dispatching to the host
  // lock array implementation (see Compare_Exchange_GCC.hpp's
  // host_atomic_exchange overload for non-lock-free types) for the
  // unsupported types.  This might have a performance cost for the
  // commonly used types float and double, if users have enabled a
  // non-OpenACC CPU-based Kokkos back-end like Kokkos::Threads.
  // Investigating this would be a reasonable next step.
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
    // FIXME_OPENACC
    if (acc_on_device(acc_device_not_host)) {
      // FIXME_OPENACC DESUL's OpenACC backend does not currently
      // support device_atomic_exchange for types that are not
      // arithmetic types, or for arithmetic types that are not 4 or 8
      // bytes.
      device_atomic_exchange_for_non_arithmetic_types_is_unsupported_in_OpenACC_backend();
    }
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
  if constexpr (std::is_integral_v<T> || std::is_pointer_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_compare_exchange(dest, compare, value, MemoryOrder(), scope);
    }
  }
  // Any other trivially copyable 4- or 8-byte type (e.g., complex<float>)
  // is compared and swapped bitwise through the same-size integer type.
  // The generic atomic_load, and the lock-free fetch_op, require this
  // for every type that device_atomic_always_lock_free says is lock free.
  if constexpr (!std::is_floating_point_v<T> && std::is_trivially_copyable_v<T> &&
                ((sizeof(T) == 4) || (sizeof(T) == 8))) {
    static_assert(sizeof(unsigned int) == 4);
    static_assert(sizeof(unsigned long long int) == 8);
    // Using uint32_t and uint64_t here leads to interesting build errors.
    // This calls for more investigation, but not now.
    using cas_t =
        std::conditional_t<(sizeof(T) == 4), unsigned int, unsigned long long int>;
    cas_t return_val = atomicCAS(reinterpret_cast<cas_t*>(dest),
                                 *reinterpret_cast<cas_t*>(&compare),
                                 *reinterpret_cast<cas_t*>(&value));
    return reinterpret_cast<T&>(return_val);
  } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return atomicCAS(dest, compare, value);
  } else {
    if (acc_on_device(acc_device_not_host)) {
      // FIXME_OPENACC DESUL's OpenACC backend does not currently
      // support device_atomic_compare_exchange for types that are not
      // 4 or 8 bytes, and also are none of the following.
      //
      // * float
      // * double
      // * trivially copyable
      device_atomic_compare_exchange_for_general_types_is_unsupported_in_OpenACC_backend();
    }
    // FIXME_OPENACC This is a non-atomic host fall-back.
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
