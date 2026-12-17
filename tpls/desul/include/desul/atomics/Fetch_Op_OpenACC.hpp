/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/
#ifndef DESUL_ATOMICS_FETCH_OP_OPENACC_HPP_
#define DESUL_ATOMICS_FETCH_OP_OPENACC_HPP_

#include <algorithm>  // min, max
#include <desul/atomics/Common.hpp>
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
void device_atomic_load_with_MemoryOrderAcquire_is_unsupported_in_OpenACC_backend();

#pragma acc routine seq
void device_atomic_store_with_MemoryOrderRelease_is_unsupported_in_OpenACC_backend();

#ifdef __NVCOMPILER

template <class T>
inline constexpr bool is_openacc_integral_type_v =
    std::is_same_v<T, int> || std::is_same_v<T, unsigned int> ||
    std::is_same_v<T, unsigned long long>;

template <class T>
inline constexpr bool is_openacc_arithmetic_type_v = std::is_same_v<T, float> ||
#ifndef DESUL_CUDA_ARCH_IS_PRE_PASCAL
                                                     std::is_same_v<T, double> ||
#endif
                                                     is_openacc_integral_type_v<T>;

#else

template <class T>
inline constexpr bool is_openacc_integral_type_v = std::is_integral_v<T>;

template <class T>
inline constexpr bool is_openacc_arithmetic_type_v = std::is_arithmetic_v<T>;

#endif

//<editor-fold
// desc="device_atomic_fetch_{add,sub,mul,div,lshift,rshift,mod,max,min,and,or,xor}">
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_add(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  // NVHPC cannot tell host from device at compile time, so this path
  // also runs on host, where `acc atomic` is NOT atomic.  Dispatch to
  // the real host atomic at run time.
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_add(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr += val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_inc(
    T* ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_add(
          ptr, T(1), MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr += T(1);
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_sub(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  // NVHPC cannot tell host from device at compile time, so this path
  // also runs on host, where `acc atomic` is NOT atomic.  Dispatch to
  // the real host atomic at run time.
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_sub(ptr, val, MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr -= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_dec(
    T* ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  if constexpr (std::is_integral_v<T>) {
    if (acc_on_device(acc_device_host)) {
      return host_atomic_fetch_sub(
          ptr, T(1), MemoryOrderRelaxed(), MemoryScopeDevice());
    }
  }
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr -= T(1);
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_mul(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr *= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_div(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr /= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_lshift(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr = *ptr << val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_rshift(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr = *ptr >> val;
  }
  return old;
}

#ifdef __NVCOMPILER
// CUDA declares atomicMax and atomicMin only for integer types, so
// float and double use a compare-and-swap loop on the bit pattern.
// Every iteration does a CAS (even when nothing changes), so the value
// we return was read atomically.
template <class T>
inline constexpr bool is_openacc_floating_type_v =
    std::is_same_v<T, float> || std::is_same_v<T, double>;

#pragma acc routine seq
template <bool IsMax, class T>
T device_atomic_fetch_minmax_cas(T* ptr, const T val) {
  using cas_t = std::conditional_t<(sizeof(T) == 4), unsigned int, unsigned long long int>;
  auto* const bits_ptr = reinterpret_cast<cas_t*>(ptr);
  T old                = *ptr;  // A stale guess is fine: a failed CAS corrects it.
  while (true) {
    const T desired = IsMax ? ((old < val) ? val : old) : ((val < old) ? val : old);
    const cas_t seen = atomicCAS(bits_ptr,
                                 __builtin_bit_cast(cas_t, old),
                                 __builtin_bit_cast(cas_t, desired));
    if (seen == __builtin_bit_cast(cas_t, old)) return old;
    old = __builtin_bit_cast(T, seen);
  }
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_max(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
  old = atomicMax(ptr, val);
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_floating_type_v<T>, T> device_atomic_fetch_max(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  return device_atomic_fetch_minmax_cas<true>(ptr, val);
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_min(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
  old = atomicMin(ptr, val);
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_floating_type_v<T>, T> device_atomic_fetch_min(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  return device_atomic_fetch_minmax_cas<false>(ptr, val);
}
#endif

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_and(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr &= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_or(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr |= val;
  }
  return old;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_fetch_xor(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
#pragma acc atomic capture
  {
    old = *ptr;
    *ptr ^= val;
  }
  return old;
}
//</editor-fold>

//<editor-fold
// desc="device_atomic_{add,sub,mul,div,lshift,rshift,mod,max,min,and,or,xor}_fetch">
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_add_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr += val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_inc_fetch(
    T* ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr += T(1);
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_sub_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr -= val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_dec_fetch(
    T* ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr -= T(1);
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_mul_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr *= val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_div_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr /= val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_lshift_fetch(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr = *ptr << val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_rshift_fetch(
    T* ptr, const unsigned int val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr = *ptr >> val;
    tmp = *ptr;
  }
  return tmp;
}

#ifdef __NVCOMPILER
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_max_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
  tmp = atomicMax(ptr, val);
  tmp = std::max(tmp, val);
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_floating_type_v<T>, T> device_atomic_max_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  const T tmp = device_atomic_fetch_minmax_cas<true>(ptr, val);
  return (tmp < val) ? val : tmp;
}
#endif

#ifdef __NVCOMPILER
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_min_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
  tmp = atomicMin(ptr, val);
  tmp = std::min(tmp, val);
  return tmp;
}
#endif  // __NVCOMPILER

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_and_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr &= val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_or_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr |= val;
    tmp = *ptr;
  }
  return tmp;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_integral_type_v<T>, T> device_atomic_xor_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
#pragma acc atomic capture
  {
    *ptr ^= val;
    tmp = *ptr;
  }
  return tmp;
}
//</editor-fold>

//<editor-fold desc="device_atomic_{store,load}">
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, void> device_atomic_store(
    T* const ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
#pragma acc atomic write
  *ptr = val;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, void> device_atomic_store(
    T* const ptr, const T val, MemoryOrderRelease, MemoryScopeDevice) {
  if (acc_on_device(acc_device_not_host)) {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_store with MemoryOrderRelease.
    device_atomic_store_with_MemoryOrderRelease_is_unsupported_in_OpenACC_backend();
  }
#pragma acc atomic write
  *ptr = val;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_load(
    const T* const ptr, MemoryOrderRelaxed, MemoryScopeDevice) {
  T retval;
#pragma acc atomic read
  retval = *ptr;
  return retval;
}

#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_load(
    const T* const ptr, MemoryOrderAcquire, MemoryScopeDevice) {
  if (acc_on_device(acc_device_not_host)) {
    // FIXME_OPENACC DESUL's OpenACC backend does not currently
    // support device_atomic_load with MemoryOrderAcquire.
    device_atomic_load_with_MemoryOrderAcquire_is_unsupported_in_OpenACC_backend();
  }
  T retval;
#pragma acc atomic read
  retval = *ptr;
  return retval;
}
//</editor-fold>

}  // namespace Impl
}  // namespace desul

#endif
