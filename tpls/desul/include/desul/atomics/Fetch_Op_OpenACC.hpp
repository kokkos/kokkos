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
#include <cstring>  // memcpy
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
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_max(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T old;
  old = atomicMax(ptr, val);
  return old;
}
#endif

#ifdef __NVCOMPILER
#pragma acc routine seq
template <class T>
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_fetch_min(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  int old;
  old = atomicMin(ptr, val);
  return old;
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
std::enable_if_t<is_openacc_arithmetic_type_v<T>, T> device_atomic_max_fetch(
    T* ptr, const T val, MemoryOrderRelaxed, MemoryScopeDevice) {
  T tmp;
  tmp = atomicMax(ptr, val);
  tmp = std::max(tmp, val);
  return tmp;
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

// __int_as_float and __float_as_int are CUDA intrinsics.  Replace
// them both with memcpy.  std::bit_cast would be better, but that
// requires C++20.

#pragma acc routine seq
inline float int_as_float(int in) {
  static_assert(sizeof(int) == sizeof(float));
  float out;
  std::memcpy(&out, &in, sizeof(float));
  return out;
}

#pragma acc routine seq
inline int float_as_int(float in) {
  static_assert(sizeof(int) == sizeof(float));
  int out;
  std::memcpy(&out, &in, sizeof(int));
  return out;
}

#pragma acc routine seq
inline float device_atomic_min_fetch(float* ptr,
                              const float val,
                              MemoryOrderRelaxed,
                              MemoryScopeDevice) {
  static_assert(sizeof(int) == sizeof(float));

  int* ptr_as_int = reinterpret_cast<int*>(ptr);
  int old = *ptr_as_int;
  int assumed;

  do {
    assumed = old;
    if (int_as_float(assumed) <= val) break;

    old = atomicCAS(ptr_as_int, assumed, float_as_int(val));
  } while (assumed != old);

  return int_as_float(old);
}

// __longlong_as_double and __double_as_longlong are CUDA intrinsics.
// Replace them both with memcpy.  std::bit_cast would be better, but
// that requires C++20.

#pragma acc routine seq
inline double unsigned_long_long_as_double(unsigned long long in) {
  static_assert(sizeof(unsigned long long) == sizeof(double));
  double out;
  std::memcpy(&out, &in, sizeof(double));
  return out;
}

#pragma acc routine seq
inline unsigned long long double_as_unsigned_long_long(double in) {
  static_assert(sizeof(unsigned long long) == sizeof(double));
  unsigned long long out;
  std::memcpy(&out, &in, sizeof(unsigned long long));
  return out;
}

#pragma acc routine seq
inline double device_atomic_min_fetch(double* ptr,
                               const double val,
                               MemoryOrderRelaxed,
                               MemoryScopeDevice) {
  static_assert(sizeof(unsigned long long) == sizeof(double));

  unsigned long long* ptr_as_ull = reinterpret_cast<unsigned long long*>(ptr);
  unsigned long long old = *ptr_as_ull;
  unsigned long long assumed;

  do {
    assumed = old;
    if (unsigned_long_long_as_double(assumed) <= val) break;

    old = atomicCAS(ptr_as_ull, assumed, double_as_unsigned_long_long(val));
  } while (assumed != old);

  return unsigned_long_long_as_double(old);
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
