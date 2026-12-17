/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

#ifndef DESUL_ATOMICS_LOCK_ARRAY_OPENACC_HPP_
#define DESUL_ATOMICS_LOCK_ARRAY_OPENACC_HPP_

#include <cstddef>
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

/// \brief Index of the lock for the given address.
#pragma acc routine seq
inline std::size_t openacc_lock_offset(void* ptr) {
  return (reinterpret_cast<std::size_t>(ptr) >> 2) & OPENACC_SPACE_ATOMIC_MASK;
}

/// \brief Try to acquire the lock for the address.
///
/// Returns true on success.  Works on device and on host; each uses
/// its own copy of the lock array.
///
/// These are non-template functions on purpose.  nvc++ does not make
/// the device copy of OPENACC_SPACE_ATOMIC_LOCKS reachable from a
/// function template that is the only reference to it in a kernel.
#pragma acc routine seq
inline bool lock_address_openacc_impl(void* ptr) {
  const std::size_t o = (reinterpret_cast<std::size_t>(ptr) >> 2) & OPENACC_SPACE_ATOMIC_MASK;
  int32_t old;
#pragma acc atomic capture
  {
    old                          = OPENACC_SPACE_ATOMIC_LOCKS[o];
    OPENACC_SPACE_ATOMIC_LOCKS[o] = 1;
  }
  return old == 0;
}

/// \brief Release the lock for the address.
///
/// Call only after lock_address_openacc succeeded for the same address.
#pragma acc routine seq
inline void unlock_address_openacc_impl(void* ptr) {
  const std::size_t o = (reinterpret_cast<std::size_t>(ptr) >> 2) & OPENACC_SPACE_ATOMIC_MASK;
  int32_t old;
#pragma acc atomic capture
  {
    old                          = OPENACC_SPACE_ATOMIC_LOCKS[o];
    OPENACC_SPACE_ATOMIC_LOCKS[o] = 0;
  }
  (void)old;
}

// The scope argument exists for symmetry with the other back-ends.
#pragma acc routine seq
template <class MemoryScope>
bool lock_address_openacc(void* ptr, MemoryScope) {
  return lock_address_openacc_impl(ptr);
}

#pragma acc routine seq
template <class MemoryScope>
void unlock_address_openacc(void* ptr, MemoryScope) {
  unlock_address_openacc_impl(ptr);
}

// Accesses to data protected by a lock.
//
// The OpenACC standard has no thread fence.  Without one, a plain load
// inside a critical section can return a stale value that an earlier
// lock holder on another multiprocessor already overwrote.  We
// therefore read and write the protected data with `acc atomic read`
// and `acc atomic write` on aligned 4-byte words.  This works for any
// trivially copyable T, including types smaller than 4 bytes.  Locks
// hash on `address >> 2`, so all bytes of one word share one lock;
// writing a whole word under that lock is thus safe.

#pragma acc routine seq
inline std::uint32_t openacc_atomic_load_word(std::uint32_t* w) {
  std::uint32_t v;
#pragma acc atomic read
  v = *w;
  return v;
}

#pragma acc routine seq
inline void openacc_atomic_store_word(std::uint32_t* w, std::uint32_t v) {
#pragma acc atomic write
  *w = v;
}

/// \brief Read *src; call only while holding the lock for src.
#pragma acc routine seq
template <class T>
T openacc_locked_load(T* src) {
  T out;
  auto* const o       = reinterpret_cast<unsigned char*>(&out);
  const std::size_t a = reinterpret_cast<std::size_t>(src);
  const std::size_t e = a + sizeof(T);
  for (std::size_t w = a & ~std::size_t(3); w < e; w += 4) {
    const std::uint32_t v =
        openacc_atomic_load_word(reinterpret_cast<std::uint32_t*>(w));
    for (int b = 0; b < 4; ++b) {
      const std::size_t addr = w + b;
      if (addr >= a && addr < e) o[addr - a] = static_cast<unsigned char>(v >> (8 * b));
    }
  }
  return out;
}

/// \brief Write *dst = val; call only while holding the lock for dst.
#pragma acc routine seq
template <class T>
void openacc_locked_store(T* dst, const T& val) {
  const auto* const s = reinterpret_cast<const unsigned char*>(&val);
  const std::size_t a = reinterpret_cast<std::size_t>(dst);
  const std::size_t e = a + sizeof(T);
  for (std::size_t w = a & ~std::size_t(3); w < e; w += 4) {
    auto* const wp = reinterpret_cast<std::uint32_t*>(w);
    // Read the old word only if val does not cover all of it.
    std::uint32_t v = (w >= a && w + 4 <= e) ? 0u : openacc_atomic_load_word(wp);
    for (int b = 0; b < 4; ++b) {
      const std::size_t addr = w + b;
      if (addr >= a && addr < e) {
        v &= ~(std::uint32_t(0xFF) << (8 * b));
        v |= std::uint32_t(s[addr - a]) << (8 * b);
      }
    }
    openacc_atomic_store_word(wp, v);
  }
}

}  // namespace Impl
}  // namespace desul

#endif
