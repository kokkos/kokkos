/*
Copyright (c) 2019, Lawrence Livermore National Security, LLC
and DESUL project contributors. See the COPYRIGHT file for details.
Source: https://github.com/desul/desul

SPDX-License-Identifier: (BSD-3-Clause)
*/

// With OpenACC, all atomic_* operations go to device_atomic_*, even when
// they run on host (for example, from Kokkos::Serial).  Those functions
// call the CUDA intrinsics atomicCAS, atomicMax and atomicMin.  Without
// `-cuda`, nvc++ provides host versions.  With `-cuda`, the CUDA headers
// only declare them, so host code that reaches them fails to link.  This
// file defines host versions.  The static library pulls this object in
// only if something references one of them.

#if defined(_NVHPC_CUDA)

namespace {
template <class T>
T host_cas(T* a, T compare, T value) {
  __atomic_compare_exchange_n(a, &compare, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return compare;
}
template <class T>
T host_max(T* a, T value) {
  T old = __atomic_load_n(a, __ATOMIC_SEQ_CST);
  while (old < value && !__atomic_compare_exchange_n(
                            a, &old, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
  }
  return old;
}
template <class T>
T host_min(T* a, T value) {
  T old = __atomic_load_n(a, __ATOMIC_SEQ_CST);
  while (value < old && !__atomic_compare_exchange_n(
                            a, &old, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
  }
  return old;
}
}  // namespace

unsigned int atomicCAS(unsigned int* a, unsigned int c, unsigned int v) {
  return host_cas(a, c, v);
}
unsigned long long atomicCAS(unsigned long long* a,
                             unsigned long long c,
                             unsigned long long v) {
  return host_cas(a, c, v);
}
int atomicMax(int* a, int v) { return host_max(a, v); }
unsigned int atomicMax(unsigned int* a, unsigned int v) { return host_max(a, v); }
unsigned long long atomicMax(unsigned long long* a, unsigned long long v) {
  return host_max(a, v);
}
int atomicMin(int* a, int v) { return host_min(a, v); }
unsigned int atomicMin(unsigned int* a, unsigned int v) { return host_min(a, v); }
unsigned long long atomicMin(unsigned long long* a, unsigned long long v) {
  return host_min(a, v);
}

#endif  // _NVHPC_CUDA
