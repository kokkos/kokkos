// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SYCL_ABORT_HPP
#define KOKKOS_SYCL_ABORT_HPP

#include <Kokkos_Printf.hpp>
#if defined(KOKKOS_ENABLE_SYCL)
#include <sycl/sycl.hpp>
#if defined(__ACPP__)
#include <hipSYCL/sycl/libkernel/sscp/builtins/assert.hpp>
#endif

namespace Kokkos {
namespace Impl {

inline void sycl_abort(char const* msg) {
#if defined(__ACPP__)
  // FIXME_ACPP Kokkos::printf is a no-op on AdaptiveCpp devices and
  // __assert_fail does not exist on macOS. Use AdaptiveCpp's device assert
  // builtin instead. When implemented, this still behaves as a no-op.
  __acpp_if_target_device(
      __acpp_sscp_assert_fail(msg, __FILE__, __LINE__, "Kokkos::abort"););
// FIXME_WINDOWS __assert_fail isn't defined
#elif (!defined(NDEBUG) && !defined(_MSC_VER)) || \
    (defined(__SYCL_DEVICE_ONLY__) && defined(__GLIBC__))
  // __assert_fail is available in SYCL device code when targeting glibc.
  // Choosing "" here causes problems but a single whitespace character works.
  const char* empty = " ";
  __assert_fail(msg, empty, 0, empty);
#else
  Kokkos::printf("Aborting with message %s.\n", msg);
#endif
}

}  // namespace Impl
}  // namespace Kokkos

#endif
#endif
