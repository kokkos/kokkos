// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_INCREMENTAL_TEST_FLOATING_POINT_HPP
#define KOKKOS_INCREMENTAL_TEST_FLOATING_POINT_HPP

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif
#include <type_traits>

namespace Test {

template <class ExecutionSpace>
using double_if_supported_t =
#ifdef KOKKOS_ARCH_APPLE_GPU
    std::conditional_t<std::is_same_v<ExecutionSpace, Kokkos::SYCL>, float,
                       double>;
#else
    double;
#endif

}  // namespace Test

#endif
