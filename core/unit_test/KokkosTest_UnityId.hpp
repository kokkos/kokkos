// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TEST_UNITY_ID_HPP
#define KOKKOS_TEST_UNITY_ID_HPP

// CMake defines KOKKOS_UNITY_ID to a unique identifier per source file in unity
// builds (UNITY_BUILD_UNIQUE_ID). Tests wrap file-local definitions in
// `namespace KOKKOS_UNITY_ID { ... }` to avoid clashes between sources merged
// into one translation unit. Outside unity builds it expands to nothing, which
// turns the wrapper into an anonymous namespace.
#ifndef KOKKOS_UNITY_ID
#define KOKKOS_UNITY_ID
#endif

#endif
