# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

# The example fails to compile with NVHPC <= 23.7.
if(NOT (Kokkos_ENABLE_OPENACC AND KOKKOS_CXX_COMPILER_ID STREQUAL NVHPC AND KOKKOS_CXX_COMPILER_VERSION
                                                                            VERSION_LESS_EQUAL 23.7)
)
  kokkos_add_example_directories(01_random_numbers)
endif()
