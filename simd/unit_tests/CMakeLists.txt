# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

kokkos_include_directories(${KOKKOS_SOURCE_DIR}/simd/unit_tests/include)

if(NOT (Kokkos_ENABLE_CUDA AND WIN32))
  set(SIMD_TEST_GROUPS scalar)
  if(KOKKOS_ARCH_AVX512XEON)
    list(APPEND SIMD_TEST_GROUPS avx512)
  elseif(KOKKOS_ARCH_AVX2)
    list(APPEND SIMD_TEST_GROUPS avx2)
  elseif(KOKKOS_ARCH_ARM_SVE)
    list(APPEND SIMD_TEST_GROUPS sve)
  elseif(KOKKOS_ARCH_ARM_NEON)
    list(APPEND SIMD_TEST_GROUPS neon)
  endif()

  set(SIMD_TEST_HEADERS
      ArithmeticOps
      BitwiseOps
      ComparisonOps
      Construction
      Conversions
      GeneratorCtors
      InDeviceConstruction
      LoadStore
      MaskOps
      MathOps
      MemoryPermute
      Reductions
      Select
      ShiftOps
  )

  set(SIMD_TEST_SOURCES UnitTestMain.cpp)
  foreach(HEADER ${SIMD_TEST_HEADERS})
    foreach(GROUP ${SIMD_TEST_GROUPS})
      if(GROUP STREQUAL "scalar")
        set(SIMD_TEST_ABI_DEFINE KOKKOS_SIMD_TEST_SCALAR)
      else()
        set(SIMD_TEST_ABI_DEFINE KOKKOS_SIMD_TEST_NATIVE)
      endif()
      set(SIMD_TEST_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/TestSIMD_${HEADER}_${GROUP}.cpp)
      file(
        CONFIGURE
        OUTPUT
        ${SIMD_TEST_SOURCE}
        CONTENT
        "#define ${SIMD_TEST_ABI_DEFINE}\n#define KOKKOS_SIMD_TEST_SUITE simd_${GROUP}\n#include <TestSIMD_${HEADER}.hpp>\n"
      )
      list(APPEND SIMD_TEST_SOURCES ${SIMD_TEST_SOURCE})
    endforeach()
  endforeach()

  kokkos_add_executable_and_test(UnitTest_SIMD SOURCES ${SIMD_TEST_SOURCES})
endif()
