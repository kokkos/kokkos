// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#define KOKKOS_IMPL_PUBLIC_INCLUDE
#endif

#include <Kokkos_Abort.hpp>
#include <Kokkos_InitializeFinalize.hpp>
#include <impl/Kokkos_CheckUsage.hpp>

#include <string>

void Kokkos::Impl::report_parallel_dispatch_error(const char* func,
                                                  const char* policy,
                                                  const char* label) {
  const char* when = Kokkos::is_finalized() ? "**after** Kokkos::finalize()"
                                            : "**before** Kokkos::initialize()";

  std::string err("Kokkos ERROR: attempting to call ");
  err += std::string(func) + "() " + when + " was called. Concerns " + label +
         " with exec policy " + policy + ".";
  Kokkos::abort(err.c_str());
}

void Kokkos::Impl::report_exec_space_ctor_error(const char* name) {
  const char* when =
      Kokkos::is_finalized() ? "after finalize()" : "before initialize()";
  std::string err("Kokkos ERROR: ");
  err += std::string(name) + " execution space is being constructed " + when +
         " has been called";
  Kokkos::abort(err.c_str());
}

void Kokkos::Impl::report_exec_space_dtor_error(const char* name) {
  std::string err("Kokkos ERROR: ");
  err += std::string(name) +
         " execution space is being destructed"
         " after finalize() has been called";
  Kokkos::abort(err.c_str());
}
