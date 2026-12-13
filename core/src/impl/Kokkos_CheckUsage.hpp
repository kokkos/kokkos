// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_CHECK_USAGE_HPP
#define KOKKOS_CHECK_USAGE_HPP

#include <Kokkos_Macros.hpp>
#include <Kokkos_InitializeFinalize.hpp>
#include <impl/Kokkos_Utilities.hpp>

#include <type_traits>

// FIXME: Obtain file and line number information via std::source_location
// (since C++20) which requires GCC 11 etc.

namespace Kokkos {

template <typename... Args>
class RangePolicy;

template <typename... Args>
class MDRangePolicy;

template <typename... Args>
class TeamPolicy;

namespace Impl {

void report_exec_space_ctor_error(const char* name);
void report_exec_space_dtor_error(const char* name);
void report_parallel_dispatch_error(const char* func_name,
                                    const char* policy_name, const char* label);

template <typename T>
constexpr const char* fetch_policy_name() {
  if constexpr (std::is_same_v<T, std::size_t> ||
                is_specialization_of_v<T, RangePolicy>)
    return "RangePolicy";
  else if constexpr (is_specialization_of_v<T, MDRangePolicy>)
    return "MDRangePolicy";
  else if constexpr (is_specialization_of_v<T, TeamPolicy>)
    return "TeamPolicy";
  else
    return "Probably nested execution policy";
}

// The types CheckUsage and UsageRequires are for specifying run-time checks
// of correct usage of Kokkos functions and other constructs.
template <typename... T>
struct CheckUsage;

struct UsageRequires {
  struct isInitialized {};
  struct isNotFinalized {};
  struct insideExecEnv {};
};

template <>
struct CheckUsage<UsageRequires::isInitialized> {
  template <typename T>
  static void check(const char* func_name, const T&,
                    const char* meta_data = "no-label") {
    if (!Kokkos::is_initialized()) [[unlikely]] {
      report_parallel_dispatch_error(func_name, fetch_policy_name<T>(),
                                     meta_data);
    }
  }
};

template <>
struct CheckUsage<UsageRequires::isNotFinalized> {
  template <typename T>
  static void check(const char* func_name, const T&,
                    const char* meta_data = "no-label") {
    if (Kokkos::is_finalized()) [[unlikely]] {
      report_parallel_dispatch_error(func_name, fetch_policy_name<T>(),
                                     meta_data);
    }
  }
};

template <>
struct CheckUsage<UsageRequires::insideExecEnv> {
  template <typename T>
  static void check(const char* func_name, const T& exec_policy,
                    const char* meta_data = "no-label") {
    Kokkos::Impl::CheckUsage<
        Kokkos::Impl::UsageRequires::isNotFinalized>::check(func_name,
                                                            exec_policy,
                                                            meta_data);
    Kokkos::Impl::CheckUsage<Kokkos::Impl::UsageRequires::isInitialized>::check(
        func_name, exec_policy, meta_data);
  }
};

// NOLINTBEGIN(bugprone-exception-escape)
inline void check_execution_space_constructor_precondition(
    char const* name) noexcept {
  if (Kokkos::is_finalized()) [[unlikely]] {
    report_exec_space_ctor_error(name);
  }
  if (!Kokkos::is_initialized()) [[unlikely]] {
    report_exec_space_ctor_error(name);
  }
}

inline void check_execution_space_destructor_precondition(
    char const* name) noexcept {
  if (Kokkos::is_finalized()) [[unlikely]] {
    report_exec_space_dtor_error(name);
  }
}
// NOLINTEND(bugprone-exception-escape)

}  // namespace Impl
}  // namespace Kokkos

#endif  // KOKKOS_CHECK_USAGE_HPP
