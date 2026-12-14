// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_CHECK_USAGE_HPP
#define KOKKOS_CHECK_USAGE_HPP

#include <Kokkos_Macros.hpp>
#include <impl/Kokkos_ErrorMessage.hpp>

#include <string>
#include <string_view>

// FIXME: Obtain file and line number information via std::source_location
// (since C++20) which requires GCC 11 etc.

namespace Kokkos {
namespace Impl {

// Fail a usage_message. The message type selects the precondition and the
// text; arguments are read only after the precondition fails.
template <class Message, class Policy>
  requires(Message::kind == message::category::parallel_call)
inline void check_message(const char* func, const Policy&,
                          const char* label) noexcept {
  if (Message::violated()) [[unlikely]]
    report_parallel_call_error(Message::text, func, policy_name<Policy>(),
                               label);
}

template <class Message>
  requires(Message::kind == message::category::exec_space)
inline void check_message(const char* name) noexcept {
  if (Message::violated()) [[unlikely]]
    report_exec_space_error(name, Message::text);
}

template <class Message>
  requires(Message::kind == message::category::view_allocation)
inline void check_message(std::string_view label) noexcept {
  if (Message::violated()) [[unlikely]]
    report_view_allocation_error(Message::text, label);
}

// Check "after finalize" before "before initialize". finalize() clears the
// initialized flag, so the opposite order reports the wrong failure.
template <class Policy>
inline void check_parallel_precondition(
    const char* func_name, const Policy& policy,
    const char* label = "no-label") noexcept {
  check_message<message::parallel_after_fini>(func_name, policy, label);
  check_message<message::parallel_before_init>(func_name, policy, label);
}

template <class Policy>
inline void check_parallel_precondition(const char* func_name,
                                        const Policy& policy,
                                        const std::string& label) noexcept {
  check_parallel_precondition(func_name, policy, label.c_str());
}

inline void check_execution_space_constructor_precondition(
    const char* name) noexcept {
  check_message<message::exec_construct_after_fini>(name);
  check_message<message::exec_construct_before_init>(name);
}

inline void check_execution_space_destructor_precondition(
    const char* name) noexcept {
  check_message<message::exec_destroy_after_fini>(name);
}

inline void check_view_allocation_precondition(
    std::string_view label) noexcept {
  check_message<message::view_after_fini>(label);
  check_message<message::view_before_init>(label);
}

}  // namespace Impl
}  // namespace Kokkos

#endif  // KOKKOS_CHECK_USAGE_HPP
