// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_ERROR_MESSAGES_HPP
#define KOKKOS_ERROR_MESSAGES_HPP

#include <Kokkos_InitializeFinalize.hpp>
#include <impl/Kokkos_Utilities.hpp>

#include <string_view>
#include <type_traits>

namespace Kokkos {

template <typename... Properties>
class RangePolicy;

template <typename... Properties>
class MDRangePolicy;

template <class... Properties>
class TeamPolicy;

namespace Impl {

// Message catalog. A usage_message binds a precondition to the text reported
// when that precondition fails. Formatting happens in the reporters below,
// and only after a precondition has failed.
namespace message {

enum class category { parallel_call, exec_space, view_allocation };

struct uninitialized {
  static bool violated() noexcept { return !Kokkos::is_initialized(); }
};

struct finalized {
  static bool violated() noexcept { return Kokkos::is_finalized(); }
};

template <category Category, class Condition, class Text>
struct usage_message {
  static constexpr category kind    = Category;
  static constexpr const char* text = Text::value;
  static bool violated() noexcept { return Condition::violated(); }
};

struct parallel_before_text {
  static constexpr const char* value =
      "**before** Kokkos::initialize() was called.";
};
struct parallel_after_text {
  static constexpr const char* value =
      "**after** Kokkos::finalize() was called.";
};
struct exec_construct_before_text {
  static constexpr const char* value =
      " execution space is being constructed before initialize() has been "
      "called";
};
struct exec_construct_after_text {
  static constexpr const char* value =
      " execution space is being constructed after finalize() has been called";
};
struct exec_destroy_after_text {
  static constexpr const char* value =
      " execution space is being destructed after finalize() has been called";
};
struct view_before_text {
  static constexpr const char* value =
      "is being constructed before initialize() has been called";
};
struct view_after_text {
  static constexpr const char* value =
      "is being constructed after finalize() has been called";
};

using parallel_before_init =
    usage_message<category::parallel_call, uninitialized, parallel_before_text>;
using parallel_after_fini =
    usage_message<category::parallel_call, finalized, parallel_after_text>;
using exec_construct_before_init =
    usage_message<category::exec_space, uninitialized,
                  exec_construct_before_text>;
using exec_construct_after_fini =
    usage_message<category::exec_space, finalized, exec_construct_after_text>;
using exec_destroy_after_fini =
    usage_message<category::exec_space, finalized, exec_destroy_after_text>;
using view_before_init =
    usage_message<category::view_allocation, uninitialized, view_before_text>;
using view_after_fini =
    usage_message<category::view_allocation, finalized, view_after_text>;

}  // namespace message

template <class Policy>
constexpr const char* policy_name() noexcept {
  if constexpr (std::is_same_v<Policy, std::size_t> ||
                is_specialization_of_v<Policy, RangePolicy>)
    return "RangePolicy";
  else if constexpr (is_specialization_of_v<Policy, MDRangePolicy>)
    return "MDRangePolicy";
  else if constexpr (is_specialization_of_v<Policy, TeamPolicy>)
    return "TeamPolicy";
  else
    return "Probably nested execution policy";
}

void report_parallel_call_error(const char* when, const char* func,
                                const char* policy, const char* label) noexcept;
void report_exec_space_error(const char* name, const char* phrase) noexcept;
void report_view_allocation_error(const char* phrase,
                                  std::string_view label) noexcept;

}  // namespace Impl
}  // namespace Kokkos

#endif  // KOKKOS_ERROR_MESSAGES_HPP
