// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SIMD_AVX2_HPP
#define KOKKOS_SIMD_AVX2_HPP

#include <functional>
#include <type_traits>

#include <Kokkos_SIMD_Common.hpp>
#include <impl/Kokkos_SIMD_Impl_AVX2.hpp>

#ifdef KOKKOS_SIMD_COMMON_MATH_HPP
#error \
    "Kokkos_SIMD_AVX2.hpp must be included before Kokkos_SIMD_Common_Math.hpp!"
#endif

namespace Kokkos {

namespace Experimental {

namespace Impl {
// Selects the native conversion between mask types where one is defined.
// Calling convert_from<U>() with an explicit template argument only ever finds
// the element-wise fallback, since the native conversions are not templates.
template <typename Ops, typename U, typename Abi, typename From>
KOKKOS_FORCEINLINE_FUNCTION auto simd_mask_convert_from(From const& other) {
  using from_vector_type = simd_vector_t<U, Abi, simd_backend_t>;
  if constexpr (requires(from_vector_type v) { Ops::convert_from(v); }) {
    return Ops::convert_from(static_cast<from_vector_type>(other));
  } else {
    return Ops::template convert_from<U>(other);
  }
}

template <typename Abi>
concept Avx2Abi = std::same_as<Abi, simd_abi::avx2_fixed_size<4>> ||
                  std::same_as<Abi, simd_abi::avx2_fixed_size<8>>;

}  // namespace Impl

template <typename T, Impl::simd_size_t N>
  requires Impl::IsValidSimdType<T, simd_abi::avx2_fixed_size<N>>
class basic_simd_mask<T, simd_abi::avx2_fixed_size<N>>
    : public Impl::basic_simd_mask_base<
          basic_simd_mask<T, simd_abi::avx2_fixed_size<N>>> {
 public:
  using value_type = bool;
  using abi_type   = simd_abi::avx2_fixed_size<N>;

#ifdef KOKKOS_IMPL_BASE_FRIEND_FN_DERIVED_ACCESS_RESTRICTION_FIXED
 private:
#endif
  friend class Impl::basic_simd_mask_base<
      basic_simd_mask<T, simd_abi::avx2_fixed_size<N>>>;

  using impl_ops =
      Impl::simd_mask_native_ops<T, abi_type, Impl::simd_backend_t>;
  using impl_vector_type      = typename impl_ops::vector_type;
  using impl_host_vector_type = typename impl_ops::host_vector_type;

  alignas(alignof(impl_host_vector_type)) impl_vector_type m_value;

 public:
  static constexpr Kokkos::Impl::integral_constant<Impl::simd_size_t, N> size{};

  KOKKOS_DEFAULTED_FUNCTION basic_simd_mask() noexcept = default;

  KOKKOS_FORCEINLINE_FUNCTION explicit basic_simd_mask(
      value_type value) noexcept
      : m_value(impl_ops::set1(value)) {}

  template <typename U>
  KOKKOS_FORCEINLINE_FUNCTION explicit(Impl::needs_explicit_conversion_v<U, T>)
      basic_simd_mask(basic_simd_mask<U, abi_type> const& other) noexcept
      : m_value(Impl::simd_mask_convert_from<impl_ops, U, abi_type>(other)) {}

  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd_mask(
      impl_vector_type const& value_in) noexcept
      : m_value(value_in) {}
  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd_mask(
      G&& gen) noexcept
      : m_value(impl_ops::gen(gen)) {}

  KOKKOS_FORCEINLINE_FUNCTION constexpr operator impl_vector_type()
      const noexcept {
    return m_value;
  }

  // To allow host-only code using host intrinsic types to compile
  // in the device compilation pass, even though these are never called from
  // device
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd_mask(
      impl_host_vector_type const& value_in) noexcept
    requires(!std::same_as<impl_vector_type, impl_host_vector_type>)
      : m_value(reinterpret_cast<impl_vector_type const&>(value_in)) {
    Kokkos::abort("Unexpected invocation of host-only conversion constructor.");
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION operator impl_host_vector_type()
      const noexcept
    requires(!std::same_as<impl_vector_type, impl_host_vector_type>)
  {
    Kokkos::abort("Unexpected invocation of host-only conversion operator.");
    return reinterpret_cast<impl_host_vector_type const&>(m_value);
  }
};

template <typename T, Impl::simd_size_t N>
  requires Impl::IsValidSimdType<T, simd_abi::avx2_fixed_size<N>>
class basic_simd<T, simd_abi::avx2_fixed_size<N>>
    : public Impl::basic_simd_base<
          basic_simd<T, simd_abi::avx2_fixed_size<N>>> {
 public:
  using value_type = T;
  using abi_type   = simd_abi::avx2_fixed_size<N>;
  using mask_type  = basic_simd_mask<value_type, abi_type>;

#ifdef KOKKOS_IMPL_BASE_FRIEND_FN_DERIVED_ACCESS_RESTRICTION_FIXED
 private:
#endif
  friend class Impl::basic_simd_base<
      basic_simd<T, simd_abi::avx2_fixed_size<N>>>;

  using impl_ops = Impl::simd_native_ops<T, simd_abi::avx2_fixed_size<N>,
                                         Impl::simd_backend_t>;
  using impl_vector_type      = typename impl_ops::vector_type;
  using impl_host_vector_type = typename impl_ops::host_vector_type;

  alignas(alignof(impl_host_vector_type)) impl_vector_type m_value;

 public:
  static constexpr Kokkos::Impl::integral_constant<Impl::simd_size_t, N> size{};

  KOKKOS_DEFAULTED_FUNCTION basic_simd() noexcept = default;
  template <class U>
    requires std::convertible_to<U, value_type>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_FORCEINLINE_FUNCTION basic_simd(U&& value) noexcept
      : m_value(impl_ops::set1(value)) {}
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      impl_vector_type const& value_in) noexcept
      : m_value(value_in) {}

  template <typename U>
  KOKKOS_FORCEINLINE_FUNCTION explicit(
      Impl::needs_explicit_conversion_v<U, value_type>)
      basic_simd(basic_simd<U, abi_type> const& other) noexcept
      : m_value(impl_ops::template convert_from<U>(other)) {}

  template <class G>
    requires Impl::InvocableWithReturnType<
        G, value_type, std::integral_constant<Impl::simd_size_t, 0>>
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd(G&& gen) noexcept
      : m_value(impl_ops::gen(gen)) {}
  template <typename... Flags>
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, simd_flags<Flags...> f = {}) noexcept
      : m_value(impl_ops::load(ptr, f)) {}

  template <typename... Flags>
  KOKKOS_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      const value_type* ptr, mask_type const& mask,
      simd_flags<Flags...> f = {}) noexcept
      : m_value(impl_ops::masked_load(ptr, static_cast<impl_vector_type>(mask),
                                      f)) {}

  KOKKOS_FORCEINLINE_FUNCTION constexpr operator impl_vector_type()
      const noexcept {
    return m_value;
  }

  // To allow host-only code using host intrinsic types to compile
  // in the device compilation pass, even though these are never called from
  // device
  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION constexpr explicit basic_simd(
      impl_host_vector_type const& value_in) noexcept
    requires(!std::same_as<impl_vector_type, impl_host_vector_type>)
      : m_value(reinterpret_cast<impl_vector_type const&>(value_in)) {
    Kokkos::abort("Unexpected invocation of host-only conversion constructor.");
  }

  KOKKOS_IMPL_HOST_FORCEINLINE_FUNCTION operator impl_host_vector_type()
      const noexcept
    requires(!std::same_as<impl_vector_type, impl_host_vector_type>)
  {
    Kokkos::abort("Unexpected invocation of host-only conversion operator.");
    return reinterpret_cast<impl_host_vector_type const&>(m_value);
  }
};

}  // namespace Experimental

KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(double,
                                Experimental::simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(float,
                                Experimental::simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(float,
                                Experimental::simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(std::int32_t,
                                Experimental::simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(std::int32_t,
                                Experimental::simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(std::int64_t,
                                Experimental::simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MATH_FN(std::uint64_t,
                                Experimental::simd_abi::avx2_fixed_size<4>)

namespace Experimental {

KOKKOS_SIMD_IMPL_DEFINE_LOAD_FN_AVX2(Impl::Avx2Abi)

KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(double, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(float, simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(float, simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(std::int32_t,
                                      simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(std::int32_t,
                                      simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(std::int64_t,
                                      simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_STORE_FN_AVX2(std::uint64_t,
                                      simd_abi::avx2_fixed_size<4>)

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
KOKKOS_SIMD_IMPL_DEFINE_MASKED_FN_AVX2(condition)
#endif

KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(double, double,
                                               simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(float, float,
                                               simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(float, float,
                                               simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(std::int32_t, std::int32_t,
                                               simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(std::int32_t, std::int32_t,
                                               simd_abi::avx2_fixed_size<8>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(std::int64_t, std::int64_t,
                                               simd_abi::avx2_fixed_size<4>)
KOKKOS_SIMD_IMPL_DEFINE_MEMORY_PERMUTE_FN_AVX2(std::uint64_t, std::int64_t,
                                               simd_abi::avx2_fixed_size<4>)

}  // namespace Experimental
}  // namespace Kokkos

#endif
