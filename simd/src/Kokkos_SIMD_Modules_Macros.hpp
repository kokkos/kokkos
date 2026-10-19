// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SIMD_MODULES_MACROS_HPP
#define KOKKOS_SIMD_MODULES_MACROS_HPP

// Make the relevant symbols for the kokkos.simd module (Kokkos_SIMD.cppm) and
// kokkos.simd_impl module (Kokkos_SIMD_Impl.cppm) available through the
// KOKKOS_SIMD_MODULES_SYMBOLS_COMMON and KOKKOS_SIMD_MODULES_IMPL_SYMBOLS
// macros so that don't need to repeat all of them in those modules and in
// kokkos.simd_detail (Kokkos_SIMD_Detail.cppm). See Kokkos_SIMD_Detail.cppm for
// further explanations.

#include <Kokkos_Macros.hpp>

#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
#define KOKKOS_SIMD_MODULES_SYMBOL_DEPRECATED_CONDITION \
  using ::Kokkos::Experimental::condition;
#else
#define KOKKOS_SIMD_MODULES_SYMBOL_DEPRECATED_CONDITION
#endif

#define KOKKOS_SIMD_MODULES_SYMBOLS_COMMON                  \
  namespace Kokkos {                                        \
  using ::Kokkos::abs;                                      \
  using ::Kokkos::acos;                                     \
  using ::Kokkos::acosh;                                    \
  using ::Kokkos::asin;                                     \
  using ::Kokkos::asinh;                                    \
  using ::Kokkos::atan;                                     \
  using ::Kokkos::atan2;                                    \
  using ::Kokkos::atanh;                                    \
  using ::Kokkos::cbrt;                                     \
  using ::Kokkos::ceil;                                     \
  using ::Kokkos::copysign;                                 \
  using ::Kokkos::cos;                                      \
  using ::Kokkos::cosh;                                     \
  using ::Kokkos::erf;                                      \
  using ::Kokkos::erfc;                                     \
  using ::Kokkos::exp;                                      \
  using ::Kokkos::exp2;                                     \
  using ::Kokkos::floor;                                    \
  using ::Kokkos::fma;                                      \
  using ::Kokkos::hypot;                                    \
  using ::Kokkos::lgamma;                                   \
  using ::Kokkos::log;                                      \
  using ::Kokkos::log10;                                    \
  using ::Kokkos::log2;                                     \
  using ::Kokkos::pow;                                      \
  using ::Kokkos::round;                                    \
  using ::Kokkos::sin;                                      \
  using ::Kokkos::sinh;                                     \
  using ::Kokkos::sqrt;                                     \
  using ::Kokkos::tan;                                      \
  using ::Kokkos::tanh;                                     \
  using ::Kokkos::tgamma;                                   \
  using ::Kokkos::trunc;                                    \
                                                            \
  using ::Kokkos::max;                                      \
  using ::Kokkos::min;                                      \
  }                                                         \
                                                            \
  namespace Kokkos::Experimental {                          \
  using ::Kokkos::Experimental::all_of;                     \
  using ::Kokkos::Experimental::any_of;                     \
  using ::Kokkos::Experimental::basic_simd;                 \
  using ::Kokkos::Experimental::basic_simd_mask;            \
  KOKKOS_SIMD_MODULES_SYMBOL_DEPRECATED_CONDITION           \
  using ::Kokkos::Experimental::none_of;                    \
  using ::Kokkos::Experimental::partial_gather_from;        \
  using ::Kokkos::Experimental::partial_scatter_to;         \
  using ::Kokkos::Experimental::reduce;                     \
  using ::Kokkos::Experimental::reduce_max;                 \
  using ::Kokkos::Experimental::reduce_min;                 \
  using ::Kokkos::Experimental::round_half_to_nearest_even; \
  using ::Kokkos::Experimental::select;                     \
  using ::Kokkos::Experimental::simd;                       \
  using ::Kokkos::Experimental::simd_flag_aligned;          \
  using ::Kokkos::Experimental::simd_flag_default;          \
  using ::Kokkos::Experimental::simd_mask;                  \
  using ::Kokkos::Experimental::simd_partial_load;          \
  using ::Kokkos::Experimental::simd_partial_store;         \
  using ::Kokkos::Experimental::simd_unchecked_load;        \
  using ::Kokkos::Experimental::simd_unchecked_store;       \
  using ::Kokkos::Experimental::unchecked_gather_from;      \
  using ::Kokkos::Experimental::unchecked_scatter_to;       \
                                                            \
  using ::Kokkos::Experimental::operator+=;                 \
  using ::Kokkos::Experimental::operator*=;                 \
  using ::Kokkos::Experimental::operator-=;                 \
  using ::Kokkos::Experimental::operator/=;                 \
  using ::Kokkos::Experimental::operator+;                  \
  using ::Kokkos::Experimental::operator*;                  \
  using ::Kokkos::Experimental::operator-;                  \
  using ::Kokkos::Experimental::operator/;                  \
  using ::Kokkos::Experimental::operator&=;                 \
  using ::Kokkos::Experimental::operator|=;                 \
  using ::Kokkos::Experimental::operator^=;                 \
  using ::Kokkos::Experimental::operator>>=;                \
  using ::Kokkos::Experimental::operator<<=;                \
                                                            \
  namespace simd_abi {                                      \
  using ::Kokkos::Experimental::simd_abi::scalar;           \
  }                                                         \
  }

#if defined(KOKKOS_ARCH_AVX2)
#define KOKKOS_SIMD_MODULES_SYMBOLS                        \
  KOKKOS_SIMD_MODULES_SYMBOLS_COMMON                       \
  namespace Kokkos::Experimental::simd_abi {               \
  using ::Kokkos::Experimental::simd_abi::avx2_fixed_size; \
  }
#elif defined(KOKKOS_ARCH_AVX512XEON)
#define KOKKOS_SIMD_MODULES_SYMBOLS                          \
  KOKKOS_SIMD_MODULES_SYMBOLS_COMMON                         \
  namespace Kokkos::Experimental::simd_abi {                 \
  using ::Kokkos::Experimental::simd_abi::avx512_fixed_size; \
  }
#elif defined(KOKKOS_ARCH_ARM_NEON)
#define KOKKOS_SIMD_MODULES_SYMBOLS                        \
  KOKKOS_SIMD_MODULES_SYMBOLS_COMMON                       \
  namespace Kokkos::Experimental::simd_abi {               \
  using ::Kokkos::Experimental::simd_abi::neon_fixed_size; \
  }
#elif defined(KOKKOS_ARCH_ARM_SVE)
#define KOKKOS_SIMD_MODULES_SYMBOLS                       \
  KOKKOS_SIMD_MODULES_SYMBOLS_COMMON                      \
  namespace Kokkos::Experimental::simd_abi {              \
  using ::Kokkos::Experimental::simd_abi::sve_fixed_size; \
  }
#else
#define KOKKOS_SIMD_MODULES_SYMBOLS KOKKOS_SIMD_MODULES_SYMBOLS_COMMON
#endif

#define KOKKOS_SIMD_MODULES_IMPL_COMMON_SYMBOLS                    \
  namespace Kokkos::Experimental {                                 \
  namespace simd_abi::Impl {                                       \
  using ::Kokkos::Experimental::simd_abi::Impl::host_fixed_native; \
  using ::Kokkos::Experimental::simd_abi::Impl::native_abi;        \
  using ::Kokkos::Experimental::simd_abi::Impl::native_fixed_abi;  \
  }                                                                \
  namespace Impl {                                                 \
  using ::Kokkos::Experimental::Impl::abi_set;                     \
  using ::Kokkos::Experimental::Impl::data_type_set;               \
  using ::Kokkos::Experimental::Impl::data_types;                  \
  using ::Kokkos::Experimental::Impl::device_abi_set;              \
  using ::Kokkos::Experimental::Impl::host_abi_set;                \
  using ::Kokkos::Experimental::Impl::Identity;                    \
  using ::Kokkos::Experimental::Impl::is_index_in_range;           \
  using ::Kokkos::Experimental::Impl::simd_size_t;                 \
  }                                                                \
  }

#if defined(KOKKOS_ARCH_AVX2)
#define KOKKOS_SIMD_MODULES_IMPL_SYMBOLS             \
  KOKKOS_SIMD_MODULES_IMPL_COMMON_SYMBOLS            \
  namespace Kokkos::Experimental::Impl {             \
  using ::Kokkos::Experimental::Impl::simd_host_tag; \
  using ::Kokkos::Experimental::Impl::simd_vector_t; \
  }
#else
#define KOKKOS_SIMD_MODULES_IMPL_SYMBOLS KOKKOS_SIMD_MODULES_IMPL_COMMON_SYMBOLS
#endif

#endif
