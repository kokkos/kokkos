// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TEST_SIMD_LOADSTORE_HPP
#define KOKKOS_TEST_SIMD_LOADSTORE_HPP

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.simd;
import kokkos.simd_impl;
#else
#include <Kokkos_SIMD.hpp>
#endif
#include <SIMDTesting_Utilities.hpp>

namespace {

static constexpr auto init_val = 7;

template <typename T>
struct TestArray {
  T* ptr;
  std::size_t count;

  KOKKOS_FUNCTION T* begin() const { return ptr; }
  KOKKOS_FUNCTION T* end() const { return ptr + count; }
  KOKKOS_FUNCTION T* data() const { return ptr; }
  KOKKOS_FUNCTION std::size_t size() const { return count; }
};

template <bool UsePartialLoad, Kokkos::Experimental::Impl::simd_size_t TestN,
          typename SimdType, typename... Args>
inline void host_test_simd_load(SimdType const& init, SimdType const& expected,
                                Args... args) {
  using data_type = typename SimdType::value_type;
  using abi_type  = typename SimdType::abi_type;

  constexpr auto width       = SimdType::size();
  constexpr auto full_size   = (TestN > width) ? TestN : width;
  constexpr size_t alignment = width * sizeof(data_type);

  alignas(alignment) data_type full_arr[full_size] = {0};
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < full_size; ++i)
    full_arr[i] = (i < width) ? init[i] : init_val;

  TestArray<data_type> arr{full_arr, TestN};
  SimdType result;

  if constexpr (UsePartialLoad) {
    result = simd_partial_load(arr, args...);
  } else {
    if constexpr (std::is_same_v<Kokkos::Experimental::simd_abi::Impl::
                                     host_fixed_native<data_type>,
                                 abi_type>) {
      result = Kokkos::Experimental::simd_unchecked_load(arr, args...);
    } else {
      result =
          Kokkos::Experimental::simd_unchecked_load<SimdType>(arr, args...);
    }
  }

  auto mask = (result == expected);
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < width; ++i) {
    EXPECT_TRUE(mask[i]);
  }
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
inline void host_test_simd_load(SimdType const& init, SimdType const& expected,
                                Args... args) {
  host_test_simd_load<UsePartialLoad, SimdType::size()>(init, expected,
                                                        args...);
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
inline void host_test_simd_unaligned_load(SimdType const& init,
                                          SimdType const& expected,
                                          Args... args) {
  using data_type = typename SimdType::value_type;
  using abi_type  = typename SimdType::abi_type;

  constexpr size_t alignment =
      SimdType::size() * sizeof(typename SimdType::value_type);

  alignas(alignment)
      typename SimdType::value_type arr[SimdType::size() + 1] = {0};
  simd_unchecked_store(init, arr + 1, Kokkos::Experimental::simd_flag_default);

  SimdType result;

  if constexpr (UsePartialLoad) {
    result = simd_partial_load(arr + 1, args...);
  } else {
    if constexpr (std::is_same_v<Kokkos::Experimental::simd_abi::Impl::
                                     host_fixed_native<data_type>,
                                 abi_type>) {
      result = Kokkos::Experimental::simd_unchecked_load(arr + 1, args...);
    } else {
      result =
          Kokkos::Experimental::simd_unchecked_load<SimdType>(arr + 1, args...);
    }
  }

  auto mask = (result == expected);
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < SimdType::size();
       ++i) {
    EXPECT_TRUE(mask[i]);
  }
}

template <bool UsePartialLoad, Kokkos::Experimental::Impl::simd_size_t TestN,
          typename SimdType, typename... Args>
inline void host_test_simd_store(SimdType const& init, SimdType const& expected,
                                 Args... args) {
  using value_type = typename SimdType::value_type;

  constexpr auto width       = SimdType::size();
  constexpr auto full_size   = (TestN > width) ? TestN : width;
  constexpr size_t alignment = width * sizeof(value_type);

  alignas(alignment) value_type full_arr[full_size] = {0};
  for (unsigned i = 0; i < full_size; ++i) full_arr[i] = init_val;

  TestArray<value_type> arr{full_arr, TestN};

  if constexpr (UsePartialLoad) {
    Kokkos::Experimental::simd_partial_store(init, arr, args...);
  } else {
    Kokkos::Experimental::simd_unchecked_store(init, arr, args...);
  }

  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < full_size; ++i) {
    auto expected_val =
        (i < TestN && i < SimdType::size()) ? expected[i] : init_val;
    EXPECT_EQ(full_arr[i], expected_val);
  }
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
inline void host_test_simd_store(SimdType const& init, SimdType const& expected,
                                 Args... args) {
  host_test_simd_store<UsePartialLoad, SimdType::size()>(init, expected,
                                                         args...);
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
inline void host_test_simd_unaligned_store(SimdType const& init,
                                           SimdType const& expected,
                                           Args... args) {
  constexpr size_t alignment =
      SimdType::size() * sizeof(typename SimdType::value_type);

  alignas(alignment)
      typename SimdType::value_type arr[SimdType::size() + 1] = {0};
  for (unsigned i = 1; i < SimdType::size() + 1; ++i) arr[i] = init_val;

  if constexpr (UsePartialLoad) {
    simd_partial_store(init, arr + 1, args...);
  } else {
    simd_unchecked_store(init, arr + 1, args...);
  }

  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < SimdType::size();
       ++i) {
    EXPECT_EQ(arr[i + 1], expected[i]);
  }
}

template <typename Abi, typename DataType>
inline void host_test_simd_loadstore() {
  using simd_type = Kokkos::Experimental::basic_simd<DataType, Abi>;
  using mask_type = typename simd_type::mask_type;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr auto width = simd_type::size();

  constexpr size_type larger_range  = width * 2;
  constexpr size_type shorter_range = width / 2;

  mask_type mask(KOKKOS_LAMBDA(std::size_t i) { return i % 2 == 0; });
  simd_type expected(KOKKOS_LAMBDA(std::size_t i) { return (i + 1) * 12; });

  auto fill_expected_masked = [&](DataType base_val) {
    return simd_type(KOKKOS_LAMBDA(std::size_t i) {
      return mask[i] ? expected[i] : base_val;
    });
  };
  auto fill_expected_in_range = [&](size_type range, DataType base_val) {
    return simd_type(KOKKOS_LAMBDA(size_type i) {
      return (i < range) ? expected[i] : base_val;
    });
  };
  auto fill_expected_masked_in_range = [&](size_type range, DataType base_val) {
    return simd_type(KOKKOS_LAMBDA(size_type i) {
      return (mask[i] && i < range) ? expected[i] : base_val;
    });
  };

  {
    DataType base_val = init_val;

    auto expected_masked = fill_expected_masked(base_val);
    auto expected_larger = fill_expected_in_range(larger_range, base_val);
    auto expected_masked_larger =
        fill_expected_masked_in_range(larger_range, base_val);
    auto expected_masked_shorter =
        fill_expected_masked_in_range(shorter_range, base_val);

    // unchecked_store
    host_test_simd_store<false>(expected, expected);
    host_test_simd_unaligned_store<false>(expected, expected);
    host_test_simd_store<false>(expected, expected,
                                Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_store<false>(
        expected, expected, Kokkos::Experimental::simd_flag_default);
    host_test_simd_store<false>(expected, expected,
                                Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_store<false>(expected, expected_masked, mask);
    host_test_simd_unaligned_store<false>(expected, expected_masked, mask);
    host_test_simd_store<false>(expected, expected_masked, mask,
                                Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_store<false>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    host_test_simd_store<false>(expected, expected_masked, mask,
                                Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_store<false, larger_range>(expected, expected_larger);
    host_test_simd_store<false, larger_range>(expected, expected_masked_larger,
                                              mask);

    // partial_store
    host_test_simd_store<true>(expected, expected_masked, mask);
    host_test_simd_unaligned_store<true>(expected, expected_masked, mask);
    host_test_simd_store<true>(expected, expected_masked, mask,
                               Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_store<true>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    host_test_simd_store<true>(expected, expected_masked, mask,
                               Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_store<true, larger_range>(expected, expected_masked_larger,
                                             mask);
    if constexpr (width > 1)
      host_test_simd_store<true, shorter_range>(expected,
                                                expected_masked_shorter, mask);
  }

  {
    DataType base_val = DataType();

    auto expected_masked = fill_expected_masked(base_val);
    auto expected_larger = fill_expected_in_range(larger_range, base_val);
    auto expected_masked_larger =
        fill_expected_masked_in_range(larger_range, base_val);
    auto expected_masked_shorter =
        fill_expected_masked_in_range(shorter_range, base_val);

    // unchecked_load
    host_test_simd_load<false>(expected, expected);
    host_test_simd_unaligned_load<false>(expected, expected);
    host_test_simd_load<false>(expected, expected,
                               Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_load<false>(
        expected, expected, Kokkos::Experimental::simd_flag_default);
    host_test_simd_load<false>(expected, expected,
                               Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_load<false>(expected, expected_masked, mask);
    host_test_simd_unaligned_load<false>(expected, expected_masked, mask);
    host_test_simd_load<false>(expected, expected_masked, mask,
                               Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_load<false>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    host_test_simd_load<false>(expected, expected_masked, mask,
                               Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_load<false, larger_range>(expected, expected_larger);
    host_test_simd_load<false, larger_range>(expected, expected_masked_larger,
                                             mask);

    // partial_load
    host_test_simd_load<true>(expected, expected_masked, mask);
    host_test_simd_unaligned_load<true>(expected, expected_masked, mask);
    host_test_simd_load<true>(expected, expected_masked, mask,
                              Kokkos::Experimental::simd_flag_default);
    host_test_simd_unaligned_load<true>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    host_test_simd_load<true>(expected, expected_masked, mask,
                              Kokkos::Experimental::simd_flag_aligned);

    host_test_simd_load<true, larger_range>(expected, expected_masked_larger,
                                            mask);
    if constexpr (width > 1)
      host_test_simd_load<true, shorter_range>(expected,
                                               expected_masked_shorter, mask);
  }
}

template <typename Abi, typename DataType>
inline void host_check_loadstore() {
  if constexpr (is_simd_avail_v<DataType, Abi>) {
    host_test_simd_loadstore<Abi, DataType>();
  }
}

template <typename Abi, typename... DataTypes>
inline void host_check_loadstore_all_types(
    Kokkos::Experimental::Impl::data_types<DataTypes...>) {
  (host_check_loadstore<Abi, DataTypes>(), ...);
}

template <typename... Abis>
inline void host_check_loadstore_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  using DataTypes = Kokkos::Experimental::Impl::data_type_set;
  (host_check_loadstore_all_types<Abis>(DataTypes()), ...);
}

template <bool UsePartialLoad, Kokkos::Experimental::Impl::simd_size_t TestN,
          typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_load(SimdType const& init,
                                                  SimdType const& expected,
                                                  Args... args) {
  using data_type = typename SimdType::value_type;
  using abi_type  = typename SimdType::abi_type;

  constexpr auto width       = SimdType::size();
  constexpr auto full_size   = (TestN > width) ? TestN : width;
  constexpr size_t alignment = width * sizeof(data_type);

  alignas(alignment) data_type full_arr[full_size] = {0};
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < full_size; ++i)
    full_arr[i] = (i < width) ? init[i] : init_val;

  TestArray<data_type> arr{full_arr, TestN};
  SimdType result;

  if constexpr (UsePartialLoad) {
    result = simd_partial_load(arr, args...);
  } else {
    if constexpr (std::is_same_v<Kokkos::Experimental::simd_abi::Impl::
                                     host_fixed_native<data_type>,
                                 abi_type>) {
      result = Kokkos::Experimental::simd_unchecked_load(arr, args...);
    } else {
      result =
          Kokkos::Experimental::simd_unchecked_load<SimdType>(arr, args...);
    }
  }

  device_check_equality(result, expected, width);
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_load(SimdType const& init,
                                                  SimdType const& expected,
                                                  Args... args) {
  device_test_simd_load<UsePartialLoad, SimdType::size()>(init, expected,
                                                          args...);
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_unaligned_load(
    SimdType const& init, SimdType const& expected, Args... args) {
  using data_type = typename SimdType::value_type;
  using abi_type  = typename SimdType::abi_type;

  constexpr size_t alignment =
      SimdType::size() * sizeof(typename SimdType::value_type);

  alignas(alignment)
      typename SimdType::value_type arr[SimdType::size() + 1] = {0};
  simd_unchecked_store(init, arr + 1, Kokkos::Experimental::simd_flag_default);

  SimdType result;

  if constexpr (UsePartialLoad) {
    result = simd_partial_load(arr + 1, args...);
  } else {
    if constexpr (std::is_same_v<Kokkos::Experimental::simd_abi::Impl::
                                     host_fixed_native<data_type>,
                                 abi_type>) {
      result = Kokkos::Experimental::simd_unchecked_load(arr + 1, args...);
    } else {
      result =
          Kokkos::Experimental::simd_unchecked_load<SimdType>(arr + 1, args...);
    }
  }

  device_check_equality(result, expected, SimdType::size());
}

template <bool UsePartialLoad, Kokkos::Experimental::Impl::simd_size_t TestN,
          typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_store(SimdType const& init,
                                                   SimdType const& expected,
                                                   Args... args) {
  using value_type = typename SimdType::value_type;

  constexpr auto width       = SimdType::size();
  constexpr auto full_size   = (TestN > width) ? TestN : width;
  constexpr size_t alignment = width * sizeof(value_type);

  alignas(alignment) value_type full_arr[full_size] = {0};
  for (unsigned i = 0; i < full_size; ++i) full_arr[i] = init_val;

  TestArray<value_type> arr{full_arr, TestN};

  if constexpr (UsePartialLoad) {
    Kokkos::Experimental::simd_partial_store(init, arr, args...);
  } else {
    Kokkos::Experimental::simd_unchecked_store(init, arr, args...);
  }

  kokkos_checker checker;
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < full_size; ++i) {
    auto expected_val =
        (i < TestN && i < SimdType::size()) ? expected[i] : init_val;
    checker.equality(full_arr[i], expected_val);
  }
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_store(SimdType const& init,
                                                   SimdType const& expected,
                                                   Args... args) {
  device_test_simd_store<UsePartialLoad, SimdType::size()>(init, expected,
                                                           args...);
}

template <bool UsePartialLoad, typename SimdType, typename... Args>
KOKKOS_INLINE_FUNCTION void device_test_simd_unaligned_store(
    SimdType const& init, SimdType const& expected, Args... args) {
  constexpr size_t alignment =
      SimdType::size() * sizeof(typename SimdType::value_type);

  alignas(alignment)
      typename SimdType::value_type arr[SimdType::size() + 1] = {0};
  for (unsigned i = 1; i < SimdType::size() + 1; ++i) arr[i] = init_val;

  if constexpr (UsePartialLoad) {
    simd_partial_store(init, arr + 1, args...);
  } else {
    simd_unchecked_store(init, arr + 1, args...);
  }

  kokkos_checker checker;
  for (Kokkos::Experimental::Impl::simd_size_t i = 0; i < SimdType::size();
       ++i) {
    checker.equality(arr[i + 1], expected[i]);
  }
}

template <typename Abi, typename DataType>
KOKKOS_INLINE_FUNCTION void device_test_simd_loadstore() {
  using simd_type = Kokkos::Experimental::basic_simd<DataType, Abi>;
  using mask_type = typename simd_type::mask_type;
  using size_type = Kokkos::Experimental::Impl::simd_size_t;

  constexpr auto width = simd_type::size();

  constexpr size_type larger_range  = width * 2;
  constexpr size_type shorter_range = width / 2;

  mask_type mask([=](std::size_t i) { return i % 2 == 0; });
  simd_type expected([=](std::size_t i) { return (i + 1) * 12; });

  auto fill_expected_masked = [&](DataType base_val) {
    return simd_type(
        [=](std::size_t i) { return mask[i] ? expected[i] : base_val; });
  };
  auto fill_expected_in_range = [&](size_type range, DataType base_val) {
    return simd_type(
        [=](size_type i) { return (i < range) ? expected[i] : base_val; });
  };
  auto fill_expected_masked_in_range = [&](size_type range, DataType base_val) {
    return simd_type([=](size_type i) {
      return (mask[i] && i < range) ? expected[i] : base_val;
    });
  };

  {
    DataType base_val = init_val;

    auto expected_masked = fill_expected_masked(base_val);
    auto expected_larger = fill_expected_in_range(larger_range, base_val);
    auto expected_masked_larger =
        fill_expected_masked_in_range(larger_range, base_val);
    auto expected_masked_shorter =
        fill_expected_masked_in_range(shorter_range, base_val);

    // unchecked_store
    device_test_simd_store<false>(expected, expected);
    device_test_simd_unaligned_store<false>(expected, expected);
    device_test_simd_store<false>(expected, expected,
                                  Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_store<false>(
        expected, expected, Kokkos::Experimental::simd_flag_default);
    device_test_simd_store<false>(expected, expected,
                                  Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_store<false>(expected, expected_masked, mask);
    device_test_simd_unaligned_store<false>(expected, expected_masked, mask);
    device_test_simd_store<false>(expected, expected_masked, mask,
                                  Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_store<false>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    device_test_simd_store<false>(expected, expected_masked, mask,
                                  Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_store<false, larger_range>(expected, expected_larger);
    device_test_simd_store<false, larger_range>(expected,
                                                expected_masked_larger, mask);

    // partial_store
    device_test_simd_store<true>(expected, expected_masked, mask);
    device_test_simd_unaligned_store<true>(expected, expected_masked, mask);
    device_test_simd_store<true>(expected, expected_masked, mask,
                                 Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_store<true>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    device_test_simd_store<true>(expected, expected_masked, mask,
                                 Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_store<true, larger_range>(expected, expected_masked_larger,
                                               mask);
    if constexpr (width > 1)
      device_test_simd_store<true, shorter_range>(
          expected, expected_masked_shorter, mask);
  }

  {
    DataType base_val = DataType();

    auto expected_masked = fill_expected_masked(base_val);
    auto expected_larger = fill_expected_in_range(larger_range, base_val);
    auto expected_masked_larger =
        fill_expected_masked_in_range(larger_range, base_val);
    auto expected_masked_shorter =
        fill_expected_masked_in_range(shorter_range, base_val);

    // unchecked_load
    device_test_simd_load<false>(expected, expected);
    device_test_simd_unaligned_load<false>(expected, expected);
    device_test_simd_load<false>(expected, expected,
                                 Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_load<false>(
        expected, expected, Kokkos::Experimental::simd_flag_default);
    device_test_simd_load<false>(expected, expected,
                                 Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_load<false>(expected, expected_masked, mask);
    device_test_simd_unaligned_load<false>(expected, expected_masked, mask);
    device_test_simd_load<false>(expected, expected_masked, mask,
                                 Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_load<false>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    device_test_simd_load<false>(expected, expected_masked, mask,
                                 Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_load<false, larger_range>(expected, expected_larger);
    device_test_simd_load<false, larger_range>(expected, expected_masked_larger,
                                               mask);

    // partial_load
    device_test_simd_load<true>(expected, expected_masked, mask);
    device_test_simd_unaligned_load<true>(expected, expected_masked, mask);
    device_test_simd_load<true>(expected, expected_masked, mask,
                                Kokkos::Experimental::simd_flag_default);
    device_test_simd_unaligned_load<true>(
        expected, expected_masked, mask,
        Kokkos::Experimental::simd_flag_default);
    device_test_simd_load<true>(expected, expected_masked, mask,
                                Kokkos::Experimental::simd_flag_aligned);

    device_test_simd_load<true, larger_range>(expected, expected_masked_larger,
                                              mask);
    if constexpr (width > 1)
      device_test_simd_load<true, shorter_range>(expected,
                                                 expected_masked_shorter, mask);
  }
}

template <typename Abi, typename DataType>
KOKKOS_INLINE_FUNCTION void device_check_loadstore() {
  if constexpr (is_simd_avail_v<DataType, Abi>) {
    device_test_simd_loadstore<Abi, DataType>();
  }
}

template <typename Abi, typename... DataTypes>
KOKKOS_INLINE_FUNCTION void device_check_loadstore_all_types(
    Kokkos::Experimental::Impl::data_types<DataTypes...>) {
  (device_check_loadstore<Abi, DataTypes>(), ...);
}

template <typename... Abis>
KOKKOS_INLINE_FUNCTION void device_check_loadstore_all_abis(
    Kokkos::Experimental::Impl::abi_set<Abis...>) {
  using DataTypes = Kokkos::Experimental::Impl::data_type_set;
  (device_check_loadstore_all_types<Abis>(DataTypes()), ...);
}

class simd_device_loadstore_functor {
 public:
  KOKKOS_INLINE_FUNCTION void operator()(int) const {
    device_check_loadstore_all_abis(test_device_abi_set());
  }
};

TEST(KOKKOS_SIMD_TEST_SUITE, host_loadstore) {
  host_check_loadstore_all_abis(test_host_abi_set());
}

KOKKOS_SIMD_DEVICE_TEST(KOKKOS_SIMD_TEST_SUITE, device_loadstore) {
  Kokkos::parallel_for(1, simd_device_loadstore_functor());
  Kokkos::fence();
}

}  // namespace

#endif
