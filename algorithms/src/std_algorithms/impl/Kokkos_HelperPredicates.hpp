// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_STD_ALGORITHMS_HELPER_PREDICATES_HPP
#define KOKKOS_STD_ALGORITHMS_HELPER_PREDICATES_HPP

#include <Kokkos_Macros.hpp>

// naming convetion:
// StdAlgoSomeExpressiveNameUnaryPredicate
// StdAlgoSomeExpressiveNameBinaryPredicate

namespace Kokkos {
namespace Experimental {
namespace Impl {

// ------------------
// UNARY PREDICATES
// ------------------
template <class T>
struct StdAlgoEqualsValUnaryPredicate {
  T m_value;

  KOKKOS_FUNCTION
  constexpr bool operator()(const T& val) const { return val == m_value; }

  KOKKOS_FUNCTION
  constexpr explicit StdAlgoEqualsValUnaryPredicate(const T& _value)
      : m_value(_value) {}
};

template <class T>
struct StdAlgoNotEqualsValUnaryPredicate {
  T m_value;

  KOKKOS_FUNCTION
  constexpr bool operator()(const T& val) const { return !(val == m_value); }

  KOKKOS_FUNCTION
  constexpr explicit StdAlgoNotEqualsValUnaryPredicate(const T& _value)
      : m_value(_value) {}
};

template <class ValueType, class PredicateType>
struct StdAlgoNegateUnaryPredicateWrapper {
  PredicateType m_pred;

  KOKKOS_FUNCTION
  constexpr bool operator()(const ValueType& val) const { return !m_pred(val); }

  KOKKOS_FUNCTION
  constexpr explicit StdAlgoNegateUnaryPredicateWrapper(
      const PredicateType& pred)
      : m_pred(pred) {}
};

// Turns a binary predicate into a unary one by fixing its second argument.
template <class ValueType, class BinaryPredicateType>
struct StdAlgoBindSecondArgUnaryPredicate {
  BinaryPredicateType m_pred;
  ValueType m_value;

  template <class T>
  KOKKOS_FUNCTION constexpr bool operator()(const T& val) const {
    return m_pred(val, m_value);
  }

  KOKKOS_FUNCTION
  constexpr StdAlgoBindSecondArgUnaryPredicate(const BinaryPredicateType& pred,
                                               const ValueType& value)
      : m_pred(pred), m_value(value) {}
};

// ------------------
// BINARY PREDICATES
// ------------------
template <class ValueType1, class ValueType2 = ValueType1>
struct StdAlgoEqualBinaryPredicate {
  KOKKOS_FUNCTION
  constexpr bool operator()(const ValueType1& a, const ValueType2& b) const {
    return a == b;
  }
};

template <class ValueType1, class ValueType2 = ValueType1>
struct StdAlgoLessThanBinaryPredicate {
  KOKKOS_FUNCTION
  constexpr bool operator()(const ValueType1& a, const ValueType2& b) const {
    return a < b;
  }
};

}  // namespace Impl
}  // namespace Experimental
}  // namespace Kokkos
#endif
