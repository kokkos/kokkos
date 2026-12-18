// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_CUDA_TEAM_HPP
#define KOKKOS_CUDA_TEAM_HPP

#include <algorithm>

#include <Kokkos_Macros.hpp>

/* only compile this file if CUDA is enabled for Kokkos */
#if defined(KOKKOS_ENABLE_CUDA)

#include <utility>
#include <Kokkos_Parallel.hpp>

#include <Cuda/Kokkos_Cuda_KernelLaunch.hpp>
#include <Cuda/Kokkos_Cuda_ReduceScan.hpp>
#include <Cuda/Kokkos_Cuda_BlockSize_Deduction.hpp>
#include <Kokkos_Vectorization.hpp>

#include <cuda/std/version>
// cuda::ptx::elect_sync requires CCCL >= 3.1.0.
#if defined(CCCL_VERSION) && CCCL_VERSION >= 3001000
#include <cuda/ptx>
#endif

#include <impl/Kokkos_Tools.hpp>
#include <type_traits>
#include <typeinfo>

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------

namespace Kokkos {
namespace Impl {

template <typename Type>
struct CudaJoinFunctor {
  using value_type = Type;

  KOKKOS_INLINE_FUNCTION
  static void join(value_type& update, const value_type& input) {
    update += input;
  }
};

/// \brief Warp lane mask of the vector that holds team thread vector_index.
///
/// Tuned for ThreadVectorRange collectives: vector reductions and scans,
/// single(PerThread) broadcasts, and cuda_team_vector_barrier(). The mask
/// names exactly the vector_length lanes of one team thread, so it is not
/// valid for TeamThreadRange or TeamVectorRange collectives, which span
/// several vectors or warps.
///
/// Cuda team closures run with blockDim = (vector_length, team_size, 1), so
/// the vector lanes of each team thread are vector_length consecutive lanes:
/// \code
///   vector_length                       : the size of the vector, blockDim.x
///   0xffffffffu >> (32 - vector_length) : vector_length bits set to 1; unlike
///                                       : ((1 << vector_length) - 1) this is
///                                       : also defined for vector_length 32
///   vector_index                        : my thread ID in the team,
///                                       : threadIdx.y (not a lane's
///                                       : threadIdx.x)
///   (vector_index * vector_length) & 31 : the first lane of my vector in the
///                                       : warp, e.g. if vector_length is 8,
///                                       : there are 4 vectors in a warp and
///                                       : thread 6 starts at lane
///                                       : (6 * 8) & 31 = 16
/// \endcode
///
/// Requires vector_length to be a power of two in [1, 32];
/// TeamPolicyInternal<Cuda>::impl_determine_vector_length rounds requests
/// down to one. Then vector_length divides the warp size, no vector straddles
/// a warp, and the first lane equals
/// (vector_index % (32 / vector_length)) * vector_length without the integer
/// division and modulo. Other vector lengths are not supported.
KOKKOS_INLINE_FUNCTION
unsigned cuda_team_vector_mask(unsigned vector_length, unsigned vector_index) {
  return (0xffffffffu >> (32u - vector_length))
         << ((vector_index * vector_length) & 31u);
}

/// \brief Vector length known at compile time, for StaticVectorLength.
///
/// Vector operations take their vector length either as the run-time value
/// blockDim.x or as CudaStaticVectorLength<N>, which converts to the same
/// unsigned value but lets masks, strides, and comparisons fold. (Unlike
/// std::integral_constant, the conversion is usable in device code.)
template <int VectorLength>
struct CudaStaticVectorLength {
  KOKKOS_FUNCTION constexpr operator unsigned() const { return VectorLength; }
};

/// True if the vector length is a CudaStaticVectorLength, i.e. known at
/// compile time.
template <class VectorLength>
inline constexpr bool cuda_vector_length_is_static_v = false;

template <int VectorLength>
inline constexpr bool
    cuda_vector_length_is_static_v<CudaStaticVectorLength<VectorLength>> = true;

/// True if the vector length is known at compile time to be 1: there is then
/// nothing to check, synchronize, or broadcast across vector lanes.
template <class VectorLength>
inline constexpr bool cuda_vector_length_is_one_v = false;

template <>
inline constexpr bool cuda_vector_length_is_one_v<CudaStaticVectorLength<1>> =
    true;

/// True if the vector length is known at compile time to be 32, i.e. each team
/// thread is one full warp.
template <class VectorLength>
inline constexpr bool cuda_vector_length_is_warp_v = false;

template <>
inline constexpr bool cuda_vector_length_is_warp_v<CudaStaticVectorLength<32>> =
    true;

/// \brief True on exactly one lane of the calling warp.
///
/// For Hopper, Blackwell, and Rubin, elects with elect.sync, which requires
/// sm_90 or newer: cuda::ptx::elect_sync (CCCL >= 3.1.0) or the equivalent
/// PTX. The elected lane is unspecified. Otherwise, elects lane 0. Requires
/// blockDim.x == 32 and all 32 lanes to call it convergently.
///
/// The overload with leader_lane also sets it to the elected lane on every
/// lane. cuda::ptx::elect_sync does not return the lane, so with CCCL the lane
/// is found with a warp ballot.
#if defined(KOKKOS_ARCH_HOPPER) || defined(KOKKOS_ARCH_BLACKWELL) || \
    defined(KOKKOS_ARCH_RUBIN)
__device__ __forceinline__ bool cuda_vector_is_elected() {
#if defined(CCCL_VERSION) && CCCL_VERSION >= 3001000
  return cuda::ptx::elect_sync(0xffffffffu);
#else
  unsigned is_elected;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, %1;\n\t"
      "selp.u32 %0, 1, 0, p;\n"
      "}"
      : "=r"(is_elected)
      : "r"(0xffffffffu));
  return is_elected != 0;
#endif
}

__device__ __forceinline__ bool cuda_vector_is_elected(unsigned& leader_lane) {
#if defined(CCCL_VERSION) && CCCL_VERSION >= 3001000
  const bool is_elected = cuda::ptx::elect_sync(0xffffffffu);
  leader_lane           = __ffs(__ballot_sync(0xffffffffu, is_elected)) - 1;
  return is_elected;
#else
  unsigned is_elected;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync %0|p, %2;\n\t"
      "selp.u32 %1, 1, 0, p;\n"
      "}"
      : "=r"(leader_lane), "=r"(is_elected)
      : "r"(0xffffffffu));
  return is_elected != 0;
#endif
}
#else
__device__ __forceinline__ bool cuda_vector_is_elected() {
  return threadIdx.x == 0;
}

__device__ __forceinline__ bool cuda_vector_is_elected(unsigned& leader_lane) {
  leader_lane = 0;
  return threadIdx.x == 0;
}
#endif

/// \brief Synchronize the vector lanes of the calling team thread.
///
/// __syncwarp over cuda_team_vector_mask(vector_length, threadIdx.y): waits
/// until every lane of the calling thread's vector arrives, and orders the
/// memory accesses of those lanes. Used at the end of
/// parallel_for(ThreadVectorRange) and of single(PerThread) and
/// single(PerTeam).
///
/// This is a vector barrier only. Other vectors in the same warp are not
/// synchronized; use team_barrier() for the whole team. Every lane of the
/// vector must reach the call. vector_length is blockDim.x or a
/// CudaStaticVectorLength; same layout and power-of-two requirements as
/// cuda_team_vector_mask.
template <class VectorLength>
KOKKOS_INLINE_FUNCTION void cuda_team_vector_barrier(
    VectorLength vector_length) {
  (void)vector_length;
  // Keep the full-warp mask literal so the compiler can specialize this path.
  KOKKOS_IF_ON_DEVICE(
      (if constexpr (!cuda_vector_length_is_one_v<VectorLength>) {
        if (vector_length == 32u) {
          __syncwarp(0xffffffffu);
        } else {
          __syncwarp(cuda_team_vector_mask(vector_length, threadIdx.y));
        }
      }))
}

KOKKOS_INLINE_FUNCTION
void cuda_team_vector_barrier() {
  KOKKOS_IF_ON_DEVICE((cuda_team_vector_barrier(blockDim.x);))
}

/// \brief Reduce value across the vector lanes of the calling team thread;
///        every lane receives the result.
///
/// vector_length is blockDim.x or a CudaStaticVectorLength. Same layout and
/// power-of-two requirements as cuda_team_vector_mask.
template <class VectorLength, class WrappedReducerType>
KOKKOS_INLINE_FUNCTION void cuda_vector_reduce(
    VectorLength vector_length, WrappedReducerType const& wrapped_reducer,
    typename WrappedReducerType::value_type& value) {
  (void)vector_length;
  (void)wrapped_reducer;
  (void)value;

  KOKKOS_IF_ON_DEVICE(
      (if constexpr (!cuda_vector_length_is_one_v<VectorLength>) {
        if (vector_length == 1u) return;

        // Intra vector lane shuffle reduction:
        typename WrappedReducerType::value_type tmp(value);
        typename WrappedReducerType::value_type tmp2 = tmp;

        unsigned mask = cuda_team_vector_mask(vector_length, threadIdx.y);

        for (int i = vector_length; (i >>= 1);) {
          in_place_shfl_down(tmp2, tmp, i, vector_length, mask);
          if ((int)threadIdx.x < i) {
            wrapped_reducer.join(&tmp, &tmp2);
          }
        }

        // Broadcast from root lane to all other lanes.
        // Cannot use "butterfly" algorithm to avoid the broadcast
        // because floating point summation is not associative
        // and thus different threads could have different results.

        in_place_shfl(tmp2, tmp, 0, vector_length, mask);
        value = tmp2;
      }))
}

/**\brief  Team member_type passed to the TeamPolicy closure.
 *
 *  Cuda thread blocks for team closures are dimensioned as:
 *    blockDim.x == number of "vector lanes" per "thread"
 *    blockDim.y == number of "threads" per team
 *    blockDim.z == 1
 */
class CudaTeamMember {
 public:
  using execution_space      = Kokkos::Cuda;
  using scratch_memory_space = execution_space::scratch_memory_space;
  using team_handle          = CudaTeamMember;
  using thread_handle        = ThreadHandleType<team_handle>;

 private:
  mutable void* m_team_reduce;
  scratch_memory_space m_team_shared;
  int m_team_reduce_size;
  int m_league_rank;
  int m_league_size;

 public:
  KOKKOS_INLINE_FUNCTION
  const execution_space::scratch_memory_space& team_shmem() const {
    return m_team_shared.set_team_thread_mode(0, 1, 0);
  }

  KOKKOS_INLINE_FUNCTION
  const execution_space::scratch_memory_space& team_scratch(
      const int& level) const {
    return m_team_shared.set_team_thread_mode(level, 1, 0);
  }

  KOKKOS_INLINE_FUNCTION
  const execution_space::scratch_memory_space& thread_scratch(
      const int& level) const {
    return m_team_shared.set_team_thread_mode(level, team_size(), team_rank());
  }

  KOKKOS_INLINE_FUNCTION int league_rank() const { return m_league_rank; }
  KOKKOS_INLINE_FUNCTION int league_size() const { return m_league_size; }
  KOKKOS_INLINE_FUNCTION int team_rank() const {
    KOKKOS_IF_ON_DEVICE((return threadIdx.y;))
    KOKKOS_IF_ON_HOST((return 0;))
  }

  KOKKOS_INLINE_FUNCTION int team_size() const {
    KOKKOS_IF_ON_DEVICE((return blockDim.y;))
    KOKKOS_IF_ON_HOST((return 1;))
  }

  KOKKOS_INLINE_FUNCTION void team_barrier() const {
    KOKKOS_IF_ON_DEVICE((__syncthreads();))
  }

  //--------------------------------------------------------------------------

  template <class ValueType>
  KOKKOS_INLINE_FUNCTION void team_broadcast(ValueType& val,
                                             const int& thread_id) const {
    (void)val;
    (void)thread_id;
    KOKKOS_IF_ON_DEVICE((
        // Wait for shared data write until all threads arrive here
        __syncthreads();
        if (threadIdx.x == 0u && threadIdx.y == (uint32_t)thread_id) {
          *((ValueType*)m_team_reduce) = val;
        }
        // Wait for shared data read until root thread writes
        __syncthreads();
        val = *((ValueType*)m_team_reduce);))
  }

  template <class Closure, class ValueType>
  KOKKOS_INLINE_FUNCTION void team_broadcast(Closure const& f, ValueType& val,
                                             const int& thread_id) const {
    (void)f;
    (void)val;
    (void)thread_id;
    KOKKOS_IF_ON_DEVICE(
        (f(val);
         // Wait for shared data write until all threads arrive here
         __syncthreads();
         if (threadIdx.x == 0u && threadIdx.y == (uint32_t)thread_id) {
           *((ValueType*)m_team_reduce) = val;
         }
         // Wait for shared data read until root thread writes
         __syncthreads();
         val = *((ValueType*)m_team_reduce);))
  }

  //--------------------------------------------------------------------------
  /**\brief  Reduction across a team
   *
   *  Mapping of teams onto blocks:
   *    blockDim.x  is "vector lanes"
   *    blockDim.y  is team "threads"
   *    blockDim.z  is 1
   *
   *  Requires:
   *    blockDim.x is power two
   *    blockDim.x <= CudaTraits::WarpSize
   */
  template <typename ReducerType>
  KOKKOS_INLINE_FUNCTION std::enable_if_t<is_reducer_v<ReducerType>>
  team_reduce(ReducerType const& reducer) const noexcept {
    team_reduce(reducer, reducer.reference());
  }

  template <typename ReducerType>
  KOKKOS_INLINE_FUNCTION std::enable_if_t<is_reducer_v<ReducerType>>
  team_reduce(ReducerType const& reducer,
              typename ReducerType::value_type& value) const noexcept {
    (void)reducer;
    (void)value;

    KOKKOS_IF_ON_DEVICE((
        typename Impl::FunctorAnalysis<
            Impl::FunctorPatternInterface::REDUCE, TeamPolicy<Cuda>,
            ReducerType, typename ReducerType::value_type>::Reducer
            wrapped_reducer(reducer);

        impl_team_reduce(wrapped_reducer, value); reducer.reference() = value;))
  }

  template <typename WrappedReducerType>
  KOKKOS_INLINE_FUNCTION std::enable_if_t<is_reducer_v<WrappedReducerType>>
  impl_team_reduce(
      WrappedReducerType const& wrapped_reducer,
      typename WrappedReducerType::value_type& value) const noexcept {
    (void)wrapped_reducer;
    (void)value;

    KOKKOS_IF_ON_DEVICE(
        (cuda_intra_block_reduction(value, wrapped_reducer, blockDim.y);))
  }

  //--------------------------------------------------------------------------
  /** \brief  Intra-team exclusive prefix sum with team_rank() ordering
   *          with intra-team non-deterministic ordering accumulation.
   *
   *  The global inter-team accumulation value will, at the end of the
   *  league's parallel execution, be the scan's total.
   *  Parallel execution ordering of the league's teams is non-deterministic.
   *  As such the base value for each team's scan operation is similarly
   *  non-deterministic.
   */
  template <typename Type>
  KOKKOS_INLINE_FUNCTION Type team_scan(const Type& value,
                                        Type* const global_accum) const {
    KOKKOS_IF_ON_DEVICE((
        Type* const base_data = (Type*)m_team_reduce;

        __syncthreads();  // Don't write in to shared data until all threads
                          // have entered this function

        if (0 == threadIdx.y) { base_data[0] = 0; }

        base_data[threadIdx.y + 1] = value;
        Impl::CudaJoinFunctor<Type> cuda_join_functor;
        typename Impl::FunctorAnalysis<
            Impl::FunctorPatternInterface::SCAN, TeamPolicy<Cuda>,
            Impl::CudaJoinFunctor<Type>, Type>::Reducer
            reducer(cuda_join_functor);
        Impl::cuda_intra_block_reduce_scan<true>(reducer, base_data + 1);

        if (global_accum) {
          if (blockDim.y == threadIdx.y + 1) {
            base_data[blockDim.y] =
                atomic_fetch_add(global_accum, base_data[blockDim.y]);
          }
          __syncthreads();  // Wait for atomic
          base_data[threadIdx.y] += base_data[blockDim.y];
        }

        return base_data[threadIdx.y];))

    KOKKOS_IF_ON_HOST(((void)value; (void)global_accum; return Type();))
  }

  /** \brief  Intra-team exclusive prefix sum with team_rank() ordering.
   *
   *  The highest rank thread can compute the reduction total as
   *    reduction_total = dev.team_scan( value ) + value ;
   */
  template <typename Type>
  KOKKOS_INLINE_FUNCTION Type team_scan(const Type& value) const {
    return this->template team_scan<Type>(value, nullptr);
  }

  //----------------------------------------

  template <typename ReducerType>
  KOKKOS_INLINE_FUNCTION static std::enable_if_t<is_reducer_v<ReducerType>>
  vector_reduce(ReducerType const& reducer) {
    vector_reduce(reducer, reducer.reference());
  }

  template <typename ReducerType>
  KOKKOS_INLINE_FUNCTION static std::enable_if_t<is_reducer_v<ReducerType>>
  vector_reduce(ReducerType const& reducer,
                typename ReducerType::value_type& value) {
    (void)reducer;
    (void)value;

    KOKKOS_IF_ON_DEVICE(
        (typename Impl::FunctorAnalysis<
             Impl::FunctorPatternInterface::REDUCE, TeamPolicy<Cuda>,
             ReducerType, typename ReducerType::value_type>::Reducer
             wrapped_reducer(reducer);

         impl_vector_reduce(wrapped_reducer, value);
         reducer.reference() = value;))
  }

  template <typename WrappedReducerType>
  KOKKOS_INLINE_FUNCTION static std::enable_if_t<
      is_reducer_v<WrappedReducerType>>
  impl_vector_reduce(WrappedReducerType const& wrapped_reducer,
                     typename WrappedReducerType::value_type& value) {
    (void)wrapped_reducer;
    (void)value;

    KOKKOS_IF_ON_DEVICE(
        (Impl::cuda_vector_reduce(blockDim.x, wrapped_reducer, value);))
  }

  //----------------------------------------
  // Private for the driver

  KOKKOS_INLINE_FUNCTION
  CudaTeamMember(void* shared, const size_t shared_begin,
                 const size_t shared_size, void* scratch_level_1_ptr,
                 const size_t scratch_level_1_size, const int arg_league_rank,
                 const int arg_league_size)
      : m_team_reduce(shared),
        m_team_shared(static_cast<char*>(shared) + shared_begin, shared_size,
                      scratch_level_1_ptr, scratch_level_1_size),
        m_team_reduce_size(shared_begin),
        m_league_rank(arg_league_rank),
        m_league_size(arg_league_size) {}

 public:
  // Declare to avoid unused private member warnings which are trigger
  // when SFINAE excludes the member function which uses these variables
  // Making another class a friend also surpresses these warnings
  bool impl_avoid_sfinae_warning() const noexcept {
    return m_team_reduce_size > 0 && m_team_reduce != nullptr;
  }
};

/// \brief Team member of a TeamPolicy with StaticVectorLength<VectorLength>.
///
/// A CudaTeamMember whose vector length (blockDim.x) is known at compile
/// time. Operations without an overload for it use the CudaTeamMember ones.
template <int VectorLength>
class CudaStaticVectorTeamMember : public CudaTeamMember {
 public:
  using CudaTeamMember::CudaTeamMember;
};

}  // namespace Impl
}  // namespace Kokkos

//----------------------------------------------------------------------------
//----------------------------------------------------------------------------

namespace Kokkos {
namespace Impl {

template <typename iType>
struct TeamThreadRangeBoundariesStruct<iType, CudaTeamMember> {
  using index_type = iType;
  const CudaTeamMember& member;
  const iType start;
  const iType end;

  KOKKOS_INLINE_FUNCTION
  TeamThreadRangeBoundariesStruct(const CudaTeamMember& arg_thread,
                                  iType arg_count)
      : member(arg_thread), start(0), end(arg_count) {}

  KOKKOS_INLINE_FUNCTION
  TeamThreadRangeBoundariesStruct(const CudaTeamMember& arg_thread,
                                  iType arg_begin, iType arg_end)
      : member(arg_thread), start(arg_begin), end(arg_end) {}
};

template <typename iType>
struct TeamVectorRangeBoundariesStruct<iType, CudaTeamMember> {
  using index_type = iType;
  const CudaTeamMember& member;
  const iType start;
  const iType end;

  KOKKOS_INLINE_FUNCTION
  TeamVectorRangeBoundariesStruct(const CudaTeamMember& arg_thread,
                                  const iType& arg_count)
      : member(arg_thread), start(0), end(arg_count) {}

  KOKKOS_INLINE_FUNCTION
  TeamVectorRangeBoundariesStruct(const CudaTeamMember& arg_thread,
                                  const iType& arg_begin, const iType& arg_end)
      : member(arg_thread), start(arg_begin), end(arg_end) {}
};

/// Operations without an overload for it use the CudaTeamMember range.
/// RangePolicy(team, ...) returns member from space(), so it keeps the
/// member's own type.
template <typename iType, int VectorLength>
struct TeamVectorRangeBoundariesStruct<iType,
                                       CudaStaticVectorTeamMember<VectorLength>>
    : TeamVectorRangeBoundariesStruct<iType, CudaTeamMember> {
  using base_t = TeamVectorRangeBoundariesStruct<iType, CudaTeamMember>;
  const CudaStaticVectorTeamMember<VectorLength>& member;

  KOKKOS_FUNCTION
  TeamVectorRangeBoundariesStruct(
      const CudaStaticVectorTeamMember<VectorLength>& arg_thread,
      const iType& arg_count)
      : base_t(arg_thread, arg_count), member(arg_thread) {}

  KOKKOS_FUNCTION
  TeamVectorRangeBoundariesStruct(
      const CudaStaticVectorTeamMember<VectorLength>& arg_thread,
      const iType& arg_begin, const iType& arg_end)
      : base_t(arg_thread, arg_begin, arg_end), member(arg_thread) {}
};

template <typename iType>
struct ThreadVectorRangeBoundariesStruct<iType, CudaTeamMember> {
  using index_type = iType;
  const index_type start;
  const index_type end;

  KOKKOS_INLINE_FUNCTION
  ThreadVectorRangeBoundariesStruct(const CudaTeamMember, index_type arg_count)
      : start(static_cast<index_type>(0)), end(arg_count) {}

  KOKKOS_INLINE_FUNCTION
  ThreadVectorRangeBoundariesStruct(const CudaTeamMember, index_type arg_begin,
                                    index_type arg_end)
      : start(arg_begin), end(arg_end) {}
};

/// Operations without an overload for it use the CudaTeamMember range.
template <typename iType, int VectorLength>
struct ThreadVectorRangeBoundariesStruct<
    iType, CudaStaticVectorTeamMember<VectorLength>>
    : ThreadVectorRangeBoundariesStruct<iType, CudaTeamMember> {
  using ThreadVectorRangeBoundariesStruct<
      iType, CudaTeamMember>::ThreadVectorRangeBoundariesStruct;
};

}  // namespace Impl

template <typename iType>
KOKKOS_INLINE_FUNCTION
    Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>
    TeamThreadRange(const Impl::CudaTeamMember& thread, iType count) {
  return Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, count);
}

template <typename iType1, typename iType2>
KOKKOS_INLINE_FUNCTION Impl::TeamThreadRangeBoundariesStruct<
    std::common_type_t<iType1, iType2>, Impl::CudaTeamMember>
TeamThreadRange(const Impl::CudaTeamMember& thread, iType1 begin, iType2 end) {
  using iType = std::common_type_t<iType1, iType2>;
  return Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, iType(begin), iType(end));
}

template <typename iType>
KOKKOS_INLINE_FUNCTION
    Impl::TeamVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>
    TeamVectorRange(const Impl::CudaTeamMember& thread, const iType& count) {
  return Impl::TeamVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, count);
}

template <typename iType1, typename iType2>
KOKKOS_INLINE_FUNCTION Impl::TeamVectorRangeBoundariesStruct<
    std::common_type_t<iType1, iType2>, Impl::CudaTeamMember>
TeamVectorRange(const Impl::CudaTeamMember& thread, const iType1& begin,
                const iType2& end) {
  using iType = std::common_type_t<iType1, iType2>;
  return Impl::TeamVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, iType(begin), iType(end));
}

template <typename iType, int VectorLength>
KOKKOS_INLINE_FUNCTION Impl::TeamVectorRangeBoundariesStruct<
    iType, Impl::CudaStaticVectorTeamMember<VectorLength>>
TeamVectorRange(const Impl::CudaStaticVectorTeamMember<VectorLength>& thread,
                const iType& count) {
  return Impl::TeamVectorRangeBoundariesStruct<
      iType, Impl::CudaStaticVectorTeamMember<VectorLength>>(thread, count);
}

template <typename iType1, typename iType2, int VectorLength>
KOKKOS_INLINE_FUNCTION Impl::TeamVectorRangeBoundariesStruct<
    std::common_type_t<iType1, iType2>,
    Impl::CudaStaticVectorTeamMember<VectorLength>>
TeamVectorRange(const Impl::CudaStaticVectorTeamMember<VectorLength>& thread,
                const iType1& begin, const iType2& end) {
  using iType = std::common_type_t<iType1, iType2>;
  return Impl::TeamVectorRangeBoundariesStruct<
      iType, Impl::CudaStaticVectorTeamMember<VectorLength>>(
      thread, iType(begin), iType(end));
}

template <typename iType>
KOKKOS_INLINE_FUNCTION
    Impl::ThreadVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>
    ThreadVectorRange(const Impl::CudaTeamMember& thread, iType count) {
  return Impl::ThreadVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, count);
}

template <typename iType1, typename iType2>
KOKKOS_INLINE_FUNCTION Impl::ThreadVectorRangeBoundariesStruct<
    std::common_type_t<iType1, iType2>, Impl::CudaTeamMember>
ThreadVectorRange(const Impl::CudaTeamMember& thread, iType1 arg_begin,
                  iType2 arg_end) {
  using iType = std::common_type_t<iType1, iType2>;
  return Impl::ThreadVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>(
      thread, iType(arg_begin), iType(arg_end));
}

template <typename iType, int VectorLength>
KOKKOS_INLINE_FUNCTION Impl::ThreadVectorRangeBoundariesStruct<
    iType, Impl::CudaStaticVectorTeamMember<VectorLength>>
ThreadVectorRange(const Impl::CudaStaticVectorTeamMember<VectorLength>& thread,
                  iType count) {
  return Impl::ThreadVectorRangeBoundariesStruct<
      iType, Impl::CudaStaticVectorTeamMember<VectorLength>>(thread, count);
}

template <typename iType1, typename iType2, int VectorLength>
KOKKOS_INLINE_FUNCTION Impl::ThreadVectorRangeBoundariesStruct<
    std::common_type_t<iType1, iType2>,
    Impl::CudaStaticVectorTeamMember<VectorLength>>
ThreadVectorRange(const Impl::CudaStaticVectorTeamMember<VectorLength>& thread,
                  iType1 arg_begin, iType2 arg_end) {
  using iType = std::common_type_t<iType1, iType2>;
  return Impl::ThreadVectorRangeBoundariesStruct<
      iType, Impl::CudaStaticVectorTeamMember<VectorLength>>(
      thread, iType(arg_begin), iType(arg_end));
}

KOKKOS_INLINE_FUNCTION
Impl::ThreadSingleStruct<Impl::CudaTeamMember> PerTeam(
    const Impl::CudaTeamMember& thread) {
  return Impl::ThreadSingleStruct<Impl::CudaTeamMember>(thread);
}

KOKKOS_INLINE_FUNCTION
Impl::VectorSingleStruct<Impl::CudaTeamMember> PerThread(
    const Impl::CudaTeamMember& thread) {
  return Impl::VectorSingleStruct<Impl::CudaTeamMember>(thread);
}

template <int VectorLength>
KOKKOS_INLINE_FUNCTION
    Impl::VectorSingleStruct<Impl::CudaStaticVectorTeamMember<VectorLength>>
    PerThread(const Impl::CudaStaticVectorTeamMember<VectorLength>& thread) {
  return Impl::VectorSingleStruct<
      Impl::CudaStaticVectorTeamMember<VectorLength>>(thread);
}

//----------------------------------------------------------------------------

/** \brief  Inter-thread parallel_for.
 *
 *  Executes closure(iType i) for each i=[0..N).
 *
 * The range [0..N) is mapped to all threads of the the calling thread team.
 * If the closure accepts (thread_handle, iType), the thread handle is passed
 * so the body can use the vector lanes.
 */
template <typename iType, class Closure>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>&
        loop_boundaries,
    const Closure& closure) {
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE((
      using thread_handle_t = Impl::ThreadHandleType<Impl::CudaTeamMember>;

      for (iType i = loop_boundaries.start + threadIdx.y;
           i < loop_boundaries.end; i += blockDim.y) {
        if constexpr (std::is_invocable_v<Closure, iType>) {
          closure(i);
        } else if constexpr (std::is_invocable_v<
                                 Closure, thread_handle_t const&, iType>) {
          closure(thread_handle_t(loop_boundaries.member), i);
        } else {
          static_assert(Kokkos::Impl::always_false<Closure>::value,
                        "Kokkos::parallel_for(TeamThreadRange) closure must be "
                        "invocable with (iType) or (ThreadHandleType, iType)");
        }
      }))
}

//----------------------------------------------------------------------------

/** \brief  Inter-thread parallel_reduce with a reducer.
 *
 *  Executes closure(iType i, ValueType & val) for each i=[0..N)
 *
 *  The range [0..N) is mapped to all threads of the
 *  calling thread team and a summation of val is
 *  performed and put into result.
 *  If the closure accepts (thread_handle, iType, ValueType&), the thread
 *  handle is passed so the body can use the vector lanes.
 */
template <typename iType, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(const Impl::TeamThreadRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember>& loop_boundaries,
                const Closure& closure, const ReducerType& reducer) {
  KOKKOS_IF_ON_DEVICE(
      (using value_type            = typename ReducerType::value_type;
       using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>,
           ReducerType, value_type>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;
       using thread_handle_t = Impl::ThreadHandleType<Impl::CudaTeamMember>;

       wrapped_reducer_type wrapped_reducer(reducer); value_type value;
       wrapped_reducer.init(&value);

       for (iType i = loop_boundaries.start + threadIdx.y;
            i < loop_boundaries.end; i += blockDim.y) {
         if constexpr (std::is_invocable_v<Closure, iType, value_type&>) {
           closure(i, value);
         } else if constexpr (std::is_invocable_v<Closure,
                                                  thread_handle_t const&, iType,
                                                  value_type&>) {
           closure(thread_handle_t(loop_boundaries.member), i, value);
         } else {
           static_assert(
               Kokkos::Impl::always_false<Closure>::value,
               "Kokkos::parallel_reduce(TeamThreadRange) closure must be "
               "invocable with (iType, ValueType&) or "
               "(ThreadHandleType, iType, ValueType&)");
         }
       }

       loop_boundaries.member.impl_team_reduce(wrapped_reducer, value);
       wrapped_reducer.final(&value); reducer.reference() = value;))
  // Avoid bogus warning about reducer value being uninitialized with combined
  // reducers
  KOKKOS_IF_ON_HOST(((void)loop_boundaries; (void)closure;
                     reducer.init(reducer.reference());
                     Kokkos::abort("Should only run on the device!");));
}

/** \brief  Inter-thread parallel_reduce assuming summation.
 *
 *  Executes closure(iType i, ValueType & val) for each i=[0..N)
 *
 *  The range [0..N) is mapped to all threads of the
 *  calling thread team and a summation of val is
 *  performed and put into result.
 *  If the closure accepts (thread_handle, iType, ValueType&), the thread
 *  handle is passed so the body can use the vector lanes.
 */
template <typename iType, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(const Impl::TeamThreadRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember>& loop_boundaries,
                const Closure& closure, ValueType& result) {
  (void)loop_boundaries;
  (void)closure;
  (void)result;

  KOKKOS_IF_ON_DEVICE(
      (using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>, Closure,
           ValueType>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;
       using value_type           = typename wrapped_reducer_type::value_type;
       using thread_handle_t = Impl::ThreadHandleType<Impl::CudaTeamMember>;

       wrapped_reducer_type wrapped_reducer(closure); value_type value{};
       wrapped_reducer.init(&value);

       for (iType i = loop_boundaries.start + threadIdx.y;
            i < loop_boundaries.end; i += blockDim.y) {
         if constexpr (std::is_invocable_v<Closure, iType, value_type&>) {
           closure(i, value);
         } else if constexpr (std::is_invocable_v<Closure,
                                                  thread_handle_t const&, iType,
                                                  value_type&>) {
           closure(thread_handle_t(loop_boundaries.member), i, value);
         } else {
           static_assert(
               Kokkos::Impl::always_false<Closure>::value,
               "Kokkos::parallel_reduce(TeamThreadRange) closure must be "
               "invocable with (iType, ValueType&) or "
               "(ThreadHandleType, iType, ValueType&)");
         }
       }

       loop_boundaries.member.impl_team_reduce(wrapped_reducer, value);
       wrapped_reducer.final(&value); result = value;

       ))
}

namespace Impl {

/// \brief parallel_for(TeamVectorRange) over [start, end): lane threadIdx.x of
///        team thread threadIdx.y runs start + threadIdx.y * vector_length +
///        threadIdx.x, then strides by blockDim.y * vector_length.
///        vector_length is blockDim.x or a CudaStaticVectorLength.
template <class VectorLength, typename iType, class Closure>
KOKKOS_INLINE_FUNCTION void cuda_team_vector_for(VectorLength vector_length,
                                                 iType start, iType end,
                                                 const Closure& closure) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  KOKKOS_IF_ON_DEVICE((
      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        for (iType i = start + threadIdx.y; i < end; i += blockDim.y) {
          closure(i);
        }
      } else {
        for (iType i = start + threadIdx.y * vector_length + threadIdx.x;
             i < end; i += blockDim.y * vector_length) {
          closure(i);
        }
      }))
}

/// \brief Accumulate closure(i, value) over the calling lane's share of
///        [start, end), as in cuda_team_vector_for, then reduce across the
///        vector lanes and the team threads; every lane receives the result.
///        vector_length is blockDim.x or a CudaStaticVectorLength.
template <class VectorLength, typename iType, class Closure,
          class WrappedReducerType>
KOKKOS_INLINE_FUNCTION void cuda_team_vector_reduce(
    VectorLength vector_length, CudaTeamMember const& member, iType start,
    iType end, Closure const& closure,
    WrappedReducerType const& wrapped_reducer,
    typename WrappedReducerType::value_type& value) {
  (void)vector_length;
  (void)member;
  (void)start;
  (void)end;
  (void)closure;
  KOKKOS_IF_ON_DEVICE((
      wrapped_reducer.init(&value);

      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        for (iType i = start + threadIdx.y; i < end; i += blockDim.y) {
          closure(i, value);
        }
      } else {
        for (iType i = start + threadIdx.y * vector_length + threadIdx.x;
             i < end; i += blockDim.y * vector_length) {
          closure(i, value);
        }
      }

      cuda_vector_reduce(vector_length, wrapped_reducer, value);
      member.impl_team_reduce(wrapped_reducer, value);))
}

template <class VectorLength, typename iType, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION void cuda_team_vector_reduce_into_reducer(
    VectorLength vector_length, CudaTeamMember const& member, iType start,
    iType end, Closure const& closure, ReducerType const& reducer) {
  (void)vector_length;
  (void)member;
  (void)start;
  (void)end;
  (void)closure;
  (void)reducer;
  KOKKOS_IF_ON_DEVICE(
      (using value_type            = typename ReducerType::value_type;
       using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>,
           ReducerType, value_type>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;

       wrapped_reducer_type wrapped_reducer(reducer); value_type value;
       cuda_team_vector_reduce(vector_length, member, start, end, closure,
                               wrapped_reducer, value);
       wrapped_reducer.final(&value); reducer.reference() = value;))
}

template <class VectorLength, typename iType, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION void cuda_team_vector_reduce_into_value(
    VectorLength vector_length, CudaTeamMember const& member, iType start,
    iType end, Closure const& closure, ValueType& result) {
  (void)vector_length;
  (void)member;
  (void)start;
  (void)end;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE(
      (using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>, Closure,
           ValueType>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;
       using value_type           = typename wrapped_reducer_type::value_type;

       wrapped_reducer_type wrapped_reducer(closure); value_type value;
       cuda_team_vector_reduce(vector_length, member, start, end, closure,
                               wrapped_reducer, value);
       wrapped_reducer.final(&value); result = value;))
}

}  // namespace Impl

template <typename iType, class Closure>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>&
        loop_boundaries,
    const Closure& closure) {
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_for(blockDim.x, loop_boundaries.start,
                                  loop_boundaries.end, closure);))
}

template <typename iType, int VectorLength, class Closure>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::TeamVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>>& loop_boundaries,
    const Closure& closure) {
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_for(Impl::CudaStaticVectorLength<VectorLength>{},
                                  loop_boundaries.start, loop_boundaries.end,
                                  closure);))
}

template <typename iType, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(const Impl::TeamVectorRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember>& loop_boundaries,
                const Closure& closure, const ReducerType& reducer) {
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_reduce_into_reducer(
           blockDim.x, loop_boundaries.member, loop_boundaries.start,
           loop_boundaries.end, closure, reducer);))
  // Avoid bogus warning about reducer value being uninitialized with combined
  // reducers
  KOKKOS_IF_ON_HOST(((void)loop_boundaries; (void)closure;
                     reducer.init(reducer.reference());
                     Kokkos::abort("Should only run on the device!");));
}

template <typename iType, int VectorLength, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_reduce(
    const Impl::TeamVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>>& loop_boundaries,
    const Closure& closure, const ReducerType& reducer) {
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_reduce_into_reducer(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.member,
           loop_boundaries.start, loop_boundaries.end, closure, reducer);))
  // Avoid bogus warning about reducer value being uninitialized with combined
  // reducers
  KOKKOS_IF_ON_HOST(((void)loop_boundaries; (void)closure;
                     reducer.init(reducer.reference());
                     Kokkos::abort("Should only run on the device!");));
}

template <typename iType, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(const Impl::TeamVectorRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember>& loop_boundaries,
                const Closure& closure, ValueType& result) {
  (void)loop_boundaries;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_reduce_into_value(
           blockDim.x, loop_boundaries.member, loop_boundaries.start,
           loop_boundaries.end, closure, result);))
}

template <typename iType, int VectorLength, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!Kokkos::is_reducer<ValueType>::value>
parallel_reduce(
    const Impl::TeamVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>>& loop_boundaries,
    const Closure& closure, ValueType& result) {
  (void)loop_boundaries;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_team_vector_reduce_into_value(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.member,
           loop_boundaries.start, loop_boundaries.end, closure, result);))
}

//----------------------------------------------------------------------------

namespace Impl {

/// \brief parallel_for(ThreadVectorRange) over [start, end): lane l runs
///        l, l + vector_length, ..., then the vector lanes synchronize.
///        vector_length is blockDim.x or a CudaStaticVectorLength.
template <class VectorLength, typename iType, class Closure>
KOKKOS_INLINE_FUNCTION void cuda_thread_vector_for(VectorLength vector_length,
                                                   iType start, iType end,
                                                   const Closure& closure) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  KOKKOS_IF_ON_DEVICE((
      // unroll 1 for static vector lengths is based on empirical investigation
      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        _Pragma("unroll 1") for (iType i = start; i < end; ++i) { closure(i); }
      } else {
        if constexpr (cuda_vector_length_is_static_v<VectorLength>) {
          _Pragma("unroll 1") for (iType i = start + threadIdx.x; i < end;
                                   i += vector_length) {
            closure(i);
          }
        } else {
          for (iType i = start + threadIdx.x; i < end; i += vector_length) {
            closure(i);
          }
        }

        // Sync up all the threads that were in the vector
        // * Everyone in the vector is actually done when the parallel_for
        //   returns
        // * Any memory modifications made within the lambda are visible to
        //   other threads in the warp
        cuda_team_vector_barrier(vector_length);
      }))
}

}  // namespace Impl

/** \brief  Intra-thread vector parallel_for.
 *
 *  Executes closure(iType i) for each i=[0..N)
 *
 * The range [0..N) is mapped to all vector lanes of the the calling thread.
 */
template <typename iType, class Closure>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::ThreadVectorRangeBoundariesStruct<iType, Impl::CudaTeamMember>&
        loop_boundaries,
    const Closure& closure) {
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_for(blockDim.x, loop_boundaries.start,
                                    loop_boundaries.end, closure);))
}

template <typename iType, int VectorLength, class Closure>
KOKKOS_INLINE_FUNCTION void parallel_for(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>>& loop_boundaries,
    const Closure& closure) {
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_for(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.start,
           loop_boundaries.end, closure);))
}

//----------------------------------------------------------------------------

/** \brief  Intra-thread vector parallel_reduce.
 *
 *  Calls closure(iType i, ValueType & val) for each i=[0..N).
 *
 *  The range [0..N) is mapped to all vector lanes of
 *  the calling thread and a reduction of val is performed using +=
 *  and output into result.
 *
 *  The identity value for the += operator is assumed to be the default
 *  constructed value.
 */
namespace Impl {

/// \brief Accumulate closure(i, value) over the calling lane's share of
///        [start, end), then reduce across the vector lanes; every lane
///        receives the result. vector_length is blockDim.x or a
///        CudaStaticVectorLength.
template <class VectorLength, typename iType, class Closure,
          class WrappedReducerType>
KOKKOS_INLINE_FUNCTION void cuda_thread_vector_reduce(
    VectorLength vector_length, iType start, iType end, Closure const& closure,
    WrappedReducerType const& wrapped_reducer,
    typename WrappedReducerType::value_type& value) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  KOKKOS_IF_ON_DEVICE((
      wrapped_reducer.init(&value);

      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        for (iType i = start; i < end; ++i) {
          closure(i, value);
        }
      } else {
        for (iType i = start + threadIdx.x; i < end; i += vector_length) {
          closure(i, value);
        }
      }

      cuda_vector_reduce(vector_length, wrapped_reducer, value);))
}

template <class VectorLength, typename iType, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION void cuda_thread_vector_reduce_into_reducer(
    VectorLength vector_length, iType start, iType end, Closure const& closure,
    ReducerType const& reducer) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  (void)reducer;
  KOKKOS_IF_ON_DEVICE(
      (using value_type            = typename ReducerType::value_type;
       using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>,
           ReducerType, value_type>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;

       wrapped_reducer_type wrapped_reducer(reducer); value_type value;
       cuda_thread_vector_reduce(vector_length, start, end, closure,
                                 wrapped_reducer, value);
       wrapped_reducer.final(&value); reducer.reference() = value;))
}

template <class VectorLength, typename iType, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION void cuda_thread_vector_reduce_into_value(
    VectorLength vector_length, iType start, iType end, Closure const& closure,
    ValueType& result) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE(
      (using functor_analysis_type = typename Impl::FunctorAnalysis<
           Impl::FunctorPatternInterface::REDUCE,
           TeamPolicy<typename Impl::CudaTeamMember::execution_space>, Closure,
           ValueType>;
       using wrapped_reducer_type = typename functor_analysis_type::Reducer;
       using value_type           = typename wrapped_reducer_type::value_type;

       wrapped_reducer_type wrapped_reducer(closure); value_type value;
       cuda_thread_vector_reduce(vector_length, start, end, closure,
                                 wrapped_reducer, value);
       wrapped_reducer.final(&value); result = value;))
}

}  // namespace Impl

template <typename iType, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<is_reducer<ReducerType>::value>
parallel_reduce(Impl::ThreadVectorRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember> const& loop_boundaries,
                Closure const& closure, ReducerType const& reducer) {
  KOKKOS_IF_ON_DEVICE((Impl::cuda_thread_vector_reduce_into_reducer(
                           blockDim.x, loop_boundaries.start,
                           loop_boundaries.end, closure, reducer);))
  // Avoid bogus warning about reducer value being uninitialized with combined
  // reducers
  KOKKOS_IF_ON_HOST(((void)loop_boundaries; (void)closure;
                     reducer.init(reducer.reference());
                     Kokkos::abort("Should only run on the device!");));
}

template <typename iType, int VectorLength, class Closure, class ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<is_reducer<ReducerType>::value>
parallel_reduce(
    Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>> const&
        loop_boundaries,
    Closure const& closure, ReducerType const& reducer) {
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_reduce_into_reducer(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.start,
           loop_boundaries.end, closure, reducer);))
  // Avoid bogus warning about reducer value being uninitialized with combined
  // reducers
  KOKKOS_IF_ON_HOST(((void)loop_boundaries; (void)closure;
                     reducer.init(reducer.reference());
                     Kokkos::abort("Should only run on the device!");));
}

/** \brief  Intra-thread vector parallel_reduce.
 *
 *  Calls closure(iType i, ValueType & val) for each i=[0..N).
 *
 *  The range [0..N) is mapped to all vector lanes of
 *  the calling thread and a reduction of val is performed using +=
 *  and output into result.
 *
 *  The identity value for the += operator is assumed to be the default
 *  constructed value.
 */
template <typename iType, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!is_reducer<ValueType>::value>
parallel_reduce(Impl::ThreadVectorRangeBoundariesStruct<
                    iType, Impl::CudaTeamMember> const& loop_boundaries,
                Closure const& closure, ValueType& result) {
  (void)loop_boundaries;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE((Impl::cuda_thread_vector_reduce_into_value(
                           blockDim.x, loop_boundaries.start,
                           loop_boundaries.end, closure, result);))
}

template <typename iType, int VectorLength, class Closure, typename ValueType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<!is_reducer<ValueType>::value>
parallel_reduce(
    Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>> const&
        loop_boundaries,
    Closure const& closure, ValueType& result) {
  (void)loop_boundaries;
  (void)closure;
  (void)result;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_reduce_into_value(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.start,
           loop_boundaries.end, closure, result);))
}

//----------------------------------------------------------------------------

/** \brief  Inter-thread parallel exclusive prefix sum.
 *
 *  Executes closure(iType i, ValueType & val, bool final) for each i=[0..N)
 *
 *  The range [0..N) is mapped to each rank in the team (whose global rank is
 *  less than N) and a scan operation is performed. The last call to closure has
 *  final == true.
 *  If the closure accepts (thread_handle, iType, ValueType&, bool), the thread
 *  handle is passed so the body can use the vector lanes.
 */
// This is the same code as in HIP.
template <typename iType, typename FunctorType, typename ValueType>
KOKKOS_INLINE_FUNCTION void parallel_scan(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>&
        loop_bounds,
    const FunctorType& lambda, ValueType& return_val) {
  // Extract ValueType from the Functor
  using functor_value_type = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::SCAN, void, FunctorType,
      void>::value_type;
  static_assert(std::is_same_v<functor_value_type, ValueType>,
                "Non-matching value types of functor and return type");

  using thread_handle_t = Impl::ThreadHandleType<Impl::CudaTeamMember>;

  const auto start     = loop_bounds.start;
  const auto end       = loop_bounds.end;
  auto& member         = loop_bounds.member;
  const auto team_size = member.team_size();
  const auto team_rank = member.team_rank();
  const auto nchunk    = (end - start + team_size - 1) / team_size;
  ValueType accum      = 0;

  auto const invoke = [&](iType i, ValueType& val, bool final_pass) {
    if constexpr (std::is_invocable_v<FunctorType, iType, ValueType&, bool>) {
      lambda(i, val, final_pass);
    } else if constexpr (std::is_invocable_v<FunctorType,
                                             thread_handle_t const&, iType,
                                             ValueType&, bool>) {
      lambda(thread_handle_t(member), i, val, final_pass);
    } else {
      static_assert(Kokkos::Impl::always_false<FunctorType>::value,
                    "Kokkos::parallel_scan(TeamThreadRange) closure must be "
                    "invocable with (iType, ValueType&, bool) or "
                    "(ThreadHandleType, iType, ValueType&, bool)");
    }
  };

  // each team has to process one or more chunks of the prefix scan
  for (iType i = 0; i < nchunk; ++i) {
    auto ii = start + i * team_size + team_rank;
    // local accumulation for this chunk
    ValueType local_accum = 0;
    // user updates value with prefix value
    if (ii < loop_bounds.end) invoke(ii, local_accum, false);
    // perform team scan
    local_accum = member.team_scan(local_accum);
    // add this blocks accum to total accumulation
    ValueType val = accum + local_accum;
    // user updates their data with total accumulation
    if (ii < loop_bounds.end) invoke(ii, val, true);
    // the last value needs to be propogated to next chunk
    if (team_rank == team_size - 1) accum = val;
    // broadcast last value to rest of the team
    member.team_broadcast(accum, team_size - 1);
  }
  return_val = accum;
}

/** \brief  Inter-thread parallel exclusive prefix sum.
 *
 *  Executes closure(iType i, ValueType & val, bool final) for each i=[0..N)
 *
 *  The range [0..N) is mapped to each rank in the team (whose global rank is
 *  less than N) and a scan operation is performed. The last call to closure has
 *  final == true.
 */
template <typename iType, typename FunctorType>
KOKKOS_INLINE_FUNCTION void parallel_scan(
    const Impl::TeamThreadRangeBoundariesStruct<iType, Impl::CudaTeamMember>&
        loop_bounds,
    const FunctorType& lambda) {
  // Extract value_type from functor
  using value_type = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::SCAN, void, FunctorType,
      void>::value_type;

  value_type dummy;
  parallel_scan(loop_bounds, lambda, dummy);
}

//----------------------------------------------------------------------------

/** \brief  Intra-thread vector parallel scan with reducer.
 *
 *  Executes closure(iType i, ValueType & val, bool final) for each i=[0..N)
 *
 *  The range [0..N) is mapped to all vector lanes in the
 *  thread and a scan operation is performed.
 *  The last call to closure has final == true.
 */
namespace Impl {

/// \brief parallel_scan(ThreadVectorRange) over [start, end) with a reducer.
///        vector_length is blockDim.x or a CudaStaticVectorLength; a length
///        of 1 runs serially without shuffles.
template <class VectorLength, typename iType, class Closure,
          typename ReducerType>
KOKKOS_INLINE_FUNCTION void cuda_thread_vector_scan(
    VectorLength vector_length, iType start, iType end, const Closure& closure,
    const ReducerType& reducer) {
  (void)vector_length;
  (void)start;
  (void)end;
  (void)closure;
  (void)reducer;
  KOKKOS_IF_ON_DEVICE((

      using value_type = typename ReducerType::value_type;

      value_type accum;

      reducer.init(accum);

      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        for (iType i = start; i < end; ++i) {
          closure(i, accum, true);
        }
      } else {
        const value_type identity = accum;

        // Loop through boundaries by vector-length chunks
        // must scan at each iteration

        // All thread "lanes" must loop the same number of times.
        // Determine an loop end for all thread "lanes."
        // Requires:
        //   vector_length is power of two and thus
        //     ( end % vector_length ) == ( end & ( vector_length - 1 ) )
        //   1 <= vector_length <= CudaTraits::WarpSize

        const int mask = vector_length - 1;
        const unsigned active_mask =
            cuda_team_vector_mask(vector_length, threadIdx.y);
        const iType rem = (end - start) & mask;  // == (end - start) % length
        const iType padded_end = end + (rem ? vector_length - rem : 0);

        for (iType i = start + threadIdx.x; i < padded_end;
             i += vector_length) {
          value_type val = identity;

          // First acquire per-lane contributions.
          // This sets i's val to i-1's contribution
          // to make the latter in_place_shfl_up an
          // exclusive scan -- the final accumulation
          // of i's val will be included in the second
          // closure call later.
          if (i - 1 < end && threadIdx.x > 0) {
            closure(i - 1, val, false);
          }

          // Bottom up exclusive scan in triangular pattern
          // where each CUDA thread is the root of a reduction tree
          // from the zeroth "lane" to itself.
          //  [t] += [t-1] if t >= 1
          //  [t] += [t-2] if t >= 2
          //  [t] += [t-4] if t >= 4
          //  ...
          //  This differs from the non-reducer overload, where an inclusive
          //  scan was implemented, because in general the binary operator
          //  cannot be inverted and we would not be able to remove the
          //  inclusive contribution by inversion.
          for (int j = 1; j < (int)vector_length; j <<= 1) {
            value_type tmp = identity;
            in_place_shfl_up(tmp, val, j, vector_length, active_mask);
            if (j <= (int)threadIdx.x) {
              reducer.join(val, tmp);
            }
          }

          // Include accumulation
          reducer.join(val, accum);

          // Update i's contribution into the val
          // and add it to accum for next round
          if (i < end) closure(i, val, true);
          in_place_shfl(accum, val, mask, vector_length, active_mask);
        }
      }

      reducer.reference() = accum;

      ))
}

}  // namespace Impl

template <typename iType, class Closure, typename ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_scan(const Impl::ThreadVectorRangeBoundariesStruct<
                  iType, Impl::CudaTeamMember>& loop_boundaries,
              const Closure& closure, const ReducerType& reducer) {
  (void)loop_boundaries;
  (void)closure;
  (void)reducer;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_scan(blockDim.x, loop_boundaries.start,
                                     loop_boundaries.end, closure, reducer);))
}

template <typename iType, int VectorLength, class Closure, typename ReducerType>
KOKKOS_INLINE_FUNCTION std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
parallel_scan(
    const Impl::ThreadVectorRangeBoundariesStruct<
        iType, Impl::CudaStaticVectorTeamMember<VectorLength>>& loop_boundaries,
    const Closure& closure, const ReducerType& reducer) {
  (void)loop_boundaries;
  (void)closure;
  (void)reducer;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_thread_vector_scan(
           Impl::CudaStaticVectorLength<VectorLength>{}, loop_boundaries.start,
           loop_boundaries.end, closure, reducer);))
}

//----------------------------------------------------------------------------

/** \brief  Intra-thread vector parallel exclusive prefix sum.
 *
 *  Executes closure(iType i, ValueType & val, bool final) for each i=[0..N)
 *
 *  The range [0..N) is mapped to all vector lanes in the
 *  thread and a scan operation is performed.
 *  The last call to closure has final == true.
 */
template <typename iType, class TeamMemberType, class Closure>
  requires(std::is_base_of_v<Impl::CudaTeamMember, TeamMemberType>)
KOKKOS_INLINE_FUNCTION void parallel_scan(
    const Impl::ThreadVectorRangeBoundariesStruct<iType, TeamMemberType>&
        loop_boundaries,
    const Closure& closure) {
  using value_type = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::SCAN, void, Closure,
      void>::value_type;
  value_type dummy;
  parallel_scan(loop_boundaries, closure, Kokkos::Sum<value_type>(dummy));
}

/** \brief  Intra-thread vector parallel exclusive prefix sum.
 *
 *  Executes closure(iType i, ValueType & val, bool final) for each i=[0..N)
 *
 *  The range [0..N) is mapped to all vector lanes in the
 *  thread and a scan operation is performed.
 *  The last call to closure has final == true.
 */
template <typename iType, class TeamMemberType, class Closure,
          typename ValueType>
  requires(std::is_base_of_v<Impl::CudaTeamMember, TeamMemberType>)
KOKKOS_INLINE_FUNCTION void parallel_scan(
    const Impl::ThreadVectorRangeBoundariesStruct<iType, TeamMemberType>&
        loop_boundaries,
    const Closure& closure, ValueType& return_val) {
  // Extract ValueType from the Closure
  using closure_value_type = typename Kokkos::Impl::FunctorAnalysis<
      Kokkos::Impl::FunctorPatternInterface::SCAN, void, Closure,
      ValueType>::value_type;
  static_assert(std::is_same_v<closure_value_type, ValueType>,
                "Non-matching value types of closure and return type");

  // Device assigns accum through the reducer but host does not so
  // value-initialize only the host result.
  (void)loop_boundaries;
  (void)closure;
  KOKKOS_IF_ON_DEVICE(
      (ValueType accum;
       parallel_scan(loop_boundaries, closure, Kokkos::Sum<ValueType>(accum));
       return_val = accum;))
  KOKKOS_IF_ON_HOST((return_val = ValueType{};))
}

}  // namespace Kokkos

namespace Kokkos {

namespace Impl {

/// \brief single(PerThread): lambda() runs on one vector lane, then the vector
///        lanes synchronize. vector_length is blockDim.x or a
///        CudaStaticVectorLength.
///
/// The lane is the first one, or for CudaStaticVectorLength<32> the one chosen
/// by cuda_vector_is_elected(). elect.sync is used only for a full warp: over a
/// partial-warp mask it elects one lane per vector.
template <class VectorLength, class FunctorType>
KOKKOS_INLINE_FUNCTION void cuda_vector_single(VectorLength vector_length,
                                               const FunctorType& lambda) {
  (void)vector_length;
  (void)lambda;
  KOKKOS_IF_ON_DEVICE((
      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        lambda();
      } else if constexpr (cuda_vector_length_is_warp_v<VectorLength>) {
        if (cuda_vector_is_elected()) {
          lambda();
        }
        cuda_team_vector_barrier(vector_length);
      } else {
        if (threadIdx.x == 0) {
          lambda();
        }
        cuda_team_vector_barrier(vector_length);
      }))
}

/// \brief single(PerThread) with a value: lambda(val) runs on one vector lane,
///        chosen as for cuda_vector_single(vector_length, lambda), which then
///        broadcasts val to the other lanes.
template <class VectorLength, class FunctorType, class ValueType>
KOKKOS_INLINE_FUNCTION void cuda_vector_single(VectorLength vector_length,
                                               const FunctorType& lambda,
                                               ValueType& val) {
  (void)vector_length;
  (void)lambda;
  (void)val;
  KOKKOS_IF_ON_DEVICE((
      if constexpr (cuda_vector_length_is_one_v<VectorLength>) {
        lambda(val);
      } else if constexpr (cuda_vector_length_is_warp_v<VectorLength>) {
        unsigned leader_lane;
        if (cuda_vector_is_elected(leader_lane)) {
          lambda(val);
        }
        in_place_shfl(val, val, leader_lane, 32u, 0xffffffffu);
      } else {
        if (threadIdx.x == 0) {
          lambda(val);
        }
        unsigned mask = cuda_team_vector_mask(vector_length, threadIdx.y);
        in_place_shfl(val, val, 0, vector_length, mask);
      }))
}

}  // namespace Impl

template <class FunctorType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::VectorSingleStruct<Impl::CudaTeamMember>&,
    const FunctorType& lambda) {
  (void)lambda;
  KOKKOS_IF_ON_DEVICE((Impl::cuda_vector_single(blockDim.x, lambda);))
}

template <int VectorLength, class FunctorType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::VectorSingleStruct<
        Impl::CudaStaticVectorTeamMember<VectorLength>>&,
    const FunctorType& lambda) {
  (void)lambda;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_vector_single(Impl::CudaStaticVectorLength<VectorLength>{},
                                lambda);))
}

template <class FunctorType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::ThreadSingleStruct<Impl::CudaTeamMember>&,
    const FunctorType& lambda) {
  (void)lambda;
  KOKKOS_IF_ON_DEVICE((if (threadIdx.x == 0 && threadIdx.y == 0) { lambda(); }))
  Impl::cuda_team_vector_barrier();
}

template <class FunctorType, class ValueType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::VectorSingleStruct<Impl::CudaTeamMember>&,
    const FunctorType& lambda, ValueType& val) {
  (void)lambda;
  (void)val;
  KOKKOS_IF_ON_DEVICE((Impl::cuda_vector_single(blockDim.x, lambda, val);))
}

template <int VectorLength, class FunctorType, class ValueType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::VectorSingleStruct<
        Impl::CudaStaticVectorTeamMember<VectorLength>>&,
    const FunctorType& lambda, ValueType& val) {
  (void)lambda;
  (void)val;
  KOKKOS_IF_ON_DEVICE(
      (Impl::cuda_vector_single(Impl::CudaStaticVectorLength<VectorLength>{},
                                lambda, val);))
}

template <class FunctorType, class ValueType>
KOKKOS_INLINE_FUNCTION void single(
    const Impl::ThreadSingleStruct<Impl::CudaTeamMember>& single_struct,
    const FunctorType& lambda, ValueType& val) {
  (void)single_struct;
  (void)lambda;
  (void)val;
  KOKKOS_IF_ON_DEVICE(
      (if (threadIdx.x == 0 && threadIdx.y == 0) { lambda(val); }

       single_struct.team_member.team_broadcast(val, 0);))
}

}  // namespace Kokkos

#endif /* defined(KOKKOS_ENABLE_CUDA) */

#endif /* #ifndef KOKKOS_CUDA_TEAM_HPP */
