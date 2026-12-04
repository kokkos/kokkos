// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SHARED_ALLOC_HPP
#define KOKKOS_SHARED_ALLOC_HPP

#include <Kokkos_Macros.hpp>
#include <Kokkos_Core_fwd.hpp>
#include <impl/Kokkos_Error.hpp>  // Impl::throw_runtime_exception
#include <Kokkos_Atomic.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <utility>

namespace Kokkos {
namespace Impl {

template <class DstMemorySpace, class SrcMemorySpace>
struct MemorySpaceAccess;

template <class MemorySpace = void, class DestroyFunctor = void>
class SharedAllocationRecord;

template <class MemorySpace, class DestroyFunctor>
inline void deallocate_via_destroy_functor(SharedAllocationRecord<void, void>*);

template <class MemorySpace>
SharedAllocationRecord<MemorySpace, void>* allocate_shared_allocation_record(
    MemorySpace const&, std::string const&, size_t);

template <class MemorySpace>
void* allocate_tracked_shared_allocation(MemorySpace const&, std::string const&,
                                         size_t);

template <class MemorySpace>
SharedAllocationRecord<MemorySpace, void>* get_shared_allocation_record(void*);

template <class MemorySpace>
void deallocate_tracked_shared_allocation(void*);

template <class MemorySpace>
void deallocate_shared_allocation_record(SharedAllocationRecord<void, void>*);

template <class MemorySpace, class ExecutionSpace>
void* reallocate_tracked_shared_allocation(void*, size_t);

template <class MemorySpace, class ExecutionSpace>
void print_shared_allocation_records(std::ostream&, MemorySpace const&, bool);

class SharedAllocationHeader {
 private:
  using Record = SharedAllocationRecord<void, void>;

#if defined(KOKKOS_ARCH_AMD_GPU)
  static constexpr unsigned maximum_label_length =
      (1u << 8 /* 256 */) - sizeof(Record*);
#else
  static constexpr unsigned maximum_label_length =
      (1u << 7 /* 128 */) - sizeof(Record*);
#endif

  template <class, class>
  friend class SharedAllocationRecord;
  template <class MemorySpace>
  friend SharedAllocationRecord<MemorySpace, void>*
  get_shared_allocation_record(void*);
  template <class MemorySpace, class ExecutionSpace>
  friend void print_shared_allocation_records(std::ostream&, MemorySpace const&,
                                              bool);
  friend void fill_host_accessible_header_info(
      SharedAllocationRecord<void, void>*, SharedAllocationHeader&,
      std::string const&);

  Record* m_record;
  char m_label[maximum_label_length];

 public:
  /* Given user memory get pointer to the header */
  KOKKOS_INLINE_FUNCTION static const SharedAllocationHeader* get_header(
      void const* alloc_ptr) {
    return reinterpret_cast<SharedAllocationHeader const*>(
        static_cast<char const*>(alloc_ptr) - sizeof(SharedAllocationHeader));
  }

  KOKKOS_INLINE_FUNCTION
  const char* label() const { return m_label; }
};

template <class MemorySpace>
SharedAllocationHeader* checked_allocation_with_header(MemorySpace const& space,
                                                       std::string const& label,
                                                       size_t alloc_size) {
  return reinterpret_cast<SharedAllocationHeader*>(space.allocate(
      label.c_str(), alloc_size + sizeof(SharedAllocationHeader), alloc_size));
}

template <class ExecutionSpace, class MemorySpace>
SharedAllocationHeader* checked_allocation_with_header(
    ExecutionSpace const& exec_space, MemorySpace const& space,
    std::string const& label, size_t alloc_size) {
  return reinterpret_cast<SharedAllocationHeader*>(
      space.allocate(exec_space, label.c_str(),
                     alloc_size + sizeof(SharedAllocationHeader), alloc_size));
}

void fill_host_accessible_header_info(SharedAllocationRecord<void, void>*,
                                      SharedAllocationHeader&,
                                      std::string const&);

template <class MemorySpace, class ExecutionSpace>
void initialize_shared_allocation_header(
    SharedAllocationRecord<void, void>* record,
    SharedAllocationHeader* allocation_header,
    ExecutionSpace const& execution_space, std::string const& label,
    bool fence_after_copy) {
  if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
    fill_host_accessible_header_info(record, *allocation_header, label);
  } else {
    SharedAllocationHeader header;
    fill_host_accessible_header_info(record, header, label);

    Kokkos::Impl::DeepCopy<MemorySpace, HostSpace>(
        execution_space, allocation_header, &header,
        sizeof(SharedAllocationHeader));

    if (fence_after_copy) {
      execution_space.fence(
          std::string("SharedAllocationRecord<") + MemorySpace::name() +
          ", void>::SharedAllocationRecord(): fence after copying header "
          "from HostSpace");
    }
  }
}

// Specialization that is the base class.
// Base type that handles all memory-space independent interface
// Manages printing,tracking,sanity,size,pointer access,header, etc.
template <>
class SharedAllocationRecord<void, void> {
 protected:
#if defined(KOKKOS_ARCH_AMD_GPU)
  static_assert(sizeof(SharedAllocationHeader) == (1u << 8 /* 256 */),
                "sizeof(SharedAllocationHeader) != 256");
#else
  static_assert(sizeof(SharedAllocationHeader) == (1u << 7 /* 128 */),
                "sizeof(SharedAllocationHeader) != 128");
#endif

  template <class, class>
  friend class SharedAllocationRecord;
  template <class MemorySpace, class ExecutionSpace>
  friend void print_shared_allocation_records(std::ostream&, MemorySpace const&,
                                              bool);

  using function_type = void (*)(SharedAllocationRecord<void, void>*);

  SharedAllocationHeader* const m_alloc_ptr;
  size_t const m_alloc_size;
  function_type const m_dealloc;
#ifdef KOKKOS_ENABLE_DEBUG
  SharedAllocationRecord* const m_root;
  SharedAllocationRecord* m_prev;
  SharedAllocationRecord* m_next;
#endif
  int m_count;
  std::string m_label;

  SharedAllocationRecord(SharedAllocationRecord&&)                 = delete;
  SharedAllocationRecord(const SharedAllocationRecord&)            = delete;
  SharedAllocationRecord& operator=(SharedAllocationRecord&&)      = delete;
  SharedAllocationRecord& operator=(const SharedAllocationRecord&) = delete;
  virtual ~SharedAllocationRecord()                                = default;

  /**\brief  Construct and insert into 'arg_root' tracking set.
   *         use_count is zero.
   */
  SharedAllocationRecord(
#ifdef KOKKOS_ENABLE_DEBUG
      SharedAllocationRecord* arg_root,
#endif
      SharedAllocationHeader* arg_alloc_ptr, size_t arg_alloc_size,
      function_type arg_dealloc, const std::string& label);
 private:
  static inline thread_local int t_tracking_enabled = 1;

#ifdef KOKKOS_ENABLE_NEXTSILICON
  // FIXME_NEXTSILICON: containment for the TLS read, same rationale as
  // NextSiliconThreadSpaceGuard::host_thread_is_on_device()
  // (Kokkos_NextSilicon_ThreadSpaceGuard.hpp): if `t_tracking_enabled` were
  // read directly inline in tracking_enabled()'s KOKKOS_IF_ON_HOST branch,
  // the underlying TLS-address intrinsic is speculatable and can be hoisted
  // past the host/device split during lowering, executing unconditionally.
  // Keeping the read behind a non-inlined `weak` wrapper makes the call
  // opaque at the use site, so it can't be hoisted out of the branch.
  static __attribute__((weak)) int host_tracking_enabled() {
    return t_tracking_enabled;
  }
#endif

 public:
  virtual std::string get_label() const { return std::string("Unmanaged"); }

#if defined(__EDG__)
#pragma push
#pragma diag_suppress implicit_return_from_non_void_function
#endif
  static KOKKOS_FUNCTION int tracking_enabled() {
#ifdef KOKKOS_ENABLE_NEXTSILICON
    KOKKOS_IF_ON_HOST(return host_tracking_enabled();)
#else
    KOKKOS_IF_ON_HOST(return t_tracking_enabled;)
#endif
    KOKKOS_IF_ON_DEVICE(return 0;)
    KOKKOS_IMPL_UNREACHABLE();
  }
#if defined(__EDG__)
#pragma pop
#endif

  /**\brief A host process thread claims and disables the
   *        shared allocation tracking flag.
   */
  static void tracking_disable() { t_tracking_enabled = 0; }

  /**\brief A host process thread releases and enables the
   *        shared allocation tracking flag.
   */
  static void tracking_enable() { t_tracking_enabled = 1; }

  SharedAllocationRecord()
      : m_alloc_ptr(nullptr),
        m_alloc_size(0),
        m_dealloc(nullptr),
#ifdef KOKKOS_ENABLE_DEBUG
        m_root(this),
        m_prev(this),
        m_next(this),
#endif
        m_count(0) {
  }

  static constexpr unsigned maximum_label_length =
      SharedAllocationHeader::maximum_label_length;

  KOKKOS_FUNCTION
  const SharedAllocationHeader* head() const { return m_alloc_ptr; }

  /* User's memory begins at the end of the header */
  KOKKOS_FUNCTION
  void* data() const { return static_cast<void*>(m_alloc_ptr + 1); }

  /* User's memory begins at the end of the header */
  size_t size() const { return m_alloc_size - sizeof(SharedAllocationHeader); }

  int use_count() const { return Kokkos::atomic_load(&m_count); }

  /* Increment use count */
  static void increment(SharedAllocationRecord*);

  /* Decrement use count. If 1->0 then remove from the tracking list and invoke
   * m_dealloc */
  static SharedAllocationRecord* decrement(SharedAllocationRecord*);

  /* Given a root record and data pointer find the record */
  static SharedAllocationRecord* find(SharedAllocationRecord* const,
                                      void* const);

  /*  Sanity check for the whole set of records to which the input record
   * belongs. Locks the set's insert/erase operations until the sanity check is
   * complete.
   */
  static bool is_sane(SharedAllocationRecord*);

  /*  Print host-accessible records */
  static void print_host_accessible_records(
      std::ostream&, const char* const space_name,
      const SharedAllocationRecord* const root, const bool detail);
};

// Template specialization for ordinary MemorySpaces without special destroy
// functor Handles allocation and deallocation for all MemorySpaces that behave
// ordinarily via forwarding to free functions. Inherits general interface from
// ShareAllocationRecord<void,void>
template <class MemorySpace>
class SharedAllocationRecord<MemorySpace, void>
    : public SharedAllocationRecord<void, void> {
 private:
  using record_base_t = SharedAllocationRecord<void, void>;

  template <class, class>
  friend void* reallocate_tracked_shared_allocation(void*, size_t);
  template <class MemorySpaceT, class ExecutionSpace>
  friend void print_shared_allocation_records(std::ostream&,
                                              MemorySpaceT const&, bool);

 protected:
  MemorySpace m_space;

#ifdef KOKKOS_ENABLE_DEBUG
  inline static record_base_t s_root_record;
#endif

 public:
  using derived_t = SharedAllocationRecord<MemorySpace, void>;

  SharedAllocationRecord(const SharedAllocationRecord&)            = delete;
  SharedAllocationRecord(SharedAllocationRecord&&)                 = delete;
  SharedAllocationRecord& operator=(const SharedAllocationRecord&) = delete;
  SharedAllocationRecord& operator=(SharedAllocationRecord&&)      = delete;

  template <class ExecutionSpace>
  SharedAllocationRecord(
      ExecutionSpace const& execution_space, MemorySpace const& space,
      std::string const& label, std::size_t alloc_size,
      SharedAllocationRecord<void, void>::function_type dealloc =
          &deallocate_shared_allocation_record<MemorySpace>)
      : SharedAllocationRecord<void, void>(
#ifdef KOKKOS_ENABLE_DEBUG
            &s_root_record,
#endif
            checked_allocation_with_header(execution_space, space, label,
                                           alloc_size),
            sizeof(SharedAllocationHeader) + alloc_size, dealloc, label),
        m_space(space) {
    initialize_shared_allocation_header<MemorySpace>(
        this, this->m_alloc_ptr, execution_space, label, false);
  }

  SharedAllocationRecord(
      MemorySpace const& space, std::string const& label,
      std::size_t alloc_size,
      SharedAllocationRecord<void, void>::function_type dealloc =
          &deallocate_shared_allocation_record<MemorySpace>)
      : SharedAllocationRecord<void, void>(
#ifdef KOKKOS_ENABLE_DEBUG
            &s_root_record,
#endif
            checked_allocation_with_header(space, label, alloc_size),
            sizeof(SharedAllocationHeader) + alloc_size, dealloc, label),
        m_space(space) {
    if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
      fill_host_accessible_header_info(this, *this->m_alloc_ptr, label);
    } else {
      typename MemorySpace::execution_space execution_space;
      initialize_shared_allocation_header<MemorySpace>(
          this, this->m_alloc_ptr, execution_space, label, true);
    }
  }

  // NOLINTBEGIN(bugprone-exception-escape)
  ~SharedAllocationRecord() override {
    auto alloc_ptr  = this->m_alloc_ptr;
    auto alloc_size = this->m_alloc_size;
    auto label      = this->m_label;
    m_space.deallocate(label.c_str(), alloc_ptr, alloc_size,
                       alloc_size - sizeof(SharedAllocationHeader));
  }
  // NOLINTEND(bugprone-exception-escape)

  static derived_t* allocate(MemorySpace const& space, std::string const& label,
                             size_t alloc_size) {
    return allocate_shared_allocation_record<MemorySpace>(space, label,
                                                          alloc_size);
  }

  /**\brief Allocate tracked memory in the space. */
  static void* allocate_tracked(MemorySpace const& space,
                                std::string const& label, size_t alloc_size) {
    return allocate_tracked_shared_allocation<MemorySpace>(space, label,
                                                           alloc_size);
  }

  /**\brief Deallocate tracked memory in the space. */
  static void deallocate_tracked(void* alloc_ptr) {
    deallocate_tracked_shared_allocation<MemorySpace>(alloc_ptr);
  }

  /**\brief Reallocate tracked memory in the space.
   * \note The ExecutionSpace template parameter delays the use of the
   * execution-space type until this function is instantiated.
   */
  template <class ExecutionSpace = typename MemorySpace::execution_space>
  static void* reallocate_tracked(void* alloc_ptr, size_t alloc_size) {
    return reallocate_tracked_shared_allocation<MemorySpace, ExecutionSpace>(
        alloc_ptr, alloc_size);
  }

  static derived_t* get_record(void* alloc_ptr) {
    return get_shared_allocation_record<MemorySpace>(alloc_ptr);
  }

  std::string get_label() const override { return this->m_label; }

  /**\brief Print tracked records for this memory space. */
  template <class ExecutionSpace = Kokkos::DefaultHostExecutionSpace>
  static void print_records(std::ostream& stream, MemorySpace const& space,
                            bool detail = false) {
    print_shared_allocation_records<MemorySpace, ExecutionSpace>(stream, space,
                                                                 detail);
  }
};

// AnonymousSpace is used for type-erased reference-counted data handles.  It
// does not own allocations and consequently has no allocate/deallocate API.
template <>
class SharedAllocationRecord<Kokkos::AnonymousSpace, void>
    : public SharedAllocationRecord<void, void> {};

template <class MemorySpace, class DestroyFunctor>
class SharedAllocationRecord
    : public SharedAllocationRecord<MemorySpace, void> {
 private:
  template <typename ExecutionSpace>
  SharedAllocationRecord(const ExecutionSpace& execution_space,
                         const MemorySpace& arg_space,
                         const std::string& arg_label, const size_t arg_alloc)
      /*  Allocate user memory as [ SharedAllocationHeader , user_memory ] */
      : SharedAllocationRecord<MemorySpace, void>(
            execution_space, arg_space, arg_label, arg_alloc,
            &deallocate_via_destroy_functor<MemorySpace, DestroyFunctor>),
        m_destroy() {}

  SharedAllocationRecord(const MemorySpace& arg_space,
                         const std::string& arg_label, const size_t arg_alloc)
      /*  Allocate user memory as [ SharedAllocationHeader , user_memory ] */
      : SharedAllocationRecord<MemorySpace, void>(
            arg_space, arg_label, arg_alloc,
            &deallocate_via_destroy_functor<MemorySpace, DestroyFunctor>),
        m_destroy() {}

 public:
  SharedAllocationRecord()                                         = delete;
  SharedAllocationRecord(const SharedAllocationRecord&)            = delete;
  SharedAllocationRecord& operator=(const SharedAllocationRecord&) = delete;
  ~SharedAllocationRecord()                                        = default;

  DestroyFunctor m_destroy;

  // Allocate with a zero use count.  Incrementing the use count from zero to
  // one inserts the record into the tracking list.  Decrementing the count from
  // one to zero removes from the tracking list and deallocates.
  KOKKOS_INLINE_FUNCTION static SharedAllocationRecord* allocate(
      const MemorySpace& arg_space, const std::string& arg_label,
      const size_t arg_alloc) {
    KOKKOS_IF_ON_HOST(
        (return new SharedAllocationRecord(arg_space, arg_label, arg_alloc);))
    KOKKOS_IF_ON_DEVICE(
        ((void)arg_space; (void)arg_label; (void)arg_alloc; return nullptr;))
    KOKKOS_IMPL_UNREACHABLE();
  }

  template <typename ExecutionSpace>
  KOKKOS_INLINE_FUNCTION static SharedAllocationRecord* allocate(
      const ExecutionSpace& exec_space, const MemorySpace& arg_space,
      const std::string& arg_label, const size_t arg_alloc) {
    KOKKOS_IF_ON_HOST(
        (return new SharedAllocationRecord(exec_space, arg_space, arg_label,
                                           arg_alloc);))
    KOKKOS_IF_ON_DEVICE(((void)exec_space; (void)arg_space; (void)arg_label;
                         (void)arg_alloc; return nullptr;))
    KOKKOS_IMPL_UNREACHABLE();
  }
};

union SharedAllocationTracker {
 private:
  using Record = SharedAllocationRecord<void, void>;

  enum : uintptr_t { DO_NOT_DEREF_FLAG = 0x01ul };

  // The allocation record resides in Host memory space
  uintptr_t m_record_bits;
  Record* m_record;

 public:
  // Use macros instead of inline functions to reduce
  // pressure on compiler optimization by reducing
  // number of symbols and inline functions.

#ifdef KOKKOS_ENABLE_IMPL_REF_COUNT_BRANCH_UNLIKELY
#define KOKKOS_IMPL_BRANCH_PROB [[unlikely]]
#else
#define KOKKOS_IMPL_BRANCH_PROB
#endif

#define KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT \
  KOKKOS_IF_ON_HOST(                                    \
      (if (!(m_record_bits & DO_NOT_DEREF_FLAG))        \
           KOKKOS_IMPL_BRANCH_PROB { Record::increment(m_record); }))

#define KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT \
  KOKKOS_IF_ON_HOST(                                    \
      (if (!(m_record_bits & DO_NOT_DEREF_FLAG))        \
           KOKKOS_IMPL_BRANCH_PROB { Record::decrement(m_record); }))

#define KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS(rhs,               \
                                                        override_tracking) \
  (((!override_tracking) || (rhs.m_record_bits & DO_NOT_DEREF_FLAG) ||     \
    (!Record::tracking_enabled()))                                         \
       ? rhs.m_record_bits | DO_NOT_DEREF_FLAG                             \
       : rhs.m_record_bits)

  /** \brief  Assign a specialized record */
  inline void assign_allocated_record_to_uninitialized(Record* arg_record) {
    if (arg_record) {
      Record::increment(m_record = arg_record);
    } else {
      m_record_bits = DO_NOT_DEREF_FLAG;
    }
  }

  template <class MemorySpace>
  constexpr SharedAllocationRecord<MemorySpace, void>* get_record()
      const noexcept {
    return (m_record_bits & DO_NOT_DEREF_FLAG)
               ? nullptr
               : static_cast<SharedAllocationRecord<MemorySpace, void>*>(
                     m_record);
  }

  template <class MemorySpace>
  std::string get_label() const {
    return (m_record_bits == DO_NOT_DEREF_FLAG)
               ? std::string()
               : reinterpret_cast<SharedAllocationRecord<MemorySpace, void>*>(
                     m_record_bits & ~DO_NOT_DEREF_FLAG)
                     ->get_label();
  }

  KOKKOS_INLINE_FUNCTION
  int use_count() const {
    KOKKOS_IF_ON_HOST((Record* const tmp = reinterpret_cast<Record*>(
                           m_record_bits & ~DO_NOT_DEREF_FLAG);
                       return (tmp ? tmp->use_count() : 0);))

    KOKKOS_IF_ON_DEVICE((return 0;))
    KOKKOS_IMPL_UNREACHABLE();
  }

  KOKKOS_INLINE_FUNCTION bool has_record() const {
    return (m_record_bits & (~DO_NOT_DEREF_FLAG)) != 0;
  }

  KOKKOS_FORCEINLINE_FUNCTION
  void clear() {
    // If this is tracking then must decrement
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    // Reset to default constructed value.
    m_record_bits = DO_NOT_DEREF_FLAG;
  }

  // Copy:
  KOKKOS_FORCEINLINE_FUNCTION
  // NOLINTNEXTLINE(bugprone-exception-escape)
  ~SharedAllocationTracker(){KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT}

  KOKKOS_FORCEINLINE_FUNCTION
#if defined(KOKKOS_COMPILER_NVCC) || !defined(KOKKOS_COMPILER_GNU) || \
    (KOKKOS_COMPILER_GNU < 1220) || (KOKKOS_COMPILER_GNU > 1250)
      // FIXME_GCC: The ViewSupport test fails with gcc 12.2-12.5
      // because this constructor is optimized out, which leads to a nullptr
      // dereference. Removing the constexpr fixes the issue but nvcc complains,
      // so we keep the constexpr but only when using anything other than those
      // four faulty gcc versions.
      constexpr
#endif
      SharedAllocationTracker()
      : m_record_bits(DO_NOT_DEREF_FLAG) {
  }

  // Move:

  KOKKOS_FORCEINLINE_FUNCTION
  SharedAllocationTracker(SharedAllocationTracker&& rhs) noexcept
      : m_record_bits(rhs.m_record_bits) {
    rhs.m_record_bits = DO_NOT_DEREF_FLAG;
  }

  KOKKOS_FORCEINLINE_FUNCTION
  // NOLINTNEXTLINE(bugprone-exception-escape)
  SharedAllocationTracker& operator=(SharedAllocationTracker&& rhs) {
    if (&rhs == this) return *this;
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    this->m_record_bits = rhs.m_record_bits;
    rhs.m_record_bits   = DO_NOT_DEREF_FLAG;
    return *this;
  }

  // Copy:

  KOKKOS_FORCEINLINE_FUNCTION
  SharedAllocationTracker(const SharedAllocationTracker& rhs)
      : m_record_bits(KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS(
            rhs, true)){KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT}

        /** \brief  Copy construction may disable tracking. */
        KOKKOS_FORCEINLINE_FUNCTION SharedAllocationTracker(
            const SharedAllocationTracker& rhs, const bool enable_tracking)
      : m_record_bits(KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS(
            rhs,
            enable_tracking)){KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT}

        KOKKOS_FORCEINLINE_FUNCTION SharedAllocationTracker
        &
        operator=(const SharedAllocationTracker& rhs) {
    if (&rhs == this) return *this;
    // If this is tracking then must decrement
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    m_record_bits = KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS(rhs, true);
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT
    return *this;
  }

  /*  The following functions (assign_direct and assign_force_disable)
   *  are the result of deconstructing the
   *  KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS macro.  This
   *  allows the caller to do the check for tracking enabled and managed
   *  apart from the assignment of the record because the tracking
   *  enabled / managed question may be important for other tasks as well
   */

  /** \brief  Copy assignment without the carry bits logic
   *         This assumes that externally defined tracking is explicitly enabled
   */
  KOKKOS_FORCEINLINE_FUNCTION
  void assign_direct(const SharedAllocationTracker& rhs) {
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    m_record_bits = rhs.m_record_bits;
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT
  }

  /** \brief  Copy assignment without the increment
   *         we cannot assume that current record is unmanaged
   *         but with externally defined tracking explicitly disabled
   *         we can go straight to the do not deref flag     */
  KOKKOS_FORCEINLINE_FUNCTION
  void assign_force_disable(const SharedAllocationTracker& rhs) {
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    m_record_bits = rhs.m_record_bits | DO_NOT_DEREF_FLAG;
  }

  // report if record is tracking or not
  KOKKOS_FORCEINLINE_FUNCTION
  bool tracking_enabled() { return (!(m_record_bits & DO_NOT_DEREF_FLAG)); }

  /** \brief  Copy assignment may disable tracking */
  KOKKOS_FORCEINLINE_FUNCTION
  void assign(const SharedAllocationTracker& rhs, const bool enable_tracking) {
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
    m_record_bits =
        KOKKOS_IMPL_SHARED_ALLOCATION_CARRY_RECORD_BITS(rhs, enable_tracking);
    KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT
  }

#undef KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_INCREMENT
#undef KOKKOS_IMPL_SHARED_ALLOCATION_TRACKER_DECREMENT
#undef KOKKOS_IMPL_BRANCH_PROB
};

struct SharedAllocationDisableTrackingGuard {
  SharedAllocationDisableTrackingGuard() {
    KOKKOS_ASSERT(
        (Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_enabled()));
    Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_disable();
  }

  SharedAllocationDisableTrackingGuard(
      const SharedAllocationDisableTrackingGuard&) = delete;
  SharedAllocationDisableTrackingGuard(SharedAllocationDisableTrackingGuard&&) =
      delete;

  ~SharedAllocationDisableTrackingGuard() {
    KOKKOS_ASSERT((
        !Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_enabled()));
    Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_enable();
  }
  // clang-format off
  // The old version of clang format we use is particularly egregious here
  SharedAllocationDisableTrackingGuard& operator=(
      const SharedAllocationDisableTrackingGuard&) = delete;
  SharedAllocationDisableTrackingGuard& operator=(
      SharedAllocationDisableTrackingGuard&&) = delete;
  // clang-format on
};

template <class FunctorType, class... Args>
inline FunctorType construct_with_shared_allocation_tracking_disabled(
    Args&&... args) {
  [[maybe_unused]] auto guard = SharedAllocationDisableTrackingGuard{};
  return {std::forward<Args>(args)...};
}

// Implementation of free functions for reuse in specializations of
// SharedAllocationRecord

template <class MemorySpace, class DestroyFunctor>
inline void deallocate_via_destroy_functor(
    SharedAllocationRecord<void, void>* record_ptr) {
  using base_type = SharedAllocationRecord<MemorySpace, void>;
  using this_type = SharedAllocationRecord<MemorySpace, DestroyFunctor>;

  this_type* const ptr =
      static_cast<this_type*>(static_cast<base_type*>(record_ptr));

  ptr->m_destroy.destroy_shared_allocation();

  delete ptr;
}

template <class MemorySpace>
SharedAllocationRecord<MemorySpace, void>* allocate_shared_allocation_record(
    MemorySpace const& space, std::string const& label, size_t alloc_size) {
  return new SharedAllocationRecord<MemorySpace, void>(space, label,
                                                       alloc_size);
}

template <class MemorySpace>
void* allocate_tracked_shared_allocation(MemorySpace const& space,
                                         std::string const& label,
                                         size_t alloc_size) {
  if (!alloc_size) return nullptr;

  auto* record =
      allocate_shared_allocation_record<MemorySpace>(space, label, alloc_size);
  SharedAllocationRecord<void, void>::increment(record);
  return record->data();
}

template <class MemorySpace>
SharedAllocationRecord<MemorySpace, void>* get_shared_allocation_record(
    void* alloc_ptr) {
  using record_type = SharedAllocationRecord<MemorySpace, void>;
  using header_type = SharedAllocationHeader;

  header_type const* const allocation_header =
      alloc_ptr ? header_type::get_header(alloc_ptr) : nullptr;

  if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
    if (!alloc_ptr ||
        allocation_header->m_record->head() != allocation_header) {
      Kokkos::Impl::throw_runtime_exception(
          std::string("Kokkos::Impl::SharedAllocationRecord<") +
          std::string(MemorySpace::name()) +
          std::string(", void>::get_record ERROR"));
    }

    return static_cast<record_type*>(allocation_header->m_record);
  } else {
    header_type header;
    if (alloc_ptr) {
      typename MemorySpace::execution_space execution_space;
      Kokkos::Impl::DeepCopy<HostSpace, MemorySpace, decltype(execution_space)>(
          execution_space, &header, allocation_header,
          sizeof(SharedAllocationHeader));
      execution_space.fence(
          std::string("SharedAllocationRecord<") + MemorySpace::name() +
          ", void>::get_record(): fence after copying header to HostSpace");
    }

    record_type* const record =
        alloc_ptr ? static_cast<record_type*>(header.m_record) : nullptr;

    if (!alloc_ptr || !record || record->head() != allocation_header) {
      Kokkos::Impl::throw_runtime_exception(
          std::string("Kokkos::Impl::SharedAllocationRecord<") +
          std::string(MemorySpace::name()) +
          std::string(", void>::get_record ERROR"));
    }

    return record;
  }
}

template <class MemorySpace>
void deallocate_tracked_shared_allocation(void* alloc_ptr) {
  if (alloc_ptr != nullptr) {
    auto* record = get_shared_allocation_record<MemorySpace>(alloc_ptr);
    SharedAllocationRecord<void, void>::decrement(record);
  }
}

template <class MemorySpace>
inline void deallocate_shared_allocation_record(
    SharedAllocationRecord<void, void>* record_ptr) {
  delete static_cast<SharedAllocationRecord<MemorySpace, void>*>(record_ptr);
}

template <class MemorySpace, class ExecutionSpace>
void* reallocate_tracked_shared_allocation(void* alloc_ptr, size_t alloc_size) {
  using record_type = SharedAllocationRecord<MemorySpace, void>;

  record_type* const old_record =
      get_shared_allocation_record<MemorySpace>(alloc_ptr);
  record_type* const new_record =
      allocate_shared_allocation_record<MemorySpace>(
          old_record->m_space, old_record->get_label(), alloc_size);

  Kokkos::Impl::DeepCopy<MemorySpace, MemorySpace>(
      ExecutionSpace{}, new_record->data(), old_record->data(),
      std::min(old_record->size(), new_record->size()));
  Kokkos::fence(std::string("SharedAllocationRecord<") + MemorySpace::name() +
                ", void>::reallocate_tracked(): fence after copying data");

  SharedAllocationRecord<void, void>::increment(new_record);
  SharedAllocationRecord<void, void>::decrement(old_record);

  return new_record->data();
}

template <class MemorySpace, class ExecutionSpace>
void print_shared_allocation_records([[maybe_unused]] std::ostream& stream,
                                     MemorySpace const&,
                                     [[maybe_unused]] bool detail) {
#ifdef KOKKOS_ENABLE_DEBUG
  if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
    SharedAllocationRecord<void, void>::print_host_accessible_records(
        stream, MemorySpace::name(),
        &SharedAllocationRecord<MemorySpace, void>::s_root_record, detail);
  } else {
    SharedAllocationRecord<void, void>* record =
        &SharedAllocationRecord<MemorySpace, void>::s_root_record;

    char buffer[256];
    SharedAllocationHeader header;

    if (detail) {
      do {
        if (record->m_alloc_ptr) {
          Kokkos::Impl::DeepCopy<HostSpace, MemorySpace, ExecutionSpace>(
              ExecutionSpace{}, &header, record->m_alloc_ptr,
              sizeof(SharedAllocationHeader));
          Kokkos::fence(
              "SharedAllocationRecord::print_records(): fence after copying "
              "header to HostSpace");
        } else {
          header.m_label[0] = 0;
        }

        // Formatting dependent on sizeof(uintptr_t)
        const char* format_string;

        if (sizeof(uintptr_t) == sizeof(unsigned long)) {
          format_string =
              "%s addr( 0x%.12lx ) list( 0x%.12lx 0x%.12lx ) extent[ "
              "0x%.12lx + %.8ld ] count(%d) dealloc(0x%.12lx) %s\n";
        } else if (sizeof(uintptr_t) == sizeof(unsigned long long)) {
          format_string =
              "%s addr( 0x%.12llx ) list( 0x%.12llx 0x%.12llx ) extent[ "
              "0x%.12llx + %.8ld ] count(%d) dealloc(0x%.12llx) %s\n";
        }

        std::snprintf(
            buffer, 256, format_string, MemorySpace::execution_space::name(),
            reinterpret_cast<uintptr_t>(record),
            reinterpret_cast<uintptr_t>(record->m_prev),
            reinterpret_cast<uintptr_t>(record->m_next),
            reinterpret_cast<uintptr_t>(record->m_alloc_ptr),
            record->m_alloc_size, record->m_count,
            reinterpret_cast<uintptr_t>(record->m_dealloc), header.m_label);
        stream << buffer;
        record = record->m_next;
      } while (record !=
               &SharedAllocationRecord<MemorySpace, void>::s_root_record);
    } else {
      do {
        if (record->m_alloc_ptr) {
          Kokkos::Impl::DeepCopy<HostSpace, MemorySpace, ExecutionSpace>(
              ExecutionSpace{}, &header, record->m_alloc_ptr,
              sizeof(SharedAllocationHeader));
          Kokkos::fence(
              "SharedAllocationRecord::print_records(): fence after copying "
              "header to HostSpace");

          // Formatting dependent on sizeof(uintptr_t)
          const char* format_string;

          if (sizeof(uintptr_t) == sizeof(unsigned long)) {
            format_string = "%s [ 0x%.12lx + %ld ] %s\n";
          } else if (sizeof(uintptr_t) == sizeof(unsigned long long)) {
            format_string = "%s [ 0x%.12llx + %ld ] %s\n";
          }

          std::snprintf(buffer, 256, format_string,
                        MemorySpace::execution_space::name(),
                        reinterpret_cast<uintptr_t>(record->data()),
                        record->size(), header.m_label);
        } else {
          std::snprintf(buffer, 256, "%s [ 0 + 0 ]\n",
                        MemorySpace::execution_space::name());
        }
        stream << buffer;
        record = record->m_next;
      } while (record !=
               &SharedAllocationRecord<MemorySpace, void>::s_root_record);
    }
  }
#else
  Kokkos::Impl::throw_runtime_exception(
      std::string("SharedAllocationHeader<") +
      std::string(MemorySpace::name()) +
      std::string(
          ">::print_records only works with KOKKOS_ENABLE_DEBUG enabled"));
#endif
}
} /* namespace Impl */
} /* namespace Kokkos */

#endif
