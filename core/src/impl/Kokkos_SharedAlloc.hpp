// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_SHARED_ALLOC_HPP
#define KOKKOS_SHARED_ALLOC_HPP

#include <Kokkos_Macros.hpp>
#include <Kokkos_Core_fwd.hpp>
#include <impl/Kokkos_Error.hpp>  // Impl::throw_runtime_exception
#include <Kokkos_Atomic.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <iomanip>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace Kokkos {
namespace Impl {

template <class DstMemorySpace, class SrcMemorySpace>
struct MemorySpaceAccess;

// Inheritance hierarchy to manage shared allocations.
// Separates concerns of the lifetime management via reference counting
// (SharedAllocationRecord), the memory ownership
// (ManagedSharedAllocationRecord), and the destruction (for e.g. non
// implicit-lifetime types)(DestroyingSharedAllocationRecord) into different
// classes. RAII is used to track what to do at the end of lifetime.

// Base type that provides reference counting for an allocation including a
// header. Automatically manages lifetime via reference counting, thus destroys
// itself when count reaches 0. Provides access to data, header, and size.
class SharedAllocationRecord;

// Derived class of SharedAllocationRecord that owns
// the memory pointed to by its base class.
// The memory is allocated/deallocated via a MemorySpace.
template <class MemorySpace>
class ManagedSharedAllocationRecord;

// Derived class of ManagedSharedAllocationRecord that knows how to
// destroy objects before deallocating via a functor that can have a state
template <class MemorySpace, class DestroyFunctor>
class DestroyingSharedAllocationRecord;

class SharedAllocationHeader {
 private:
  using Record = SharedAllocationRecord;

#if defined(KOKKOS_ARCH_AMD_GPU)
  static constexpr unsigned maximum_label_length =
      (1u << 8 /* 256 */) - sizeof(Record*);
#else
  static constexpr unsigned maximum_label_length =
      (1u << 7 /* 128 */) - sizeof(Record*);
#endif

  friend class SharedAllocationRecord;
  template <class>
  friend class ManagedSharedAllocationRecord;
  friend void fill_host_accessible_header_info(SharedAllocationRecord*,
                                               SharedAllocationHeader&,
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

void fill_host_accessible_header_info(SharedAllocationRecord*,
                                      SharedAllocationHeader&,
                                      std::string const&);

template <class MemorySpace, class ExecutionSpace>
void initialize_shared_allocation_header(
    SharedAllocationRecord* record, SharedAllocationHeader* allocation_header,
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

class SharedAllocationRecord {
 protected:
#if defined(KOKKOS_ARCH_AMD_GPU)
  static_assert(sizeof(SharedAllocationHeader) == (1u << 8 /* 256 */),
                "sizeof(SharedAllocationHeader) != 256");
#else
  static_assert(sizeof(SharedAllocationHeader) == (1u << 7 /* 128 */),
                "sizeof(SharedAllocationHeader) != 128");
#endif

  SharedAllocationHeader* const m_alloc_ptr;
  size_t const m_alloc_size;
  int m_count;

  SharedAllocationRecord(SharedAllocationHeader* arg_alloc_ptr,
                         size_t arg_alloc_size);

  virtual ~SharedAllocationRecord() = default;

 public:
  SharedAllocationRecord(SharedAllocationRecord&&)                 = delete;
  SharedAllocationRecord(const SharedAllocationRecord&)            = delete;
  SharedAllocationRecord& operator=(SharedAllocationRecord&&)      = delete;
  SharedAllocationRecord& operator=(const SharedAllocationRecord&) = delete;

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
      : m_alloc_ptr(nullptr), m_alloc_size(0), m_count(0) {}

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
};

template <class MemorySpace>
class ManagedSharedAllocationRecord : public SharedAllocationRecord {
 private:
  using record_base_t = SharedAllocationRecord;

 public:
  using derived_t = ManagedSharedAllocationRecord;

 protected:
  MemorySpace m_space;
  std::string m_label;

#ifdef KOKKOS_ENABLE_DEBUG
  inline static std::mutex m_mutex;
  inline static std::vector<derived_t*> m_records;
#endif

  template <class ExecutionSpace>
  ManagedSharedAllocationRecord(ExecutionSpace const& execution_space,
                                MemorySpace const& space,
                                std::string const& label,
                                std::size_t alloc_size)
      : SharedAllocationRecord(
            reinterpret_cast<SharedAllocationHeader*>(space.allocate(
                execution_space, label.c_str(),
                alloc_size + sizeof(SharedAllocationHeader), alloc_size)),
            sizeof(SharedAllocationHeader) + alloc_size),
        m_space(space),
        m_label(label) {
    initialize_shared_allocation_header<MemorySpace>(
        this, this->m_alloc_ptr, execution_space, label, false);
#ifdef KOKKOS_ENABLE_DEBUG
    std::lock_guard<std::mutex> guard(m_mutex);
    m_records.push_back(this);
#endif
  }

  ManagedSharedAllocationRecord(MemorySpace const& space,
                                std::string const& label,
                                std::size_t alloc_size)
      : SharedAllocationRecord(
            reinterpret_cast<SharedAllocationHeader*>(space.allocate(
                label.c_str(), alloc_size + sizeof(SharedAllocationHeader),
                alloc_size)),

            sizeof(SharedAllocationHeader) + alloc_size),
        m_space(space),
        m_label(label) {
    if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
      fill_host_accessible_header_info(this, *this->m_alloc_ptr, label);
    } else {
      typename MemorySpace::execution_space execution_space;
      initialize_shared_allocation_header<MemorySpace>(
          this, this->m_alloc_ptr, execution_space, label, true);
    }
#ifdef KOKKOS_ENABLE_DEBUG
    std::lock_guard<std::mutex> guard(m_mutex);
    m_records.push_back(this);
#endif
  }

 public:
  ManagedSharedAllocationRecord(const ManagedSharedAllocationRecord&) = delete;
  ManagedSharedAllocationRecord(ManagedSharedAllocationRecord&&)      = delete;
  ManagedSharedAllocationRecord& operator=(
      const ManagedSharedAllocationRecord&) = delete;
  ManagedSharedAllocationRecord& operator=(ManagedSharedAllocationRecord&&) =
      delete;

  // NOLINTBEGIN(bugprone-exception-escape)
  virtual ~ManagedSharedAllocationRecord() override {
    auto alloc_ptr  = this->m_alloc_ptr;
    auto alloc_size = this->m_alloc_size;
    m_space.deallocate(m_label.c_str(), alloc_ptr, alloc_size,
                       alloc_size - sizeof(SharedAllocationHeader));
#ifdef KOKKOS_ENABLE_DEBUG
    std::lock_guard<std::mutex> guard(m_mutex);
    m_records.erase(std::remove(m_records.begin(), m_records.end(), this),
                    m_records.end());
#endif
  }
  // NOLINTEND(bugprone-exception-escape)

  static derived_t* allocate(MemorySpace const& space, std::string const& label,
                             size_t alloc_size) {
    return new ManagedSharedAllocationRecord(space, label, alloc_size);
  }

  /**\brief Allocate tracked memory in the space. */
  static void* allocate_tracked(MemorySpace const& space,
                                std::string const& label, size_t alloc_size) {
    if (!alloc_size) return nullptr;

    auto* record = allocate(space, label, alloc_size);
    SharedAllocationRecord::increment(record);
    return record->data();
  }

  /**\brief Deallocate tracked memory in the space. */
  static void deallocate_tracked(void* alloc_ptr) {
    if (alloc_ptr != nullptr) {
      auto* record = get_record(alloc_ptr);
      SharedAllocationRecord::decrement(record);
    }
  }

  /**\brief Reallocate tracked memory in the space.
   * \note The ExecutionSpace template parameter delays the use of the
   * execution-spac:until this function is instantiated.
   */
  template <class ExecutionSpace = typename MemorySpace::execution_space>
  static void* reallocate_tracked(void* alloc_ptr, size_t alloc_size) {
    using record_type = ManagedSharedAllocationRecord;

    record_type* const old_record = get_record(alloc_ptr);
    record_type* const new_record =
        allocate(old_record->m_space, old_record->get_label(), alloc_size);

    Kokkos::Impl::DeepCopy<MemorySpace, MemorySpace>(
        ExecutionSpace{}, new_record->data(), old_record->data(),
        std::min(old_record->size(), new_record->size()));
    Kokkos::fence(std::string("ManagedSharedAllocationRecord<") +
                  MemorySpace::name() +
                  ", void>::reallocate_tracked(): fence after copying data");

    SharedAllocationRecord::increment(new_record);
    SharedAllocationRecord::decrement(old_record);

    return new_record->data();
  }

  static derived_t* get_record(void* alloc_ptr) {
    using record_type = ManagedSharedAllocationRecord;
    using header_type = SharedAllocationHeader;

    header_type const* const allocation_header =
        alloc_ptr ? header_type::get_header(alloc_ptr) : nullptr;

    if constexpr (MemorySpaceAccess<HostSpace, MemorySpace>::accessible) {
      if (!alloc_ptr ||
          allocation_header->m_record->head() != allocation_header) {
        Kokkos::Impl::throw_runtime_exception(
            std::string("Kokkos::Impl::ManagedSharedAllocationRecord<") +
            std::string(MemorySpace::name()) +
            std::string(", void>::get_record ERROR"));
      }

      return static_cast<record_type*>(allocation_header->m_record);
    } else {
      header_type header;
      if (alloc_ptr) {
        typename MemorySpace::execution_space execution_space;
        Kokkos::Impl::DeepCopy<HostSpace, MemorySpace,
                               decltype(execution_space)>(
            execution_space, &header, allocation_header,
            sizeof(SharedAllocationHeader));
        execution_space.fence(
            std::string("ManagedSharedAllocationRecord<") +
            MemorySpace::name() +
            ", void>::get_record(): fence after copying header to HostSpace");
      }

      record_type* const record =
          alloc_ptr ? static_cast<record_type*>(header.m_record) : nullptr;

      if (!alloc_ptr || !record || record->head() != allocation_header) {
        Kokkos::Impl::throw_runtime_exception(
            std::string("Kokkos::Impl::ManagedSharedAllocationRecord<") +
            std::string(MemorySpace::name()) +
            std::string(", void>::get_record ERROR"));
      }

      return record;
    }
  }

  std::string get_label() const override { return m_label; }

  SharedAllocationRecord* find([[maybe_unused]] void* const arg_data_ptr) {
#ifndef KOKKOS_ENABLE_DEBUG
    Kokkos::Impl::throw_runtime_exception(
        std::string("ManagedSharedAllocationRecord<") +
        std::string(MemorySpace::name()) +
        std::string(">.find only works with KOKKOS_ENABLE_DEBUG enabled"));
    return nullptr;
#else
    std::lock_guard<std::mutex> guard(m_mutex);

    // search for the record with this data pointer
    struct is_same_data_ptr {
      void* const data_ptr;

      bool operator()(SharedAllocationRecord* other) {
        return other->data() == data_ptr;
      }
    };

    const auto it = std::find_if(m_records.begin(), m_records.end(),
                                 is_same_data_ptr{arg_data_ptr});

    return it == m_records.end() ? nullptr : *it;
#endif
  }

  virtual void print(std::ostream& stream, bool detail) {
#define KOKKOS_PAD_HEX(ptr) \
  "0x" << std::hex << std::setw(12) << std::setfill('0')

    stream << MemorySpace::name() << " [ " << KOKKOS_PAD_HEX(data()) << " + "
           << std::dec << this->size() << " ] " << get_label() << "\n";
    if (detail) {
      stream << " addr( " << KOKKOS_PAD_HEX(this) << ") extent[ "
             << KOKKOS_PAD_HEX(this->m_alloc_ptr) << " + " << std::dec
             << std::setw(8) << this->size() << " ] count(" << this->use_count()
             << ")\n";
    }
#undef KOKKOS_PAD_HEX
  }

  void print_records([[maybe_unused]] std::ostream& stream,
                     [[maybe_unused]] bool detail = false) {
#ifndef KOKKOS_ENABLE_DEBUG
    Kokkos::Impl::throw_runtime_exception(
        std::string("ManagedSharedAllocationRecord<") +
        std::string(MemorySpace::name()) +
        std::string(
            ">.print_records only works with KOKKOS_ENABLE_DEBUG enabled"));
#else

    std::lock_guard<std::mutex> guard(m_mutex);

    for (ManagedSharedAllocationRecord* record : m_records) {
      record->print(stream, detail);
    }
#endif
  }
};

// AnonymousSpace is used for type-erased reference-counted data.  It
// does not own allocations and consequently has no allocate/deallocate API.
template <>
class ManagedSharedAllocationRecord<Kokkos::AnonymousSpace>
    : public SharedAllocationRecord {};

template <class MemorySpace, class DestroyFunctor>
class DestroyingSharedAllocationRecord final
    : public ManagedSharedAllocationRecord<MemorySpace> {
 private:
  template <typename ExecutionSpace>
  DestroyingSharedAllocationRecord(const ExecutionSpace& execution_space,
                                   const MemorySpace& arg_space,
                                   const std::string& arg_label,
                                   const size_t arg_alloc)
      /*  Allocate user memory as [ SharedAllocationHeader , user_memory ] */
      : ManagedSharedAllocationRecord<MemorySpace>(execution_space, arg_space,
                                                   arg_label, arg_alloc),
        m_destroy() {}

  DestroyingSharedAllocationRecord(const MemorySpace& arg_space,
                                   const std::string& arg_label,
                                   const size_t arg_alloc)
      : ManagedSharedAllocationRecord<MemorySpace>(arg_space, arg_label,
                                                   arg_alloc),
        m_destroy() {}

 public:
  DestroyingSharedAllocationRecord() = delete;
  DestroyingSharedAllocationRecord(const DestroyingSharedAllocationRecord&) =
      delete;
  DestroyingSharedAllocationRecord& operator=(
      const DestroyingSharedAllocationRecord&) = delete;
  ~DestroyingSharedAllocationRecord() override {
    m_destroy.destroy_shared_allocation();
  }

  DestroyFunctor m_destroy;

  void print(std::ostream& stream, bool detail) override {
    ManagedSharedAllocationRecord<MemorySpace>::print(stream, detail);
    if (detail)
      stream << "destruction via functor (" << m_destroy.get_name()
             << ") at addr (" << &m_destroy << ")\n";
  }

  // Allocate with a zero use count.  Incrementing the use count from zero to
  // one inserts the record into the tracking list.  Decrementing the count from
  // one to zero removes from the tracking list and deallocates.
  KOKKOS_INLINE_FUNCTION static DestroyingSharedAllocationRecord* allocate(
      const MemorySpace& arg_space, const std::string& arg_label,
      const size_t arg_alloc) {
    KOKKOS_IF_ON_HOST((return new DestroyingSharedAllocationRecord(
                                  arg_space, arg_label, arg_alloc);))
    KOKKOS_IF_ON_DEVICE(
        ((void)arg_space; (void)arg_label; (void)arg_alloc; return nullptr;))
    KOKKOS_IMPL_UNREACHABLE();
  }

  template <typename ExecutionSpace>
  KOKKOS_INLINE_FUNCTION static DestroyingSharedAllocationRecord* allocate(
      const ExecutionSpace& exec_space, const MemorySpace& arg_space,
      const std::string& arg_label, const size_t arg_alloc) {
    KOKKOS_IF_ON_HOST(
        (return new DestroyingSharedAllocationRecord(exec_space, arg_space,
                                                     arg_label, arg_alloc);))
    KOKKOS_IF_ON_DEVICE(((void)exec_space; (void)arg_space; (void)arg_label;
                         (void)arg_alloc; return nullptr;))
    KOKKOS_IMPL_UNREACHABLE();
  }
};

union SharedAllocationTracker {
 private:
  using Record = SharedAllocationRecord;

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
  constexpr ManagedSharedAllocationRecord<MemorySpace>* get_record()
      const noexcept {
    return (m_record_bits & DO_NOT_DEREF_FLAG)
               ? nullptr
               : static_cast<ManagedSharedAllocationRecord<MemorySpace>*>(
                     m_record);
  }

  std::string get_label() const {
    return (m_record_bits == DO_NOT_DEREF_FLAG)
               ? std::string()
               : reinterpret_cast<SharedAllocationRecord*>(m_record_bits &
                                                           ~DO_NOT_DEREF_FLAG)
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
    KOKKOS_ASSERT((Kokkos::Impl::SharedAllocationRecord::tracking_enabled()));
    Kokkos::Impl::SharedAllocationRecord::tracking_disable();
  }

  SharedAllocationDisableTrackingGuard(
      const SharedAllocationDisableTrackingGuard&) = delete;
  SharedAllocationDisableTrackingGuard(SharedAllocationDisableTrackingGuard&&) =
      delete;

  ~SharedAllocationDisableTrackingGuard() {
    KOKKOS_ASSERT((!Kokkos::Impl::SharedAllocationRecord::tracking_enabled()));
    Kokkos::Impl::SharedAllocationRecord::tracking_enable();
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

} /* namespace Impl */
} /* namespace Kokkos */

#endif
