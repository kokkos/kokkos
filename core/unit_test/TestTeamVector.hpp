// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <Kokkos_Macros.hpp>
#ifdef KOKKOS_ENABLE_EXPERIMENTAL_CXX20_MODULES
import kokkos.core;
#else
#include <Kokkos_Core.hpp>
#endif

#include <Kokkos_Timer.hpp>
#include <Kokkos_TypeInfo.hpp>
#include <iostream>
#include <cstdlib>
#include <cstdint>
#include <cinttypes>
#include <iterator>
#include <utility>
#include <TestNonTrivialScalarTypes.hpp>

namespace TestTeamVector {

template <typename Scalar, class ExecutionSpace>
struct functor_team_for {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_team_for(Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_int =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_int::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    using size_type           = typename shmem_space::size_type;
    const size_type shmemSize = team.team_size() * 13;
    shared_int values         = shared_int(team.team_shmem(), shmemSize);

    if (values.data() == nullptr ||
        static_cast<size_type>(values.extent(0)) < shmemSize) {
      Kokkos::printf("FAILED to allocate shared memory of size %u\n",
                     static_cast<unsigned int>(shmemSize));
    } else {
      // Initialize shared memory.
      values(team.team_rank()) = 0;

      // Accumulate value into per thread shared memory.
      // This is non blocking.
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 131), [&](int i) {
        values(team.team_rank()) +=
            i - team.league_rank() + team.league_size() + team.team_size();
      });

      // Wait for all memory to be written.
      team.team_barrier();

      // One thread per team executes the comparison.
      Kokkos::single(Kokkos::PerTeam(team), [&]() {
        Scalar test  = 0;
        Scalar value = 0;

        for (int i = 0; i < 131; ++i) {
          test +=
              i - team.league_rank() + team.league_size() + team.team_size();
        }

        for (int i = 0; i < team.team_size(); ++i) {
          value += values(i);
        }

        if (test != value) {
          Kokkos::printf("FAILED team_parallel_for %i %i %lf %lf\n",
                         team.league_rank(), team.team_rank(),
                         static_cast<double>(test), static_cast<double>(value));
          flag() = 1;
        }
      });
    }
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_team_reduce {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_team_reduce(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_scalar_t =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_scalar_t::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar value = Scalar();
    shared_scalar_t shared_value(team.team_scratch(0), 1);

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        value);

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        shared_value(0));

    team.team_barrier();

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      Scalar test = 0;

      for (int i = 0; i < 131; ++i) {
        test += i - team.league_rank() + team.league_size() + team.team_size();
      }

      if (test != value) {
        if (team.league_rank() == 0) {
          Kokkos::printf("FAILED team_parallel_reduce %i %i %lf %lf %lu\n",
                         team.league_rank(), team.team_rank(),
                         static_cast<double>(test), static_cast<double>(value),
                         static_cast<unsigned long>(sizeof(Scalar)));
        }

        flag() = 1;
      }
      if (test != shared_value(0)) {
        if (team.league_rank() == 0) {
          Kokkos::printf(
              "FAILED team_parallel_reduce with shared result %i %i %lf %lf "
              "%lu\n",
              team.league_rank(), team.team_rank(), static_cast<double>(test),
              static_cast<double>(shared_value(0)),
              static_cast<unsigned long>(sizeof(Scalar)));
        }

        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_team_reduce_reducer {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_team_reduce_reducer(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_scalar_t =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_scalar_t::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar value = 0;
    shared_scalar_t shared_value(team.team_scratch(0), 1);

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        Kokkos::Sum<Scalar>(value));

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        Kokkos::Sum<Scalar>(shared_value(0)));

    team.team_barrier();

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      Scalar test = 0;

      for (int i = 0; i < 131; ++i) {
        test += i - team.league_rank() + team.league_size() + team.team_size();
      }

      if (test != value) {
        Kokkos::printf(
            "FAILED team_vector_parallel_reduce_reducer %i %i %lf %lf\n",
            team.league_rank(), team.team_rank(), static_cast<double>(test),
            static_cast<double>(value));

        flag() = 1;
      }
      if (test != shared_value(0)) {
        Kokkos::printf(
            "FAILED team_vector_parallel_reduce_reducer shared value %i %i %lf "
            "%lf\n",
            team.league_rank(), team.team_rank(), static_cast<double>(test),
            static_cast<double>(shared_value(0)));

        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_team_vector_for {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_team_vector_for(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_int =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_int::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    using size_type = typename shared_int::size_type;

    const size_type shmemSize = team.team_size() * 13;
    shared_int values         = shared_int(team.team_shmem(), shmemSize);

    if (values.data() == nullptr ||
        static_cast<size_type>(values.extent(0)) < shmemSize) {
      Kokkos::printf("FAILED to allocate shared memory of size %u\n",
                     static_cast<unsigned int>(shmemSize));
    } else {
      team.team_barrier();

      Kokkos::single(Kokkos::PerThread(team),
                     [&]() { values(team.team_rank()) = 0; });

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, 131), [&](int i) {
        Kokkos::single(Kokkos::PerThread(team), [&]() {
          values(team.team_rank()) +=
              i - team.league_rank() + team.league_size() + team.team_size();
        });
      });

      team.team_barrier();

      Kokkos::single(Kokkos::PerTeam(team), [&]() {
        Scalar test  = 0;
        Scalar value = 0;

        for (int i = 0; i < 131; ++i) {
          test +=
              i - team.league_rank() + team.league_size() + team.team_size();
        }

        for (int i = 0; i < team.team_size(); ++i) {
          value += values(i);
        }

        if (test != value) {
          Kokkos::printf("FAILED team_vector_parallel_for %i %i %lf %lf\n",
                         team.league_rank(), team.team_rank(),
                         static_cast<double>(test), static_cast<double>(value));
          flag() = 1;
        }
      });
    }
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_team_vector_reduce {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;
  functor_team_vector_reduce(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_int =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_int::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar value = Scalar();

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        value);

    team.team_barrier();

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      Scalar test = 0;

      for (int i = 0; i < 131; ++i) {
        test += i - team.league_rank() + team.league_size() + team.team_size();
      }

      if (test != value) {
        if (team.league_rank() == 0) {
          Kokkos::printf(
              "FAILED team_vector_parallel_reduce %i %i %lf %lf %lu\n",
              team.league_rank(), team.team_rank(), static_cast<double>(test),
              static_cast<double>(value),
              static_cast<unsigned long>(sizeof(Scalar)));
        }

        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_team_vector_reduce_reducer {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_team_vector_reduce_reducer(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_int =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_int::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar value = 0;

    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 131),
        [&](int i, Scalar &val) {
          val += i - team.league_rank() + team.league_size() + team.team_size();
        },
        Kokkos::Sum<Scalar>(value));

    team.team_barrier();

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      Scalar test = 0;

      for (int i = 0; i < 131; ++i) {
        test += i - team.league_rank() + team.league_size() + team.team_size();
      }

      if (test != value) {
        Kokkos::printf(
            "FAILED team_vector_parallel_reduce_reducer %i %i %lf %lf\n",
            team.league_rank(), team.team_rank(), static_cast<double>(test),
            static_cast<double>(value));

        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_single {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;
  int nStart;
  int nEnd;

  functor_vec_single(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_,
      const int start_, const int end_)
      : flag(flag_), nStart(start_), nEnd(end_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    // Warning: this test case intentionally violates permissible semantics.
    // It is not valid to get references to members of the enclosing region
    // inside a parallel_for and write to it.
    Scalar value = 0;

    Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, nStart, nEnd),
                         [&](int i) {
                           value = i;  // This write is violating Kokkos
                                       // semantics for nested parallelism.
                         });

    Kokkos::single(
        Kokkos::PerThread(team), [&](Scalar &val) { val = 1; }, value);

    Scalar value2 = 0;
    Kokkos::parallel_reduce(
        Kokkos::ThreadVectorRange(team, nStart, nEnd),
        [&](int /*i*/, Scalar &val) { val += value; }, value2);

    if (value2 != (value * Scalar(nEnd - nStart))) {
      Kokkos::printf("FAILED vector_single broadcast %i %i %lf %lf\n",
                     team.league_rank(), team.team_rank(),
                     static_cast<double>(value2), static_cast<double>(value));

      flag() = 1;
    }
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_for {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_vec_for(Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  using shmem_space = typename ExecutionSpace::scratch_memory_space;
  using shared_int =
      Kokkos::View<Scalar *, shmem_space, Kokkos::MemoryUnmanaged>;
  unsigned team_shmem_size(int team_size) const {
    return shared_int::shmem_size(team_size * 13);
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    shared_int values = shared_int(team.team_shmem(), team.team_size() * 13);

    if (values.data() == nullptr ||
        values.extent(0) < (unsigned)team.team_size() * 13) {
      Kokkos::printf("FAILED to allocate memory of size %i\n",
                     static_cast<int>(team.team_size() * 13));
      flag() = 1;
    } else {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, 13), [&](int i) {
        values(13 * team.team_rank() + i) =
            i - team.team_rank() - team.league_rank() + team.league_size() +
            team.team_size();
      });

      Kokkos::single(Kokkos::PerThread(team), [&]() {
        Scalar test  = 0;
        Scalar value = 0;

        for (int i = 0; i < 13; ++i) {
          test += i - team.team_rank() - team.league_rank() +
                  team.league_size() + team.team_size();
          value += values(13 * team.team_rank() + i);
        }

        if (test != value) {
          Kokkos::printf("FAILED vector_par_for %i %i %lf %lf\n",
                         team.league_rank(), team.team_rank(),
                         static_cast<double>(test), static_cast<double>(value));

          flag() = 1;
        }
      });
    }
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_red {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_vec_red(Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar value = 0;

    // When no reducer is given the default is summation.
    Kokkos::parallel_reduce(
        Kokkos::ThreadVectorRange(team, 13),
        [&](int i, Scalar &val) { val += i; }, value);

    Kokkos::single(Kokkos::PerThread(team), [&]() {
      Scalar test = 0;

      for (int i = 0; i < 13; i++) test += i;

      if (test != value) {
        Kokkos::printf("FAILED vector_par_reduce %i %i %lf %lf\n",
                       team.league_rank(), team.team_rank(), (double)test,
                       (double)value);
        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_red_reducer {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;

  functor_vec_red_reducer(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    // Must initialize to the identity value for the reduce operation
    // for this test:
    //   ( identity, operation ) = ( 1 , *= )
    Scalar value = 1;

    Kokkos::parallel_reduce(
        Kokkos::ThreadVectorRange(team, 13),
        [&](int i, Scalar &val) { val *= (i % 5 + 1); },
        Kokkos::Prod<Scalar>(value));

    Kokkos::single(Kokkos::PerThread(team), [&]() {
      Scalar test = 1;

      for (int i = 0; i < 13; i++) test *= (i % 5 + 1);

      if (test != value) {
        Kokkos::printf("FAILED vector_par_reduce_reducer %i %i %lf %lf\n",
                       team.league_rank(), team.team_rank(), (double)test,
                       (double)value);

        flag() = 1;
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_scan {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;
  functor_vec_scan(Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Kokkos::parallel_scan(Kokkos::ThreadVectorRange(team, 13), [&](int i,
                                                                   Scalar &val,
                                                                   bool final) {
      val += i;

      if (final) {
        Scalar test = 0;
        for (int k = 0; k <= i; k++) test += k;

        if (test != val) {
          Kokkos::printf("FAILED vector_par_scan %i %i %lf %lf\n",
                         team.league_rank(), team.team_rank(),
                         static_cast<double>(test), static_cast<double>(val));

          flag() = 1;
        }
      }
    });
  }
};

template <typename Scalar, class ExecutionSpace>
struct functor_vec_scan_begin_end {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;
  functor_vec_scan_begin_end(
      Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Kokkos::parallel_scan(Kokkos::ThreadVectorRange(team, 4, 13),
                          [&](int i, Scalar &val, bool final) {
                            val += i;

                            if (final) {
                              Scalar test = 0;
                              for (int k = 4; k <= i; k++) test += k;

                              if (test != val) {
                                Kokkos::printf(
                                    "FAILED vector_par_scan_begin_end %i %i "
                                    "%lf %lf\n",
                                    team.league_rank(), team.team_rank(),
                                    static_cast<double>(test),
                                    static_cast<double>(val));

                                flag() = 1;
                              }
                            }
                          });
  }
};

// Temporary: This condition will progressively be reduced when parallel_scan
// with return value will be implemented for more backends.
#if !defined(KOKKOS_ENABLE_OPENACC)
template <typename Scalar, class ExecutionSpace>
struct functor_vec_scan_ret_val {
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, ExecutionSpace> flag;
  int team_size;

  functor_vec_scan_ret_val(Kokkos::View<int, ExecutionSpace> flag_, int tsize)
      : flag(flag_), team_size(tsize) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team) const {
    Scalar return_val;
    int upper_bound = 13;

    Kokkos::parallel_scan(
        Kokkos::ThreadVectorRange(team, upper_bound),
        [&](int i, Scalar &val, bool final) {
          val += i;

          if (final) {
            Scalar test = 0;
            for (int k = 0; k <= i; k++) test += k;

            if (test != val) {
              Kokkos::printf("FAILED vector_par_scan %i %i %lf %lf\n",
                             team.league_rank(), team.team_rank(),
                             static_cast<double>(test),
                             static_cast<double>(val));

              flag() = 1;
            }
          }
        },
        return_val);

    // Suppressing diagnostic and not casting since that test is being
    // instantantiated with user-defined types such as array_reduce
    // NOLINTNEXTLINE(bugprone-integer-division)
    Scalar sum_ref = ((upper_bound - 1) * (upper_bound)) / 2;

    if (flag() == 0 && return_val != sum_ref) {
      Kokkos::printf(
          "FAILED vector_scan_ret_val: league_rank %i, team_rank %i, sum_ref "
          "%lf, return_val %lf\n",
          team.league_rank(), team.team_rank(), static_cast<double>(sum_ref),
          static_cast<double>(return_val));

      flag() = 1;
    }
  }
};
#endif

template <typename Scalar, class ExecutionSpace>
struct functor_reduce {
  using value_type      = double;
  using policy_type     = Kokkos::TeamPolicy<ExecutionSpace>;
  using execution_space = ExecutionSpace;

  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag;
  functor_reduce(Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> flag_)
      : flag(flag_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(typename policy_type::member_type team, double &sum) const {
    sum += team.league_rank() * 100 + team.thread_rank();
  }
};

template <typename Scalar, class ExecutionSpace>
bool test_scalar(int nteams, int team_size, int test) {
// FIXME_NEXTSILICON ecore panic on 1.4.0-136 in
// functor_vec_single<Test::array_reduce<double, 3>>
#ifdef KOKKOS_ENABLE_NEXTSILICON
  if (std::is_same_v<ExecutionSpace, Kokkos::Experimental::NextSilicon> &&
      std::is_same_v<Scalar, Test::array_reduce<double, 3>> &&
      (test == 4 || test == 11)) {
    std::cerr << "ecore panic on 1.4.0-136\n";
    return true;
  }
#endif
  Kokkos::View<int, Kokkos::LayoutLeft, ExecutionSpace> d_flag("flag");
  typename Kokkos::View<int, Kokkos::LayoutLeft,
                        ExecutionSpace>::host_mirror_type h_flag("h_flag");
  h_flag() = 0;
  Kokkos::deep_copy(d_flag, h_flag);

  if (test == 0) {
    Kokkos::parallel_for(
        std::string("A"),
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_red<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 1) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_red_reducer<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 2) {
#if !defined(KOKKOS_ENABLE_OPENACC)
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_scan<Scalar, ExecutionSpace>(d_flag));
#endif
  } else if (test == 3) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_for<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 4) {
    Kokkos::parallel_for(
        "B", Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_single<Scalar, ExecutionSpace>(d_flag, 0, 13));
  } else if (test == 5) {
    Kokkos::parallel_for(Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size),
                         functor_team_for<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 6) {
    Kokkos::parallel_for(Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size),
                         functor_team_reduce<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 7) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size),
        functor_team_reduce_reducer<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 8) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_team_vector_for<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 9) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_team_vector_reduce<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 10) {
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_team_vector_reduce_reducer<Scalar, ExecutionSpace>(d_flag));
  } else if (test == 11) {
    Kokkos::parallel_for(
        "B", Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_single<Scalar, ExecutionSpace>(d_flag, 4, 13));
  } else if (test == 12) {
// Temporary: This condition will progressively be reduced when parallel_scan
// with return value will be implemented for more backends.
#if !defined(KOKKOS_ENABLE_OPENACC)
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_scan_ret_val<Scalar, ExecutionSpace>(d_flag, team_size));
#endif
  } else if (test == 13) {
#if !defined(KOKKOS_ENABLE_OPENACC)
    Kokkos::parallel_for(
        Kokkos::TeamPolicy<ExecutionSpace>(nteams, team_size, 8),
        functor_vec_scan_begin_end<Scalar, ExecutionSpace>(d_flag));
#endif
  }

  Kokkos::deep_copy(h_flag, d_flag);

  return (h_flag() == 0);
}

template <class ExecutionSpace>
bool Test(int test) {
  bool passed = true;

// With SYCL 33*8 exceeds the maximum work group size
#ifdef KOKKOS_ENABLE_SYCL
  int team_size = 31;
#else
  int team_size = 33;
#endif
  // Can't use concurrency here since some backends have a maximum team size
  // that is smaller (and smaller than 33).
  int const team_size_max =
      Kokkos::TeamPolicy<ExecutionSpace>(1, 1).team_size_max(
          KOKKOS_LAMBDA(
              typename Kokkos::TeamPolicy<ExecutionSpace>::member_type){},
          Kokkos::ParallelForTag{});
  if (team_size > team_size_max) team_size = team_size_max;
  passed = passed && test_scalar<int, ExecutionSpace>(317, team_size, test);
  passed = passed &&
           test_scalar<long long int, ExecutionSpace>(317, team_size, test);
  passed = passed && test_scalar<float, ExecutionSpace>(317, team_size, test);
  passed = passed && test_scalar<double, ExecutionSpace>(317, team_size, test);
  passed = passed &&
           test_scalar<Test::my_complex, ExecutionSpace>(317, team_size, test);
  passed = passed && test_scalar<Test::array_reduce<double, 1>, ExecutionSpace>(
                         317, team_size, test);
  passed = passed && test_scalar<Test::array_reduce<float, 1>, ExecutionSpace>(
                         317, team_size, test);
  passed = passed && test_scalar<Test::array_reduce<double, 3>, ExecutionSpace>(
                         317, team_size, test);

  return passed;
}

}  // namespace TestTeamVector

namespace Test {

// Computes y^T*A*x
// ( modified from kokkos-tutorials/GTC2016/Exercises/ThreeLevelPar )

template <typename ScalarType, class DeviceType>
class TestTripleNestedReduce {
 public:
  using execution_space = DeviceType;
  using size_type       = typename execution_space::size_type;

  TestTripleNestedReduce(const size_type &nrows, const size_type &ncols,
                         const size_type &team_size,
                         const size_type &vector_length) {
    run_test(nrows, ncols, team_size, vector_length);
  }

  void run_test(const size_type &nrows, const size_type &ncols, int team_size,
                const size_type &vector_length) {
    int const max_team_size =
        Kokkos::TeamPolicy<execution_space>(1, 1).team_size_max(
            KOKKOS_LAMBDA(
                typename Kokkos::TeamPolicy<execution_space>::member_type){},
            Kokkos::ParallelForTag{});
    if (team_size > max_team_size) team_size = max_team_size;

#ifdef KOKKOS_ENABLE_HPX
    team_size = 1;
    if (!std::is_same_v<execution_space, Kokkos::Experimental::HPX>) {
      team_size = 1;
    }
#endif

    // using Layout = Kokkos::LayoutLeft;
    using Layout = Kokkos::LayoutRight;

    using ViewVector = Kokkos::View<ScalarType *, DeviceType>;
    using ViewMatrix = Kokkos::View<ScalarType **, Layout, DeviceType>;

    ViewVector y("y", nrows);
    ViewVector x("x", ncols);
    ViewMatrix A("A", nrows, ncols);

    using range_policy = Kokkos::RangePolicy<DeviceType>;

    // Initialize y vector.
    Kokkos::parallel_for(
        range_policy(0, nrows), KOKKOS_LAMBDA(const int i) { y(i) = 1; });

    // Initialize x vector.
    Kokkos::parallel_for(
        range_policy(0, ncols), KOKKOS_LAMBDA(const int i) { x(i) = 1; });
    Kokkos::fence();

    using team_policy = Kokkos::TeamPolicy<DeviceType>;
    using member_type = typename Kokkos::TeamPolicy<DeviceType>::member_type;

    // Initialize A matrix, note 2D indexing computation.
    Kokkos::parallel_for(
        team_policy(nrows, Kokkos::AUTO),
        KOKKOS_LAMBDA(const member_type &teamMember) {
          const int j = teamMember.league_rank();
          Kokkos::parallel_for(Kokkos::TeamThreadRange(teamMember, ncols),
                               [&](const int i) { A(j, i) = 1; });
        });
    Kokkos::fence();

    // Three level parallelism kernel to force caching of vector x.
    ScalarType result = 0.0;
    int chunk_size    = 128;
    Kokkos::parallel_reduce(
        team_policy(nrows / chunk_size, team_size, vector_length),
        KOKKOS_LAMBDA(const member_type &teamMember, double &update) {
          const int row_start = teamMember.league_rank() * chunk_size;
          const int row_end   = row_start + chunk_size;
          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(teamMember, row_start, row_end),
              [&](const int i) {
                ScalarType sum_i = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::ThreadVectorRange(teamMember, ncols),
                    [&](const int j, ScalarType &innerUpdate) {
                      innerUpdate += A(i, j) * x(j);
                    },
                    sum_i);
                Kokkos::single(Kokkos::PerThread(teamMember),
                               [&]() { update += y(i) * sum_i; });
              });
        },
        result);
    Kokkos::fence();

    const ScalarType solution = (ScalarType)nrows * (ScalarType)ncols;
    if (int64_t(solution) != int64_t(result)) {
      printf("  TestTripleNestedReduce failed solution(%" PRId64
             ") != result(%" PRId64
             "),"
             " nrows(%" PRId32 ") ncols(%" PRId32 ") league_size(%" PRId32
             ") team_size(%" PRId32 ")\n",
             int64_t(solution), int64_t(result), int32_t(nrows), int32_t(ncols),
             int32_t(nrows / chunk_size), int32_t(team_size));
    }

    ASSERT_EQ(solution, result);
  }
};

namespace VectorScanReducer {
enum class ScanType : bool { Inclusive, Exclusive };

template <typename ExecutionSpace, ScanType scan_type, int n,
          int n_vector_range, class Reducer>
struct checkScan {
  const int n_team_thread_range = 1000;
  const int n_per_team          = n_team_thread_range * n_vector_range;

  using size_type  = typename ExecutionSpace::size_type;
  using value_type = typename Reducer::value_type;
  using view_type  = Kokkos::View<value_type[n], ExecutionSpace>;

  view_type inputs  = view_type{"inputs"};
  view_type outputs = view_type{"outputs"};

  struct ThreadVectorFunctor {
    KOKKOS_FUNCTION void operator()(const size_type j, value_type &update,
                                    const bool final) const {
      const size_type element = j + m_team_offset + m_thread_offset;
      const auto tmp          = m_inputs(element);
      if (scan_type == ScanType::Inclusive) {
        m_reducer.join(update, tmp);
        if (final) {
          m_outputs(element) = update;
        }
      } else {
        if (final) {
          m_outputs(element) = update;
        }
        m_reducer.join(update, tmp);
      }
    }

    const Reducer &m_reducer;
    const size_type &m_team_offset;
    const size_type &m_thread_offset;
    const view_type &m_outputs;
    const view_type &m_inputs;
  };

  struct TeamThreadRangeFunctor {
    KOKKOS_FUNCTION void operator()(const size_type i) const {
      const size_type thread_offset = i * n_vector_range;
      Kokkos::parallel_scan(
          Kokkos::ThreadVectorRange(m_team, n_vector_range),
          ThreadVectorFunctor{m_reducer, m_team_offset, thread_offset,
                              m_outputs, m_inputs},
          m_reducer);
    }

    const typename Kokkos::TeamPolicy<ExecutionSpace>::member_type &m_team;
    const Reducer &m_reducer;
    const size_type &m_team_offset;
    const view_type &m_outputs;
    const view_type &m_inputs;
  };

  KOKKOS_FUNCTION void operator()(
      const typename Kokkos::TeamPolicy<ExecutionSpace>::member_type &team)
      const {
    const size_type iTeam       = team.league_rank();
    const size_type iTeamOffset = iTeam * n_per_team;
    value_type dummy;
    Reducer reducer = {dummy};
    Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team, n_team_thread_range),
        TeamThreadRangeFunctor{team, reducer, iTeamOffset, outputs, inputs});
  }

  KOKKOS_FUNCTION void operator()(size_type i) const { inputs(i) = i * 1. / n; }

  void run() {
    const int n_teams = n / n_per_team;

    Kokkos::parallel_for(Kokkos::RangePolicy<ExecutionSpace>(0, n), *this);

    // run ThreadVectorRange parallel_scan
    Kokkos::TeamPolicy<ExecutionSpace> policy(n_teams, Kokkos::AUTO,
                                              Kokkos::AUTO);
    const std::string label =
        (scan_type == ScanType::Inclusive ? std::string("inclusive")
                                          : std::string("exclusive")) +
        "Scan" + std::string(Kokkos::Impl::TypeInfo<Reducer>::name());
    Kokkos::parallel_for(label, policy, *this);
    Kokkos::fence();

    auto host_outputs =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, outputs);
    auto host_inputs =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, inputs);

    Kokkos::View<value_type[n], Kokkos::HostSpace> expected("expected");
    {
      typename Reducer::result_view_type result("result");
      Reducer reducer(result);
      value_type identity;
      reducer.init(identity);

      for (int i = 0; i < expected.extent_int(0); ++i) {
        const int vector       = i % n_vector_range;
        const value_type accum = vector == 0 ? identity : expected(i - 1);
        const value_type val =
            scan_type == ScanType::Inclusive
                ? host_inputs(i)
                : (vector == 0 ? identity : host_inputs(i - 1));
        expected(i) = accum;
        reducer.join(expected(i), val);
// This fence should not be necessary, however MSVC produces the wrong
// result for expected without it since some version released in mid 2025.
// Specifically VS 2022 17.12.3 did not have it 17.14.7 does.
// It doesn't matter where inside this loop over i the fence goes, but it
// can't be outside the loop.
#ifdef KOKKOS_COMPILER_MSVC  // FIXME_MSVC
        Kokkos::memory_fence();
#endif
      }
    }
    for (int i = 0; i < host_outputs.extent_int(0); ++i)
      ASSERT_EQ(host_outputs(i), expected(i)) << "differ at index " << i;
  }
};
}  // namespace VectorScanReducer

TEST(TEST_CATEGORY, team_vector) {
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(0)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(1)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(2)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(3)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(4)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(5)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(6)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(7)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(8)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(9)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(10)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(11)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(12)));
  ASSERT_TRUE((TestTeamVector::Test<TEST_EXECSPACE>(13)));
}

TEST(TEST_CATEGORY, triple_nested_parallelism) {
// With KOKKOS_ENABLE_DEBUG enabled, the functor uses too many registers to run
// with a team size of 32 on GPUs, 16 is the max possible (at least on a K80
// GPU) See https://github.com/kokkos/kokkos/issues/1513
// For Intel GPUs, the requested workgroup size is just too large here.
#if defined(KOKKOS_ENABLE_DEBUG) && defined(KOKKOS_ENABLE_CUDA)
  if (!std::is_same_v<TEST_EXECSPACE, Kokkos::Cuda>)
#elif defined(KOKKOS_ENABLE_SYCL)
  if (!std::is_same_v<TEST_EXECSPACE, Kokkos::SYCL>)
#endif
  {
    TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 32, 32);
    TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 32, 16);
  }
#if defined(KOKKOS_ENABLE_SYCL)
  if (!std::is_same_v<TEST_EXECSPACE, Kokkos::SYCL>)
#endif
  {
#ifdef KOKKOS_ENABLE_DEPRECATED_CODE_5
    TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 16, 33);
    TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 16, 19);
#endif
  }
  TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 16, 16);
  TestTripleNestedReduce<double, TEST_EXECSPACE>(8192, 2048, 7, 16);
}

TEST(TEST_CATEGORY, parallel_scan_with_reducers) {
  using T = double;
  using namespace VectorScanReducer;

  constexpr int n              = 1000000;
  constexpr int n_vector_range = 100;

#ifdef KOKKOS_IMPL_32BIT
  GTEST_SKIP() << "Failing KOKKOS_IMPL_32BIT";  // FIXME_32BIT
#endif

  checkScan<TEST_EXECSPACE, ScanType::Exclusive, n, n_vector_range,
            Kokkos::Prod<T, TEST_EXECSPACE>>()
      .run();
  checkScan<TEST_EXECSPACE, ScanType::Inclusive, n, n_vector_range,
            Kokkos::Prod<T, TEST_EXECSPACE>>()
      .run();

  checkScan<TEST_EXECSPACE, ScanType::Exclusive, n, n_vector_range,
            Kokkos::Max<T, TEST_EXECSPACE>>()
      .run();
  checkScan<TEST_EXECSPACE, ScanType::Inclusive, n, n_vector_range,
            Kokkos::Max<T, TEST_EXECSPACE>>()
      .run();

  checkScan<TEST_EXECSPACE, ScanType::Exclusive, n, n_vector_range,
            Kokkos::Min<T, TEST_EXECSPACE>>()
      .run();
  checkScan<TEST_EXECSPACE, ScanType::Inclusive, n, n_vector_range,
            Kokkos::Min<T, TEST_EXECSPACE>>()
      .run();

  (void)n;
  (void)n_vector_range;
}

namespace ThreadVectorScanReturnValue {
// ThreadVectorRange parallel_scan with reducer must write the total back to
// reducer.reference(). Check the (range, functor, const Reducer&) overload.
// Each thread does a local scan and stores the result to be compared on the
// host.
template <class ExecutionSpace, class Reducer>
void check_scan_return_value() {
  using value_type = typename Reducer::value_type;
  using policy_t   = Kokkos::TeamPolicy<ExecutionSpace>;
  using member_t   = typename policy_t::member_type;

  const int n_vector = 13;
  const int n_thread = 7;
  const int league   = 2;

  Kokkos::View<value_type *, ExecutionSpace> totals("totals",
                                                    league * n_thread);

  Kokkos::parallel_for(
      policy_t(league, Kokkos::AUTO), KOKKOS_LAMBDA(const member_t &team) {
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, n_thread), [&](const int i) {
              const int chunk = team.league_rank() * n_thread + i;
              value_type local{};
              const Reducer reducer(local);
              Kokkos::parallel_scan(
                  Kokkos::ThreadVectorRange(team, n_vector),
                  [&](const int j, value_type &upd, const bool /*final*/) {
                    const value_type contrib = static_cast<value_type>(j + 1);
                    reducer.join(upd, contrib);
                  },
                  reducer);
              totals(chunk) = local;
            });
      });
  Kokkos::fence();

  value_type expected{};
  {
    Reducer reducer(expected);
    reducer.init(expected);
    for (int j = 0; j < n_vector; ++j) {
      const value_type contrib = static_cast<value_type>(j + 1);
      reducer.join(expected, contrib);
    }
  }

  auto h_totals = Kokkos::create_mirror_view_and_copy(totals);
  for (int i = 0; i < league * n_thread; ++i) {
    ASSERT_EQ(h_totals(i), expected) << "differ at chunk " << i;
  }
}
}  // namespace ThreadVectorScanReturnValue

TEST(TEST_CATEGORY, thread_vector_scan_return_value) {
  using T = double;
  ThreadVectorScanReturnValue::check_scan_return_value<
      TEST_EXECSPACE, Kokkos::Max<T, TEST_EXECSPACE>>();
}

// ThreadVectorRange operations and single(PerThread) under each
// StaticVectorLength, with the run-time vector length as a baseline.
namespace {

using runtime_policy = Kokkos::TeamPolicy<TEST_EXECSPACE>;

/// StaticVectorLength<1> needs no shuffles, <8> uses partial-warp masks, and
/// <32> uses full-warp masks and elect.sync in single(PerThread).
template <int N>
using static_policy =
    Kokkos::TeamPolicy<TEST_EXECSPACE,
                       Kokkos::Experimental::StaticVectorLength<N>>;

/// N for a StaticVectorLength<N> policy, and 8 for the run-time policy.
template <class Policy>
constexpr int test_vector_length =
    Policy::traits::static_vector_length::vector_length != 0
        ? Policy::traits::static_vector_length::vector_length
        : 8;

/// Ranges with zero, partial, and multiple vector-length chunks and nonzero
/// starts.
constexpr std::pair<int, int> test_ranges[] = {
    {0, 0}, {4, 13}, {2, 5}, {3, 16}, {1, 70}};

/// Trivial functor for querying team_size_max.
template <class Policy>
struct FunctorFor {
  KOKKOS_FUNCTION void operator()(const typename Policy::member_type &) const {}
};

/// 4 teams of up to 4 threads, at test_vector_length<Policy>.
template <class Policy>
Policy make_policy() {
  constexpr int vector_length = test_vector_length<Policy>;
  const int team_size         = std::min(
      4, Policy(1, 1, vector_length)
             .team_size_max(FunctorFor<Policy>{}, Kokkos::ParallelForTag{}));
  return Policy(4, team_size, vector_length);
}

/// Calls run(begin, end) for each of test_ranges, if Policy supports
/// test_vector_length<Policy>.
template <class Policy>
void for_each_range(void (*run)(int, int)) {
  if (test_vector_length<Policy> > Policy::vector_length_max()) return;
  for (auto [begin, end] : test_ranges) run(begin, end);
}

/// Failure counts of a kernel's checks, one per check so that a test failure
/// names the operation that failed.
template <std::size_t NumChecks>
using error_counts = Kokkos::View<int[NumChecks], TEST_EXECSPACE>;

/// Expects that no check named in check_names failed.
template <class ErrorCounts, std::size_t NumChecks>
void expect_no_errors(const ErrorCounts &errors,
                      const char *const (&check_names)[NumChecks],
                      int vector_length, int begin, int end) {
  auto h_errors =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, errors);
  for (std::size_t i = 0; i < NumChecks; ++i) {
    EXPECT_EQ(h_errors(i), 0)
        << check_names[i] << " failed with vector length " << vector_length
        << " over [" << begin << ", " << end << ")";
  }
}

/// The sum of i over [begin, end).
KOKKOS_INLINE_FUNCTION long range_sum(int begin, int end) {
  return (long(end) * (end - 1) - long(begin) * (begin - 1)) / 2;
}

/// A 16-byte class type that is not trivially default constructible, which
/// Cuda shuffles as multiple words.
using complex_t = Kokkos::complex<double>;

/// The parts differ, so that mixing them up changes the result.
KOKKOS_INLINE_FUNCTION complex_t complex_contribution(int i) {
  return complex_t(i, -i);
}

KOKKOS_INLINE_FUNCTION complex_t complex_range_sum(int begin, int end) {
  const long sum = range_sum(begin, end);
  return complex_t(sum, -sum);
}

enum class VectorOperationCheck {
  single_broadcast,
  single_complex_broadcast,
  single_once,
  vector_for,
  vector_count_reduce,
  complex_reduce,
  complex_scan,
  team_vector_reduce,
  team_thread_reduce,
  count
};

constexpr const char *vector_operation_check_names[] = {
    "single(PerThread) broadcast",
    "single(PerThread) broadcast of complex",
    "single(PerThread) runs once",
    "parallel_for",
    "parallel_reduce over ThreadVectorRange(team, count)",
    "parallel_reduce of complex",
    "parallel_scan of complex",
    "parallel_reduce over TeamVectorRange",
    "parallel_reduce over TeamThreadRange",
};
static_assert(std::size(vector_operation_check_names) ==
              static_cast<std::size_t>(VectorOperationCheck::count));

/// Every vector operation of a team thread not covered by run_reducers, over
/// [begin, end). Each lane checks every result it receives.
template <class Policy>
void run_vector_operations(int begin, int end) {
  using member_t = typename Policy::member_type;
  using Check    = VectorOperationCheck;

  const Policy policy = make_policy<Policy>();
  error_counts<std::size(vector_operation_check_names)> errors("errors");
  Kokkos::View<long **, TEST_EXECSPACE> thread_sums(
      "thread_sums", policy.league_size(), policy.team_size());
  Kokkos::View<int **, TEST_EXECSPACE> single_counts(
      "single_counts", policy.league_size(), policy.team_size());

  Kokkos::parallel_for(
      policy, KOKKOS_LAMBDA(const member_t &team) {
        auto check = [&](const Check id, const bool ok) {
          if (!ok) Kokkos::atomic_add(&errors(static_cast<int>(id)), 1);
        };
        const long expected_sum = range_sum(begin, end);
        const int league_rank   = team.league_rank();
        const int team_rank     = team.team_rank();
        auto range              = Kokkos::ThreadVectorRange(team, begin, end);

        int broadcast = 0;
        Kokkos::single(
            Kokkos::PerThread(team), [&](int &val) { val = end + 1; },
            broadcast);
        check(Check::single_broadcast, broadcast == end + 1);

        const int thread_index = league_rank * team.team_size() + team_rank;
        complex_t thread_single_complex;
        Kokkos::single(
            Kokkos::PerThread(team),
            [&](complex_t &val) {
              val = complex_contribution(end + thread_index);
            },
            thread_single_complex);
        check(
            Check::single_complex_broadcast,
            thread_single_complex == complex_contribution(end + thread_index));

        Kokkos::single(Kokkos::PerThread(team), [&]() {
          Kokkos::atomic_add(&single_counts(league_rank, team_rank), 1);
        });
        check(Check::single_once, single_counts(league_rank, team_rank) == 1);

        Kokkos::parallel_for(range, [&](const int i) {
          Kokkos::atomic_add(&thread_sums(league_rank, team_rank), long(i));
        });
        check(Check::vector_for,
              thread_sums(league_rank, team_rank) == expected_sum);

        long count_sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::ThreadVectorRange(team, end - begin),
            [&](const int k, long &val) { val += begin + k; }, count_sum);
        check(Check::vector_count_reduce, count_sum == expected_sum);

        complex_t reduced_complex;
        Kokkos::parallel_reduce(
            range,
            [&](const int i, complex_t &val) {
              val += complex_contribution(i);
            },
            reduced_complex);
        check(Check::complex_reduce,
              reduced_complex == complex_range_sum(begin, end));

        Kokkos::parallel_scan(
            range, [&](const int i, complex_t &val, const bool final) {
              if (final)
                check(Check::complex_scan, val == complex_range_sum(begin, i));
              val += complex_contribution(i);
            });

        // The Cuda StaticVectorLength member type has no overloads for these,
        // so they use the CudaTeamMember ones.
        long team_vector_sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamVectorRange(team, begin, end),
            [&](const int k, long &val) { val += k; }, team_vector_sum);
        check(Check::team_vector_reduce, team_vector_sum == expected_sum);

        long team_thread_sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, begin, end),
            [&](const int k, long &val) { val += k; }, team_thread_sum);
        check(Check::team_thread_reduce, team_thread_sum == expected_sum);
      });

  expect_no_errors(errors, vector_operation_check_names,
                   test_vector_length<Policy>, begin, end);
}
}  // namespace

/// ThreadVectorRange parallel_for, single(PerThread), complex parallel_reduce
/// and parallel_scan, and team-level reductions under each StaticVectorLength.
TEST(TEST_CATEGORY, thread_vector_static_vector_length) {
  for_each_range<runtime_policy>(run_vector_operations<runtime_policy>);
  for_each_range<static_policy<1>>(run_vector_operations<static_policy<1>>);
  for_each_range<static_policy<8>>(run_vector_operations<static_policy<8>>);
  for_each_range<static_policy<32>>(run_vector_operations<static_policy<32>>);
}

namespace {

/// Small integers, so that every sum, minimum, maximum and bit pattern below is
/// exact in each tested type and independent of the order of joins. Sums over
/// up to 69 values in [-1, 1] fit in int8_t.
template <class T>
KOKKOS_INLINE_FUNCTION T sum_value(int i) {
  return static_cast<T>(i % 3 - 1);
}
/// Non-monotonic, so that a max-scan is not just the latest value.
template <class T>
KOKKOS_INLINE_FUNCTION T minmax_value(int i) {
  return static_cast<T>((i * 37) % 23 - 11);
}
template <class T>
KOKKOS_INLINE_FUNCTION T bit_value(int i) {
  return static_cast<T>(1 << (i % 7));
}

/// Results computed sequentially.
template <class T>
struct Expected {
  using identity = Kokkos::reduction_identity<T>;
  KOKKOS_INLINE_FUNCTION static T sum(int begin, int end) {
    T r = identity::sum();
    for (int i = begin; i < end; ++i) r += sum_value<T>(i);
    return r;
  }
  KOKKOS_INLINE_FUNCTION static T min(int begin, int end) {
    T r = identity::min();
    for (int i = begin; i < end; ++i)
      if (minmax_value<T>(i) < r) r = minmax_value<T>(i);
    return r;
  }
  KOKKOS_INLINE_FUNCTION static T max(int begin, int end) {
    T r = identity::max();
    for (int i = begin; i < end; ++i)
      if (minmax_value<T>(i) > r) r = minmax_value<T>(i);
    return r;
  }
  KOKKOS_INLINE_FUNCTION static T band(int begin, int end) {
    T r = identity::band();
    for (int i = begin; i < end; ++i) r &= static_cast<T>(~bit_value<T>(i));
    return r;
  }
  KOKKOS_INLINE_FUNCTION static T bor(int begin, int end) {
    T r = identity::bor();
    for (int i = begin; i < end; ++i) r |= bit_value<T>(i);
    return r;
  }
};

enum class ReducerCheck {
  sum,
  sum_reducer,
  min,
  max,
  band,
  bor,
  scan,
  scan_total,
  scan_max,
  count
};

constexpr const char *reducer_check_names[] = {
    "parallel_reduce",
    "parallel_reduce with Sum",
    "parallel_reduce with Min",
    "parallel_reduce with Max",
    "parallel_reduce with BAnd",
    "parallel_reduce with BOr",
    "parallel_scan",
    "parallel_scan with total",
    "parallel_scan with Max",
};
static_assert(std::size(reducer_check_names) ==
              static_cast<std::size_t>(ReducerCheck::count));

/// Built-in reducers and scans over ThreadVectorRange [begin, end). Every
/// vector lane checks its result.
template <class T, class Policy>
void run_reducers(int begin, int end) {
  using member_t = typename Policy::member_type;
  using Check    = ReducerCheck;

  error_counts<std::size(reducer_check_names)> errors("errors");

  Kokkos::parallel_for(
      make_policy<Policy>(), KOKKOS_LAMBDA(const member_t &team) {
        using E    = Expected<T>;
        auto range = Kokkos::ThreadVectorRange(team, begin, end);
        auto check = [&](const Check id, const bool ok) {
          if (!ok) Kokkos::atomic_add(&errors(static_cast<int>(id)), 1);
        };

        T sum{};
        Kokkos::parallel_reduce(
            range, [&](const int i, T &v) { v += sum_value<T>(i); }, sum);
        check(Check::sum, sum == E::sum(begin, end));

        T sum_reducer{};
        Kokkos::parallel_reduce(
            range, [&](const int i, T &v) { v += sum_value<T>(i); },
            Kokkos::Sum<T>(sum_reducer));
        check(Check::sum_reducer, sum_reducer == E::sum(begin, end));

        T min{};
        Kokkos::parallel_reduce(
            range,
            [&](const int i, T &v) {
              if (minmax_value<T>(i) < v) v = minmax_value<T>(i);
            },
            Kokkos::Min<T>(min));
        check(Check::min, min == E::min(begin, end));

        T max{};
        Kokkos::parallel_reduce(
            range,
            [&](const int i, T &v) {
              if (minmax_value<T>(i) > v) v = minmax_value<T>(i);
            },
            Kokkos::Max<T>(max));
        check(Check::max, max == E::max(begin, end));

        if constexpr (std::is_integral_v<T>) {
          T band{};
          Kokkos::parallel_reduce(
              range,
              [&](const int i, T &v) { v &= static_cast<T>(~bit_value<T>(i)); },
              Kokkos::BAnd<T>(band));
          check(Check::band, band == E::band(begin, end));

          T bor{};
          Kokkos::parallel_reduce(
              range, [&](const int i, T &v) { v |= bit_value<T>(i); },
              Kokkos::BOr<T>(bor));
          check(Check::bor, bor == E::bor(begin, end));
        }

        Kokkos::parallel_scan(range, [&](const int i, T &v, const bool final) {
          if (final) check(Check::scan, v == E::sum(begin, i));
          v += sum_value<T>(i);
        });

        T scanned_sum{};
        Kokkos::parallel_scan(
            range,
            [&](const int i, T &v, const bool final) {
              if (final) check(Check::scan_total, v == E::sum(begin, i));
              v += sum_value<T>(i);
            },
            scanned_sum);
        check(Check::scan_total, scanned_sum == E::sum(begin, end));

        T scanned_max{};
        Kokkos::parallel_scan(
            range,
            [&](const int i, T &v, const bool final) {
              if (final) check(Check::scan_max, v == E::max(begin, i));
              if (minmax_value<T>(i) > v) v = minmax_value<T>(i);
            },
            Kokkos::Max<T>(scanned_max));
        check(Check::scan_max, scanned_max == E::max(begin, end));
      });

  expect_no_errors(errors, reducer_check_names, test_vector_length<Policy>,
                   begin, end);
}

template <class T>
void check_reducers_all_policies() {
  for_each_range<runtime_policy>(run_reducers<T, runtime_policy>);
  for_each_range<static_policy<1>>(run_reducers<T, static_policy<1>>);
  for_each_range<static_policy<8>>(run_reducers<T, static_policy<8>>);
  for_each_range<static_policy<32>>(run_reducers<T, static_policy<32>>);
}
}  // namespace

/// Built-in reducers and scans over ThreadVectorRange under each
/// StaticVectorLength, for types covering sub-word (int8_t), 32-bit (int) and
/// 64-bit (double) shuffles.
TEST(TEST_CATEGORY, thread_vector_static_vector_length_reducers) {
  check_reducers_all_policies<std::int8_t>();
  check_reducers_all_policies<int>();
  check_reducers_all_policies<double>();
}

namespace {

enum class TeamHandleRangeCheck {
  range_for,
  range_reduce,
  range_max,
  range_count_reduce,
  count
};

constexpr const char *team_handle_range_check_names[] = {
    "parallel_for over RangePolicy(team)",
    "parallel_reduce over RangePolicy(team)",
    "parallel_reduce over RangePolicy(team) with Max",
    "parallel_reduce over RangePolicy(team, count)",
};
static_assert(std::size(team_handle_range_check_names) ==
              static_cast<std::size_t>(TeamHandleRangeCheck::count));

/// parallel_for and parallel_reduce over RangePolicy(team, begin, end), and
/// parallel_reduce over RangePolicy(team, count).
template <class Policy>
void run_team_handle_range(int begin, int end) {
  using member_t = typename Policy::member_type;
  using Check    = TeamHandleRangeCheck;

  const Policy policy = make_policy<Policy>();
  error_counts<std::size(team_handle_range_check_names)> errors("errors");
  Kokkos::View<long *, TEST_EXECSPACE> team_sums("team_sums",
                                                 policy.league_size());

  Kokkos::parallel_for(
      policy, KOKKOS_LAMBDA(const member_t &team) {
        auto check = [&](const Check id, const bool ok) {
          if (!ok) Kokkos::atomic_add(&errors(static_cast<int>(id)), 1);
        };
        const long expected_sum = range_sum(begin, end);
        const int league_rank   = team.league_rank();
        const auto range        = Kokkos::RangePolicy(team, begin, end);
        static_assert(
            std::is_same_v<decltype(range.space()), const member_t &>);

        Kokkos::parallel_for(range, [&](const int i) {
          Kokkos::atomic_add(&team_sums(league_rank), long(i));
        });
        team.team_barrier();
        check(Check::range_for, team_sums(league_rank) == expected_sum);

        long range_reduce_sum = 0;
        Kokkos::parallel_reduce(
            range, [&](const int i, long &val) { val += i; }, range_reduce_sum);
        check(Check::range_reduce, range_reduce_sum == expected_sum);

        int range_max = 0;
        Kokkos::parallel_reduce(
            range, [&](const int i, int &val) { val = Kokkos::max(val, i); },
            Kokkos::Max<int>(range_max));
        check(Check::range_max, begin == end || range_max == end - 1);

        // RangePolicy has no deduction guide for the count form.
        const auto count_range =
            Kokkos::RangePolicy<member_t>(team, end - begin);
        static_assert(
            std::is_same_v<decltype(count_range.space()), const member_t &>);
        long count_sum = 0;
        Kokkos::parallel_reduce(
            count_range, [&](const int k, long &val) { val += begin + k; },
            count_sum);
        check(Check::range_count_reduce, count_sum == expected_sum);
      });

  expect_no_errors(errors, team_handle_range_check_names,
                   test_vector_length<Policy>, begin, end);
}
}  // namespace

/// parallel_for and parallel_reduce over RangePolicy(team, ...) under each
/// StaticVectorLength.
TEST(TEST_CATEGORY, team_handle_range_policy_static_vector_length) {
  for_each_range<runtime_policy>(run_team_handle_range<runtime_policy>);
  for_each_range<static_policy<1>>(run_team_handle_range<static_policy<1>>);
  for_each_range<static_policy<8>>(run_team_handle_range<static_policy<8>>);
  for_each_range<static_policy<32>>(run_team_handle_range<static_policy<32>>);
}

namespace {

enum class MDRangeReduceCheck { thread_vector, team_vector, count };

constexpr const char *md_range_reduce_check_names[] = {
    "parallel_reduce over ThreadVectorMDRange",
    "parallel_reduce over TeamVectorMDRange",
};
static_assert(std::size(md_range_reduce_check_names) ==
              static_cast<std::size_t>(MDRangeReduceCheck::count));

/// Team threads in the MDRange reductions, more than make_policy's team size.
constexpr int md_range_team_extent = 5;

/// A distinct value for each league rank and MDRange index.
KOKKOS_INLINE_FUNCTION long md_range_value(int league_rank, int i, int j,
                                           int k) {
  return 1000L * league_rank + 100L * i + 10L * j + k;
}

/// The sum of md_range_value over j in [0, n1) and k in [0, n2).
KOKKOS_INLINE_FUNCTION long md_range_inner_sum(int league_rank, int i, int n1,
                                               int n2) {
  return long(n1) * n2 * (1000L * league_rank + 100L * i) +
         10L * n2 * (long(n1) * (n1 - 1) / 2) + n1 * (long(n2) * (n2 - 1) / 2);
}

/// parallel_reduce over a ThreadVectorMDRange of extents n1 x n2 in each team
/// thread, and over a TeamVectorMDRange of extents
/// md_range_team_extent x n1 x n2. On Cuda both finish with the member's
/// vector_reduce.
template <class Policy>
void run_md_range_reduce(int n1, int n2) {
  using member_t = typename Policy::member_type;
  using Check    = MDRangeReduceCheck;

  const Policy policy = make_policy<Policy>();
  error_counts<std::size(md_range_reduce_check_names)> errors("errors");
  const int n0 = md_range_team_extent;

  Kokkos::parallel_for(
      policy, KOKKOS_LAMBDA(const member_t &team) {
        auto check = [&](const Check id, const bool ok) {
          if (!ok) Kokkos::atomic_add(&errors(static_cast<int>(id)), 1);
        };
        const int league_rank = team.league_rank();

        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, n0), [&](const int i) {
              long thread_sum = 0;
              Kokkos::parallel_reduce(
                  Kokkos::ThreadVectorMDRange<Kokkos::Rank<2>, member_t>(
                      team, n1, n2),
                  [&](const int j, const int k, long &val) {
                    val += md_range_value(league_rank, i, j, k);
                  },
                  thread_sum);
              check(Check::thread_vector,
                    thread_sum == md_range_inner_sum(league_rank, i, n1, n2));
            });

        long team_sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamVectorMDRange<Kokkos::Rank<3>, member_t>(team, n0, n1,
                                                                 n2),
            [&](const int i, const int j, const int k, long &val) {
              val += md_range_value(league_rank, i, j, k);
            },
            team_sum);
        long expected_team_sum = 0;
        for (int i = 0; i < n0; ++i) {
          expected_team_sum += md_range_inner_sum(league_rank, i, n1, n2);
        }
        check(Check::team_vector, team_sum == expected_team_sum);
      });

  expect_no_errors(errors, md_range_reduce_check_names,
                   test_vector_length<Policy>, 0, n1 * n2);
}

/// Inner extents with empty, partial, and multiple vector-length chunks.
template <class Policy>
void for_each_md_range_extent() {
  if (test_vector_length<Policy> > Policy::vector_length_max()) return;
  for (auto [n1, n2] : {std::pair{0, 5}, std::pair{1, 1}, std::pair{3, 7},
                        std::pair{2, 16}, std::pair{5, 13}}) {
    run_md_range_reduce<Policy>(n1, n2);
  }
}
}  // namespace

/// parallel_reduce over ThreadVectorMDRange and TeamVectorMDRange, which use
/// the member's vector_reduce, under each StaticVectorLength.
TEST(TEST_CATEGORY, md_range_reduce_static_vector_length) {
  for_each_md_range_extent<runtime_policy>();
  for_each_md_range_extent<static_policy<1>>();
  for_each_md_range_extent<static_policy<8>>();
  for_each_md_range_extent<static_policy<32>>();
}

}  // namespace Test
