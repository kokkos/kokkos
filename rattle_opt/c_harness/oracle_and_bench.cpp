// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Kokkos Rattlecage Stage 1 Oracle & Pinned Shipped Baseline Benchmark Harness

#include <Kokkos_Core.hpp>
#include <Kokkos_Complex.hpp>
#include <Kokkos_Random.hpp>
#include <Kokkos_SIMD.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

static uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
static void dump_bin(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
    std::exit(1);
  }
  f.write(reinterpret_cast<const char*>(v.data()),
          static_cast<std::streamsize>(v.size() * sizeof(T)));
}

static uint32_t ulp_diff_f32(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return 0;
  if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
  uint32_t ua, ub;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  if ((ua & 0x7FFFFFFFu) == 0 && (ub & 0x7FFFFFFFu) == 0) {
    return (ua == ub) ? 0u : 1u;
  }
  int32_t ia = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua)
                                  : static_cast<int32_t>(ua);
  int32_t ib = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub)
                                  : static_cast<int32_t>(ub);
  int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

static double median_ns(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <typename Fn>
static double bench_kernel(Fn&& fn, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> times;
  times.reserve(rounds);
  for (int r = 0; r < rounds; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(
        std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  return median_ns(times);
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::string dump_dir;
    int rounds = 25;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--dump-dir") == 0 && i + 1 < argc) {
        dump_dir = argv[++i];
      } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
        rounds = std::atoi(argv[++i]);
      }
    }

    using simd_f32 =
        Kokkos::Experimental::basic_simd<float,
                                         Kokkos::Experimental::simd_abi::avx2_fixed_size<8>>;
    static_assert(simd_f32::size() == 8);

    constexpr size_t N = 65536;
    constexpr size_t NV = N / 8;

    // Deterministic input vectors
    std::vector<float> in_exp(N), in_tanh(N), in_log(N);
    std::vector<float> in_hx(N), in_hy(N);
    std::vector<float> ar32(N), ai32(N), br32(N), bi32(N);
    std::vector<double> ar64(N), ai64(N), br64(N), bi64(N);
    std::vector<uint64_t> in_u64(N);

    for (size_t i = 0; i < N; ++i) {
      double t = static_cast<double>(i) / static_cast<double>(N - 1);
      in_exp[i] = static_cast<float>(-20.0 + 40.0 * t);
      in_tanh[i] = static_cast<float>(-10.0 + 20.0 * t);
      in_log[i] = static_cast<float>(1e-5 * std::pow(1e10, t));
      in_hx[i] = static_cast<float>(-1000.0 + 2000.0 * t);
      in_hy[i] = static_cast<float>(1000.0 - 2000.0 * ((i * 7919) % N) /
                                    static_cast<double>(N));
      ar32[i] = static_cast<float>(std::sin(0.01 * i));
      ai32[i] = static_cast<float>(std::cos(0.013 * i));
      br32[i] = static_cast<float>(std::cos(0.017 * i));
      bi32[i] = static_cast<float>(std::sin(0.019 * i));
      ar64[i] = std::sin(0.01 * i);
      ai64[i] = std::cos(0.013 * i);
      br64[i] = std::cos(0.017 * i);
      bi64[i] = std::sin(0.019 * i);
      in_u64[i] = (i * 2654435761ULL + 17ULL) & 0xFFFFULL;
    }

    // Edge cases for SIMD math (16 elements = 2 AVX2 vectors)
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;
    std::vector<float> edge_x = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-38f, -1e-38f, 1e-42f, -1e-42f,
        88.722839f, -88.722839f, 100.0f, -104.0f, 1e-6f, -1e-6f, pinf, ninf,
        qnan, 0.5f, -0.5f, 9.010913f, -9.010913f, 20.0f, -20.0f, 3.4028235e38f};
    std::vector<float> edge_y = {
        0.0f, -0.0f, 0.0f, 1.0f, 1e-38f, 1e-38f, 1e-42f, 1e-42f,
        1e38f, 1e38f, 3e38f, 4e38f, pinf, ninf, qnan, qnan,
        pinf, 0.5f, 1e-20f, 1e20f, 0.0f, 1.0f, -1.0f, 3.4028235e38f};

    std::vector<float> out_exp(N), out_tanh(N), out_hypot(N), out_log(N);
    std::vector<float> out_cmul_r32(N), out_cmul_i32(N);
    std::vector<double> out_cmul_r64(N), out_cmul_i64(N);
    std::vector<uint64_t> out_exscan(N), out_inscan(N), out_xorshift64(N);

    // 1. SIMD exp
    auto run_exp = [&]() {
      for (size_t i = 0; i < N; i += 8) {
        simd_f32 v(&in_exp[i], Kokkos::Experimental::simd_flag_default);
        simd_f32 r = Kokkos::exp(v);
        Kokkos::Experimental::simd_unchecked_store(r, &out_exp[i]);
      }
    };

    // 2. SIMD tanh
    auto run_tanh = [&]() {
      for (size_t i = 0; i < N; i += 8) {
        simd_f32 v(&in_tanh[i], Kokkos::Experimental::simd_flag_default);
        simd_f32 r = Kokkos::tanh(v);
        Kokkos::Experimental::simd_unchecked_store(r, &out_tanh[i]);
      }
    };

    // 3. SIMD hypot
    auto run_hypot = [&]() {
      for (size_t i = 0; i < N; i += 8) {
        simd_f32 vx(&in_hx[i], Kokkos::Experimental::simd_flag_default);
        simd_f32 vy(&in_hy[i], Kokkos::Experimental::simd_flag_default);
        simd_f32 r = Kokkos::hypot(vx, vy);
        Kokkos::Experimental::simd_unchecked_store(r, &out_hypot[i]);
      }
    };

    // 4. SIMD log
    auto run_log = [&]() {
      for (size_t i = 0; i < N; i += 8) {
        simd_f32 v(&in_log[i], Kokkos::Experimental::simd_flag_default);
        simd_f32 r = Kokkos::log(v);
        Kokkos::Experimental::simd_unchecked_store(r, &out_log[i]);
      }
    };

    // 5. Kokkos::complex<float> multiply (AoS baseline as shipped)
    std::vector<Kokkos::complex<float>> ca32(N), cb32(N), co32(N);
    std::vector<Kokkos::complex<double>> ca64(N), cb64(N), co64(N);
    for (size_t i = 0; i < N; ++i) {
      ca32[i] = Kokkos::complex<float>(ar32[i], ai32[i]);
      cb32[i] = Kokkos::complex<float>(br32[i], bi32[i]);
      ca64[i] = Kokkos::complex<double>(ar64[i], ai64[i]);
      cb64[i] = Kokkos::complex<double>(br64[i], bi64[i]);
    }
    auto run_cmul32 = [&]() {
      for (size_t i = 0; i < N; ++i) {
        co32[i] = ca32[i] * cb32[i];
      }
    };
    auto run_cmul64 = [&]() {
      for (size_t i = 0; i < N; ++i) {
        co64[i] = ca64[i] * cb64[i];
      }
    };

    // 6. Kokkos Serial parallel_reduce & parallel_scan
    Kokkos::View<uint64_t*, Kokkos::HostSpace> v_in("v_in", N);
    Kokkos::View<uint64_t*, Kokkos::HostSpace> v_ex("v_ex", N);
    Kokkos::View<uint64_t*, Kokkos::HostSpace> v_inc("v_inc", N);
    for (size_t i = 0; i < N; ++i) v_in(i) = in_u64[i];

    uint64_t reduce_sum = 0;
    auto run_reduce_serial = [&]() {
      uint64_t s = 0;
      Kokkos::parallel_reduce(
          Kokkos::RangePolicy<Kokkos::Serial>(0, N),
          KOKKOS_LAMBDA(const size_t i, uint64_t& acc) { acc += v_in(i); }, s);
      reduce_sum = s;
    };

    auto run_exscan_serial = [&]() {
      Kokkos::parallel_scan(
          Kokkos::RangePolicy<Kokkos::Serial>(0, N),
          KOKKOS_LAMBDA(const size_t i, uint64_t& acc, const bool final) {
            if (final) v_ex(i) = acc;
            acc += v_in(i);
          });
    };

    auto run_inscan_serial = [&]() {
      Kokkos::parallel_scan(
          Kokkos::RangePolicy<Kokkos::Serial>(0, N),
          KOKKOS_LAMBDA(const size_t i, uint64_t& acc, const bool final) {
            acc += v_in(i);
            if (final) v_inc(i) = acc;
          });
    };

    // 7. Kokkos Random_XorShift64
    auto run_xorshift64 = [&]() {
      Kokkos::Random_XorShift64<Kokkos::Serial> gen(123456789ULL);
      for (size_t i = 0; i < N; ++i) {
        out_xorshift64[i] = gen.urand64();
      }
    };

    // Execute & benchmark all kernels
    double ns_exp = bench_kernel(run_exp, 5, rounds);
    double ns_tanh = bench_kernel(run_tanh, 5, rounds);
    double ns_hypot = bench_kernel(run_hypot, 5, rounds);
    double ns_log = bench_kernel(run_log, 5, rounds);
    double ns_cmul32 = bench_kernel(run_cmul32, 5, rounds);
    double ns_cmul64 = bench_kernel(run_cmul64, 5, rounds);
    double ns_reduce = bench_kernel(run_reduce_serial, 5, rounds);
    double ns_exscan = bench_kernel(run_exscan_serial, 5, rounds);
    double ns_inscan = bench_kernel(run_inscan_serial, 5, rounds);
    double ns_rng64 = bench_kernel(run_xorshift64, 5, rounds);

    for (size_t i = 0; i < N; ++i) {
      out_cmul_r32[i] = co32[i].real();
      out_cmul_i32[i] = co32[i].imag();
      out_cmul_r64[i] = co64[i].real();
      out_cmul_i64[i] = co64[i].imag();
      out_exscan[i] = v_ex(i);
      out_inscan[i] = v_inc(i);
    }

    // Independent double-precision reference verification
    uint32_t max_ulp_exp = 0, max_ulp_tanh = 0, max_ulp_hypot = 0, max_ulp_log = 0;
    for (size_t i = 0; i < N; ++i) {
      max_ulp_exp = std::max(max_ulp_exp,
                             ulp_diff_f32(out_exp[i], static_cast<float>(std::exp(static_cast<double>(in_exp[i])))));
      max_ulp_tanh = std::max(max_ulp_tanh,
                              ulp_diff_f32(out_tanh[i], static_cast<float>(std::tanh(static_cast<double>(in_tanh[i])))));
      max_ulp_hypot = std::max(max_ulp_hypot,
                               ulp_diff_f32(out_hypot[i], static_cast<float>(std::hypot(static_cast<double>(in_hx[i]), static_cast<double>(in_hy[i])))));
      max_ulp_log = std::max(max_ulp_log,
                             ulp_diff_f32(out_log[i], static_cast<float>(std::log(static_cast<double>(in_log[i])))));
    }

    std::printf("=== Kokkos C++ Shipped Oracle & Baseline (N=%zu, rounds=%d) ===\n",
                N, rounds);
    std::printf("simd_exp_f32x8    : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  max_ulp_ref=%u\n",
                ns_exp / N, ns_exp / 1000.0, (unsigned long long)fnv1a_bytes(out_exp.data(), N * 4), max_ulp_exp);
    std::printf("simd_tanh_f32x8   : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  max_ulp_ref=%u\n",
                ns_tanh / N, ns_tanh / 1000.0, (unsigned long long)fnv1a_bytes(out_tanh.data(), N * 4), max_ulp_tanh);
    std::printf("simd_hypot_f32x8  : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  max_ulp_ref=%u\n",
                ns_hypot / N, ns_hypot / 1000.0, (unsigned long long)fnv1a_bytes(out_hypot.data(), N * 4), max_ulp_hypot);
    std::printf("simd_log_f32x8    : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  max_ulp_ref=%u\n",
                ns_log / N, ns_log / 1000.0, (unsigned long long)fnv1a_bytes(out_log.data(), N * 4), max_ulp_log);
    std::printf("complex_mul_f32   : %8.3f ns/elem  (total %9.1f us)  fnv_r=%016llx fnv_i=%016llx\n",
                ns_cmul32 / N, ns_cmul32 / 1000.0,
                (unsigned long long)fnv1a_bytes(out_cmul_r32.data(), N * 4),
                (unsigned long long)fnv1a_bytes(out_cmul_i32.data(), N * 4));
    std::printf("complex_mul_f64   : %8.3f ns/elem  (total %9.1f us)  fnv_r=%016llx fnv_i=%016llx\n",
                ns_cmul64 / N, ns_cmul64 / 1000.0,
                (unsigned long long)fnv1a_bytes(out_cmul_r64.data(), N * 8),
                (unsigned long long)fnv1a_bytes(out_cmul_i64.data(), N * 8));
    std::printf("reduce_sum_u64    : %8.3f ns/elem  (total %9.1f us)  sum=%llu\n",
                ns_reduce / N, ns_reduce / 1000.0, (unsigned long long)reduce_sum);
    std::printf("exscan_u64        : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  last=%llu\n",
                ns_exscan / N, ns_exscan / 1000.0,
                (unsigned long long)fnv1a_bytes(out_exscan.data(), N * 8),
                (unsigned long long)out_exscan[N - 1]);
    std::printf("inscan_u64        : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  last=%llu\n",
                ns_inscan / N, ns_inscan / 1000.0,
                (unsigned long long)fnv1a_bytes(out_inscan.data(), N * 8),
                (unsigned long long)out_inscan[N - 1]);
    std::printf("xorshift64_u64    : %8.3f ns/elem  (total %9.1f us)  fnv=%016llx  first=%llu last=%llu\n",
                ns_rng64 / N, ns_rng64 / 1000.0,
                (unsigned long long)fnv1a_bytes(out_xorshift64.data(), N * 8),
                (unsigned long long)out_xorshift64[0],
                (unsigned long long)out_xorshift64[N - 1]);

    if (!dump_dir.empty()) {
      dump_bin(dump_dir + "/in_exp.bin", in_exp);
      dump_bin(dump_dir + "/in_tanh.bin", in_tanh);
      dump_bin(dump_dir + "/in_log.bin", in_log);
      dump_bin(dump_dir + "/in_hx.bin", in_hx);
      dump_bin(dump_dir + "/in_hy.bin", in_hy);
      dump_bin(dump_dir + "/ar32.bin", ar32);
      dump_bin(dump_dir + "/ai32.bin", ai32);
      dump_bin(dump_dir + "/br32.bin", br32);
      dump_bin(dump_dir + "/bi32.bin", bi32);
      dump_bin(dump_dir + "/ar64.bin", ar64);
      dump_bin(dump_dir + "/ai64.bin", ai64);
      dump_bin(dump_dir + "/br64.bin", br64);
      dump_bin(dump_dir + "/bi64.bin", bi64);
      dump_bin(dump_dir + "/in_u64.bin", in_u64);
      dump_bin(dump_dir + "/edge_x.bin", edge_x);
      dump_bin(dump_dir + "/edge_y.bin", edge_y);

      dump_bin(dump_dir + "/ref_exp.bin", out_exp);
      dump_bin(dump_dir + "/ref_tanh.bin", out_tanh);
      dump_bin(dump_dir + "/ref_hypot.bin", out_hypot);
      dump_bin(dump_dir + "/ref_log.bin", out_log);
      dump_bin(dump_dir + "/ref_cmul_r32.bin", out_cmul_r32);
      dump_bin(dump_dir + "/ref_cmul_i32.bin", out_cmul_i32);
      dump_bin(dump_dir + "/ref_cmul_r64.bin", out_cmul_r64);
      dump_bin(dump_dir + "/ref_cmul_i64.bin", out_cmul_i64);
      dump_bin(dump_dir + "/ref_exscan.bin", out_exscan);
      dump_bin(dump_dir + "/ref_inscan.bin", out_inscan);
      dump_bin(dump_dir + "/ref_xorshift64.bin", out_xorshift64);
    }
  }
  Kokkos::finalize();
  return 0;
}
