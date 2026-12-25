// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Direct C++ FFI parity & pinned CPU-0 benchmark harness for libkokkos_rattle.so

#include "kokkos_rattle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

template <typename T>
static std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "Failed to open %s\n", path.c_str());
    std::exit(1);
  }
  size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<T> v(sz / sizeof(T));
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
  return v;
}

[[maybe_unused]] static uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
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

static bool bit_equal_f32_vec(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) return false;
  }
  return true;
}

static bool bit_equal_f64_vec(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) && std::isnan(b[i])) continue;
    uint64_t ua, ub;
    std::memcpy(&ua, &a[i], 8);
    std::memcpy(&ub, &b[i], 8);
    if (ua != ub) return false;
  }
  return true;
}

template <typename Fn>
static double bench_ns(Fn&& fn, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> t;
  t.reserve(rounds);
  for (int r = 0; r < rounds; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main(int argc, char** argv) {
  std::string oracle_dir = "oracle";
  int rounds = 25;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
      oracle_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      rounds = std::atoi(argv[++i]);
    }
  }

  auto in_exp = load_bin<float>(oracle_dir + "/in_exp.bin");
  auto in_tanh = load_bin<float>(oracle_dir + "/in_tanh.bin");
  auto in_log = load_bin<float>(oracle_dir + "/in_log.bin");
  auto in_hx = load_bin<float>(oracle_dir + "/in_hx.bin");
  auto in_hy = load_bin<float>(oracle_dir + "/in_hy.bin");
  auto ar32 = load_bin<float>(oracle_dir + "/ar32.bin");
  auto ai32 = load_bin<float>(oracle_dir + "/ai32.bin");
  auto br32 = load_bin<float>(oracle_dir + "/br32.bin");
  auto bi32 = load_bin<float>(oracle_dir + "/bi32.bin");
  auto ar64 = load_bin<double>(oracle_dir + "/ar64.bin");
  auto ai64 = load_bin<double>(oracle_dir + "/ai64.bin");
  auto br64 = load_bin<double>(oracle_dir + "/br64.bin");
  auto bi64 = load_bin<double>(oracle_dir + "/bi64.bin");
  auto in_u64 = load_bin<uint64_t>(oracle_dir + "/in_u64.bin");

  auto ref_exscan = load_bin<uint64_t>(oracle_dir + "/ref_exscan.bin");
  auto ref_inscan = load_bin<uint64_t>(oracle_dir + "/ref_inscan.bin");
  auto ref_xorshift64 = load_bin<uint64_t>(oracle_dir + "/ref_xorshift64.bin");

  const size_t N = in_exp.size();
  std::vector<float> b_f32(N), o_f32(N), f_f32(N), b_r32(N), b_i32(N), o_r32(N), o_i32(N), f_r32(N), f_i32(N);
  std::vector<double> b_r64(N), b_i64(N), o_r64(N), o_i64(N), f_r64(N), f_i64(N);
  std::vector<uint64_t> b_u64(N), o_u64(N), f_u64(N);

  int fails = 0;
  auto check = [&](const char* name, bool ok) {
    std::printf("PARITY %-28s : %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
  };

  // Track 1: exp & tanh (+ floor)
  kokkos_rattle_exp_f32_base(in_exp.data(), N, b_f32.data(), N);
  kokkos_rattle_exp_f32_opt(in_exp.data(), N, o_f32.data(), N);
  kokkos_rattle_exp_f32_floor(in_exp.data(), N, f_f32.data(), N);
  uint32_t ulp_exp = 0;
  for (size_t i = 0; i < N; ++i)
    ulp_exp = std::max(ulp_exp, ulp_diff_f32(f_f32[i], static_cast<float>(std::exp(static_cast<double>(in_exp[i])))));
  check("exp_f32 base==opt", bit_equal_f32_vec(b_f32, o_f32));
  check("exp_f32 base==floor", bit_equal_f32_vec(b_f32, f_f32));
  check("exp_f32 <= 1 ULP", ulp_exp <= 1);

  kokkos_rattle_tanh_f32_base(in_tanh.data(), N, b_f32.data(), N);
  kokkos_rattle_tanh_f32_opt(in_tanh.data(), N, o_f32.data(), N);
  kokkos_rattle_tanh_f32_floor(in_tanh.data(), N, f_f32.data(), N);
  uint32_t ulp_tanh = 0;
  for (size_t i = 0; i < N; ++i)
    ulp_tanh = std::max(ulp_tanh, ulp_diff_f32(f_f32[i], static_cast<float>(std::tanh(static_cast<double>(in_tanh[i])))));
  check("tanh_f32 base==opt", bit_equal_f32_vec(b_f32, o_f32));
  check("tanh_f32 base==floor", bit_equal_f32_vec(b_f32, f_f32));
  check("tanh_f32 <= 2 ULP", ulp_tanh <= 2);

  // Track 2: hypot & log (+ floor)
  kokkos_rattle_hypot_f32_base(in_hx.data(), N, in_hy.data(), N, b_f32.data(), N);
  kokkos_rattle_hypot_f32_opt(in_hx.data(), N, in_hy.data(), N, o_f32.data(), N);
  kokkos_rattle_hypot_f32_floor(in_hx.data(), N, in_hy.data(), N, f_f32.data(), N);
  uint32_t ulp_hypot = 0;
  for (size_t i = 0; i < N; ++i)
    ulp_hypot = std::max(ulp_hypot, ulp_diff_f32(f_f32[i], static_cast<float>(std::hypot(static_cast<double>(in_hx[i]), static_cast<double>(in_hy[i])))));
  check("hypot_f32 base==opt", bit_equal_f32_vec(b_f32, o_f32));
  check("hypot_f32 base==floor", bit_equal_f32_vec(b_f32, f_f32));
  check("hypot_f32 <= 2 ULP", ulp_hypot <= 2);

  kokkos_rattle_log_f32_base(in_log.data(), N, b_f32.data(), N);
  kokkos_rattle_log_f32_opt(in_log.data(), N, o_f32.data(), N);
  kokkos_rattle_log_f32_floor(in_log.data(), N, f_f32.data(), N);
  uint32_t ulp_log = 0;
  for (size_t i = 0; i < N; ++i)
    ulp_log = std::max(ulp_log, ulp_diff_f32(f_f32[i], static_cast<float>(std::log(static_cast<double>(in_log[i])))));
  check("log_f32 base==opt", bit_equal_f32_vec(b_f32, o_f32));
  check("log_f32 base==floor", bit_equal_f32_vec(b_f32, f_f32));
  check("log_f32 <= 1 ULP", ulp_log <= 1);

  // Track 3: complex SoA FMA (+ floor)
  kokkos_rattle_cmul_f32_base(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, b_r32.data(), N, b_i32.data(), N);
  kokkos_rattle_cmul_f32_opt(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, o_r32.data(), N, o_i32.data(), N);
  kokkos_rattle_cmul_f32_floor(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, f_r32.data(), N, f_i32.data(), N);
  check("cmul_f32 base==opt==floor", bit_equal_f32_vec(b_r32, o_r32) && bit_equal_f32_vec(b_i32, o_i32) &&
                                      bit_equal_f32_vec(b_r32, f_r32) && bit_equal_f32_vec(b_i32, f_i32));

  kokkos_rattle_conj_cmul_f32_base(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, b_r32.data(), N, b_i32.data(), N);
  kokkos_rattle_conj_cmul_f32_opt(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, o_r32.data(), N, o_i32.data(), N);
  kokkos_rattle_conj_cmul_f32_floor(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, f_r32.data(), N, f_i32.data(), N);
  check("conj_cmul_f32 base==opt==flr", bit_equal_f32_vec(b_r32, o_r32) && bit_equal_f32_vec(b_i32, o_i32) &&
                                         bit_equal_f32_vec(b_r32, f_r32) && bit_equal_f32_vec(b_i32, f_i32));

  std::fill(b_r32.begin(), b_r32.end(), 1.0f);
  std::fill(b_i32.begin(), b_i32.end(), -0.5f);
  o_r32 = b_r32; o_i32 = b_i32;
  f_r32 = b_r32; f_i32 = b_i32;
  kokkos_rattle_cmac_f32_base(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, b_r32.data(), N, b_i32.data(), N);
  kokkos_rattle_cmac_f32_opt(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, o_r32.data(), N, o_i32.data(), N);
  kokkos_rattle_cmac_f32_floor(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, f_r32.data(), N, f_i32.data(), N);
  check("cmac_f32 base==opt==floor", bit_equal_f32_vec(b_r32, o_r32) && bit_equal_f32_vec(b_i32, o_i32) &&
                                      bit_equal_f32_vec(b_r32, f_r32) && bit_equal_f32_vec(b_i32, f_i32));

  kokkos_rattle_mag_f32_base(ar32.data(), N, ai32.data(), N, b_f32.data(), N);
  kokkos_rattle_mag_f32_opt(ar32.data(), N, ai32.data(), N, o_f32.data(), N);
  check("mag_f32 base==opt", bit_equal_f32_vec(b_f32, o_f32));

  kokkos_rattle_cmul_f64_base(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, b_r64.data(), N, b_i64.data(), N);
  kokkos_rattle_cmul_f64_opt(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, o_r64.data(), N, o_i64.data(), N);
  kokkos_rattle_cmul_f64_floor(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, f_r64.data(), N, f_i64.data(), N);
  check("cmul_f64 base==opt==floor", bit_equal_f64_vec(b_r64, o_r64) && bit_equal_f64_vec(b_i64, o_i64) &&
                                      bit_equal_f64_vec(b_r64, f_r64) && bit_equal_f64_vec(b_i64, f_i64));

  std::fill(b_r64.begin(), b_r64.end(), 1.0);
  std::fill(b_i64.begin(), b_i64.end(), -0.5);
  o_r64 = b_r64; o_i64 = b_i64;
  f_r64 = b_r64; f_i64 = b_i64;
  kokkos_rattle_cmac_f64_base(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, b_r64.data(), N, b_i64.data(), N);
  kokkos_rattle_cmac_f64_opt(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, o_r64.data(), N, o_i64.data(), N);
  kokkos_rattle_cmac_f64_floor(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, f_r64.data(), N, f_i64.data(), N);
  check("cmac_f64 base==opt==floor", bit_equal_f64_vec(b_r64, o_r64) && bit_equal_f64_vec(b_i64, o_i64) &&
                                      bit_equal_f64_vec(b_r64, f_r64) && bit_equal_f64_vec(b_i64, f_i64));

  // Track 4: Regime A exact integer parity vs frozen C++ oracle (+ floor)
  uint64_t rb = kokkos_rattle_reduce_sum_u64_base(in_u64.data(), N);
  uint64_t ro = kokkos_rattle_reduce_sum_u64_opt(in_u64.data(), N);
  uint64_t rf = kokkos_rattle_reduce_sum_u64_floor(in_u64.data(), N);
  check("reduce_sum_u64 exact", rb == ro && ro == rf && rf == 2147450880ULL);

  uint64_t eb = kokkos_rattle_exscan_u64_base(in_u64.data(), N, b_u64.data(), N);
  uint64_t eo = kokkos_rattle_exscan_u64_opt(in_u64.data(), N, o_u64.data(), N);
  uint64_t ef = kokkos_rattle_exscan_u64_floor(in_u64.data(), N, f_u64.data(), N);
  check("exscan_u64 exact", eb == eo && eo == ef && b_u64 == o_u64 && f_u64 == ref_exscan);

  uint64_t ib = kokkos_rattle_inscan_u64_base(in_u64.data(), N, b_u64.data(), N);
  uint64_t io = kokkos_rattle_inscan_u64_opt(in_u64.data(), N, o_u64.data(), N);
  uint64_t ifl = kokkos_rattle_inscan_u64_floor(in_u64.data(), N, f_u64.data(), N);
  check("inscan_u64 exact", ib == io && io == ifl && b_u64 == o_u64 && f_u64 == ref_inscan);

  uint64_t sb = kokkos_rattle_xorshift64_base(123456789ULL, b_u64.data(), N);
  uint64_t so = kokkos_rattle_xorshift64_opt(123456789ULL, o_u64.data(), N);
  uint64_t sf = kokkos_rattle_xorshift64_floor(123456789ULL, f_u64.data(), N);
  check("xorshift64 exact", sb == so && so == sf && b_u64 == o_u64 && f_u64 == ref_xorshift64);

  if (fails != 0) {
    std::fprintf(stderr, "FAILED %d parity checks!\n", fails);
    return 1;
  }

  std::printf("\n=== Rattle FFI Pinned Benchmarks (libkokkos_rattle.so, N=%zu, rounds=%d) ===\n", N, rounds);
  auto report = [&](const char* name, double ns_b, double ns_o, double ns_f) {
    std::printf("%-18s : base=%7.3f  opt=%7.3f  floor=%7.3f ns/elem  (floor/opt=%5.2fx, floor/base=%5.2fx)\n",
                name, ns_b / N, ns_o / N, ns_f / N, ns_o / ns_f, ns_b / ns_f);
  };

  report("simd_exp_f32",
         bench_ns([&]() { kokkos_rattle_exp_f32_base(in_exp.data(), N, b_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_exp_f32_opt(in_exp.data(), N, o_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_exp_f32_floor(in_exp.data(), N, f_f32.data(), N); }, 5, rounds));
  report("simd_tanh_f32",
         bench_ns([&]() { kokkos_rattle_tanh_f32_base(in_tanh.data(), N, b_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_tanh_f32_opt(in_tanh.data(), N, o_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_tanh_f32_floor(in_tanh.data(), N, f_f32.data(), N); }, 5, rounds));
  report("simd_hypot_f32",
         bench_ns([&]() { kokkos_rattle_hypot_f32_base(in_hx.data(), N, in_hy.data(), N, b_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_hypot_f32_opt(in_hx.data(), N, in_hy.data(), N, o_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_hypot_f32_floor(in_hx.data(), N, in_hy.data(), N, f_f32.data(), N); }, 5, rounds));
  report("simd_log_f32",
         bench_ns([&]() { kokkos_rattle_log_f32_base(in_log.data(), N, b_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_log_f32_opt(in_log.data(), N, o_f32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_log_f32_floor(in_log.data(), N, f_f32.data(), N); }, 5, rounds));
  report("complex_mul_f32",
         bench_ns([&]() { kokkos_rattle_cmul_f32_base(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, b_r32.data(), N, b_i32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_cmul_f32_opt(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, o_r32.data(), N, o_i32.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_cmul_f32_floor(ar32.data(), N, ai32.data(), N, br32.data(), N, bi32.data(), N, f_r32.data(), N, f_i32.data(), N); }, 5, rounds));
  report("complex_mul_f64",
         bench_ns([&]() { kokkos_rattle_cmul_f64_base(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, b_r64.data(), N, b_i64.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_cmul_f64_opt(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, o_r64.data(), N, o_i64.data(), N); }, 5, rounds),
         bench_ns([&]() { kokkos_rattle_cmul_f64_floor(ar64.data(), N, ai64.data(), N, br64.data(), N, bi64.data(), N, f_r64.data(), N, f_i64.data(), N); }, 5, rounds));
  volatile uint64_t sink = 0;
  report("reduce_sum_u64",
         bench_ns([&]() { sink = kokkos_rattle_reduce_sum_u64_base(in_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_reduce_sum_u64_opt(in_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_reduce_sum_u64_floor(in_u64.data(), N); }, 5, rounds));
  report("exscan_u64",
         bench_ns([&]() { sink = kokkos_rattle_exscan_u64_base(in_u64.data(), N, b_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_exscan_u64_opt(in_u64.data(), N, o_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_exscan_u64_floor(in_u64.data(), N, f_u64.data(), N); }, 5, rounds));
  report("inscan_u64",
         bench_ns([&]() { sink = kokkos_rattle_inscan_u64_base(in_u64.data(), N, b_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_inscan_u64_opt(in_u64.data(), N, o_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_inscan_u64_floor(in_u64.data(), N, f_u64.data(), N); }, 5, rounds));
  report("xorshift64_u64",
         bench_ns([&]() { sink = kokkos_rattle_xorshift64_base(123456789ULL, b_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_xorshift64_opt(123456789ULL, o_u64.data(), N); }, 5, rounds),
         bench_ns([&]() { sink = kokkos_rattle_xorshift64_floor(123456789ULL, f_u64.data(), N); }, 5, rounds));
  (void)sink;

  std::printf("ALL 22 DIRECT RATTLE FFI PARITY CHECKS PASSED (max_ulp: exp=%u tanh=%u hypot=%u log=%u)\n",
              ulp_exp, ulp_tanh, ulp_hypot, ulp_log);
  return 0;
}
