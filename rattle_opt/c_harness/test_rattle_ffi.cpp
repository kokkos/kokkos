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

static uint64_t ulp_diff_f64(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return 0;
  if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFFFFFFFFFULL;
  uint64_t ua, ub;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  if ((ua & 0x7FFFFFFFFFFFFFFFULL) == 0 && (ub & 0x7FFFFFFFFFFFFFFFULL) == 0) {
    return (ua == ub) ? 0ULL : 1ULL;
  }
  int64_t ia = (ua & 0x8000000000000000ULL)
                   ? static_cast<int64_t>(0x8000000000000000ULL - ua)
                   : static_cast<int64_t>(ua);
  int64_t ib = (ub & 0x8000000000000000ULL)
                   ? static_cast<int64_t>(0x8000000000000000ULL - ub)
                   : static_cast<int64_t>(ub);
  if (ia >= ib) return static_cast<uint64_t>(ia) - static_cast<uint64_t>(ib);
  return static_cast<uint64_t>(ib) - static_cast<uint64_t>(ia);
}

static float bits_to_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static uint32_t f32_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

static double bits_to_f64(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

static uint64_t f64_to_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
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
  check("tanh_f32_floor <= 1 ULP", ulp_tanh <= 1);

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

  // ============================================================================
  // Exhaustive 2^32 binary32 audit of kokkos_rattle_tanh_f32_floor
  // ============================================================================
  {
    constexpr size_t CHUNK = 65536;
    std::vector<float> x_pos(CHUNK), x_neg(CHUNK), y_pos(CHUNK), y_neg(CHUNK);
    uint64_t mono_viol = 0, range_viol = 0, odd_viol = 0, nan_viol = 0;
    uint32_t exh_max_ulp = 0;
    float prev_pos = 0.0f;
    float prev_neg = 0.0f;
    for (uint64_t base = 0; base < 0x80000000ULL; base += CHUNK) {
      for (size_t j = 0; j < CHUNK; ++j) {
        uint32_t u = static_cast<uint32_t>(base + j);
        x_pos[j] = bits_to_f32(u);
        x_neg[j] = bits_to_f32(u | 0x80000000u);
      }
      kokkos_rattle_tanh_f32_floor(x_pos.data(), CHUNK, y_pos.data(), CHUNK);
      kokkos_rattle_tanh_f32_floor(x_neg.data(), CHUNK, y_neg.data(), CHUNK);
      for (size_t j = 0; j < CHUNK; ++j) {
        uint32_t u = static_cast<uint32_t>(base + j);
        float yp = y_pos[j];
        float yn = y_neg[j];
        if (u <= 0x7F800000u) {
          if (std::isnan(yp) || std::isnan(yn) || yp < 0.0f || yp > 1.0f || yn < -1.0f || yn > 0.0f) {
            ++range_viol;
          }
          if (u == 0) {
            if (f32_to_bits(yp) != 0x00000000u || f32_to_bits(yn) != 0x80000000u) ++odd_viol;
          } else {
            if (!(yp >= prev_pos)) ++mono_viol;
            if (!(yn <= prev_neg)) ++mono_viol;
          }
          prev_pos = yp;
          prev_neg = yn;
          if (f32_to_bits(yn) != (f32_to_bits(yp) ^ 0x80000000u)) ++odd_viol;
          float ref;
          if (u < 0x39000000u) {
            ref = x_pos[j];
          } else if (u >= 0x41200000u) {
            ref = 1.0f;
          } else {
            ref = static_cast<float>(std::tanh(static_cast<double>(x_pos[j])));
          }
          uint32_t d = ulp_diff_f32(yp, ref);
          if (d > exh_max_ulp) exh_max_ulp = d;
        } else {
          if (!std::isnan(yp) || !std::isnan(yn)) ++nan_viol;
        }
      }
    }
    std::printf("EXHAUSTIVE 2^32 tanh_f32_floor: max_ulp=%u mono_viol=%llu range_viol=%llu odd_viol=%llu nan_viol=%llu\n",
                exh_max_ulp,
                static_cast<unsigned long long>(mono_viol),
                static_cast<unsigned long long>(range_viol),
                static_cast<unsigned long long>(odd_viol),
                static_cast<unsigned long long>(nan_viol));
    check("tanh_f32_floor 2^32 mono=0", mono_viol == 0);
    check("tanh_f32_floor 2^32 rng=0", range_viol == 0);
    check("tanh_f32_floor 2^32 odd=0", odd_viol == 0);
    check("tanh_f32_floor 2^32 nan=0", nan_viol == 0);
    check("tanh_f32_floor 2^32 <=1ULP", exh_max_ulp <= 1);
  }

  // ============================================================================
  // Dense f64 floor parity, ULP, special-value & invariant audit
  // ============================================================================
  uint64_t f64_ulp_exp = 0, f64_ulp_tanh = 0, f64_ulp_hypot = 0, f64_ulp_log = 0;
  // 1. exp_f64_floor
  {
    std::vector<double> xs;
    xs.reserve(300000);
    xs.push_back(-INFINITY);
    for (int i = 0; i <= 200000; ++i) {
      xs.push_back(-750.0 + (1465.0 * static_cast<double>(i)) / 200000.0);
    }
    double anchors[] = {-745.1332191019412, -709.782712893384, -708.3964185322641, -700.0,
                        -1.0, 0.0, 1.0, 700.0, 709.782712893384};
    for (double a : anchors) {
      uint64_t ua = f64_to_bits(a);
      bool neg = (ua >> 63) != 0;
      uint64_t mag = ua & 0x7FFFFFFFFFFFFFFFULL;
      for (int d = -2048; d <= 2048; ++d) {
        int64_t m = static_cast<int64_t>(mag) + d;
        if (m >= 0 && static_cast<uint64_t>(m) < 0x7FF0000000000000ULL) {
          xs.push_back(bits_to_f64((neg ? 0x8000000000000000ULL : 0ULL) | static_cast<uint64_t>(m)));
        }
      }
    }
    xs.push_back(-0.0);
    xs.push_back(+0.0);
    xs.push_back(+INFINITY);
    std::sort(xs.begin(), xs.end());
    std::vector<double> ys(xs.size());
    kokkos_rattle_exp_f64_floor(xs.data(), xs.size(), ys.data(), ys.size());
    uint64_t mono_viol = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
      if (i > 0 && !(ys[i] >= ys[i - 1])) ++mono_viol;
      double ref = static_cast<double>(std::expl(static_cast<long double>(xs[i])));
      uint64_t u = ulp_diff_f64(ys[i], ref);
      if (u > f64_ulp_exp) f64_ulp_exp = u;
    }
    // Special values & unaligned tail check
    std::vector<double> sp = {NAN, -INFINITY, +INFINITY, -0.0, +0.0, -700.0, 700.0, 709.782712893384, -745.0};
    std::vector<double> sy(sp.size());
    kokkos_rattle_exp_f64_floor(sp.data(), sp.size(), sy.data(), sy.size());
    bool sp_ok = std::isnan(sy[0]) && sy[1] == 0.0 && std::isinf(sy[2]) && sy[2] > 0 && sy[3] == 1.0 && sy[4] == 1.0;
    std::printf("DENSE f64 exp_f64_floor   (n=%zu): max_ulp=%llu mono_viol=%llu special=%s\n",
                xs.size(), static_cast<unsigned long long>(f64_ulp_exp),
                static_cast<unsigned long long>(mono_viol), sp_ok ? "OK" : "FAIL");
    check("exp_f64_floor <= 1 ULP", f64_ulp_exp <= 1);
    check("exp_f64_floor mono=0", mono_viol == 0 && sp_ok);
  }

  // 2. tanh_f64_floor
  {
    std::vector<double> pos;
    pos.reserve(300000);
    pos.push_back(0.0);
    for (uint64_t u = 1; u <= 256; ++u) pos.push_back(bits_to_f64(u));
    for (int i = 1; i <= 200000; ++i) {
      pos.push_back((25.0 * static_cast<double>(i)) / 200000.0);
    }
    double anchors[] = {0.1, 0.5, 0.5625, 1.0, 19.061547465398498, 20.0};
    for (double a : anchors) {
      uint64_t ua = f64_to_bits(a);
      for (int d = -4096; d <= 4096; ++d) {
        pos.push_back(bits_to_f64(ua + static_cast<int64_t>(d)));
      }
    }
    pos.push_back(+INFINITY);
    std::sort(pos.begin(), pos.end());
    std::vector<double> neg(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) neg[i] = -pos[i];
    std::vector<double> yp(pos.size()), yn(pos.size());
    kokkos_rattle_tanh_f64_floor(pos.data(), pos.size(), yp.data(), yp.size());
    kokkos_rattle_tanh_f64_floor(neg.data(), neg.size(), yn.data(), yn.size());
    uint64_t mono_viol = 0, range_viol = 0, odd_viol = 0;
    for (size_t i = 0; i < pos.size(); ++i) {
      if (std::isnan(yp[i]) || std::isnan(yn[i]) || yp[i] < 0.0 || yp[i] > 1.0 || yn[i] < -1.0 || yn[i] > 0.0)
        ++range_viol;
      if (i > 0) {
        if (!(yp[i] >= yp[i - 1])) ++mono_viol;
        if (!(yn[i] <= yn[i - 1])) ++mono_viol;
      }
      if (f64_to_bits(yn[i]) != (f64_to_bits(yp[i]) ^ 0x8000000000000000ULL)) ++odd_viol;
      double ref = static_cast<double>(std::tanhl(static_cast<long double>(pos[i])));
      uint64_t u = ulp_diff_f64(yp[i], ref);
      if (u > f64_ulp_tanh) f64_ulp_tanh = u;
    }
    double nan_in[3] = {NAN, -0.0, +0.0}, nan_out[3] = {0, 0, 0};
    kokkos_rattle_tanh_f64_floor(nan_in, 3, nan_out, 3);
    bool sp_ok = std::isnan(nan_out[0]) && f64_to_bits(nan_out[1]) == 0x8000000000000000ULL &&
                 f64_to_bits(nan_out[2]) == 0x0000000000000000ULL;
    std::printf("DENSE f64 tanh_f64_floor  (n=%zu): max_ulp=%llu mono_viol=%llu range_viol=%llu odd_viol=%llu special=%s\n",
                pos.size() * 2, static_cast<unsigned long long>(f64_ulp_tanh),
                static_cast<unsigned long long>(mono_viol),
                static_cast<unsigned long long>(range_viol),
                static_cast<unsigned long long>(odd_viol), sp_ok ? "OK" : "FAIL");
    check("tanh_f64_floor <= 1 ULP", f64_ulp_tanh <= 1);
    check("tanh_f64_floor inv=0", mono_viol == 0 && range_viol == 0 && odd_viol == 0 && sp_ok);
  }

  // 3. hypot_f64_floor
  {
    std::vector<double> hx, hy;
    hx.reserve(250000);
    hy.reserve(250000);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      return rng;
    };
    auto rand_wide = [&]() {
      int exp = static_cast<int>(next_u64() % 2046) + 1;  // normal exponents 1..2046
      uint64_t mant = next_u64() & 0x000FFFFFFFFFFFFFULL;
      uint64_t sign = (next_u64() & 1ULL) << 63;
      return bits_to_f64(sign | (static_cast<uint64_t>(exp) << 52) | mant);
    };
    for (int i = 0; i < 200000; ++i) {
      double a = rand_wide();
      double b = rand_wide();
      if (i % 3 == 0) {
        // Same-scale pair to stress cancellation/rounding
        uint64_t ua = f64_to_bits(a);
        uint64_t exp = (ua >> 52) & 0x7FFULL;
        uint64_t mant = next_u64() & 0x000FFFFFFFFFFFFFULL;
        b = bits_to_f64(((next_u64() & 1ULL) << 63) | (exp << 52) | mant);
      }
      hx.push_back(a);
      hy.push_back(b);
    }
    // Extreme & subnormal pairs
    double edges[] = {0.0, -0.0, bits_to_f64(1), bits_to_f64(0x000FFFFFFFFFFFFFULL),
                      1e-308, 1e-200, 1.0, 1e200, 1e308, 1.7976931348623157e308,
                      +INFINITY, -INFINITY, NAN};
    for (double a : edges) {
      for (double b : edges) {
        hx.push_back(a);
        hy.push_back(b);
      }
    }
    std::vector<double> ho(hx.size()), ho_sw(hx.size());
    kokkos_rattle_hypot_f64_floor(hx.data(), hx.size(), hy.data(), hy.size(), ho.data(), ho.size());
    kokkos_rattle_hypot_f64_floor(hy.data(), hy.size(), hx.data(), hx.size(), ho_sw.data(), ho_sw.size());
    uint64_t lb_viol = 0, comm_viol = 0;
    for (size_t i = 0; i < hx.size(); ++i) {
      if (std::isnan(ho[i]) && std::isnan(ho_sw[i])) {
        // both NaN OK
      } else if (f64_to_bits(ho[i]) != f64_to_bits(ho_sw[i])) {
        ++comm_viol;
      }
      if (!std::isnan(hx[i]) && !std::isnan(hy[i])) {
        double m = std::max(std::fabs(hx[i]), std::fabs(hy[i]));
        if (!(ho[i] >= m)) ++lb_viol;
      }
      double ref = static_cast<double>(std::hypotl(static_cast<long double>(hx[i]), static_cast<long double>(hy[i])));
      uint64_t u = ulp_diff_f64(ho[i], ref);
      if (u > f64_ulp_hypot) f64_ulp_hypot = u;
    }
    // Monotonicity sweep fixing y = 1.5
    std::vector<double> mx(50000), my(50000, 1.5), mo(50000);
    for (size_t i = 0; i < mx.size(); ++i) mx[i] = static_cast<double>(i) * 0.001;
    kokkos_rattle_hypot_f64_floor(mx.data(), mx.size(), my.data(), my.size(), mo.data(), mo.size());
    uint64_t mono_viol = 0;
    for (size_t i = 1; i < mo.size(); ++i) {
      if (!(mo[i] >= mo[i - 1])) ++mono_viol;
    }
    std::printf("DENSE f64 hypot_f64_floor (n=%zu): max_ulp=%llu lb_viol=%llu comm_viol=%llu mono_viol=%llu\n",
                hx.size(), static_cast<unsigned long long>(f64_ulp_hypot),
                static_cast<unsigned long long>(lb_viol),
                static_cast<unsigned long long>(comm_viol),
                static_cast<unsigned long long>(mono_viol));
    check("hypot_f64_floor <= 2 ULP", f64_ulp_hypot <= 2);
    check("hypot_f64_floor inv=0", lb_viol == 0 && comm_viol == 0 && mono_viol == 0);
  }

  // 4. log_f64_floor
  {
    std::vector<double> lx;
    lx.reserve(300000);
    for (uint64_t u = 1; u <= 2048; ++u) lx.push_back(bits_to_f64(u));
    // Log-spaced across entire positive finite range [2^-1074, 2^1023]
    for (int i = 0; i <= 200000; ++i) {
      double t = -1073.0 + (2096.0 * static_cast<double>(i)) / 200000.0;
      lx.push_back(std::exp2(t));
    }
    // Dense around 1.0, sqrt(2)/2, sqrt(2), 2.0
    double anchors[] = {0.5, 0.7071067811865476, 1.0, 1.4142135623730951, 2.0};
    for (double a : anchors) {
      uint64_t ua = f64_to_bits(a);
      for (int d = -4096; d <= 4096; ++d) {
        lx.push_back(bits_to_f64(ua + static_cast<int64_t>(d)));
      }
    }
    lx.push_back(+INFINITY);
    std::sort(lx.begin(), lx.end());
    std::vector<double> ly(lx.size());
    kokkos_rattle_log_f64_floor(lx.data(), lx.size(), ly.data(), ly.size());
    uint64_t mono_viol = 0;
    for (size_t i = 0; i < lx.size(); ++i) {
      if (i > 0 && !(ly[i] >= ly[i - 1])) ++mono_viol;
      double ref = static_cast<double>(std::logl(static_cast<long double>(lx[i])));
      uint64_t u = ulp_diff_f64(ly[i], ref);
      if (u > f64_ulp_log) f64_ulp_log = u;
    }
    std::vector<double> sp = {NAN, -1.0, -INFINITY, -0.0, +0.0, 1.0, +INFINITY};
    std::vector<double> sy(sp.size());
    kokkos_rattle_log_f64_floor(sp.data(), sp.size(), sy.data(), sy.size());
    bool sp_ok = std::isnan(sy[0]) && std::isnan(sy[1]) && std::isnan(sy[2]) &&
                 std::isinf(sy[3]) && sy[3] < 0 && std::isinf(sy[4]) && sy[4] < 0 &&
                 f64_to_bits(sy[5]) == 0ULL && std::isinf(sy[6]) && sy[6] > 0;
    std::printf("DENSE f64 log_f64_floor   (n=%zu): max_ulp=%llu mono_viol=%llu special=%s\n",
                lx.size(), static_cast<unsigned long long>(f64_ulp_log),
                static_cast<unsigned long long>(mono_viol), sp_ok ? "OK" : "FAIL");
    check("log_f64_floor <= 1 ULP", f64_ulp_log <= 1);
    check("log_f64_floor mono=0", mono_viol == 0 && sp_ok);
  }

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

  // f64 floor kernels (N=65536, matching f32 inputs widened to f64)
  std::vector<double> in_exp64(N), in_tanh64(N), in_hx64(N), in_hy64(N), in_log64(N), out_f64(N);
  for (size_t i = 0; i < N; ++i) {
    in_exp64[i] = static_cast<double>(in_exp[i]);
    in_tanh64[i] = static_cast<double>(in_tanh[i]);
    in_hx64[i] = static_cast<double>(in_hx[i]);
    in_hy64[i] = static_cast<double>(in_hy[i]);
    in_log64[i] = static_cast<double>(in_log[i]);
  }
  auto report_f64 = [&](const char* name, double ns_f) {
    std::printf("%-18s : floor=%7.3f ns/elem\n", name, ns_f / N);
  };
  report_f64("simd_exp_f64",
             bench_ns([&]() { kokkos_rattle_exp_f64_floor(in_exp64.data(), N, out_f64.data(), N); }, 5, rounds));
  report_f64("simd_tanh_f64",
             bench_ns([&]() { kokkos_rattle_tanh_f64_floor(in_tanh64.data(), N, out_f64.data(), N); }, 5, rounds));
  report_f64("simd_hypot_f64",
             bench_ns([&]() { kokkos_rattle_hypot_f64_floor(in_hx64.data(), N, in_hy64.data(), N, out_f64.data(), N); }, 5, rounds));
  report_f64("simd_log_f64",
             bench_ns([&]() { kokkos_rattle_log_f64_floor(in_log64.data(), N, out_f64.data(), N); }, 5, rounds));

  std::printf("ALL DIRECT RATTLE FFI PARITY CHECKS PASSED (f32 max_ulp: exp=%u tanh=%u hypot=%u log=%u | f64 max_ulp: exp=%llu tanh=%llu hypot=%llu log=%llu)\n",
              ulp_exp, ulp_tanh, ulp_hypot, ulp_log,
              static_cast<unsigned long long>(f64_ulp_exp),
              static_cast<unsigned long long>(f64_ulp_tanh),
              static_cast<unsigned long long>(f64_ulp_hypot),
              static_cast<unsigned long long>(f64_ulp_log));
  return 0;
}
