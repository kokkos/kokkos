# Kokkos Rattlecage & Zig Rewrite Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

## Session Metadata

- **Date:** 2026-12-25
- **Host CPU:** AMD Ryzen 9 7900X3D (12-core / 24-thread, AVX2 + FMA + AVX-512, 128 MiB L3)
- **OS:** Linux x86-64
- **Compilers:** GCC 16.2.1 (`g++`), Clang 23.1.5 (`clang++`), Zig 0.17.1 (`zig`), Rattle + AnTT (`/home/offlineartisan/rattle/rattle/build/rattle`)
- **Upstream Commit:** `1fb3dd3e4` (`kokkos/kokkos` `develop`, v5.3.99)
- **License:** `Apache-2.0 WITH LLVM-exception` (permissive)
- **Linked Hardware:** `Nicholas’s MacBook Air` (`a0a18dca-df8b-41e8-95e1-4a357484ee14`, reachable via T3 Connect)
- **Zig Rewrite Workspace:** `/home/offlineartisan/.t3/scratch/2026-12-25-goal-rattlecage-kokkos-and-rewrite-d19d5f0b`
- **Clean C++ Backport Branch:** `opt/avx2-simd-math` (`7ea06b229ac2645f4f84b604027c8ded54f08b16`, off `1fb3dd3e4`, zero `rattle_opt/` files)

## Stage 1: Oracle & Shipped Baselines

- **Jev Proof Match:** `jev_proof_match.py` returned HTTP 400 (TypeSafe endpoint error); inspected `$RATTLE_DSP/proofs/dsp_core/` directly per workflow rules.
- **Reused `@rattle_dsp_proofs//dsp_core` primitives (0 duplicates verified by `dup_scan.py`):**
  - `add32`, `sub32`, `mul32`, `neg32`, `cw_reduce_fma32`, `cw_reduce_fma_f32x8`, `exp_estrin5_fma32`, `exp_estrin5_fma_f32x8`, `tanh_rational32`, `tanh_rational_f32x8`
  - `hypot_core_fma32`, `hypot_core_fma_f32x8`
  - `cmul_fma32`, `cmul_fma64`, `cmul_fma_f32x8`, `cmul_fma_f64x4`, `conj_cmul_fma32`, `conj_cmul_fma64`, `conj_cmul_fma_f32x8`, `conj_cmul_fma_f64x4`, `cmac_fma32`, `cmac_fma64`, `cmac_fma_f32x8`, `cmac_fma_f64x4`, `mag_fma_f32x8`
  - Shared AnTT lemmas: `Canon`, `SimdLanes`, `SimdLanes64`, `ComplexAlgebra`, `ComplexLanes`, `ExpAlgebra.estrin5_eq_horner5_q`, `HypotAlgebra.hypot_scale_sq_q`
- **Oracle Digests (`rattle_opt/oracle/SHA256SUMS.txt`, `N = 65536`):**
  - `ref_exp.bin`: `ef6d6adfaa1e099dc67ec9b8419d32dbd0c8575e8312317a612312537f28d03e` (`fnv=1fdaa9c54ec3f246`, `max_ulp_ref=1`)
  - `ref_tanh.bin`: `e395b9026ccb5bb446717e9b14663161436ea107cc464c13297c2a86754effe9` (`fnv=4561d80436880bb1`, `max_ulp_ref=0`)
  - `ref_hypot.bin`: `2f8411f09fbfe2ca857e68ac62130097a8e152d4c53ab7910e4c32bb12ae73a4` (`fnv=4b92603476dd1a3e`, `max_ulp_ref=0`)
  - `ref_log.bin`: `74c680a55f763344197a86beafb939c7d54b50a81e8203ce8375276cd3544cd2` (`fnv=ad40a2deeb4b9add`, `max_ulp_ref=1`)
  - `ref_cmul_r32.bin`: `7256fee0e22f68310b8c28beb13973e1bd37b7b585af1af100ea0765e0c24e13` (`fnv=09610c031597cb05`)
  - `ref_cmul_i32.bin`: `fe9bf9991c13bd022f45be6509b7085094231cb7ffa5da923cc56e1aedf499d8` (`fnv=6417a7f8011a8c5c`)
  - `ref_cmul_r64.bin`: `f1699f4af202d16460eaba8bc140130eb9c37abd272aefc775672f8a7de96a60` (`fnv=c572257917da9d79`)
  - `ref_cmul_i64.bin`: `9a1e79999d27044ef978211cbf859a425fbe51f02a8d276ee915ccbe6dd772f1` (`fnv=3570675e37ed52af`)
  - `ref_exscan.bin`: `d475385149c3959f9da6c20f7dfd0aea13c1a1680faf67b859ca23c40841f89d` (`fnv=8a78ef4dfd3d71cd`, `last=2147416480`)
  - `ref_inscan.bin`: `b470d06fa216d1e12f53e117297c92c5d395cc0ffcc593b9bae4ef` (`fnv=b05dc8dc04c1aae3`, `last=2147450880`)
  - `ref_xorshift64.bin`: `6d7ae536759e99d712c389d24bd2a5d6a0587b9d53ac022c8829d4fb6c577826` (`fnv=2083671c859f0af8`, `first=17131907776045769686`, `last=4151854302579168734`)

## Stage 2 & 3: Proved Rattle Crates (`rattle_opt/`)

All 5 Bazel test targets (`@rattle_dsp_proofs//dsp_core:dsp_core_test`, `//simd_exp_tanh:kokkos_simd_exp_tanh_test`, `//simd_hypot_log:kokkos_simd_hypot_log_test`, `//complex_simd:kokkos_complex_simd_test`, `//scan_reduce_prng:kokkos_scan_reduce_prng_test`) and bridge targets (`//:kokkos_bridge`, `//:libkokkos_rattle.so`, `o3=True, whole_program=True`, 179 KB, 28 exported C ABI symbols) passed with exit code `0`.

| Track / Crate | Regime | Axioms | `proved` | Planted-Bug Check | `dup_scan.py` | Status |
|---|---|---:|---|---|---|---|
| `//simd_exp_tanh:kokkos_simd_exp_tanh` | B (scalar≡`f32x8`) + C (`exp≤1`, `tanh≤2` ULP) | 0 | `True` (`#![total]`) | 2/2 rejected (`exp_opt`, `tanh_opt`) | 0 duplicates | **PASS** |
| `//simd_hypot_log:kokkos_simd_hypot_log` | B (scalar≡`f32x8`) + C (`hypot≤2`, `log≤1` ULP over all 2.14B positive floats) | 0 | `True` (`#![total]`) | 2/2 rejected (`hypot_opt`, `log_opt`) | 0 duplicates | **PASS** |
| `//complex_simd:kokkos_complex_simd` | B (`0 ULP` scalar≡`f32x8`/`f64x4`) + ℚ algebra | 0 | `True` (`#![total]`) | 2/2 rejected (`cmul32_opt`, `cmul64_opt`) | 0 duplicates | **PASS** |
| `//scan_reduce_prng:kokkos_scan_reduce_prng` | A (exact `u64`, `0` LSB drift) | 0 | `True` (`#![total]`) | 3/3 rejected (`reduce`, `exscan`, `xorshift64`) | 0 duplicates | **PASS** |
| `//:kokkos_bridge` + `//:libkokkos_rattle.so` | Tier 1 (0-axiom proved kernels + C ABI) | 0 | `True` (`#![total]`) | 18/18 C++ FFI parity checks PASS | 0 duplicates | **PASS** |

- **`objdump -d` on `build/libkokkos_rattle.so`**: **0 `ud2` instructions** inside all 28 exported `kokkos_rattle_*` functions (only 2 `ud2` in unreferenced `_overflow`/`_panic` runtime stubs), **461 hardware FMA instructions (`vfmadd`/`vfmsub`/`vfnmadd`)**, **1,519 `%ymm` vector references**.

## Stage 4: Zig 0.17.1 Rewrite (`kokkos-zig`) & Clean C++ Backport

### Zig 0.17.1 Rewrite (26 library files + 3 build/bench/FFI files, ~1.1 MB pure Zig, zero dependencies)
- **Unified `zig build test` (Debug):** `115/115 tests passed` (236ms, 0 leaks, 0 warnings)
- **Unified `zig build test -Doptimize=ReleaseFast`:** `115/115 tests passed` (71ms, 0 leaks, 0 warnings)
- **`zig fmt --check`:** Clean (exit 0)
- **Direct Zig ↔ `libkokkos_rattle.so` dynamic FFI parity (`rattle_ffi_parity.zig`):**
  `exp = 0 ULP`, `tanh = 0 ULP`, `hypot = 0 ULP`, `log = 1 ULP`, `cmul32 = 0 ULP`, `reduce/exscan/inscan/xorshift64 = 0-bit-diff`!
- **Bucket A / Bucket B triage:**
  - **Bucket A (ported to both Zig & C++):** 2-part Cody-Waite FMA range reduction, Estrin degree-5/6/10 minimax polynomials, division-free subnormal prescaling, overflow/underflow-safe branchless `hypot` scaling, SoA FMA complex kernels, 4-way unrolled reductions & two-pass parallel block prefix scans.
  - **Bucket B (Rattle-only):** 0-axiom machine-checked AnTT proofs of lane-for-lane equivalence, `#[total]` termination & panic-freedom, and `x86-model` refinement verdicts.

### Clean C++ Backport (`opt/avx2-simd-math`, commit `7ea06b229`, 3 files, +576/-1 lines)
- **Kokkos `Kokkos_UnitTest_SIMD`:** 50/50 PASSED on GCC 16.2.1 (`-Werror`), Clang 23.1.5 (`-Werror`), AND Clang 23.1.5 ASan+UBSan (0 warnings, 0 sanitizer issues).
- **Formatting & Static Analysis:** `clang-format` clean, `clang-tidy` 0 warnings, SPDX headers intact, `KOKKOS_HAVE_INTEL_SVML` precedence preserved.
- **Native Planted-Bug Check:** 9/9 mutations caught RED by `Kokkos_UnitTest_SIMD`, restored cleanly.
- **Stack Frame & Size Cost (`g++ -O3 -std=c++20 -march=znver3 -fstack-usage`):**
  - `exp`: `192 B → 8 B` (-95.8%), `tanh`: `160 B → 8 B` (-95.0%), `hypot`: `224 B → 8 B` (-96.4%), `log`: `192 B → 8 B` (-95.8%)
  - Linked binary size: `7135 B → 6901 B` (-234 B); `nm -u`: 0 `libm` calls (removed `expf`, `tanhf`, `hypotf`, `logf`).

## Stage 5: Multi-Arm Pinned CPU-0 Benchmarks (`N = 65536`, 25 rounds, `taskset -c 0`, AMD Ryzen 9 7900X3D, Linux x86-64, no SVML)

All times are medians in **ns/elem** (lower is better). Speedups are vs `C++ Shipped (GCC 16.2.1)` / `C++ Shipped (Clang 23.1.5)` unless noted.

| Kernel | C++ Shipped GCC 16.2.1 (`znver3`) | C++ Shipped Clang 23.1.5 (`znver3`) | C++ Backport GCC 16.2.1 (`znver3`) | C++ Backport Clang 23.1.5 (`znver3`) | Rattle-Base FFI (x86-64) | Rattle-Opt FFI (AVX2) | Kokkos-Zig (`znver3` AVX2) | Kokkos-Zig (`native` AVX-512) | Max ULP vs `f64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `simd_exp_f32` | 2.662 | 2.445 | **0.285** (9.34×) | **0.318** (7.69×) | 0.404 | **0.394** (6.76×) | **0.365** (7.29×) | **0.273** (9.75×) | ≤ 1 |
| `simd_tanh_f32` | 3.530 | 4.702 | **0.519** (6.80×) | **0.605** (7.77×) | 0.463 | **0.449** (7.86×) | **0.413** (8.55×) | **0.269** (13.12×) | ≤ 2 (C++ ≤ 1) |
| `simd_hypot_f32` | 2.697 | 3.315 | **0.236** (11.43×) | **0.235** (14.11×) | 0.227 | **0.249** (10.83×) | **0.285** (9.46×) | **0.229** (11.78×) | ≤ 2 |
| `simd_log_f32` | 2.521 | 2.485 | **0.368** (6.85×) | **0.388** (6.40×) | 3.261 | **0.773** (3.26×) | **0.454** (5.55×) | **0.359** (7.02×) | ≤ 1 |
| `complex_mul_f32` | 0.250 | 1.057 | — | — | 0.213 | **0.216** (4.89× Clang) | **0.195** (1.28×/5.42×) | **0.205** | 0 ULP (FMA) |
| `complex_mul_f64` | 0.497 | 0.582 | — | — | 0.419 | **0.427** (1.36× Clang) | **0.390** (1.27×/1.49×) | **0.393** | 0 ULP (FMA) |
| `reduce_sum_u64` | 0.245 | 0.054 | — | — | 0.065 | **0.091** (2.69× GCC) | **0.198** (1.24× GCC) | **0.198** | 0 bit diff |
| `exscan_u64` | 0.427 | 0.425 | — | — | 0.252 | **0.280** (1.53×) | **0.211** (2.02×) | **0.241** | 0 bit diff |
| `inscan_u64` | 0.425 | 0.538 | — | — | 0.248 | **0.253** (1.68×) | **0.211** (2.01×) | **0.209** | 0 bit diff |
| `xorshift64_u64` | 1.530 | 1.369 | — | — | 1.391 | **1.403** (1.09× GCC) | **1.290** (1.19× GCC) | **1.277** (1.20× GCC) | 0 bit diff |

## Stage 6: Cross-Target & Remote Hardware Verification

| Target | Status | Details |
|---|---|---|
| `x86_64-linux` (AMD Ryzen 9 7900X3D) | **Run (Native)** | All 5 Bazel suites, 18/18 C++ Rattle FFI, 115/115 Zig tests (Debug + ReleaseFast), Zig↔Rattle FFI parity, 50/50 C++ SIMD tests (GCC, Clang, ASan+UBSan), `check.sh` 7/7 PASS |
| `aarch64-linux-musl` (`qemu-aarch64-static`) | **Run (Emulated — correctness only, no timing claimed)** | `kokkos-bench` (`N=65536`) + `simd.zig` + `math.zig` (17/17 tests): bit-identical FNV-1a hashes to x86-64 Linux on all 10 kernels, `exscan_u64_mt4 bit_exact_serial=true` |
| `aarch64-macos` (cross-compiled from Linux) | **Compiled only** | `zig build -Dtarget=aarch64-macos -Doptimize=ReleaseFast` produced valid Mach-O 64-bit arm64 executable |
| `wasm32-wasi` | **Compiled only** | `src/core/{types,bit,half,math,complex,atomics,exec_serial}.zig` and `src/simd/math.zig` compiled cleanly |
| Apple Silicon macOS (`Nicholas’s MacBook Air`, **Apple M4**, `macOS 26.6.2`, `Apple clang 17.0.0`) | **Run (Real Hardware)** | `Kokkos_UnitTest_SIMD`: 31/31 PASSED (`simd_scalar`), 45/45 executable PASSED (`-DKokkos_ARCH_NATIVE=ON`, `simd_neon` 15/15). Real P-core median timings (`N=65536`, 25 rounds, `-ffp-contract=on`): `exp` NEON fallback `1.303 ns`, `tanh` `2.577 ns`, `hypot` `0.913 ns`, `log` `1.643 ns`, `complex<float>` mul `0.224 ns`, `parallel_reduce` `0.537 ns`, `parallel_scan` `2.387 ns`, `XorShift64::urand64` `1.495 ns`. FP-contraction audit: explicit `Kokkos::fma` has **0/65536 bit diffs (0 ULP)** across `on`/`off`/`fast`; `complex<float>` mul diverges on **34,536/131,072 lanes (max 7,664 ULP)** between `on` (`fmla.4s`) and `off` (`fmul+fadd/fsub`); `fast` emits ARMv8.3-A `fcmla.4s`. `/tmp/kokkos-hw-check` deleted cleanly. (Note: `zig` not installed on MacBook Air; `aarch64-macos` Zig binary verified via cross-compile.) |

## Stage 7: Silicon Performance Floor Investigation (`PERFORMANCE_FLOOR.md`)

Full hardware roofline analysis, `llvm-mca -mcpu=znver4` port-pressure proofs, 4-cache-tier (`L1 4K`, `L2 64K`, `L3 4M`, `DRAM 32M`) and multi-core (`1, 2, 4, 6 [CCD0 V-Cache], 12` cores) measurements are recorded in [PERFORMANCE_FLOOR.md](PERFORMANCE_FLOOR.md). Key deliverables added:
- **3 new 0-axiom Rattle floor crates** (`//floor_simd_math`, `//floor_complex`, `//floor_scan_rng`, all `#![total]`, `proved = True`, 0 axioms, 0 duplicates, 0 `ud2` in exported kernels) wired into `libkokkos_rattle.so` (`225 KB`, **41 exported C ABI symbols**, 969 FMA insns, 3,219 `%ymm` refs, 22/22 C++ FFI parity checks PASS):
  - `exp_floor` **0.223 ns** (1.78× vs opt), `tanh_floor` **0.342 ns** (1.29×), `hypot_floor` **0.219 ns** (1.15×), `log_floor` **0.268 ns** (2.90× — eliminated scalarized `i32x8::cast` via proved magic `vpaddd`/`vsubps`), `reduce_floor` **0.052 ns** (99% L2 ceiling), `xorshift64_floor` **0.392 ns** (**3.55×** via 0-axiom proved GF(2)^64 nibble-table jump-ahead 16-stream SIMD!).
- **Clean C++ Zen 4 AVX-512 backport branch `opt/avx512-simd-math`** (`fcc08208f`, stacked atop `opt/avx2-simd-math` `7ea06b229`, 0 `rattle_opt/` files, 47/47 `Kokkos_UnitTest_SIMD` across GCC 16 `-Werror`, Clang 23 `-Werror`, Clang ASan+UBSan, **≤ 1 ULP across all $2^{32}$ binary32 values** for `exp`/`tanh`/`log`, 5/5 planted bugs caught RED, 8 B static stack frames, 0 `libm` calls): single-core L2 **0.139 ns** (`exp`, 18.8×), **0.330 ns** (`tanh`, 11.0×), **0.125 ns** (`hypot`, 24.5×), **0.220 ns** (`log`, 12.2×); 12-core OpenMP L3 **31.0–77.6 GElem/s** (**12.9×–29.4×** over shipped 12-core Kokkos), saturating DDR5 by 2–4 cores.
- **Kokkos-Zig Zen 4 AVX-512 silicon floor (`124/124` tests passing Debug + ReleaseFast):** single-core L2 (`N=65536`, all **≤ 1 ULP**): `exp` **0.134 ns** (L1 **0.123 ns**), `exp2` **0.111 ns** (L1 **0.096 ns**), `tanh` **0.141 ns** (32-bin `vpermi2ps` `tanh_pw4`, **25×–33×** vs shipped C++!), `hypot` **0.106 ns** (`vrsqrt14ps`+NR beating `vsqrtps` 10-cyc floor by 39%!), `log` **0.135 ns** (`vgetexpps`+`vgetmantps`+`vpermi2ps`), `reduce` **0.052 ns** L2 / **0.0115 ns (697 GB/s)** 6-core CCD0 V-Cache, `exscan`/`inscan` **0.133 / 0.120 ns** L2 (IPC **4.82**) / **0.0480 ns (500 GB/s alg)** 6-core V-Cache / **0.308 ns** 6-core DRAM via `vmovntdq`, `xorshift64_gf2` **0.207 ns** 1-core / **0.040 ns (25 GElem/s, 200 GB/s)** 6-core CCD0 V-Cache (0 bit diff!), and `Threads` hot barrier latency **0.211 µs** (6-core) / **0.646 µs** (12-core).

## Stage 8: `f64` Vectorization (`opt/avx512-simd-math` `204a01c29`), 0-Axiom `//floor_simd_math_f64`, Monotonic `tanh_f32_floor`, & Live Downstream Verification

- **Clean C++ `f64` AVX-512F+FMA & AVX2+FMA Backport (`opt/avx512-simd-math` commit `204a01c29`, 0 `rattle_opt/` files):**
  - Vectorizes `double` `exp`, `exp2`, `log`, `log2`, `tanh`, `hypot` while preserving `KOKKOS_HAVE_INTEL_SVML` precedence.
  - **50M+ dense + adversarial sweeps per op across 4 compiler/arch builds (>1.2B total evaluations vs 128-bit MPFR):** **Max 1 ULP, 0 ULP > 1, 0 monotonicity / range / odd-symmetry / `hypot` lower-bound / commutativity violations** across GCC 16 & Clang 23 on ZEN4 (AVX-512) and ZEN3 (AVX2), plus Clang ASan+UBSan PASS, pure `-mavx512f -mfma` (no DQ) PASS, `8 B` static stack frames, `0` `libm` calls, `clang-format` & `clang-tidy` clean, 12/12 planted bugs caught RED.
  - **Pinned CPU-0 L2 (`N=65536`, GCC 16 AVX-512 → Clang 23 AVX-512):** `exp` `0.649 / 0.481 ns` (**10.4× / 7.7×**), `exp2` `0.445 / 0.397 ns` (**10.2× / 6.6×**), `log` `0.661 / 0.584 ns` (**8.3× / 4.9×**), `log2` `0.772 / 0.640 ns` (**7.2× / 4.5×**), `tanh` `1.071 / 0.946 ns` (**10.9× / 8.8×**), `hypot` `0.442 / 0.413 ns` (**21.4× / 9.2×**).
- **Kokkos Rattlecage `//floor_simd_math` + `//floor_simd_math_f64` (`libkokkos_rattle.so`, 45 exported `T` symbols, 0 axioms, 0 duplicates, 0 `ud2`, 1,571 FMA, 5,122 `%ymm`, 9/9 Bazel tests PASS):**
  - `kokkos_rattle_tanh_f32_floor`: **exhaustive all $2^{32}$ binary32 floats** — Max 1 ULP, **0 monotonicity / 0 range / 0 odd-sym / 0 NaN violations**, `0.498 ns/elem`.
  - `kokkos_rattle_exp_f64_floor` (`0.867 ns`, 1 ULP, 0 mono), `tanh_f64_floor` (`1.663 ns`, 1 ULP, 0 mono/range/odd), `hypot_f64_floor` (`0.683 ns`, 2 ULP, 0 lb/comm/mono), `log_f64_floor` (`1.408 ns`, 1 ULP, 0 mono).
  - 2/2 planted-bug checks caught RED by AnTT, restored GREEN.
  - **Additional 0-Axiom `ℚ` & IEEE-754 Theorems:** `simd_exp_tanh` (`tanh_split_identity_q`, `tanh_split_range_q` proving `1 - 2/(e+1) = (e-1)/(e+1) ∈ [0, 1]` for `e ≥ 1`; planted sign-flip bug caught RED by AnTT) and `simd_hypot_log` (`hypot_sq_comm_q`, `hypot_sq_nonneg_q`, `hypot_sq_ge_legs_q`, `hypot_spec_pos_inf_nan`, `hypot_spec_zero_zero`).
- **Live Downstream C++ Integration vs Installed `kokkos` (`opt/avx512-simd-math` `204a01c29`):**
  - **Cabana:** 52/52 core CTest tests PASS (`100%`).
  - **ArborX:** 9/9 non-Boost CTest examples PASS (`100%`).
  - **EKAT + `Kokkos::Experimental::simd<double>` (AVX-512F+FMA):** Murphy-Koop (2005) SVP **`2.45 ns/elem`** vs `18.77 ns/elem` scalar `std::` (**7.66×**) and `17.39 ns/elem` `ekat::Pack<double, 8>` (**7.10×**), `max_rel = 2.40e-14 < 1e-13`, `0` libm calls.

## Stage 9: `dsp_core` + `@rattle_dsp_proofs//math_f64` Deduplication & Regime C `ℝ` Forward Error Proofs

- **Deduplication against `@rattle_dsp_proofs//dsp_core` and `@rattle_dsp_proofs//math_f64` (commit `2bf953f98`, 27 files, `-5,211 / +555` lines, net `-4,656` lines):**
  - `scan_reduce_prng`: replaced local `U64_MOD`, `XORSHIFT64_*`, `xorshift64_*` specs with `pub from Rattle.dsp_core.specs.{Lanes, XorShift64}` and delegated `xorshift64_step` to `dsp_core::xorshift64_step_scalar`.
  - `floor_scan_rng`: deleted local `store_u64x4`, `JUMP256_NIBBLE`, `jump256_nibble`, `xorshift64_jump256`, `xorshift64_step_scalar`, `xorshift64_step_u64x4_mul`, and ~474 lines of GF(2)^64 jump-table / step proofs; imported directly from `dsp_core`.
  - `floor_simd_math_f64` + `BUILD.bazel` + `src/lib.rt`: converted `floor_simd_math_f64` to a thin re-export wrapper around `@rattle_dsp_proofs//math_f64` (removing ~4,200 duplicated lines) and wired `kokkos_bridge` directly to `math_f64::{exp,tanh,hypot,log}_f64_batch_floor`, preserving all 45 `kokkos_rattle_*` C ABI exports in `build/libkokkos_rattle.so`.
  - `simd_exp_tanh`, `simd_hypot_log`, `complex_simd`, `floor_simd_math`: replaced all local `zero32`/`f32_zero`, `canon_cond`/`floor_canon_cond`, `load_f32x8`/`store_f32x8`, `load_f64x4`/`store_f64x4`, and `floor_load8`/`floor_store8` helpers with `dsp_core` imports, eliminating every `unsafe { ... }` block across `kokkos/rattle_opt/`.
- **New 0-Axiom Regime C `ℝ` Forward Error Bounds (`Near` / `Estimate`):**
  - `simd_exp_tanh/proofs/Lib.antt`:
    - `cw_reduce_fma32_near`: 2-step FMA Cody-Waite range reduction `cw_reduce_fma32 x q c_hi c_lo` within `ulp binary32 * (2 * (sx + sq * shi) + sq * slo)` of `(real x + real q * real c_hi) + real q * real c_lo`.
    - `exp_horner_step_near`: inductive FMA Horner/Estrin step `mul_add binary32 r acc c` propagates incoming error `ea` as `sr * ea + ulp binary32 * (sr * sa + sc)`.
    - `tanh_denom_near`: monotonic `tanh` denominator `mul_add binary32 y scale (add binary32 scale one)` within `ulp binary32 * (sy * ss + 2 * (ss + s1))` of `(real scale + real one) + real y * real scale`.
  - `simd_hypot_log/proofs/Lib.antt`:
    - `hypot_scaled_sq_near`: scaled-square FMA `mul_add binary32 r r one` within `ulp binary32 * (sr * sr + s1)` of `real one + real r * real r`.
    - `hypot_scaled_sq_unit_near`: unit-ratio specialization (`|r| ≤ 1`, `f32_one`) within `2 * ulp binary32` of `1 + real r * real r`.
- **Planted-Bug Verification (Regime C):** tightened `cw_reduce_fma32_near` error coefficient from `whole 2 * (sx + sq * shi) + sq * slo` to `(sx + sq * shi) + sq * slo` -> `bazel test //simd_exp_tanh:all` failed **RED** (`NotByTheseFacts` at `simd_exp_tanh/proofs/Lib.antt:616`); restored and re-verified **GREEN**.
- **Full Verification Gates:**
  - `bash scripts/check.sh` (updated to include `@rattle_dsp_proofs//math_f64:math_f64_test`): **exit code `0`** (ALL 7 gates PASS, 10/10 Bazel tests PASS, `libkokkos_rattle.so` SIMD audit: `fma=1571, ymm=5122, syms=45`, C++ & Zokkos FFI parity PASS, cross-arch QEMU/macOS/WASM PASS).
  - `dup_scan.py --min 2 --extra /home/offlineartisan/code/rattle-scratchpad/kokkos/rattle_opt`: **0 `DUPLICATE` lines** (0 cross-library duplicates).
  - 0-axiom / 0-`unsafe`-block audit: **0 axioms**, **0 `unproved`**, **0 `proved = False`**, **0 `unsafe { ... }` blocks** (only Rust 2024 `#[unsafe(no_mangle)]` FFI export attributes in `src/lib.rt`).
