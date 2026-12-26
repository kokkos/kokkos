# Kokkos Target Sheet (`rattle_opt/TARGET_SHEET.md`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/kokkos/kokkos`
- **Fork URL:** `https://github.com/offlineartisan/kokkos`
- **Base Commit:** `1fb3dd3e4` (`upstream/develop`, Kokkos 5.3.99)
- **PR Base Branch:** `develop` (NEVER `main`)
- **Root License:** `Apache-2.0 WITH LLVM-exception` (permissive; NOT copyleft)
- **Per-File SPDX Headers:** Every touched C++/CMake/shell file carries:
  `// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception`
  `// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project`
  Verified by `REUSE.toml` / `reuse-lint-file`.
- **Formatter & Linter:** `clang-format` v16 (Google style, `SortIncludes: false` — never reorder includes), `cmake-format`, `clang-tidy` (`.clang-tidy`: `bugprone-*`, `modernize-use-nullptr/using`, `kokkos-*`).
- **Compiler Standard & Warning Gates:** C++20 minimum (`-DCMAKE_CXX_STANDARD=20`), `-DKokkos_ENABLE_COMPILER_WARNINGS=ON`, `-DCMAKE_CXX_FLAGS="-Werror"`.
- **Sanitizer Presets:** Clang ASan + UBSan (`-fsanitize=address,undefined`).
- **AI Policy:** Significant AI-generated/modified commits add `Assisted-By:` trailer; never alter `Signed-off-by:`.
- **Coding Conventions:** `CamelCase` classes/template params, `snake_case` functions/members, `m_` prefix for private members, `ALL_UPPERCASE` macros, no in-source CMake builds, never modify `tpls/`.
- **Work in Flight (upstream `develop`, checked 2026-12-25):**
  - `#9855` (`simd_add_bound_checks_for_load_store`): range-based load/store overloads in `simd/` (does not conflict with math kernels).
  - `#9831` (`simd-sve-remove-halfsize`): SVE-512 support (different backend).
  - `#9891` (`complex_interop`): deprecates `std::complex` interop except converting constructor.
  - `#9868` (`integral-types-mdrangepolicy-tile-recommendation`): MDRangePolicy tile sizing.
  - Note: Fork branch `origin/simd-avx2-float-math` (`755f078dc`) previously prototyped AVX2 `exp`/`tanh`/`hypot` without Rattle proof coverage. This session starts clean off `upstream/develop` (`1fb3dd3e4`), builds 0-axiom Rattle formal proofs for all 4 tracks, produces a full Zig 0.17.1 rewrite, and verifies a clean C++ backport separately.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 GCC Release (Default) | Serial + OpenMP + AVX2 (`Kokkos_ARCH_ZEN3`), no SVML | GCC 16.2.1 (`-O3 -march=znver3`) | `-ffp-contract=fast` (GCC default; audited at `-ffp-contract=off`) | Standard Linux 8 MB thread stack; keep kernel frames < 4 KB | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Clang Release | Serial + Threads + AVX2 (`Kokkos_ARCH_ZEN3`), no SVML | Clang 23.1.5 (`-O3 -march=znver3`) | `-ffp-contract=on` (audited at `-ffp-contract=off`) | Standard Linux 8 MB thread stack | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Clang ASan/UBSan | Serial + AVX2 | Clang 23.1.5 (`-fsanitize=address,undefined`) | `-ffp-contract=on` | Standard Linux 8 MB | **Native (run)** |
| Linux x86-64 Rattle FFI | Proved `libkokkos_rattle.so` (`-O3`, AVX2/FMA) | Rattle + AnTT (`x86_64-linux`, 0 axioms) | Explicit `mul_add` (Regime B/C exact) | Flat stack, 0 `%rsp` spills in inner loops | **Native (run + pinned CPU-0 bench)** |
| Linux x86-64 Zig 0.17.1 Rewrite | `kokkos-zig` (`ReleaseFast`, `@Vector` native AVX2/FMA) | Zig 0.17.1 (`x86_64-linux`) | Explicit `@mulAdd` | Flat stack | **Native (run + pinned CPU-0 bench)** |
| ARM64 Linux (Emulated) | Zig rewrite + C++ backport (`aarch64-linux-musl`) | `zig` / `zig c++` 0.17.1 + `qemu-aarch64-static` | Default ON vs `-ffp-contract=off` | 8 MB | **Emulated (run — correctness & FP contraction only; no timing)** |
| WASM32 (`wasm32-wasi`) | Zig rewrite (`Serial` space, scalar/SIMD128) | Zig 0.17.1 | IEEE-754 | 1 MB WASM stack | **Compiled only** |
| Apple Silicon macOS (Linked HW) | Zig rewrite (`aarch64-macos`) + Clang C++ | Apple Clang / Zig on Nicholas's MacBook Air (T3 Connect) | `-ffp-contract=on` (Apple Clang default) | 8 MB main / 512 KB worker | **Linked real hardware (when reachable)** |

## 3. Configuration Options

| Option | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests |
|---|---|---|---|---|
| `Kokkos_ENABLE_SERIAL` | Auto-ON if no other backend | Deterministic single-thread order | Baseline serial | All `Serial` tests |
| `Kokkos_ENABLE_OPENMP` | OFF | Parallel reduction order may differ for FP; exact for integers | Multi-core OpenMP scaling | All `OpenMP` tests |
| `Kokkos_ENABLE_THREADS` | OFF | Parallel reduction order may differ for FP; exact for integers | Multi-core `std::thread` scaling | All `Threads` tests |
| `Kokkos_ARCH_ZEN3` | OFF (generic x86-64) | Enables AVX2 + FMA (`-march=znver3`) | Activates `avx2_fixed_size<8>` (`f32x8`) and `<4>` (`f64x4`) | SIMD AVX2 test suite |
| `KOKKOS_HAVE_INTEL_SVML` | OFF on GCC/Clang | Uses Intel SVML for `exp`/`log`/`cbrt` when ON; scalar fallback when OFF | Major SIMD math throughput delta | IntelLLVM CI |
| `CMAKE_CXX_FLAGS` FP contraction | Compiler default | `-ffp-contract=off` enforces 0-ULP Regime B parity; default allows FMA contraction | Minor throughput delta | Audited explicitly |

## 4. Shipped-Build Impact Truth Table

| Subsystem / File | Executed in GCC/Clang Default AVX2 Build? | Bypassed When |
|---|---|---|
| `simd/src/Kokkos_SIMD_Common_Math.hpp` (`exp`, `tanh`, `hypot`, `log`) | **YES** (falls back to scalar array store + lane-by-lane `libm`!) | IntelLLVM with `KOKKOS_HAVE_INTEL_SVML` (for `exp`/`log`/`cbrt` only; `tanh`/`hypot` ALWAYS fall back) |
| `simd/src/impl/Kokkos_SIMD_Impl_AVX2.hpp` | **YES** (`Kokkos_ARCH_ZEN3` / `-mavx2 -mfma`) | Non-AVX2 / scalar ABI |
| `core/src/Kokkos_Complex.hpp` | **YES** (scalar AoS complex ops) | User custom SoA loops |
| `algorithms/src/Kokkos_Random.hpp` (`XorShift64`, `XorShift1024`) | **YES** (all host & device backends) | Never |
| `core/src/Kokkos_Parallel_Reduce.hpp` / `Kokkos_Parallel_Scan.hpp` | **YES** (Serial / OpenMP / Threads) | Never |

## 5. Numerical & Cross-Backend API Contract

- **Track 1 (`simd_exp_tanh`) — Regime B (Rattle scalar-model ≡ Rattle `f32x8` opt: `0 ULP`) + Regime C (vs double-precision glibc independent reference):**
  - `exp(f32)`: `≤ 1 ULP` vs `(float)std::exp((double)x)` across finite normal range, exact special values (`NaN`, `+Inf`, `-Inf`, `±0`, underflow to `+0`, overflow to `+Inf`).
  - `tanh(f32)`: `≤ 2 ULP` vs `(float)std::tanh((double)x)`, exact sign of `±0`, exact saturation to `±1.0f` for `|x| ≥ 9.010913347f`, exact `NaN` propagation.
  - Exact algebraic proof over `ℚ` that Estrin degree-5 ≡ Horner degree-5 (`dsp_core::lemmas::ExpAlgebra`).
- **Track 2 (`simd_hypot_log`) — Regime B (Rattle scalar-model ≡ Rattle `f32x8` opt: `0 ULP`) + Regime C (vs double-precision glibc):**
  - `hypot(f32, f32)`: overflow/underflow-safe scaling `mx * sqrt(fma(mn/mx, mn/mx, 1.0))`, `≤ 2 ULP` vs `(float)std::hypot((double)x, (double)y)`, exact IEEE-754 `hypot(±Inf, NaN) = +Inf`, `hypot(±0, ±0) = +0`.
  - `log(f32)`: IEEE-754 mantissa/exponent split `[sqrt(0.5), sqrt(2))` + odd-power minimax polynomial, `≤ 1 ULP` vs `(float)std::log((double)x)`, exact special values (`x < 0 → NaN`, `±0 → -Inf`, `+Inf → +Inf`, `NaN → NaN`).
- **Track 3 (`complex_simd`) — Regime B (`0 ULP` at `-ffp-contract=off` vs explicit FMA spec) + exact `ℚ` algebra:**
  - `cmul_fma32`, `conj_cmul_fma32`, `cmac_fma32`, `magsq_fma32`, `cmul_fma64`, `conj_cmul_fma64`, `cmac_fma64` — `0 ULP` bit-exact match between `rattle-base`, `rattle-opt`, C++ FMA backport, and Zig `@mulAdd`.
- **Track 4 (`scan_reduce_prng`) — Regime A (Exact integer arithmetic, `0` LSB drift):**
  - `exclusive_scan_u64`, `inclusive_scan_u64`, `reduce_sum_u64`: exact modular `u64` / non-overflowing `ℕ` specification, `0` bit difference across C++ Kokkos, Rattle `base`/`opt`, and Zig rewrite.
  - `xorshift64_step` / `xorshift64_batch`: bit-exact (`0` bit diff) with `Kokkos::Random_XorShift64::urand64()` and `urand()`!

## 6. Stack Frame Budget

- Hard fail: any function frame growing by `> 32 KB`, or wrapper frame `> 4 KB`.
- Warn: any function frame growing by `> 8 KB`.
- Audit via `g++ -O3 -march=znver3 -fstack-usage` before/after on every modified C++ header/unit.

## 7. Role of Rattle on Each Target

- **x86-64 Linux:** 0-axiom proved Rattle kernels (`base` and `opt`) compiled to `libkokkos_rattle.so` (`o3=True, whole_program=True`), serving as verified reference oracle and SIMD throughput ceiling via direct C++ and Zig FFI.
- **ARM64 / macOS / WASM / Pure-Zig & Pure-C++ builds:** Native Zig rewrite (`kokkos-zig`) and clean C++ backport ship with ZERO Rattle dependencies; Rattle proofs cover the x86-64 Linux Rattle kernels in `rattle_opt/` only.
