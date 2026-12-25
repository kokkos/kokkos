# Kokkos Performance Floor Analysis — AMD Ryzen 9 7900X3D (Zen 4)

> **Proof & Verification Boundary:** Formal 0-axiom machine-checked proofs (`#![total]`, `proved = True`, 0 axioms, 0 `unsafe`, 0 `dsp_core` duplicates) cover the x86-64 Linux Rattle kernels in `rattle_opt/` (`libkokkos_rattle.so`, 41 exported C ABI symbols). The C++ (`opt/avx2-simd-math`, `opt/avx512-simd-math`) and Kokkos-Zig (`src/`) backports are **not** formally verified; they are empirically validated via full unit suites, exhaustive `2^32` binary32 ULP sweeps, frozen C++ oracle digests, cross-architecture emulation (`aarch64-linux-musl` QEMU, `wasm32-wasi`, `aarch64-macos`), and planted-bug checks.

---

## 1. Empirical Silicon Roofline (AMD Ryzen 9 7900X3D, Zen 4)

Host architecture: **AMD Ryzen 9 7900X3D** (12 physical cores / 24 threads across **2 asymmetric CCDs**: **CCD0** cores 0–5 with **96 MiB 3D V-Cache**, **CCD1** cores 6–11 with **32 MiB L3**; 128 MiB L3 total, 1 MiB L2/core, 32 KiB L1d/core, AVX-512F/DQ/VL/BW + AVX2 + FMA, `performance` governor, ~4.91 GHz sustained under heavy ZMM load, 5.66 GHz peak boost).

### A. Single-Core Zen 4 AVX-512 Instruction Ceilings (`CPU0`, `hw_roofline_probe.cpp` + `llvm-mca -mcpu=znver4`)

| Instruction (512-bit `%zmm`) | `llvm-mca` Latency | `llvm-mca` rThroughput | Measured `ns/zmm` | Measured `ns/elem` | Throughput (`Gzmm/s`) | Key Microarchitectural Takeaway |
|---|---:|---:|---:|---:|---:|---|
| `vfmadd231ps` (`f32x16`) | 4 cyc | 1.00 cyc | 0.204 ns | **0.0127 ns/f32** | 4.91 | 157.1 GFLOP/s per core (~4.91 GHz sustained) |
| `vrcp14ps` (`f32x16`) | 5 cyc | 1.00 cyc | 0.203 ns | **0.0127 ns/f32** | 4.92 | **6.0× faster** than `vdivps` — unlocks NR-based `tanh` |
| `vrsqrt14ps` (`f32x16`) | 5 cyc | 1.00 cyc | 0.204 ns | **0.0127 ns/f32** | 4.90 | **10.2× faster** than `vsqrtps` — breaks the `vsqrtps` wall in `hypot`! |
| `vscalefps` (`f32x16`) | 3 cyc | 1.00 cyc | 0.406 ns | **0.0254 ns/f32** | 2.46 | Exact `x * 2^floor(k)` (subnormals/Inf/0) in 2.0 real cycles, 0 branches |
| `vgetexpps` / `vgetmantps` | 3 cyc | 1.00 cyc | ~0.20 ns | **~0.0125 ns/f32** | ~4.9 | Hardware subnormal normalization for `log`/`log2` in 1 cycle |
| `vdivps` (`f32x16`) | 11 cyc | 6.00 cyc | 1.218 ns | **0.0762 ns/f32** | 0.82 | Hard divider bottleneck — avoid in hot loops |
| `vsqrtps` (`f32x16`) | 15 cyc | 10.00 cyc | 2.076 ns | **0.1298 ns/f32** | 0.48 | Hard sqrt pipe wall — beaten by 39% via `vrsqrt14ps` + Tuckerman NR |
| `vpaddq` (`u64x8`) | 1 cyc | 0.50 cyc | ~0.10 ns | **~0.0127 ns/u64** | ~9.8 | 100% memory-bandwidth bound (>600 GB/s compute ceiling) |
| `vpmullq` (`u64x8`, AVX-512DQ) | 3 cyc | 1.00 cyc | 0.203 ns | **0.0254 ns/u64** | 4.92 | 8× 64-bit multiplies/cycle — unlocks GF(2)^64 SIMD `xorshift64` |

### B. 4-Cache-Tier & Multi-Core Memory Bandwidth Ceilings

| Cache Tier | Working Set | Threads | Read-Only (`8 B/u64`) | Read+Write Copy (`16 B/u64`) | Hardware Physics |
|---|---|---:|---:|---:|---|
| **L1d** (`2K u64` / `4K f32`) | 16–32 KiB | 1 (`CPU0`) | **0.0421 ns** (**189.8 GB/s**) | **0.0562 ns** (**284.8 GB/s**) | 2× 32B load + 1× 32B store pipes |
| **L2** (`32K–64K u64`) | 256 KiB–1 MiB | 1 (`CPU0`) | **0.0512–0.0564 ns** (**142–156 GB/s**) | **0.1142–0.1349 ns** (**119–140 GB/s**) | 32 B/cyc L2↔L1d bus |
| **L3 3D V-Cache** (`4M u64`) | 32 / 64 MiB | 1 (`CPU0`) | **0.0670 ns** (**119.4 GB/s**) | **0.2926 ns** (**54.7 GB/s**) | Single-core L3 ring bandwidth |
| **L3 3D V-Cache** (`4M u64`) | 32 / 64 MiB | 6 (**CCD0**) | **0.0146 ns** (**547.3 GB/s**) | **0.0485 ns** (**329.9 GB/s**) | **All 64 MiB resident in CCD0's 96 MiB 3D V-Cache!** |
| **L3 Dual-CCD** (`4M u64`) | 32 / 64 MiB | 12 (`0–11`) | **0.0074 ns** (**1,077.9 GB/s**) | **0.0680 ns** (**235.3 GB/s**) | RO >1 TB/s; 64 MiB RW spills CCD1's 32 MiB L3! |
| **DRAM DDR5** (`32M u64`) | 256 / 512 MiB | 1 (`CPU0`) | **0.1713 ns** (**46.7 GB/s**) | **0.5108 ns** (**31.3 GB/s**) | Single-core MLP limited |
| **DRAM DDR5** (`32M u64`) | 256 / 512 MiB | 6 (`CCD0`) | **0.1174 ns** (**68.1 GB/s**) | **0.4340 ns** (**36.9 GB/s**) | Dual-channel DDR5 approaching saturation |
| **DRAM DDR5** (`32M u64`) | 256 / 512 MiB | 12 (`0–11`) | **0.0983 ns** (**81.4 GB/s**) | **0.4010 ns** (**39.9 GB/s**, ~60 GB/s w/ RFO) | Full DDR5 bus saturation |

---

## 2. Master Single-Core Comparison vs Silicon Floor (`CPU0`, `N = 65536` L2-resident)

All values are medians in **ns/elem** (lower is better). Speedups in parentheses are vs **C++ Shipped Kokkos `1fb3dd3e4` (GCC 16.2.1)** on identical hardware (no SVML).

| Kernel | C++ Shipped GCC (`1fb3dd3e4`) | C++ Backport AVX2 (`7ea06b229`) | C++ Backport AVX-512 (`fcc08208f`) | Rattle-Opt FFI (AVX2, 0-axiom) | **Rattle-Floor FFI (AVX2, 0-axiom)** | Kokkos-Zig Baseline (`native`) | **Kokkos-Zig Floor (`native` Zen 4)** | Empirical Silicon Floor (L2) | Max ULP / Exactness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`simd_exp_f32`** | 2.662 | 0.285 (9.3×) | **0.139** (19.2×) | 0.396 | **0.223** (11.9×) | 0.273 | **0.134** (19.9×; L1 **0.123**) | ~0.12 ns (11 cyc/16) | **≤ 1 ULP** (C++ all $2^{32}$) |
| **`simd_tanh_f32`** | 3.530 | 0.519 (6.8×) | **0.330** (10.7×) | 0.440 | **0.342** (10.3×) | 0.269 | **0.141** (**25.0×**; L1 **0.135**) | ~0.12 ns (8.7 cyc/16) | **≤ 1 ULP** (Zig/C++), ≤ 2 (Rattle) |
| **`simd_hypot_f32`** | 2.697 | 0.236 (11.4×) | **0.125** (21.6×) | 0.251 | **0.219** (12.3×) | 0.229 | **0.106** (**25.5×**; L1 **0.105**) | ~0.095 ns (6.1 cyc/16) | **≤ 1 ULP** fast / ≤ 2 full |
| **`simd_log_f32`** | 2.521 | 0.368 (6.9×) | **0.220** (11.5×) | 0.777 | **0.268** (9.4×) | 0.359 | **0.135** (**18.7×**; L1 **0.133**) | ~0.12 ns (8.6 cyc/16) | **≤ 1 ULP** (C++ all $2^{32}$) |
| **`complex_mul_f32`** | 0.250 | — | 0.200 | 0.224 | **0.216** | 0.205 | **0.157** L2 (`16K`) / **0.187** (`64K`) | **0.152 ns** (24 B/elem L2) | **0 ULP** (bit-exact FMA) |
| **`complex_mul_f64`** | 0.497 | — | 0.392 | 0.463 | **0.429** | 0.393 | **0.314** L2 (`4K`) / **0.380** (`64K`) | **0.304 ns** (48 B/elem L2) | **0 ULP** (bit-exact FMA) |
| **`reduce_sum_u64`** | 0.245 | — | 0.249 | 0.083 | **0.052** (4.7×) | 0.198 | **0.052** (4.7×; L1 **0.029**) | **0.051 ns** (8 B/elem L2) | **0 bit diff** (`2147450880`) |
| **`exscan_u64`** | 0.427 | — | 0.422 | 0.238 | **0.241** | 0.211 | **0.133–0.135** (in-place / L2) | **0.114 ns** (`vpermq` + 16 B) | **0 bit diff** (`8a78ef4dfd3d71cd`) |
| **`inscan_u64`** | 0.425 | — | 1.553 | 0.248 | **0.228** | 0.209 | **0.120–0.121** (in-place / L2) | **0.114 ns** (`vpermq` + 16 B) | **0 bit diff** (`b05dc8dc04c1aae3`) |
| **`xorshift64_u64`** | 1.530 | — | 1.424 | 1.389 | **0.392** (**3.90×**) | 1.277 | **0.207** (**7.39×**; kernel **0.185**) | ~0.16–0.18 ns (GF(2) + 8 B) | **0 bit diff** (`2083671c859f0af8`) |

*(Bonus Zig floor transcendentals at L1 `4K` / L2 `64K`, all **≤ 1 ULP**: `exp2BatchF32` = **0.0956 / 0.1107 ns**, `log2BatchF32` = **0.1679 / 0.1700 ns**, `hypotBatchF64` = **0.3080 / 0.3150 ns**, `expBatchF64` = **0.5048 / 0.5161 ns**.)*

---

## 3. `llvm-mca -mcpu=znver4` Static Port-Pressure & Spill Audit

All hot inner loops compile with **0 stack spills** (and **0 `ud2`** inside all 41 exported `libkokkos_rattle.so` kernels):

| Hot Loop (Kokkos-Zig Floor, `-OReleaseFast -mcpu=native`) | Unroll / Width | Loop Insns | Spills | `llvm-mca` Cycles/Iter | Cycles / Elem | Block RThroughput | IPC | Bottleneck Unit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `expBatchF32` | 4× ZMM (64 f32) | 69 | **0** | 44.20 | **0.691** | 44.0 | 1.56 | `Zn4FP0/1` (`vscalefps` + FMA) |
| `tanhBatchF32` (`tanh_pw4`) | 3× ZMM (48 f32) | 74 | **0** | 26.07 | **0.543** | 16.5 | 2.84 | `Zn4FP1` (`vpermi2ps`) + FMA |
| `hypotBatchF32` (fast path) | 2× ZMM (32 f32) | 29 | **0** | 12.22 | **0.382** | 12.0 | 2.37 | `Zn4FP0/1` (`vrsqrt14ps` + NR FMA) |
| `logBatchF32` | 4× ZMM (64 f32) | 81 | **0** | 34.24 | **0.535** | 30.0 | 2.37 | `Zn4FP1` (`vpermi2ps`) + `vgetmantps` |
| `cmulBatchF32` | 2× ZMM (32 f32) | 25 | **0** | 8.08 | **0.253** | 8.0 | 3.09 | L2/L1 Load/Store pipes (97% sat.) |
| `cmulBatchF64` | 2× ZMM (16 f64) | 25 | **0** | 8.08 | **0.505** | 8.0 | 3.09 | L2/L1 Load/Store pipes (97% sat.) |
| `reduceSumSlice(u64)` | 4× ZMM (32 u64) | 9 | **0** | 2.05 | **0.064** | 2.0 | **4.39** | L2/L1 Load pipes (99% sat.) |
| `inclusiveScanSumSlice(u64)` | 4× YMM (16 u64) | 39 | **0** | 8.09 | **0.506** | 8.0 | **4.82** | `Zn4FP1` (`vpermq` 1.0 cyc/op floor) |
| `exclusiveScanSumSlice(u64)` | 4× YMM (16 u64) | 43 | **0** | 9.08 | **0.568** | 8.0 | **4.73** | `Zn4FP1` (`vpermq` 1.0 cyc/op floor) |

---

## 4. 4-Cache-Tier & Multi-Core Roofline (Kokkos-Zig `Threads` vs C++ Kokkos `OpenMP`)

### A. Single-Core 4-Cache-Tier Scaling (`taskset -c 0`, `ns/elem`)

| Tier | Arm | `exp` | `tanh` | `hypot` | `log` | `cmul32` | `cmul64` | `reduce` | `exscan` | `inscan` | `xor64` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **L1 (`4K`)** | C++ Shipped (`1fb3dd3e4`) | 2.641 | 3.602 | 3.074 | 2.678 | 0.217 | 0.406 | 0.270 | 0.423 | 1.540 | 1.393 |
| **L1 (`4K`)** | C++ AVX-512 (`fcc08208f`) | 0.164 | 0.334 | 0.139 | 0.238 | 0.211 | 0.417 | 0.266 | 0.434 | 1.533 | 1.388 |
| **L1 (`4K`)** | **Kokkos-Zig Floor** | **0.139** | **0.160** | **0.124** | **0.143** | **0.166** | **0.336** | **0.028** | **0.213** | **0.192** | **0.221** |
| **L2 (`64K`)** | C++ Shipped (`1fb3dd3e4`) | 2.606 | 3.616 | 3.059 | 2.679 | 0.224 | 0.439 | 0.259 | 0.464 | 1.525 | 1.392 |
| **L2 (`64K`)** | C++ AVX-512 (`fcc08208f`) | 0.139 | 0.330 | 0.125 | 0.220 | 0.200 | 0.392 | 0.249 | 0.422 | 1.553 | 1.424 |
| **L2 (`64K`)** | **Kokkos-Zig Floor** | **0.163** | **0.193** | **0.137** | **0.165** | **0.198** | **0.383** | **0.054** | **0.204** | **0.190** | **0.220** |
| **L3 (`4M`)** | C++ Shipped (`1fb3dd3e4`) | 2.621 | 3.636 | 3.728 | 2.499 | 0.462 | 1.125 | 0.249 | 0.456 | 1.567 | 1.396 |
| **L3 (`4M`)** | C++ AVX-512 (`fcc08208f`) | 0.173 | 0.329 | **0.120** | 0.224 | **0.355** | **1.018** | 0.234 | 0.447 | 1.512 | 1.392 |
| **L3 (`4M`)** | **Kokkos-Zig Floor** | **0.170** | **0.206** | 0.132 | **0.137** | 0.383 | 1.118 | **0.071** | **0.222** | **0.178** | **0.216** |
| **DRAM (`32M`)** | C++ Shipped (`1fb3dd3e4`) | 2.638 | 3.646 | 3.672 | 2.494 | 0.746 | 1.268 | 0.248 | 0.629 | 1.539 | 1.409 |
| **DRAM (`32M`)** | C++ AVX-512 (`fcc08208f`) | **0.208** | 0.339 | **0.321** | 0.245 | **0.718** | **1.378** | 0.251 | 0.657 | 1.548 | 1.436 |
| **DRAM (`32M`)** | **Kokkos-Zig Floor** | 0.226 | **0.276** | 0.383 | **0.215** | 0.885 | 2.036 | **0.188** | **0.385** | **0.391** | **0.531** |

*(Note: `kokkos-roofline` uses general `4K`-aligned buffers while `math.zig` / `exec_serial.zig` microbenchmarks with non-4K-aliased / in-place buffers measure even lower: `exp` 0.123/0.134 ns, `tanh` 0.135/0.141 ns, `hypot` 0.105/0.106 ns, `log` 0.133/0.135 ns, `exscan` 0.133 ns, `inscan` 0.120 ns, `xor64` 0.207 ns.)*

### B. Multi-Core Peak Roofline (`L3 4M` & `DRAM 32M`, `ns/elem` & peak throughput)

| Workload & Tier | Peak Arm | `exp` | `tanh` | `hypot` | `log` | `reduce` | `exscan` | `inscan` | `xor64` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L3 (`4M`), 6T CCD0 V-Cache** | **Kokkos-Zig `Threads`** (`taskset -c 0-5`, 0.21 µs barrier) | **0.0254** (39.4 GE/s) | **0.0306** (**32.7 GE/s**) | **0.0243** (41.2 GE/s) | **0.0380** (26.3 GE/s) | **0.0115** (**697 GB/s**) | **0.0525** (**457 GB/s** alg) | **0.0480** (**500 GB/s** alg) | **0.0400** (**25.0 GE/s**, **200 GB/s**) |
| **L3 (`4M`), 12T Dual-CCD** | **C++ AVX-512 `OpenMP`** (`OMP_PROC_BIND=close`) | **0.0172** (**58.2 GE/s**) | 0.0322 (31.1 GE/s) | **0.0129** (**77.6 GE/s**) | **0.0202** (**49.5 GE/s**) | 0.0347 (231 GB/s) | 0.0875 (183 GB/s) | 0.0879 (182 GB/s) | 0.1300 (7.7 GE/s) |
| **DRAM (`32M`), 6T–12T** | **C++ AVX-512 `OpenMP`** (`12T`) | **0.1528** (DDR5 sat.) | 0.1556 (DDR5 sat.) | 0.2731 (DDR5 sat.) | **0.1467** (DDR5 sat.) | **0.1031** (77.6 GB/s) | 0.5440 (29.4 GB/s) | 0.5227 (30.6 GB/s) | 0.1882 (42.5 GB/s) |
| **DRAM (`32M`), 6T–12T** | **Kokkos-Zig `Threads`** (`6T/12T`, `vmovntdq` NT stores) | 0.1665 (DDR5 sat.) | **0.1484** (DDR5 sat.) | **0.2710** (DDR5 sat.) | 0.1663 (DDR5 sat.) | **0.1023** (**78.2 GB/s**) | **0.3412** (**70.3 GB/s** alg) | **0.3082** (**77.9 GB/s** alg) | **0.2525** (DDR5 write-alloc) |

---

## 5. Key Microarchitectural Breakthroughs Discovered

1. **Breaking the `vsqrtps` 10-Cycle Divider Wall in `hypot` (`0.106 ns`, ≤ 1 ULP):** Zen 4's `vsqrtps %zmm` stalls at 10.0 cyc/16-elem (`0.1298 ns/f32`). Using `vrsqrt14ps` (1.0 cyc/16-elem) + one Tuckerman-rounded FMA Newton-Raphson step with a single unsigned integer range check (`s in [2^-100, 2^100]`) and a cold `noinline` exact IEEE-754 fallback beats `vsqrtps` by **39% (`6.11 cyc/16`)** while achieving **≤ 1 ULP** on normal inputs and exact `hypot(±Inf, NaN) == +Inf`.
2. **Eliminating `vdivps` & `exp` Completely in `tanh` (`0.141 ns`, ≤ 1 ULP):** Replacing `vdivps` (6.0 cyc) + `exp(-2|x|)` with a 32-bin logarithmic `vpermi2ps` degree-4 Horner minimax table (`tanh_pw4` in `src/simd/math.zig`) drops single-core `tanh` to **0.141 ns/elem** (**25×–33×** over shipped Kokkos, **2.33×** faster than even AVX-512 `vrcp14ps`+`vscalefps`!).
3. **Breaking the 6-Cycle Scalar Dependency Wall in `RandomXorShift64` (0-bit-diff & 0-axiom proved!):** Because `XorShift64` state transitions are linear over $\mathbb{F}_2^{64}$, precomputing jump-ahead matrices $M^{2^k}$ / `JUMP256_NIBBLE` unlocks **32-stream AVX-512 (`vpmullq`)** generation in Zig (**0.207 ns** 1-core = **7.4×**, **0.040 ns** 6-core CCD0 = **38.3×**, **0 bit diff**) AND a **0-axiom formally proved** 16-stream SIMD jump-ahead kernel in Rattle (**0.392 ns** = **3.55×** faster than scalar, where AnTT even rejects a single 1-bit flip in the `.rodata` jump table!).
4. **Rattle x86-64-v3 Proved Floor (`libkokkos_rattle.so`, 41 symbols, 0 axioms):** Because Rattle currently compiles to x86-64-v3 (AVX2+FMA `%ymm`), 4× `f32x8` (32-wide unroll) + proved magic `i32 -> f32` (`vpaddd`/`vsubps` eliminating scalarized `i32x8::cast`) cuts proved `log` by **2.90×** (`0.777 → 0.268 ns`), `exp` by **1.78×** (`0.396 → 0.223 ns`), and `reduce_sum_u64` to **0.052 ns** (**99% of L2 ceiling**!) with **0 `ud2`** and **0 inner-loop spill stores**.
5. **Non-Temporal Streaming Stores (`vmovntdq`) on 2-Pass DRAM Prefix Scans:** For buffers `>= 64 MiB`, `vmovntdq` + `sfence` eliminates 256 MiB of DDR5 read-for-ownership (RFO) traffic, letting 6-core Kokkos-Zig `inclusiveScanSumSlice` run at **0.308 ns/elem** (**1.70× faster** than 12-core C++ OpenMP `0.523 ns`).
6. **Ryzen 9 7900X3D Asymmetric 2-CCD Roofline:** On 64 MiB working sets (`4M × 16 B` R+W), pinning **6 cores to CCD0** (96 MiB 3D V-Cache) achieves **697 GB/s** (`reduce`) and **500 GB/s** algorithmic (`inscan`), outperforming unpinned 12-core runs that spill across CCD1's 32 MiB L3. Conversely, compute-heavy 32 MiB `f32` workloads (`exp`, `hypot`, `log`) with `OMP_PROC_BIND=close` scale across all 12 cores to **49.5–77.6 GElem/s** and saturate DDR5 by **2–4 cores** at `N = 32M`.
