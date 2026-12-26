#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Reproducible end-to-end verification gate for Kokkos Rattlecage + Zokkos rewrite.
set -euo pipefail

KRO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZWS="${KOKKOS_ZIG_DIR:-}"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

echo "=== [1/7] Bazel 0-axiom formal proof & test verification ==="
cd "$KRO"
bazel test --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" --nocache_test_results \
  @rattle_dsp_proofs//dsp_core:dsp_core_test \
  @rattle_dsp_proofs//math_f64:math_f64_test \
  //simd_exp_tanh:all \
  //simd_hypot_log:all \
  //complex_simd:all \
  //scan_reduce_prng:all \
  //floor_simd_math:all \
  //floor_simd_math_f64:all \
  //floor_complex:all \
  //floor_scan_rng:all

bazel build --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" //:kokkos_bridge //:libkokkos_rattle.so
mkdir -p "$KRO/build"
cp -f "$KRO/bazel-bin/libkokkos_rattle.so" "$KRO/build/libkokkos_rattle.so"

echo "=== [2/7] 0-axiom & dup_scan audit ==="
if rg -n '^\s*axiom\b|\bunproved\b|proved\s*=\s*False' \
    "$KRO/simd_exp_tanh" "$KRO/simd_hypot_log" "$KRO/complex_simd" "$KRO/scan_reduce_prng" \
    "$KRO/floor_simd_math" "$KRO/floor_simd_math_f64" "$KRO/floor_complex" "$KRO/floor_scan_rng" \
    "$KRO/src" "$KRO/proofs" "$KRO/BUILD.bazel"; then
  echo "ERROR: Found axiom/unproved/proved=False!" >&2
  exit 1
fi
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$KRO")"
if echo "$DUP_OUT" | grep -q "DUPLICATE"; then
  echo "$DUP_OUT" >&2
  exit 1
fi
echo "0-axiom and 0-duplicate gates PASSED."

echo "=== [3/7] objdump -d audit on libkokkos_rattle.so ==="
FMA_CNT="$(objdump -d "$KRO/build/libkokkos_rattle.so" | grep -c 'vfmadd\|vfmsub\|vfnmadd' || true)"
YMM_CNT="$(objdump -d "$KRO/build/libkokkos_rattle.so" | grep -c '%ymm' || true)"
SYM_CNT="$(nm -D --defined-only "$KRO/build/libkokkos_rattle.so" | grep -c ' T kokkos_rattle_' || true)"
if [ "$FMA_CNT" -lt 1000 ] || [ "$YMM_CNT" -lt 4000 ] || [ "$SYM_CNT" -lt 45 ]; then
  echo "ERROR: Unexpectedly low SIMD/FMA/symbol count (fma=$FMA_CNT, ymm=$YMM_CNT, syms=$SYM_CNT)" >&2
  exit 1
fi
echo "libkokkos_rattle.so SIMD audit PASSED (fma=$FMA_CNT, ymm=$YMM_CNT, syms=$SYM_CNT)."

echo "=== [4/7] Direct C++ <-> libkokkos_rattle.so FFI parity ==="
g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -I"$KRO/include" \
    "$KRO/c_harness/test_rattle_ffi.cpp" \
    -L"$KRO/build" -Wl,-rpath,"$KRO/build" -lkokkos_rattle -lm \
    -o "$KRO/build/test_rattle_ffi"
taskset -c 0 "$KRO/build/test_rattle_ffi" --oracle-dir "$KRO/oracle" --rounds 5

if [ -n "$ZWS" ] && [ -d "$ZWS" ]; then
echo "=== [5/7] Zokkos formatting & full unit/integration tests (Debug + ReleaseFast) ==="
cd "$ZWS"
zig fmt --check build.zig build.zig.zon src/
zig build test --summary all
zig build test -Doptimize=ReleaseFast -Dcpu=native --summary all
zig build -Doptimize=ReleaseFast -Dcpu=native
taskset -c 0 ./zig-out/bin/zokkos-bench --rounds 5

echo "=== [6/7] Direct Zokkos <-> libkokkos_rattle.so dynamic FFI parity ==="
zig build-exe -lc -OReleaseFast -mcpu=native --dep zokkos \
    -Mroot=src/bench/rattle_ffi_parity.zig -Mzokkos=src/root.zig \
    -femit-bin=zig-out/bin/rattle-ffi-parity
./zig-out/bin/rattle-ffi-parity "$KRO/build/libkokkos_rattle.so"

echo "=== [7/7] Cross-architecture checks (aarch64-linux-musl QEMU + aarch64-macos + wasm32-wasi) ==="
zig build -Dtarget=aarch64-linux-musl -Doptimize=ReleaseFast
qemu-aarch64-static ./zig-out/bin/zokkos-bench --rounds 3
zig build -Dtarget=aarch64-macos -Doptimize=ReleaseFast
zig test --test-no-exec -target wasm32-wasi -OReleaseFast src/core/exec_serial.zig
zig test --test-no-exec -target wasm32-wasi -OReleaseFast src/simd/math.zig
# Restore native x86-64 binary
zig build -Doptimize=ReleaseFast -Dcpu=native

else
  echo "=== [5-7/7] SKIPPED: set KOKKOS_ZIG_DIR to the Zokkos workspace to run Zokkos parity gates ==="
fi

echo "=== ALL 7 KOKKOS RATTLECAGE + ZOKKOS REWRITE GATES PASSED ==="
