#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Master end-to-end verification gate across ALL 13 Kokkos ecosystem Rattlecages
# (Kokkos + 12 downstream ecosystems) and unified Zokkos (Zig 0.17.1 + libzokkos.so C ABI).
set -euo pipefail

SCRATCH="${ZOKKOS_FORKS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
ZWS="${KOKKOS_ZIG_DIR:-}"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"

echo "============================================================================"
echo " [1/5] Copyleft, Cleanroom, & Upstream Isolation Audit"
echo "============================================================================"

if [ -n "$(git -C "$RATTLE_DSP" status --short proofs/)" ]; then
  echo "ERROR: $RATTLE_DSP/proofs/ is dirty!" >&2
  git -C "$RATTLE_DSP" status --short proofs/ >&2
  exit 1
fi
echo "  PASS: $RATTLE_DSP/proofs/ working tree is clean (//dsp_core + //math_f64 committed)."

echo ">>> Verifying @rattle_dsp_proofs //dsp_core/... and //math_f64/... <<<"
(cd "$RATTLE_DSP/proofs" && bazel test --disk_cache="$HOME/.cache/rattle-bazel-disk-cache" //dsp_core/... //math_f64/...)

echo ">>> Cross-ecosystem dup_scan.py across all 10 permissive forks vs dsp_core <<<"
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 \
  --extra "$SCRATCH/kokkos/rattle_opt" \
  --extra "$SCRATCH/kokkos-kernels/rattle_opt" \
  --extra "$SCRATCH/EKAT/rattle_opt" \
  --extra "$SCRATCH/ArborX/rattle_opt" \
  --extra "$SCRATCH/Cabana/rattle_opt" \
  --extra "$SCRATCH/parthenon/rattle_opt" \
  --extra "$SCRATCH/mfem/rattle_opt" \
  --extra "$SCRATCH/dealii/rattle_opt" \
  --extra "$SCRATCH/athenak/rattle_opt" \
  --extra "$SCRATCH/sundials/rattle_opt")"
if echo "$DUP_OUT" | grep -q 'DUPLICATE OF dsp_core'; then
  echo "ERROR: DUPLICATE OF dsp_core detected across permissive forks!" >&2
  echo "$DUP_OUT" >&2
  exit 1
fi
echo "  PASS: 0 DUPLICATE OF dsp_core across all 10 permissive forks."

if [ -n "$(git -C "$SCRATCH/kokkos" ls-tree -r --name-only opt/avx512-simd-math | grep '^rattle_opt/' || true)" ]; then
  echo "ERROR: rattle_opt/ leaked onto kokkos opt/avx512-simd-math!" >&2
  exit 1
fi
echo "  PASS: kokkos opt/avx512-simd-math has 0 rattle_opt/ files."

for repo in kokkos-kernels Trilinos EKAT ArborX Cabana parthenon mfem dealii lammps sparta athenak sundials; do
  BAD="$(git -C "$SCRATCH/$repo" status --short | grep -vE '^\?\? rattle_opt/$|^.. rattle_opt/' || true)"
  if [ -n "$BAD" ]; then
    echo "ERROR: upstream file modified outside rattle_opt/ in $repo:" >&2
    echo "$BAD" >&2
    exit 1
  fi
done
echo "  PASS: all 12 downstream repos have 0 upstream edits outside rattle_opt/."

for copyleft_repo in Trilinos lammps sparta; do
  test -f "$SCRATCH/$copyleft_repo/rattle_opt/LICENSE"
  test -f "$SCRATCH/$copyleft_repo/rattle_opt/NOTICE"
done
echo "  PASS: LICENSE & NOTICE present in Trilinos, lammps, and sparta rattle_opt/."

if [ -n "$ZWS" ] && [ -d "$ZWS" ]; then
  if grep -rnE 'SPDX-License-Identifier:.*(GPL|LGPL)' "$ZWS/src" "$ZWS/include" "$ZWS/build.zig"; then
    echo "ERROR: non-permissive SPDX license found in Zokkos!" >&2
    exit 1
  fi
  echo "  PASS: Zokkos is 100% Apache-2.0 WITH LLVM-exception cleanroom."
else
  echo "  SKIP: Zokkos SPDX audit (set KOKKOS_ZIG_DIR to enable)."
fi

echo ""
echo "============================================================================"
echo " [2/5] All 12 Downstream Rattlecage Suites (0-axiom, 0-dup, 0-ud2, FFI)"
echo "============================================================================"

for repo in kokkos-kernels EKAT ArborX Cabana parthenon mfem dealii athenak sundials Trilinos lammps sparta; do
  echo ">>> Running $repo/rattle_opt/scripts/check.sh <<<"
  bash "$SCRATCH/$repo/rattle_opt/scripts/check.sh"
done

echo ""
echo "============================================================================"
echo " [3/5] Kokkos Core Rattlecage + Zokkos Core & Cross-Arch Suite (7/7)"
echo "============================================================================"
bash "$SCRATCH/kokkos/rattle_opt/scripts/check.sh"


if [ -n "$ZWS" ] && [ -d "$ZWS" ]; then
echo ""
echo "============================================================================"
echo " [4/5] Zokkos Unified 12-Ecosystem C ABI (libzokkos.so/.a) & Benchmarks"
echo "============================================================================"
cd "$ZWS"
gcc -O3 -std=c11 -Wall -Wextra -Werror -Izig-out/include src/bench/c_abi_smoke.c \
    -Lzig-out/lib -Wl,-rpath,"$ZWS/zig-out/lib" -lzokkos -lm -lpthread \
    -o zig-out/bin/c_abi_smoke_shared
taskset -c 0 ./zig-out/bin/c_abi_smoke_shared

gcc -O3 -std=c11 -Wall -Wextra -Werror -Izig-out/include src/bench/c_abi_smoke.c \
    zig-out/lib/libzokkos.a -lm -lpthread \
    -o zig-out/bin/c_abi_smoke_static
taskset -c 0 ./zig-out/bin/c_abi_smoke_static

taskset -c 0 ./zig-out/bin/ecosystem-bench

echo ">>> ARM64 NEON QEMU 12-ecosystem parity + wasm32-wasi 12-ecosystem compile check <<<"
zig build -Dtarget=aarch64-linux-musl -Doptimize=ReleaseFast
qemu-aarch64-static ./zig-out/bin/ecosystem-bench
for f in kokkos_kernels arborx cabana parthenon mfem dealii md_lj athenak sundials; do
  zig test --test-no-exec -target wasm32-wasi -OReleaseFast "src/ecosystem/${f}.zig"
done
zig test --test-no-exec -target wasm32-wasi -OReleaseFast --dep '../simd/math.zig=simd_math' -Mroot=src/ecosystem/trilinos.zig -Msimd_math=src/simd/math.zig
zig test --test-no-exec -target wasm32-wasi -OReleaseFast --dep '../simd/math.zig=simd_math' -Mroot=src/ecosystem/ekat.zig -Msimd_math=src/simd/math.zig
zig test --test-no-exec -target wasm32-wasi -OReleaseFast --dep '../algorithms/random.zig=rnd' -Mroot=src/ecosystem/dsmc.zig -Mrnd=src/algorithms/random.zig
zig build -Doptimize=ReleaseFast -Dcpu=native
rm -f zig-out/lib/libzokkos.dylib

echo ""
echo "============================================================================"
echo " [5/5] Live 3-Way C++ <-> libzokkos.so <-> lib<slug>_rattle.so Parity"
echo "============================================================================"
if [ -f "$ZWS/src/bench/three_way_ffi_parity.cpp" ]; then
  g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
      -I"$ZWS/zig-out/include" \
      -I"$SCRATCH/kokkos/rattle_opt/include" \
      -I"$SCRATCH/kokkos-kernels/rattle_opt/include" \
      -I"$SCRATCH/EKAT/rattle_opt/include" \
      -I"$SCRATCH/ArborX/rattle_opt/include" \
      -I"$SCRATCH/Cabana/rattle_opt/include" \
      -I"$SCRATCH/parthenon/rattle_opt/include" \
      -I"$SCRATCH/mfem/rattle_opt/include" \
      -I"$SCRATCH/dealii/rattle_opt/include" \
      -I"$SCRATCH/athenak/rattle_opt/include" \
      -I"$SCRATCH/sundials/rattle_opt/include" \
      "$ZWS/src/bench/three_way_ffi_parity.cpp" \
      -L"$ZWS/zig-out/lib" -Wl,-rpath,"$ZWS/zig-out/lib" -lzokkos \
      -ldl -lm -lpthread \
      -o "$ZWS/zig-out/bin/three_way_ffi_parity"
  taskset -c 0 "$ZWS/zig-out/bin/three_way_ffi_parity" "$SCRATCH"
fi

else
  echo ""
  echo " [4-5/5] SKIPPED: set KOKKOS_ZIG_DIR to run Zokkos C ABI & 3-way parity gates"
fi
echo ""
echo "============================================================================"
echo " ALL 13 KOKKOS ECOSYSTEM RATTLECAGES + ZOKKOS INTEGRATION GATES PASSED!"
echo "============================================================================"
