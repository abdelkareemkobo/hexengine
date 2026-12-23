#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$(cd "$PKG_DIR/../.." && pwd)"
BUILD_DIR="$PKG_DIR/build"
BLOOD_BIN="${BLOOD_BIN:-$HOME/.blood/bin/blood}"
PODMAN_IMG="${PODMAN_IMG:-ghcr.io/snapdragon-toolchain/arm64-linux:v0.8}"

mkdir -p "$BUILD_DIR/raw_ll"
rm -f "$BUILD_DIR/raw_ll/"*.ll

echo "=== [1/5] Blood check + pure VM tests + lint ==="
(
    cd "$PKG_DIR"
    "$BLOOD_BIN" check
    BLOOD_TEST_VM=1 "$BLOOD_BIN" test
    "$BLOOD_BIN" lint
)

echo "=== [2/5] Blood -> wasm32 LLVM IR + C header ==="
cat > "$BUILD_DIR/cap_cc.sh" <<EOF
#!/bin/sh
# cache-bust: $(date +%s%N)
for arg in "\$@"; do
  case "\$arg" in
    *.ll) cp "\$arg" "$BUILD_DIR/raw_ll/\$(basename "\$arg")" ;;
  esac
done
exec clang "\$@"
EOF
chmod +x "$BUILD_DIR/cap_cc.sh"

(
    cd "$PKG_DIR"
    BLOOD_CC="$BUILD_DIR/cap_cc.sh" "$BLOOD_BIN" build blood_dsp --release \
        --emit cdylib \
        --emit-header "$BUILD_DIR/vm_core_blood.h" \
        --target wasm32-unknown-unknown \
        -o "$BUILD_DIR/vm_core.wasm"
)

echo "=== [3/5] Normalize LLVM IR for elf32-hexagon ==="
python3 "$SCRIPT_DIR/ir_to_hexagon.py" "$BUILD_DIR/raw_ll" "$BUILD_DIR/vm_core_hexagon.ll"

echo "=== [4/5] Compile vm_core_v81.o & vm_core_v79.o + audit ISA in Podman ==="
podman run --rm -v "$REPO_DIR:/work" "$PODMAN_IMG" bash -lc '
set -euo pipefail
BIN=/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin
B=/work/experiments/blood-dsp/build

for ARCH in v81 v79; do
    echo "--- Compiling vm_core_${ARCH}.o (-m${ARCH}) ---"
    $BIN/hexagon-clang -m${ARCH} -mhmx -fno-vectorize -fno-slp-vectorize -fPIC -G0 -O3 -Wall -Werror \
        -c "$B/vm_core_hexagon.ll" -o "$B/vm_core_${ARCH}.o"

    echo "--- ELF header (${ARCH}) ---"
    $BIN/hexagon-llvm-readelf -h "$B/vm_core_${ARCH}.o" | grep -E "Class|Machine|Flags"

    echo "--- Unresolved symbols (${ARCH}) ---"
    UNDEF=$($BIN/llvm-nm -u "$B/vm_core_${ARCH}.o" | wc -l)
    echo "undefined_symbols=$UNDEF"
    $BIN/llvm-nm -u "$B/vm_core_${ARCH}.o" || true

    echo "--- ISA audit (${ARCH}) ---"
    HVX_OPS=$($BIN/hexagon-llvm-objdump -d "$B/vm_core_${ARCH}.o" | { grep -E "\bv[0-9]{1,2}\b|\bvmem\b|\bq[0-3]\b" || true; } | wc -l)
    LOOP0_OPS=$($BIN/hexagon-llvm-objdump -d "$B/vm_core_${ARCH}.o" | { grep -E "\bloop0\b" || true; } | wc -l)
    echo "hvx_ops=$HVX_OPS loop0_ops=$LOOP0_OPS"
    test "$HVX_OPS" -eq 0
    ls -la "$B/vm_core_${ARCH}.o"
done

echo "=== [5/5] Link & run sim_parity on hexagon-sim --mv81 and --mv79 ==="
for ARCH in v81 v79; do
    $BIN/hexagon-clang -m${ARCH} -O2 -Wall -Werror \
        -I/work/include -I"$B" \
        /work/experiments/blood-dsp/tests/sim_parity.c "$B/vm_core_${ARCH}.o" \
        -o "$B/sim_parity_${ARCH}"
    echo "--- Running hexagon-sim --m${ARCH} ---"
    $BIN/hexagon-sim --m${ARCH} "$B/sim_parity_${ARCH}"
done
'
