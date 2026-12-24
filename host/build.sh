#!/bin/sh
# HexEngine v0.2 standalone host build: host/hex2_main (aarch64, clang).
# Zero libggml / external JSON / Vulkan SDK header dependencies: links only libcdsprpc, libdl, libpthread, and libm.
#
# Inputs (environment variables):
#   FASTRPC_DIR  FastRPC root with include/fastrpc and lib/libcdsprpc.so
#   HEXSDK_INC   Optional Hexagon SDK stddef directory (falls back to FastRPC + qcom_types.h)
#   CC           C compiler (default: clang)
#
# Global flags stay armv8.6-a + dotprod/i8mm/bf16: never add +sve globally (SME is enabled
# per function in hex2_sme_lmhead.c).
set -eu
V=$(cd "$(dirname "$0")/.." && pwd)
CC=${CC:-clang}

if [ -z "${FASTRPC_DIR:-}" ]; then
    for d in /usr/local /usr "$HOME/hexagon/fastrpc"; do
        if [ -e "$d/lib/libcdsprpc.so" ] && [ -e "$d/include/fastrpc/remote.h" ]; then
            FASTRPC_DIR=$d
            break
        fi
    done
fi
if [ -z "${HEXSDK_INC:-}" ]; then
    for d in "${HEXAGON_SDK_ROOT:-}/incs/stddef" /opt/hexagon/6.7.0.0/incs/stddef /usr/include/hexagon "$HOME/hexagon/sdk/incs/stddef" "${FASTRPC_DIR:-}/include/fastrpc"; do
        if [ -n "$d" ] && [ -e "$d/AEEStdDef.h" ]; then
            HEXSDK_INC=$d
            break
        fi
    done
fi

if [ -z "${FASTRPC_DIR:-}" ] || [ ! -e "$FASTRPC_DIR/lib/libcdsprpc.so" ]; then
    echo "build.sh: set FASTRPC_DIR to your FastRPC build (missing lib/libcdsprpc.so)" >&2
    exit 1
fi
if [ -z "${HEXSDK_INC:-}" ] || [ ! -e "$HEXSDK_INC/AEEStdDef.h" ]; then
    echo "build.sh: set HEXSDK_INC to a directory containing AEEStdDef.h" >&2
    exit 1
fi
[ -e "$V/dsp/out/hex2_stub.c" ] || { echo "build.sh: missing $V/dsp/out/hex2_stub.c (build DSP first)" >&2; exit 1; }

COMPAT_INC="-include stdbool.h"
if ! grep -qE 'typedef[[:space:]].*[[:space:]]uint32[[:space:]]*;' "$HEXSDK_INC/AEEStdDef.h"; then
    COMPAT_INC="-include $V/host/qcom_types.h"
fi

# shellcheck disable=SC2086
"$CC" -O3 -Wall -march=armv8.6-a+dotprod+i8mm+lse+rcpc+bf16 $COMPAT_INC \
    -I"$V/include" -I"$V/gpu" -I"$V/dsp/out" -I"$HEXSDK_INC" -I"$FASTRPC_DIR/include/fastrpc" \
    "$V/host/hex2_main.c" "$V/host/hex2_sampler.c" "$V/host/hex2_spec.c" "$V/host/hex2_eagle3.c" "$V/host/hex2_thermal.c" \
    "$V/host/hex2_costream.c" "$V/host/hex2_quant.c" \
    "$V/host/hex2_gguf.c" "$V/host/hex2_asr.c" "$V/host/hex2_sme_lmhead.c" \
    "$V/gpu/hex2_vk.c" "$V/dsp/out/hex2_stub.c" \
    -L"$FASTRPC_DIR/lib" -Wl,-rpath,"$FASTRPC_DIR/lib" \
    -lcdsprpc -ldl -lpthread -lm -o "$V/host/hex2_main"
echo "built $V/host/hex2_main"
