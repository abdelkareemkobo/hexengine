#!/bin/sh
# Build libhexrt.so, libhexengine.so, hex_llama_cli, bench_hexengine, and cohere2_cli into ./build/
# Requires Linux aarch64 with ARMv8.6-A (dotprod + i8mm + bf16), clang, and libicu-dev (icu-uc).
# Links Hexagon v81 FastRPC automatically when FASTRPC_INC and runtime/dsp_out/hexrt_dsp_stub.c are present.
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
OUT="$ROOT/build"
mkdir -p "$OUT"

ARCH=$(uname -m)
if [ "$ARCH" != "aarch64" ] && [ "$ARCH" != "arm64" ]; then
  echo "ERROR: hexengine targets Linux ARM64 (ARMv8.6-A + dotprod + i8mm + bf16); detected $ARCH" >&2
  exit 1
fi

CC="${CC:-clang}"
MARCH="-march=armv8.6-a+dotprod+i8mm+lse+rcpc+bf16"
ICU_LIBS=$(pkg-config --libs icu-uc 2>/dev/null || echo "-licuuc")

STUB="$ROOT/runtime/dsp_out/hexrt_dsp_stub.c"
echo "[build] libhexrt.so (CC=$CC)"
if [ -n "${FASTRPC_INC:-}" ] && [ -f "$STUB" ]; then
  echo "  mode: Hexagon v81 NPU + Oryon CPU"
  "$CC" -O3 $MARCH -std=c99 -D_GNU_SOURCE -fPIC -shared -pthread \
    -I"$ROOT/runtime" -I"$FASTRPC_INC" -I"$FASTRPC_INC/fastrpc" \
    -include "$ROOT/runtime/qcom_types.h" \
    "$ROOT/runtime/hexrt.c" "$STUB" \
    ${FASTRPC_LIB:+-L"$FASTRPC_LIB" -Wl,-rpath,"$FASTRPC_LIB"} -lcdsprpc -ldl -lm \
    -o "$OUT/libhexrt.so"
else
  echo "  mode: CPU-only stubs (cohere2_cli --cpu works; set FASTRPC_INC + build runtime/dsp_out for NPU/LLM)"
  "$CC" -O3 $MARCH -std=c99 -D_GNU_SOURCE -DHEXRT_CPU_ONLY -fPIC -shared -pthread \
    -I"$ROOT/runtime" \
    "$ROOT/runtime/hexrt.c" -ldl -lm \
    -o "$OUT/libhexrt.so"
fi

CFLAGS="-O3 $MARCH -std=c99 -Wall -Wextra -Werror -fPIC -I$ROOT/src -I$ROOT/runtime"

echo "[build] libhexengine.so"
"$CC" $CFLAGS -shared -o "$OUT/libhexengine.so" "$ROOT/src/hexengine.c" \
  -L"$OUT" -lhexrt -lm -Wl,-rpath,'$ORIGIN'

echo "[build] hex_llama_cli"
"$CC" $CFLAGS -o "$OUT/hex_llama_cli" "$ROOT/src/hex_llama_cli.c" \
  -L"$OUT" -lhexengine -lhexrt -lm -pthread -Wl,-rpath,'$ORIGIN'

echo "[build] bench_hexengine"
"$CC" $CFLAGS -o "$OUT/bench_hexengine" "$ROOT/src/bench_hexengine.c" \
  -L"$OUT" -lhexengine -lhexrt -lm -pthread -Wl,-rpath,'$ORIGIN'

echo "[build] cohere2_cli"
"$CC" -O3 $MARCH -std=c99 -Wall -Wextra -I"$ROOT/runtime" \
  -o "$OUT/cohere2_cli" "$ROOT/runtime/cohere2.c" \
  -lm -ldl -pthread $ICU_LIBS -Wl,-rpath,'$ORIGIN'

echo "[build] Done:"
ls -lh "$OUT"
