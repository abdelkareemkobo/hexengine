#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
SRC="$SCRIPT_DIR/dsp"
OUT="$SCRIPT_DIR/dsp_out"
TOOLCHAIN="${HEXAGON_TOOLCHAIN:?Set HEXAGON_TOOLCHAIN to your Hexagon CMake toolchain file}"
mkdir -p "$OUT"

podman run --rm --platform linux/amd64 --userns=keep-id \
  -v "$SRC":/workspace:ro \
  -v "$TOOLCHAIN":/toolchain.cmake:ro \
  -v "$OUT":/out \
  ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 bash -lc '
    set -e
    "$HEXAGON_TOOLS_ROOT/Tools/bin/hexagon-clang" --version
    cmake -G Ninja -S /workspace -B /out/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=/toolchain.cmake \
      -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT \
      -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT \
      -DDSP_VERSION=v81 \
      -DPREBUILT_LIB_DIR=toolv21_v81 \
      -DCMAKE_INSTALL_PREFIX=/out \
      -DCMAKE_INSTALL_LIBDIR=/out
    cmake --build /out/build -j$(nproc)
    cmake --install /out/build
  '
ls -la "$OUT"
