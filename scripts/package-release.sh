#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
bin="$root/.blood/hexnpu"
lib="$root/.blood/libhexengine.so"
header="$root/.blood/hexengine.h"
dsp="$root/dsp/out"
archive=hexengine-linux-aarch64.tar.gz

if [[ $# == 0 ]]; then
    (cd "$root" && blood build packages/hexnpu_serve/src/hexnpu.blood --release --opt 3 --lto thin -o .blood/hexnpu)
elif [[ $1 == --skip-build && $# -le 2 ]]; then
    bin=${2:-$bin}
else
    echo "Usage: $0 [--skip-build [bin]]" >&2
    exit 2
fi
if [[ $# == 0 || ! -f $lib || ! -f $header ]]; then
    (cd "$root" && blood build packages/hexnpu_cabi --release --opt 3 --lto thin \
        --emit cdylib --rt-prefix hexengine --emit-header .blood/hexengine.h -o .blood/libhexengine.so)
fi

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"/{bin,lib,include,share/hexengine} "$root/dist"
install -m 755 "$bin" "$stage/bin/hexnpu"
install -m 755 "$lib" "$stage/lib/"
install -m 644 "$header" "$stage/include/"
install -m 644 "$root/skills/hexengine/SKILL.md" "$stage/share/hexengine/SKILL.md"
install -m 644 "$dsp/libhex2_skel.so" "$stage/share/hexengine/"
if [[ -f "$dsp/libhex2_skel_v79.so" ]]; then
    install -m 644 "$dsp/libhex2_skel_v79.so" "$stage/share/hexengine/"
fi
if [[ -f "$dsp/libhex2_skel_v73.so" ]]; then
    install -m 644 "$dsp/libhex2_skel_v73.so" "$stage/share/hexengine/"
fi
cp "$root"/{LICENSE,THIRD_PARTY_NOTICES.md,install.sh} "$stage/"
cd "$root/dist"
tar --owner=0 --group=0 --numeric-owner -czf "$archive" -C "$stage" bin lib include share LICENSE THIRD_PARTY_NOTICES.md install.sh
sha256sum "$archive" > SHA256SUMS.txt
echo "Created dist/$archive and dist/SHA256SUMS.txt"
