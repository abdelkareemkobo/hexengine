#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
host="$root/experiments/blood-host"
bin="$host/.blood/hexnpu"
dsp="$root/dsp/out"
archive=hexengine-linux-aarch64.tar.gz

if [[ $# == 2 && $1 == --skip-build ]]; then
    bin=$2
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--skip-build <bin>]" >&2
    exit 2
else
    (cd "$host" && blood build packages/hexnpu_serve/src/hexnpu.blood --release --opt 3 --lto thin -o .blood/hexnpu)
fi

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/bin" "$stage/share/hexengine" "$root/dist"
install -m 755 "$bin" "$stage/bin/hexnpu"
install -m 644 "$dsp/libhex2_skel.so" "$stage/share/hexengine/"
if [[ -f "$dsp/libhex2_skel_v79.so" ]]; then
    install -m 644 "$dsp/libhex2_skel_v79.so" "$stage/share/hexengine/"
fi
cp "$root"/{LICENSE,THIRD_PARTY_NOTICES.md,install.sh} "$stage/"
cd "$root/dist"
tar --owner=0 --group=0 --numeric-owner -czf "$archive" -C "$stage" bin share LICENSE THIRD_PARTY_NOTICES.md install.sh
sha256sum "$archive" > SHA256SUMS.txt
echo "Created dist/$archive and dist/SHA256SUMS.txt"
