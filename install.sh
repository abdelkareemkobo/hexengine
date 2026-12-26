#!/bin/sh
set -eu

PREFIX=${HEXENGINE_PREFIX:-$HOME/.local}
archive=hexengine-linux-aarch64.tar.gz
release=https://github.com/abdelkareemkobo/hexengine/releases/latest/download
doctor=yes
src=

usage() {
    echo "Usage: install.sh [--from-local <dir>] [--no-doctor]" >&2
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --from-local) [ -n "${2:-}" ] || usage; src=$2; shift ;;
        --no-doctor) doctor=no ;;
        *) usage ;;
    esac
    shift
done

# A bundled installer works from any working directory, even offline.
if [ -z "$src" ] && [ "${0##*/}" = install.sh ]; then
    here=$(dirname "$0")
    if [ -f "$here/bin/hexnpu" ]; then src=$here; fi
fi

if [ -z "$src" ]; then
    src=$(mktemp -d)
    trap 'rm -rf "$src"' EXIT
    curl -fsSL --proto '=https' "$release/$archive" -o "$src/$archive"
    status=$(curl -sSL --proto '=https' -o "$src/SHA256SUMS.txt" -w '%{http_code}' "$release/SHA256SUMS.txt")
    case "$status" in
        200)
            digest=$(awk -v name="$archive" '$2 == name || $2 == "*" name {print $1}' "$src/SHA256SUMS.txt")
            [ -n "$digest" ] || { echo "Missing checksum entry for $archive in SHA256SUMS.txt" >&2; exit 1; }
            (cd "$src" && printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -)
            ;;
        *) echo "Checksum verification failed: SHA256SUMS.txt returned HTTP $status" >&2; exit 1 ;;
    esac
    tar -xzf "$src/$archive" -C "$src"
fi

skels=$src/share/hexengine
dest=$PREFIX/share/hexengine
if [ ! -f "$src/bin/hexnpu" ] || [ ! -f "$skels/libhex2_skel.so" ]; then
    echo "Expected an extracted HexEngine release in $src" >&2
    exit 1
fi
install_file() (
    tmp=$(mktemp "$PREFIX/$1.XXXXXXXX")
    trap 'rm -f "$tmp"' EXIT
    install -m "$2" "$src/$1" "$tmp"
    mv -f "$tmp" "$PREFIX/$1"
)

mkdir -p "$PREFIX/bin" "$dest"
install_file bin/hexnpu 755
if [ -f "$src/lib/libhexengine.so" ] && [ -f "$src/include/hexengine.h" ]; then
    mkdir -p "$PREFIX/lib" "$PREFIX/include"
    install_file lib/libhexengine.so 755
    install_file include/hexengine.h 644
fi
chip=$(cat /sys/devices/soc0/chip_id 2>/dev/null || true)
base=$skels/libhex2_skel.so
if [ -f "$skels/libhex2_skel_v79.so" ]; then
    cp "$skels/libhex2_skel_v79.so" "$dest/"
    case "$chip" in
        SM8750P|SM8750)
            cp "$base" "$dest/libhex2_skel_v81.so"
            base=$skels/libhex2_skel_v79.so
            ;;
    esac
fi
cp "$base" "$dest/libhex2_skel.so"
echo "Installed $PREFIX/bin/hexnpu"
if [ ! -r /dev/fastrpc-cdsp ] || [ ! -w /dev/fastrpc-cdsp ]; then
    echo 'Check the FastRPC driver and udev rule: KERNEL=="fastrpc-cdsp", TAG+="uaccess"' >&2
fi
if [ "$doctor" = yes ]; then
    HEXENGINE_SKEL_DIR="$dest" "$PREFIX/bin/hexnpu" doctor
fi
