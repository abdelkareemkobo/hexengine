#!/usr/bin/env bash
# Usage: generate_vm_core.sh OUT_DIR [HOST_GENERATED_DIR]
set -euo pipefail

mkdir -p "${1:?expected an output directory}"
out=$(cd "$1" && pwd)
source_dir=${2:-}
if [[ -n $source_dir ]]; then source_dir=$(cd "$source_dir" && pwd); fi
blood=${BLOOD_BIN:-blood}
if [[ -z $source_dir && $blood == */* ]]; then blood=$(realpath "$blood"); fi
cd "$(dirname "$0")/.."

# Relative names make the manifest portable across host / SDK mount points.
manifest() {
    sha256sum package.blood src/vm_core.blood scripts/generate_vm_core.sh scripts/ir_to_hexagon.py
    (cd "$1" && sha256sum vm_core_blood.h vm_core_hexagon.ll)
}

if [[ -n $source_dir ]]; then
    if ! manifest "$source_dir" | cmp -s - "$source_dir/vm_core.sha256"; then
        echo "Stale or incomplete VM core: rerun generate_vm_core.sh on the host" >&2
        exit 1
    fi
    if [[ ! $source_dir -ef $out ]]; then
        cp "$source_dir"/{vm_core_blood.h,vm_core_hexagon.ll,vm_core.sha256} "$out/"
    fi
    exit 0
fi

# --emit ir is not a cdylib build. Capture the actual wasm32 export shard
# during the same build that emits the header, before host clang consumes it.
work=$(mktemp -d "$out/.vm_core.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export VM_CORE_TMP=$work VM_CORE_CLANG=${BLOOD_RELEASE_CC:-${BLOOD_CC:-clang}}
cat > "$work/capture-cc" <<'EOF'
#!/bin/sh
set -eu
for arg do
    case "$arg" in
        *.ll)
            if grep -q '^define .*@hex2_blood_' "$arg"; then
                cp "$arg" "$(mktemp "$VM_CORE_TMP/shard.XXXXXXXX.ll")"
            fi ;;
    esac
done
exec "$VM_CORE_CLANG" "$@"
EOF
chmod +x "$work/capture-cc"

# Never reuse a store bound to another checkout or skip capture on an object-cache hit.
export BLOOD_DB="$work/store"
"$blood" load .
BLOOD_OBJ_CACHE=0 BLOOD_CC="$work/capture-cc" BLOOD_RELEASE_CC="$work/capture-cc" \
    "$blood" build blood_dsp --release --emit cdylib --target wasm32-unknown-unknown \
    --emit-header "$work/vm_core_blood.h" -o "$work/vm_core.wasm"
python3 scripts/ir_to_hexagon.py "$work" "$work/vm_core_hexagon.ll"
manifest "$work" > "$work/vm_core.sha256"
mv "$work"/{vm_core_blood.h,vm_core_hexagon.ll,vm_core.sha256} "$out/"
