#!/usr/bin/env bash
# Run in the SDK environment. Set BLOOD_VM_CORE_DIR to use host-generated IR.
set -euo pipefail

scripts=$(cd "$(dirname "$0")" && pwd)
pkg=$(cd "$scripts/.." && pwd)
repo=$(cd "$pkg/../.." && pwd)
mkdir -p "${BUILD_DIR:=$pkg/build}"
out=$(cd "$BUILD_DIR" && pwd)
if [[ -n ${HEXAGON_TOOLS_ROOT:-} ]]; then
    bin=$(cd "$HEXAGON_TOOLS_ROOT/Tools/bin" && pwd)
elif cc=$(command -v hexagon-clang); then
    bin=$(cd "$(dirname "$cc")" && pwd)
else
    echo 'Set HEXAGON_TOOLS_ROOT or add the Hexagon SDK Tools/bin to PATH' >&2
    exit 1
fi

if [[ -z ${BLOOD_VM_CORE_DIR:-} ]]; then
    blood=${BLOOD_BIN:-blood}
    if [[ $blood == */* ]]; then blood=$(realpath "$blood"); fi
    (
        cd "$pkg"
        "$blood" check
        "$blood" test --engine vm
        "$blood" lint
    )
fi
bash "$scripts/generate_vm_core.sh" "$out" "${BLOOD_VM_CORE_DIR:-}"

for arch in v81 v79 v73; do
    obj="$out/vm_core_$arch.o"
    sim="$out/sim_parity_$arch"
    echo "=== Compiling and auditing VM core ($arch) ==="
    "$bin/hexagon-clang" "-m$arch" -mhmx -fno-vectorize -fno-slp-vectorize \
        -G0 -fPIC -O3 -Wall -Werror -c "$out/vm_core_hexagon.ll" -o "$obj"
    "$bin/hexagon-llvm-readelf" -h "$obj" | grep -E 'Class|Machine|Flags'
    "$bin/llvm-nm" -u "$obj"
    "$bin/hexagon-llvm-objdump" -d "$obj" | awk '
        /(^|[^[:alnum:]_])(v[0-9]+|vmem|q[0-3])([^[:alnum:]_]|$)/ { print; hvx++ }
        /loop0/ { loops++ }
        END { printf "hvx_ops=%d loop0_ops=%d\n", hvx, loops; exit (hvx != 0) }
    '

    "$bin/hexagon-clang" "-m$arch" -O2 -Wall -Werror -I"$repo/include" -I"$out" \
        "$pkg/tests/sim_parity.c" "$obj" -o "$sim"
    echo "=== Running hexagon-sim --m$arch ==="
    # hexagon-sim can exit zero even when the guest main returned failure.
    log="$out/sim_parity_$arch.log"
    "$bin/hexagon-sim" "--m$arch" "$sim" 2>&1 | tee "$log"
    grep -Eq '^HEX2 BLOOD-ON-DSP PARITY: checks=[1-9][0-9]* mismatches=0[[:space:]]*$' "$log"
done
