#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: AME_GEM5=/path/to/AME_gem5 bash run.sh scalar" >&2
    echo "For a case file: bash run.sh case path/to/case.json" >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
mode=$1
if [[ "$mode" == case ]]; then
    [[ $# == 2 && -f "$2" ]] || usage
else
    [[ $# == 1 ]] || usage
fi
case "$mode" in
    scalar) definition=CASE_SCALAR ;;
    case) definition=CASE_CUSTOM ;;
    *) usage ;;
esac

lab=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${AME_GEM5:?Set AME_GEM5 to the fixed AME_gem5 checkout}"
gem5_root=$(cd "$AME_GEM5" && pwd)
runtime="$gem5_root/example/common"
gem5="${GEM5_BIN:-$gem5_root/build/RISCV/gem5.opt}"
[[ -f "$runtime/crt0.S" && -f "$runtime/runtime.c" && -f "$runtime/link.ld" ]] || {
    echo "Missing the AME_gem5 standalone runtime under $runtime" >&2
    exit 2
}

results="${ZTT_RESULTS:-$lab/results}"
mkdir -p "$results"
results=$(cd "$results" && pwd)
out=$(mktemp -d "$results/$mode.XXXXXX")
elf="$out/probe.elf"
echo "Artifacts: $out"
prefix=${RISCV_PREFIX:-riscv64-unknown-elf-}
git -C "$gem5_root" rev-parse HEAD > "$out/gem5-source.txt" 2>/dev/null || true

flags=(-mabi=lp64d -O2 -g -Wall -Wextra -Werror -ffreestanding -fno-builtin
       -mcmodel=medany -fno-unwind-tables -fno-asynchronous-unwind-tables
       -ffunction-sections -fdata-sections -D"$definition" -I"$runtime/include")
sources=("$runtime/crt0.S" "$runtime/runtime.c" "$lab/main.c" "$lab/trap.S")
link=(-nostdlib -static -Wl,-T,"$runtime/link.ld" -Wl,--gc-sections -Wl,--build-id=none)

if [[ "$mode" == case ]]; then
    cp "$2" "$out/case.json"
    PYTHONDONTWRITEBYTECODE=1 python3 "$lab/case_recipe.py" "$out/case.json" "$out"
    flags+=(-I"$lab")
    sources+=("$out/case.S" "$out/case.c")
fi

compiler=${prefix}gcc
disassembler=${prefix}objdump
flags+=(-march=rv64gc -fno-tree-vectorize)
disasm_flags=(-d)

{
    printf '%q ' "$compiler" "${flags[@]}" "${sources[@]}" "${link[@]}" -o "$elf"
    printf '\n'
    "$compiler" --version
    "$compiler" "${flags[@]}" "${sources[@]}" "${link[@]}" -o "$elf"
} 2>&1 | tee "$out/build.log"

"$disassembler" "${disasm_flags[@]}" "$elf" > "$out/probe.dis"
"${prefix}readelf" -h -l -A -s "$elf" > "$out/probe.readelf"
if [[ "${ZTT_BUILD_ONLY:-0}" == 1 ]]; then
    exit 0
fi

[[ -x "$gem5" && -f "$gem5_root/example/ame_config.py" ]] || {
    echo "Build AME_gem5 or set GEM5_BIN to its executable." >&2
    exit 2
}
debug=()
trace_default=0
if [[ "$mode" == case ]]; then
    trace_default=1
fi
if [[ "${ZTT_TRACE:-$trace_default}" == 1 ]]; then
    debug=(--debug-flags=Exec --debug-file=exec.log)
fi
cmdline=$(python3 -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$elf")
run_status=0
{
    printf '%q ' "$gem5" -d "$out/m5out" "${debug[@]}" \
        "$gem5_root/example/ame_config.py" --cpu minor --mem-size 128MiB --cmd "$cmdline"
    printf '\n'
    timeout "${ZTT_TIMEOUT:-60s}" "$gem5" -d "$out/m5out" "${debug[@]}" \
        "$gem5_root/example/ame_config.py" --cpu minor --mem-size 128MiB --cmd "$cmdline"
} 2>&1 | tee "$out/run.log" || run_status=$?
sed -n 's/^ACTUAL //p' "$out/run.log" > "$out/actual.txt"
target_pc=$(awk '$NF == "ztt_target" { sub(/^0+/, "", $2); print "0x" $2; exit }' "$out/probe.readelf")
if [[ -n "$target_pc" ]]; then
    {
        printf 'Target address: %s\n' "$target_pc"
        if [[ -f "$out/m5out/exec.log" ]]; then
            grep -im 3 -E "[[:space:]]${target_pc}([[:space:]]|@)" "$out/m5out/exec.log" ||
                echo "No target line found in the execution trace"
        else
            echo "No execution trace was saved"
        fi
    } > "$out/target.log"
fi
if (( run_status != 0 )); then
    exit "$run_status"
fi
grep -Fxq "PASS $mode" "$out/run.log" || {
    echo "No guest PASS marker. See $out/run.log" >&2
    exit 2
}
