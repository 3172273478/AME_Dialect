#!/usr/bin/env bash
set -euo pipefail

lab=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
profile=clang-runtime-u32-m32-a4

usage() {
    cat >&2 <<'HELP'
bash run.sh verify INPUT.mlir
bash run.sh all INPUT.mlir EXPECTED.txt [DATA.txt]
bash run.sh lower INPUT.mlir NEW_RESULT_DIRECTORY
bash run.sh stock RESULT_DIRECTORY
bash run.sh build RESULT_DIRECTORY EXPECTED.txt [DATA.txt]
bash run.sh simulate RESULT_DIRECTORY
HELP
    exit 2
}

verify() {
    : "${BUDDY_BIN:?Set BUDDY_BIN to the directory with the Buddy release tools}"
    "${BUDDY_BIN}/buddy-opt" "$1" -o /dev/null
    echo "PARSE OK"
}

lower() {
    local input=$1 out=$2
    : "${BUDDY_BIN:?Set BUDDY_BIN to the directory with the Buddy release tools}"
    mkdir "$out"
    cp "$input" "$out/input.mlir"
    "${BUDDY_BIN}/buddy-opt" "$out/input.mlir" \
        --lower-ame --expand-strided-metadata --convert-arith-to-llvm \
        --finalize-memref-to-llvm --convert-func-to-llvm=use-bare-ptr-memref-call-conv \
        --reconcile-unrealized-casts -o "$out/lowered.mlir" 2>&1 | tee "$out/lower.log"
    "${BUDDY_BIN}/buddy-translate" --buddy-to-llvmir "$out/lowered.mlir" \
        -o "$out/buddy.ll" 2>&1 | tee "$out/translate.log"
    if grep -E 'call void @llvm\.riscv\.buddy\.' "$out/buddy.ll" > "$out/buddy-call.txt"; then
        cat "$out/buddy-call.txt"
    else
        echo "LLVM IR emitted without a matching Buddy AME call" | tee -a "$out/translate.log"
    fi
}

stock() {
    local out=$1 status=0
    : "${BUDDY_BIN:?Set BUDDY_BIN to the directory with the Buddy release tools}"
    # Prevent a large core dump if the backend aborts.
    (
        ulimit -c 0
        timeout 60s "${BUDDY_BIN}/buddy-llc" "$out/buddy.ll" -filetype=asm \
            -mtriple=riscv64 -target-abi=lp64d -mattr=+m,+v,+buddyext \
            -o "$out/stock.s"
    ) > "$out/stock.log" 2>&1 || status=$?
    printf 'stock_exit=%s\n' "$status" | tee -a "$out/stock.log"
    return "$status"
}

build() {
    local out=$1 expected=$2 data=${3:-$lab/input-ab.txt}
    : "${RUYI_CLANG:?Set RUYI_CLANG to the Ztt Clang executable}"
    : "${AME_GEM5:?Set AME_GEM5 to the fixed gem5 source directory}"
    local runtime="$AME_GEM5/example/common"
    local llvm_bin
    llvm_bin=$(cd "$(dirname "$RUYI_CLANG")" && pwd)
    local flags=(--target=riscv64-unknown-elf -march=rv64gc_ztt -mabi=lp64d
                 -mztt-profile="$profile" -fno-vectorize -fno-slp-vectorize -mcmodel=medany)
    cp "$expected" "$out/expected.txt"
    cp "$data" "$out/input.txt"
    PYTHONDONTWRITEBYTECODE=1 python3 "$lab/prepare.py" "$out"
    {
        "$RUYI_CLANG" --version
        "$RUYI_CLANG" --target=riscv64-unknown-elf -march=rv64gc -mabi=lp64d \
            -mcmodel=medany -O2 -Wno-override-module -c "$out/ztt.ll" -o "$out/ame_case.o"
        "$RUYI_CLANG" "${flags[@]}" -O2 -ffreestanding -fno-builtin \
            -ffunction-sections -fdata-sections \
            -Wall -Wextra -Werror -I"$runtime/include" -I"$out" \
            "$runtime/crt0.S" "$runtime/runtime.c" "$lab/check.c" "$lab/ztt_bridge.c" \
            "$out/ame_case.o" -nostdlib -static --ld-path="$llvm_bin/ld.lld" \
            -Wl,-T,"$runtime/link.ld" -Wl,--gc-sections -Wl,--build-id=none -o "$out/program.elf"
        "$llvm_bin/llvm-objdump" -d --mattr=+ztt "$out/program.elf" > "$out/program.dis"
    } 2>&1 | tee "$out/build.log"
    awk '/[[:space:]]mmulacc\.2d[[:space:]]/ {
        address = $1
        sub(/:$/, "", address)
        print "0x" address
    }' "$out/program.dis" > "$out/target-pc.txt"
    if [[ $(wc -l < "$out/target-pc.txt") -ne 1 ]]; then
        echo "Expected exactly one matrix multiply in the linked ELF" >&2
        return 2
    fi
}

simulate() {
    local out=$1 gem5_status=0
    : "${AME_GEM5:?Set AME_GEM5 to the fixed gem5 source directory}"
    local gem5="${GEM5_BIN:-$AME_GEM5/build/RISCV/gem5.opt}"
    local pc
    pc=$(cat "$out/target-pc.txt")
    local command
    command=$(python3 -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$out/program.elf")
    timeout 60s "$gem5" -d "$out/m5out" --debug-flags=Exec --debug-file=exec.log \
        "$AME_GEM5/example/ame_config.py" --cpu minor --mem-size 128MiB --cmd "$command" \
        2>&1 | tee "$out/run.log" || gem5_status=$?
    sed -n 's/^OUTPUT_C //p' "$out/run.log" > "$out/actual.txt"
    {
        printf 'Target address: %s\n' "$pc"
        if [[ -f "$out/m5out/exec.log" ]]; then
            grep -E "[[:space:]]${pc}[[:space:]].*ztt_mmulacc_2d" "$out/m5out/exec.log" || true
        fi
    } > "$out/target.log"
    local status=$gem5_status
    if (( gem5_status == 0 )) &&
        { ! grep -Fq 'PASS all 16 values' "$out/run.log" ||
          ! grep -Fq 'ztt_mmulacc_2d' "$out/target.log"; }; then
        echo "Missing the output check or target instruction record" | tee -a "$out/run.log"
        status=2
    fi
    printf 'gem5_exit=%s\ncase_exit=%s\n' "$gem5_status" "$status" | tee -a "$out/run.log"
    return "$status"
}

case ${1:-} in
    verify)
        [[ $# == 2 ]] || usage
        verify "$2"
        ;;
    lower)
        [[ $# == 3 ]] || usage
        lower "$2" "$3"
        ;;
    stock)
        [[ $# == 2 ]] || usage
        stock "$2"
        ;;
    build)
        [[ $# == 3 || $# == 4 ]] || usage
        build "$2" "$3" "${4:-}"
        ;;
    simulate)
        [[ $# == 2 ]] || usage
        simulate "$2"
        ;;
    all)
        [[ $# == 3 || $# == 4 ]] || usage
        mkdir -p "$lab/results"
        base=$(mktemp -d "$lab/results/sample.XXXXXX")
        out="$base/evidence"
        printf 'Results: %s\n' "$out"
        lower "$2" "$out"
        build "$out" "$3" "${4:-}"
        simulate "$out"
        ;;
    *) usage ;;
esac
