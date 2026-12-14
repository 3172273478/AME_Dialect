"""Build a single-instruction probe from case.json for the fixed gem5 profile."""

import csv
import json
from pathlib import Path
import re
import sys

from encode import encode


TYPES = {"i32": 0x40000020, "u32": 0x20, "f32": 0x20300120}
CSRS = {
    "amenlen": 0xCC0, "ameudsz": 0xCC1, "amestype": 0xCC2,
    "ameown": 0xCC3, "amefflags": 0xCC4, "amexsat": 0xCC5, "amestatus": 0x800,
}
SCALARS = {f"a{i}" for i in range(8)}


def integer(value, bits):
    number = int(value, 0) if isinstance(value, str) else value
    if type(number) is not int or not -(1 << (bits - 1)) <= number < 1 << bits:
        raise ValueError(f"{value!r} does not fit in {bits} bits")
    return number & ((1 << bits) - 1)


def words(data, exact=None):
    if not isinstance(data, list) or not data or (exact is not None and len(data) != exact):
        size = f"exactly {exact}" if exact is not None else "one or more"
        raise ValueError(f"expected a list of {size} 32-bit values")
    return [integer(item, 32) for item in data]


def matrix(name):
    if not isinstance(name, str) or not re.fullmatch(r"m(?:[0-9]|[12][0-9]|3[01])", name):
        raise ValueError(f"invalid M register {name!r}")
    return int(name[1:])


def load_inventory():
    with Path(__file__).with_name("instructions.csv").open(encoding="utf-8", newline="") as stream:
        return {row["instruction"]: row for row in csv.DictReader(stream)}


def build(case):
    keys = {"instruction", "fields", "acquire", "types", "tiles", "buffers",
            "csrs", "registers", "before", "after", "expect", "initial_status", "expect_trap"}
    unknown = case.keys() - keys
    if unknown:
        raise ValueError("unknown case fields: " + ", ".join(sorted(unknown)))
    inventory = load_inventory()
    asm = [".text", ".globl ztt_generated", "ztt_generated:"]
    data = [".data"]
    declarations, checks = [], []
    buffers = {}

    def insn(name, fields):
        try:
            return f".4byte 0x{encode(inventory[name], fields):08x} # {name}"
        except KeyError:
            raise ValueError(f"unknown instruction {name!r}") from None

    def values(symbol, values):
        data.extend([".balign 16", f".globl {symbol}", f"{symbol}:",
                     ".4byte " + ", ".join(f"0x{n:08x}" for n in values)])

    def move_tile(name, symbol, read):
        number = matrix(name)
        asm.extend([f"la t2, {symbol}", "li t0, 0", "li t3, 16", "2:"])
        if read:
            asm.extend([insn("mmove32.x.m", {"rd": 6, "ms2": number, "rs1": 5}),
                        "sw t1, 0(t2)"])
        else:
            asm.extend(["lw t1, 0(t2)",
                        insn("mmove32.m.x", {"md": number, "rs2": 6, "rs1": 5})])
        asm.extend(["addi t0, t0, 1", "addi t2, t2, 4", "blt t0, t3, 2b"])

    target = case["instruction"]
    expect = case.get("expect", {})
    trap = case.get("expect_trap")
    if trap is not None and expect:
        raise ValueError("use either expect or expect_trap")
    if trap is None and not expect:
        raise ValueError("include at least one expected result")
    trap_cause = integer(trap, 64) if trap is not None else (1 << 64) - 1
    acquire = case.get("acquire", True)
    if type(acquire) is not bool or (target == "ame.acquire" and acquire):
        raise ValueError("acquire must be true or false; use false when testing ame.acquire")
    if acquire:
        asm.extend([insn("ame.acquire", {"rd": 5, "rs1": 0}),
                    "andi t0, t0, 1", "beqz t0, 1f"])

    for name, dtype in case.get("types", {}).items():
        bits = TYPES[dtype] if isinstance(dtype, str) and dtype in TYPES else integer(dtype, 32)
        asm.append(f"li t1, 0x{bits:x}")
        if re.fullmatch(r"acc[0-3]", name):
            asm.append(insn("asettyp", {"ad": int(name[-1]), "rs1": 6}))
        else:
            asm.append(insn("msettyp", {"md": matrix(name), "rs1": 6}))
    for index, (name, data_words) in enumerate(case.get("tiles", {}).items()):
        symbol = f"input_{index}"
        values(symbol, words(data_words, 16))
        move_tile(name, symbol, read=False)

    for index, (name, data_words) in enumerate(case.get("buffers", {}).items()):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("buffer names use letters, digits and underscores")
        if name in SCALARS or name in CSRS or re.fullmatch(r"m\d+", name):
            raise ValueError(f"buffer name {name!r} is reserved")
        symbol = f"buffer_{index}"
        initial = words(data_words)
        values(symbol, initial)
        buffers[name] = (symbol, len(initial))
    for name, value in case.get("csrs", {}).items():
        if name not in {"amestype", "amestatus", "amefflags", "amexsat"}:
            raise ValueError(f"cannot initialize CSR {name!r}")
        asm.extend([f"li t1, 0x{integer(value, 64):x}", f"csrw 0x{CSRS[name]:x}, t1"])
    for reg, value in case.get("registers", {}).items():
        if reg not in SCALARS:
            raise ValueError("scalar operands use a0 through a7")
        if isinstance(value, dict):
            symbol, size = buffers[value["buffer"]]
            offset = value.get("word", 0)
            if type(offset) is not int or not 0 <= offset < size:
                raise ValueError("buffer word must select an element in the array")
            asm.append(f"la {reg}, {symbol}+{4 * offset}")
        else:
            asm.append(f"li {reg}, 0x{integer(value, 64):x}")

    for helper in case.get("before", []):
        asm.append(insn(helper[0], helper[1]))
    setup_check = []
    if acquire and "amestatus" in expect:
        values("ztt_initial_status", [0])
        asm.extend(["csrr t1, 0x800", "la t2, ztt_initial_status", "sw t1, 0(t2)"])
        declarations.append("extern uint32_t ztt_initial_status;")
        initial = integer(case.get("initial_status", 0), 32)
        setup_check = [f"    if (ztt_initial_status != 0x{initial:x}U) {{",
                       '        fprintf(stderr, "UNRESOLVED initial amestatus=0x%08x\\n", ztt_initial_status);',
                       "        return 2;", "    }"]
    asm.extend([".globl ztt_target", "ztt_target:", insn(target, case["fields"])])

    for index, (name, value) in enumerate(expect.items()):
        if name not in SCALARS and name not in CSRS:
            continue
        symbol = f"state_{index}"
        data.extend([".balign 8", f".globl {symbol}", f"{symbol}:", ".8byte 0"])
        asm.append(f"la t2, {symbol}")
        if name in CSRS:
            asm.append(f"csrr t1, 0x{CSRS[name]:x}")
        asm.append(f"sd {name if name in SCALARS else 't1'}, 0(t2)")
        declarations.append(f"extern uint64_t {symbol};")
        checks.append(f'errors += check_state("{name}", {symbol}, 0x{integer(value, 64):x}ULL);')

    for helper in case.get("after", []):
        asm.append(insn(helper[0], helper[1]))
    for index, (name, value) in enumerate(expect.items()):
        if name in SCALARS or name in CSRS:
            continue
        if name in buffers:
            symbol, count = buffers[name]
            want = words(value, count)
        else:
            symbol = f"output_{index}"
            want = words(value, 16)
            values(symbol, [0] * 16)
            move_tile(name, symbol, read=True)
        declarations.extend([f"extern uint32_t {symbol}[];",
                             f"static const uint32_t want_{index}[] = {{"
                             + ", ".join(f"0x{n:08x}U" for n in want) + "};"])
        checks.append(f'errors += check_words("{name}", {symbol}, want_{index}, {len(want)});')

    asm.extend(["csrr t0, 0xcc3", "andi t0, t0, 1", "beqz t0, 3f",
                insn("ame.release", {}), "3:", "li a0, 0", "ret", "1:", "li a0, 2", "ret"])
    if trap is not None:
        checks.append('fprintf(stderr, "FAIL expected trap did not occur\\n");')
        checks.append("errors += 1;")

    c = [
        '#include "case_checks.h"',
        f"const uint64_t ztt_expected_mcause = 0x{trap_cause:x}ULL;",
        *declarations, "int verify_generated(void)", "{",
        "    int status = ztt_generated();",
        '    if (status != 0) { fprintf(stderr, "UNRESOLVED case setup\\n"); return status; }',
        *setup_check, "    int errors = 0;", *(f"    {check}" for check in checks),
        '    if (!errors) fprintf(stderr, "PASS case\\n");',
        "    return errors ? 1 : 0;", "}",
    ]
    return "\n".join(asm + data) + "\n", "\n".join(c) + "\n"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 case_recipe.py INPUT.json OUTPUT_DIRECTORY")
    try:
        case = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        assembly, checker = build(case)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        raise SystemExit(f"case file error: {error}") from None
    output = Path(sys.argv[2])
    (output / "case.S").write_text(assembly, encoding="utf-8")
    (output / "case.c").write_text(checker, encoding="utf-8")


if __name__ == "__main__":
    main()
