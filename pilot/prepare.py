"""Prepare the explicitly limited bridge and checker for the sample."""

from pathlib import Path
import re
import sys

from reference import read_inputs, read_i32


def main():
    root = Path(sys.argv[1])
    ir = (root / "buddy.ll").read_text()
    old_symbol = "@llvm.riscv.buddy.mma.w.mm"
    declaration = re.search(
        r"^declare void " + re.escape(old_symbol) + r"\(ptr, ptr, ptr, i64, i64, i64\)",
        ir,
        re.M,
    )
    call = re.search(
        r"\bcall void " + re.escape(old_symbol) + r"\([^\n]+?i64 4, i64 4, i64 4\)",
        ir,
    )
    if not declaration or not call or ir.count("@llvm.riscv.buddy.") != 2:
        raise SystemExit("adapter expects one legacy i32 matrix multiply for 4 by 4 tiles")
    if "@ztt_mma_i32_4x4" in ir:
        raise SystemExit("reserved Ztt adapter symbol already present")
    register_types = re.search(r"^define void @ame_case\(([^\n]+?)\)", ir, re.M)
    if not register_types or len(register_types[1].split(",")) != 3:
        raise SystemExit("expected the sample ame_case function with three pointer parameters")
    try:
        matrices = read_inputs(root / "input.txt")
        answers = read_i32((root / "expected.txt").read_text().split(), "expected answer", 16)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    arrays = {"a": matrices["a"], "b": matrices["b"], "c_seed": matrices["c"], "expected": answers}
    declarations = []
    for name, numbers in arrays.items():
        values = ", ".join(map(str, numbers))
        declarations.append(f"_Alignas(16) static const int32_t {name}[16] = {{{values}}};")
    (root / "case_data.h").write_text("\n".join(declarations) + "\n")
    # Preserve the translated function and all dataflow. Retarget only the named call.
    (root / "ztt.ll").write_text(ir.replace(old_symbol, "@ztt_mma_i32_4x4"))


if __name__ == "__main__":
    main()
