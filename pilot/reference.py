"""Compute a 4x4 integer matrix reference without Buddy, Ruyi, or gem5."""

import argparse
from pathlib import Path


def read_i32(parts, label, count):
    if len(parts) != count:
        raise ValueError(f"{label} must contain {count} integers")
    try:
        values = [int(part, 10) for part in parts]
    except ValueError:
        raise ValueError(f"{label} must contain decimal integers") from None
    if any(value < -(1 << 31) or value >= 1 << 31 for value in values):
        raise ValueError(f"{label} must fit signed i32")
    return values


def read_inputs(path):
    rows = [line.split("#", 1)[0].split() for line in path.read_text().splitlines()]
    rows = [row for row in rows if row]
    if len(rows) != 12:
        raise ValueError("input needs 12 rows: four for A, four for B, four for initial C")
    values = [
        value for index, row in enumerate(rows, 1)
        for value in read_i32(row, f"row {index}", 4)
    ]
    return {"a": values[:16], "b": values[16:32], "c": values[32:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("left", choices=("a", "b"))
    parser.add_argument("right", choices=("a", "b"))
    args = parser.parse_args()
    try:
        data = read_inputs(args.data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    left, right, seed = data[args.left], data[args.right], data["c"]
    result = []
    for row in range(4):
        output_row = []
        for col in range(4):
            value = seed[4 * row + col]
            value += sum(left[4 * row + k] * right[4 * k + col] for k in range(4))
            if not -(1 << 31) <= value < 1 << 31:
                parser.error("result outside signed i32; choose smaller numbers for this exercise")
            output_row.append(value)
        result.append(output_row)
    for row in result:
        print(*row)


if __name__ == "__main__":
    main()
