"""Print a v0.6 instruction word from the inventory and numeric operand fields."""

import argparse
import csv
from pathlib import Path


def encode(row, operands):
    """Fill the named five-bit fields, keeping every fixed bit intact."""
    fields = {name: int(shift) for name, shift in
              (field.split("@") for field in row["fields"].split())}
    if operands.keys() != fields.keys():
        raise ValueError("operand fields required: " + (" ".join(fields) or "(none)"))
    word = int(row["value"], 0)
    for name, shift in fields.items():
        index = operands[name]
        if not 0 <= index < 32:
            raise ValueError(f"{name} must be a register index from 0 to 31")
        word |= index << shift
    return word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", help="Ztt mnemonic, for example madd.ew")
    parser.add_argument("fields", nargs="*", help="numeric assignments, for example md=2")
    args = parser.parse_args()
    inventory = Path(__file__).with_name("instructions.csv")
    with inventory.open(encoding="utf-8", newline="") as stream:
        rows = {row["instruction"]: row for row in csv.DictReader(stream)}
    if args.instruction not in rows:
        parser.error(f"unknown Ztt mnemonic: {args.instruction}")
    try:
        operands = {}
        for field in args.fields:
            name, index = field.split("=", 1)
            if name in operands:
                raise ValueError(f"duplicate operand field: {name}")
            operands[name] = int(index, 0)
        word = encode(rows[args.instruction], operands)
    except ValueError as error:
        parser.error(str(error))
    print(f".4byte 0x{word:08x}")


if __name__ == "__main__":
    main()
