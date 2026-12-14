"""Build the direct Ztt comparator for the tutorial's 4x4 i32 multiply."""

import argparse
import json
from pathlib import Path

from reference import read_inputs, read_i32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("left", choices=("a", "b"))
    parser.add_argument("right", choices=("a", "b"))
    args = parser.parse_args()
    try:
        data = read_inputs(args.data)
        expect = read_i32(args.expected.read_text().split(), "expected C", 16)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    template = Path(__file__).resolve().parent.parent / "isa/examples/mmulacc.2d.json"
    case = json.loads(template.read_text())
    case["tiles"] = {"m0": data[args.left], "m1": data[args.right], "m2": data["c"]}
    case["expect"]["m3"] = expect
    print(json.dumps(case, indent=2))


if __name__ == "__main__":
    main()
