#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Select a receipt by its statement fields from an already verified evaluator log."""

import argparse
import json
from pathlib import Path
import sys


def select_receipt(log, kind, fields=(), *, latest=False):
    matches = []
    for line in log.splitlines():
        envelope = json.loads(line)
        statement = json.loads(envelope["statement"])
        if statement.get("kind") != kind:
            continue
        selected = True
        for path, expected in fields:
            value = statement
            for part in path.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value != expected:
                selected = False
                break
        if selected:
            matches.append(line + b"\n")
    if not matches:
        return None
    if len(matches) != 1 and not latest:
        raise ValueError("multiple signed receipts match the same operation")
    return matches[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("kind")
    parser.add_argument("--field", action="append", default=[])
    args = parser.parse_args()
    try:
        fields = [field.split("=", 1) for field in args.field]
        if any(len(field) != 2 or not field[0] for field in fields):
            raise ValueError("field filters must have the form path=value")
        receipt = select_receipt(args.log.read_bytes(), args.kind, fields)
    except (OSError, ValueError, KeyError) as error:
        print(f"receipt: {error}", file=sys.stderr)
        return 2
    if receipt is None:
        return 1
    sys.stdout.buffer.write(receipt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
