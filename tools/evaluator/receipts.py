#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Select a receipt by its statement fields from an already verified evaluator log."""

import argparse
import json
from pathlib import Path
import sys


def matches_fields(statement, fields):
    for path, expected in fields:
        value = statement
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value != expected:
            return False
    return True


def validate_log(log, fields=()):
    """Check continuity and the expected subject of a signature-verified log."""
    for sequence, line in enumerate(log.splitlines(), 1):
        statement = json.loads(json.loads(line)["statement"])
        if statement.get("sequence") != sequence or not matches_fields(statement, fields):
            raise ValueError("signed log has an unexpected sequence or statement binding")


def select_receipt(log, kind, fields=(), *, latest=False):
    matches = []
    for line in log.splitlines():
        statement = json.loads(json.loads(line)["statement"])
        if statement.get("kind") == kind and matches_fields(statement, fields):
            matches.append(line + b"\n")
    if not matches:
        return None
    if len(matches) != 1 and not latest:
        raise ValueError("multiple signed receipts match the same operation")
    return matches[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("kind", nargs="?", help="omit to validate every statement and its sequence")
    parser.add_argument("--field", action="append", default=[])
    args = parser.parse_args()
    try:
        fields = [field.split("=", 1) for field in args.field]
        if any(len(field) != 2 or not field[0] for field in fields):
            raise ValueError("field filters must have the form path=value")
        log = args.log.read_bytes()
        if args.kind is None:
            validate_log(log, fields)
            return 0
        receipt = select_receipt(log, args.kind, fields)
    except (OSError, ValueError, KeyError) as error:
        print(f"receipt: {error}", file=sys.stderr)
        return 2
    if receipt is None:
        return 1
    sys.stdout.buffer.write(receipt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
