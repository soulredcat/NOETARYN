# SPDX-License-Identifier: Apache-2.0
"""Human-invoked offline smoke command; report writes are explicit and atomic."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from .evaluation import run_smoke


def main() -> int:
    p = argparse.ArgumentParser(prog="noetaryn")
    sub = p.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="run open synthetic reference benchmark")
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--out", type=Path)
    args = p.parse_args()
    report = run_smoke(args.seed)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=args.out.parent, prefix=".smoke-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, args.out)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    print(payload, end="")
    return 0 if report["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
