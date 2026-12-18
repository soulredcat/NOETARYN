#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack a declared conversation protocol with its exact verified CAS objects.

The protocol and output belong to the private workspace. Exam questions and
held-out documents are never read by this operator tool.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def read_object(cli, cas, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid object digest")
    data = subprocess.run([str(cli), "cas", "cat", str(cas), digest], check=True, stdout=subprocess.PIPE).stdout
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("CAS object digest differs from its declaration")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("cas", type=Path)
    parser.add_argument("--store-cli", type=Path, default=ROOT / "target/release/noetaryn-store")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    def read(digest):
        return read_object(args.store_cli, args.cas, digest)

    tokens = read(protocol["token_manifest"]).decode("utf-8")
    tokenizer = read(protocol["tokenizer_manifest"]).decode("utf-8")
    spec = read(protocol["tokenizer"]).decode("utf-8")
    merges = read(json.loads(spec)["merges_sha256"])
    json.dump({"protocol": protocol, "token_manifest_json": tokens, "tokenizer_manifest_json": tokenizer,
               "tokenizer_spec_json": spec, "merges": list(merges)}, sys.stdout, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
